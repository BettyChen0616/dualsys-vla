"""Regression tests using RPent's own LIBERO fake and the real Lento dispatcher."""

import importlib.util
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
from rpent.dashboard.events import NullDashboardEventSink
from rpent.tools.toolkit import ToolCancelled

from simplevla.harness.runtime import OpenPiPolicy
from simplevla.lento.policy import OpenPiSession, policy_request
from simplevla.lento.robots.libero_vla import _guidance
from simplevla.lento.toolkit import LentoVlaToolkit


def _fake_class():
    path = (
        Path(__file__).resolve().parents[2]
        / "code/rpent-lento/tests/unit_tests"
        / "robots/libero/test_lento_surface.py"
    )
    spec = importlib.util.spec_from_file_location("upstream_lento_fixtures", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.FakeLiberoEnv


@pytest.fixture
def make(tmp_path):
    with ExitStack() as stack:

        def create(**kwargs):
            env = _fake_class()(**kwargs)
            model = Mock()
            model.predict.return_value = np.zeros((10, 7))
            kit = LentoVlaToolkit(
                runtime_kwargs={"env": env},
                policy=model,
                image_size=16,
                dashboard_events=NullDashboardEventSink(),
                state_output_dir=tmp_path / "state",
            )
            stack.callback(kit.close)
            return kit, env, model

        yield create


def invoke(kit, **kw):
    return kit.execute_tool("vla", {"instruction": "pick up the bowl", **kw}).data


def test_prefix_and_recovery(make):
    kit, env, model = make()
    chunk = np.zeros((10, 7))
    chunk[:5, 0] = 0.1
    chunk[:5, 6] = 1
    chunk[5:] = -1
    model.predict.return_value = chunk
    result = invoke(kit, max_steps=23)
    assert result["result"]["execution"] == {
        "requested_steps": 23,
        "executed_steps": 23,
        "policy_calls": 5,
        "yield_reason": "requested_steps_executed",
    }
    np.testing.assert_allclose(
        [call.args[0]["robot0_eef_pos"][0] for call in model.predict.call_args_list],
        np.arange(5) * 0.025,
    )
    assert all(x[0] == 0.1 and x[6] == 1 for x in env.actions)
    assert not result.get("_finish") and not result["state"]["task_success"]
    prev = result["state"]["observation_id"]
    kit.execute_tool("set_gripper", {"gripper": -1, "steps": 2})
    result = invoke(kit, max_steps=1)
    assert model.predict.call_args.args[0]["robot0_gripper_qpos"][0] == 0.04
    assert result["state"]["observation_id"] != prev
    assert kit._control_steps == len(env.actions) == 26
    assert "vla" in result["state"]["available_primitives"]


@pytest.mark.parametrize("solved", [True, False])
def test_terminal_inside_chunk(make, solved):
    kit, env, model = make(
        **{("success_after_steps" if solved else "truncate_after_steps"): 17}
    )
    result = invoke(kit)
    assert result["_finish"] and result["status"] == (
        "success" if solved else "failure"
    )
    assert result["result"]["execution"]["executed_steps"] == 17
    assert invoke(kit)["_finish"]
    assert (
        kit._control_steps == len(env.actions) == 17 and model.predict.call_count == 4
    )


@pytest.mark.parametrize(
    "actions", [np.zeros((0, 7)), np.zeros((5, 8)), np.full((2, 7), np.nan)]
)
def test_invalid_actions(make, actions):
    kit, env, model = make()
    model.predict.return_value = actions
    assert invoke(kit)["result"]["status"] == "execution_failed"
    assert not env.actions


@pytest.mark.parametrize(
    "kw",
    [
        {"max_steps": 0},
        {"max_steps": True},
        {"duration_s": 1},
        {"instruction": "  "},
        {"max_steps": 1001},
    ],
)
def test_arguments(make, kw):
    kit, env, model = make()
    assert invoke(kit, **kw)["result"]["status"] == "argument_error"
    model.predict.assert_not_called()
    assert not env.actions


def test_cancel_at_step(make, monkeypatch):
    kit, env, _model = make()

    def check():
        if len(env.actions) == 3:
            raise ToolCancelled("cancel step 3")

    monkeypatch.setattr(kit, "raise_if_cancelled", check)
    assert invoke(kit)["interrupted"]
    assert len(env.actions) == kit._control_steps == 3


def raw():
    image = np.arange(40 * 32 * 3, dtype=np.uint8).reshape(40, 32, 3)
    return {
        "agentview_image": image,
        "robot0_eye_in_hand_image": image[::-1],
        "robot0_eef_pos": np.array([0.0, -0.2, 1.1]),
        "robot0_eef_quat": np.array([1.0, 0.0, 0.0, 0.0]),
        "robot0_gripper_qpos": np.array([0.02, -0.02]),
    }


def test_h1_codec_equivalence():
    from openpi_client import msgpack_numpy

    before = OpenPiPolicy("localhost", 1, None)
    before.connection = Mock()
    before.connection.recv.return_value = msgpack_numpy.packb(
        {"actions": np.zeros((5, 7))}
    )
    before.predict(raw(), "test", 10)
    reference = msgpack_numpy.unpackb(before.connection.send.call_args.args[0])
    candidate = policy_request(raw(), "test")
    assert candidate.keys() == reference.keys()
    for key, value in candidate.items():
        np.testing.assert_array_equal(value, reference[key], strict=True)


@pytest.mark.parametrize("cancel", [False, True])
def test_late_response_isolation(monkeypatch, cancel):
    from openpi_client import msgpack_numpy
    from websockets.sync import client

    metadata = msgpack_numpy.packb({})
    stale, fresh = Mock(), Mock()
    late = msgpack_numpy.packb({"actions": np.zeros((5, 7))})
    current = msgpack_numpy.packb({"actions": np.ones((5, 7))})
    stale.recv.side_effect = [
        metadata,
        ToolCancelled("cancel") if cancel else OSError("timeout"),
        late,
    ]
    fresh.recv.side_effect = [metadata, current]
    monkeypatch.setattr(client, "connect", Mock(side_effect=[stale, fresh]))
    session = OpenPiSession("127.0.0.1", 1)
    with pytest.raises(ToolCancelled if cancel else OSError):
        session.predict(raw(), "a", lambda: None)
    stale.close.assert_called_once()
    assert session.predict(raw(), "b", lambda: None).all()
    session.close()


@pytest.mark.parametrize("mode", ["molmo", "pixel"])
def test_prompt(mode):
    p = _guidance({"planner": "stateless", "pointing_mode": mode})
    assert "No VLA" not in p.sections["GENERAL"]
    assert "robo.vla" in p.sections["GENERAL"] and "vla" in p.sections["CAPABILITIES"]


@pytest.mark.parametrize(
    "name, args",
    [
        ("python", '{"code":"pass"}'),
        ("__import__", "{}"),
        ("data_read", "{}"),
        ("vla", '{"max_steps":401}'),
        ("vla", '{"max_steps":true}'),
        ("move_delta", '{"dxyz":[NaN,0,0]}'),
        ("finish", "[]"),
    ],
)
def test_json_only_boundary(name, args):
    from simplevla.lento.json_probe import GEOMETRY, parse_action

    call = {"type": "function", "function": {"name": name, "arguments": args}}
    with pytest.raises((ValueError, TypeError)):
        parse_action({"tool_calls": [call]}, GEOMETRY | {"vla"})


def test_json_single_function_only():
    from simplevla.lento.json_probe import GEOMETRY, parse_action

    call = {
        "type": "function",
        "function": {"name": "vla", "arguments": '{"instruction":"lift"}'},
    }
    for calls in ([], [call, call]):
        with pytest.raises(ValueError):
            parse_action({"tool_calls": calls}, GEOMETRY | {"vla"})
    with pytest.raises(ValueError):
        parse_action({"tool_calls": [call]}, GEOMETRY)
    assert parse_action({"tool_calls": [call]}, GEOMETRY | {"vla"}) == (
        "vla",
        {"instruction": "lift"},
    )


def test_receive_deadline(monkeypatch):
    from openpi_client import msgpack_numpy
    from websockets.sync import client

    from simplevla.lento import policy

    ws = Mock()
    ws.recv.side_effect = [msgpack_numpy.packb({}), TimeoutError()]
    monkeypatch.setattr(client, "connect", Mock(return_value=ws))
    clock = Mock()
    clock.monotonic.side_effect = [0.0, 0.1, 0.2, 3.0]
    monkeypatch.setattr(policy, "time", clock)
    session = OpenPiSession("127.0.0.1", 1, timeout_s=2)
    with pytest.raises(TimeoutError, match="OpenPI response timed out"):
        session.predict(raw(), "lift", lambda: None)
    ws.close.assert_called_once()
    assert session._ws is None


def test_json_nested_target():
    import json

    from simplevla.lento.json_probe import GEOMETRY, parse_action

    target = {"pixel_xy": [245, 257], "observation_id": "fresh"}
    args = {"target": json.dumps(target), "explanation": "inspect"}
    call = {
        "type": "function",
        "function": {"name": "move_pose", "arguments": json.dumps(args)},
    }
    name, kw = parse_action({"tool_calls": [call]}, GEOMETRY)
    assert name == "move_pose" and kw["target"] == target
