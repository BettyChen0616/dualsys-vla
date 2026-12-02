import json
from pathlib import Path
from types import SimpleNamespace
import time
import numpy as np
import pytest
from simplevla.harness_v4 import protocol
from simplevla.harness_v4.agent import Agent
from simplevla.harness_v4.feedback import receipt
from simplevla.harness_v4.memory import Memory
from simplevla.harness_v4.runtime import Runtime, PrimitiveEpisode
from x_harness.core.errors import ProgramError, InfrastructureError
from x_harness.harness.vlm import VLMResponse


def parse_h4(text, assess_previous_action=False):
    return protocol.parse(text, assess_previous_action, profile="h4")


def decision(tool="vla", args=None, first=True, progress=None):
    return {"progress": progress,
            "goal_updates": [{"goal": "apple inside basket", "status": "pending", "evidence": "on table"}] if first else [],
            "subtask": "perform the next operation", "tool": tool,
            "arguments": args if args is not None else {"instruction": "grasp the apple", "step": 12}}


@pytest.mark.parametrize("step", [5, 12, 40, 200])
def test_steps_are_control_steps(step):
    d = decision(args={"instruction": "grasp the apple", "step": step})
    assert parse_h4(json.dumps(d))["arguments"]["step"] == step


@pytest.mark.parametrize("step", [0, 4, 201, 12.0, True, "40"])
def test_bad_step_rejected(step):
    with pytest.raises(ProgramError):
        parse_h4(json.dumps(decision(args={"instruction": "pick", "step": step})))


def test_progress_and_duplicate_keys():
    with pytest.raises(ProgramError):
        parse_h4(json.dumps(decision()), True)
    with pytest.raises(ProgramError):
        parse_h4(json.dumps(decision())[:-1]+',"tool":"stop"}')
    with pytest.raises(ProgramError):
        parse_h4(json.dumps(decision())+json.dumps(decision()))
    with pytest.raises(ProgramError):
        parse_h4(json.dumps(decision(tool="move_to", args={"x":float('nan'),"y":0.0,"z":0.1})))


def test_goal_update_atomic_and_causal():
    m = Memory("h4")
    m.update_goals(decision(), 40)
    d = decision(first=False)
    d["goal_updates"] = [{"goal":"apple inside basket","status":"confirmed","evidence":"visible"},
                         {"goal":"new goal","status":"pending","evidence":""}]
    with pytest.raises(ProgramError):
        m.update_goals(d, 80)
    assert m.goals["apple inside basket"] == {"status":"pending","evidence":"on table","observation_id":40}


class ChunkVla:
    def __init__(self):
        self.calls = 0

    def act(self, images, state, text):
        self.calls += 1
        return np.tile([0, 0, .01, 0, 0, 0, 1], (50, 1))


class KernelRuntime:
    execute_vla = Runtime.execute_vla
    execute_move = Runtime.execute_move
    can_step = Runtime.can_step
    budget_code = Runtime.budget_code

    def __init__(self, max_steps=400):
        self.steps, self.max_steps, self.last_gripper = 0, max_steps, 1.0
        self.position, self.grips = np.zeros(3), []
        self.primitive_episode = SimpleNamespace(
            vla=ChunkVla(), finger_values=lambda: [.02, -.02],
            tcp_pose=lambda: (self.position.copy(), np.eye(3)), origin_rot=lambda: np.eye(3),
            vla_observation=lambda: (None, None))

    def remaining(self):
        return 100

    def _position(self):
        return self.position.copy()

    def _step(self, action):
        assert self.steps < self.max_steps
        self.steps += 1
        self.position += np.asarray(action[:3])*.05
        self.last_gripper = float(action[6])
        self.grips.append(self.last_gripper)


@pytest.mark.parametrize("step,limit,calls,executed", [(5,400,1,5),(12,400,3,12),(40,400,8,40),(40,3,1,3)])
def test_vla_kernel_exact_steps(step,limit,calls,executed):
    r=KernelRuntime(limit)
    out=r.execute_vla("grasp", step)
    assert r.steps == executed
    assert out["data"]["policy_calls"] == calls
    assert out["truncated"] == (executed < step)


def test_move_opens_only_after_reaching():
    r=KernelRuntime()
    out=r.execute_move(.1,0,0,"open")
    assert out["status"] == "completed"
    assert r.grips[-8:] == [-1.0]*8
    assert all(v == 1.0 for v in r.grips[:-8])
    assert out["data"]["gripper_phase_complete"]
    r=KernelRuntime(1)
    out=r.execute_move(.2,0,0,"open")
    assert out["status"] == "partial"
    assert r.grips == [1.0]
    assert not out["data"]["gripper_phase_complete"]


def test_move_rejects_without_steps_or_gripper_change():
    r=KernelRuntime()
    out=r.execute_move(.4,0,0,"open")
    assert out["code"] == "waypoint_required" and r.steps == 0
    assert r.last_gripper == 1


@pytest.mark.parametrize("site_id", [0, {"right": 0}])
def test_tcp_site_supports_both_robosuite_versions(site_id):
    native=SimpleNamespace(env=SimpleNamespace(
        env=SimpleNamespace(robots=[SimpleNamespace(eef_site_id=site_id)]),
        sim=SimpleNamespace(data=SimpleNamespace(site_xmat=np.eye(3).reshape(1,9)))),
        _position=lambda: np.zeros(3))
    pos,rot=PrimitiveEpisode(native).tcp_pose()
    assert pos.shape==(3,) and rot.shape==(3,3)


def observation(step):
    return {"observation_id":step,"eef_xyz_m":[.1,.2,.3],"gripper_qpos":[.02,-.02],"gripper_opening_m":.04}


def test_receipt_carries_physics_not_predicates():
    rec=receipt("a","vla",{"step":40},observation(0),observation(3),
                {"status":"partial","code":"episode_step_limit","truncated":True},20)
    assert rec["execution"]["executed_steps"] == 3
    assert rec["execution"]["requested_steps"] == 40
    assert "success" not in json.dumps(rec)
    m=Memory("h4")
    m.observe(observation(0),{})
    m.append(decision(),rec)
    ctx,_=m.context("task")
    assert ctx["recent_turns"][0]["receipt"] == rec
    assert ctx["assess_previous_action"]
    m.sam_cache['test']=True
    m.observe(observation(3),{})
    assert not m.sam_cache


class FakeRuntime:
    def __init__(self, limit=5, lose_success=False):
        self.task="put apple in basket"
        self.steps,self.max_steps,self.hz=0,limit,20
        self.stopped=self.success=False
        self.first_success_step=None
        self.frame_paths={}
        self.calls=[]
        self.lose_success=lose_success

    def remaining(self):
        return self.deadline-time.monotonic()

    def observe(self):
        return observation(self.steps)

    def execute(self,d):
        self.calls.append(d['tool'])
        if d['tool']=='stop':
            self.stopped=True
        elif d['tool']=='vla':
            self.steps+=min(d['arguments']['step'],self.max_steps-self.steps)
            self.success=not (self.lose_success and self.first_success_step is not None)
            if self.success and self.first_success_step is None:
                self.first_success_step=self.steps
        return {"status":"completed","code":"executed"}


class ScriptPlanner:
    def __init__(self,script):
        self.script=iter(script)
        self.contexts=[]

    def generate(self,ctx,images,timeout):
        self.contexts.append(ctx)
        value=next(self.script)
        if isinstance(value,Exception):
            raise value
        return VLMResponse(text=value if isinstance(value,str) else json.dumps(value))


def agent(script, runtime=None, turns=20):
    planner=ScriptPlanner(script)
    trace,audit=[],[]
    a=Agent(planner,runtime or FakeRuntime(),SimpleNamespace(max_turns=turns,episode_seconds=600,
             planner_timeout=120,out=Path('/tmp'),behavior_profile="h4"),trace.append,audit.append)
    return a,trace,audit,planner


ASSESS={"status":"completed","evidence":"visible object in basket"}


def test_final_stop_is_ordinary_and_success_is_not_auto_stop():
    a,t,au,p=agent([decision(args={"instruction":"place","step":5}),
                    decision('stop',{},False,ASSESS)])
    result=a.run()
    assert result['success'] and result['terminal_decision_turns']==1
    assert result['turns']==2
    assert 'terminal' not in json.dumps(p.contexts[-1])
    assert 'env_success' not in json.dumps(t)
    assert au[-1]['terminal_decision']


def test_final_nonstop_not_executed():
    a,t,_,_=agent([decision(args={"instruction":"place","step":5}),decision(first=False,progress=ASSESS)])
    result=a.run()
    assert a.runtime.calls==['vla']
    assert not result['success'] and result['ever_success']
    assert t[-1]['receipt']['status']=='rejected'
    assert t[-1]['receipt']['execution']['executed_steps']==0


def test_turn_limit_with_zero_step_sam_and_cache():
    d=decision('sam',{'targets':['apple'],'camera':'front'})
    a,t,_,_=agent([d,decision('sam',d['arguments'],False),decision('stop',{},False)],turns=2)
    result=a.run()
    assert a.runtime.calls==['sam','stop']
    assert result['sam_cache_hits']==1 and result['steps']==0
    assert t[1]['receipt']['cache']['hit']


def test_success_can_be_lost():
    a,_,_,_=agent([decision(),decision(first=False,progress=ASSESS),decision('stop',{},False,ASSESS)],
                   FakeRuntime(400,True))
    result=a.run()
    assert result['outcome']=='lost_after_success' and not result['success']


def test_format_errors_are_bounded_and_infra_propagates():
    a,_,_,_=agent(['bad']*3)
    assert a.run()['reason']=='protocol_error'
    assert not a.runtime.calls and not a.memory.goals
    a,t,_,_=agent([InfrastructureError('server down')])
    with pytest.raises(InfrastructureError):
        a.run()
    assert t[-1]['receipt']['code']=='infrastructure_error'


def test_tool_deadline_is_valid_truncation_not_infra_retry():
    r=FakeRuntime(400)
    def timed_out(d):
        r.steps=2
        r.deadline=0
        raise InfrastructureError('request exceeded episode deadline')
    r.execute=timed_out
    a,t,_,_=agent([decision()],r)
    result=a.run()
    assert result['valid'] and result['reason']=='time_limit'
    assert t[-1]['receipt']['execution']['executed_steps']==2
    assert t[-1]['receipt']['code']=='wall_time_limit'
