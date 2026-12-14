"""Subscription teacher adapter; only visible H1 decisions reach the SFT trace."""
import json
import os
from pathlib import Path
import signal
import subprocess
import tempfile
import time

from simplevla.sft.codex_budget import BudgetStop, guard


class CollectionCodexPlanner:
    def __init__(self, model, effort, budget_dir, episode_dir):
        self.model, self.effort = model, effort
        self.budget_dir, self.episode_dir = budget_dir, episode_dir
        self.calls = 0

    def generate(self, context, images, timeout):
        from simplevla.harness_v4.protocol import H1Response, context_text, system_prompt, tool_schemas
        from x_harness.harness.vlm import VLMResponse
        from x_harness.core.errors import InfrastructureError
        self.calls += 1
        started = time.monotonic()
        try:
            quota = guard(self.budget_dir)
        except (BudgetStop, OSError, ValueError) as exc:
            raise InfrastructureError(f"Codex quota guard stopped: {exc}") from exc
        remaining = timeout - (time.monotonic() - started)
        if remaining <= 0:
            raise InfrastructureError("No planner time remains after quota check")
        logs = self.episode_dir / "teacher_calls"
        logs.mkdir(exist_ok=True)
        metadata = dict(model=self.model, reasoning_effort=self.effort, quota=quota,
                        requested_max_tokens=8192, effective_max_tokens=None,
                        server_token_cap_supported=False, hidden_reasoning_supervised=False)
        with tempfile.TemporaryDirectory(prefix="h1-astra-") as tmp:
            folder = Path(tmp)
            schema, output = folder / "schema.json", folder / "response.json"
            schema.write_text(json.dumps(H1Response.model_json_schema()))
            command = ["codex", "exec", "--ephemeral", "--skip-git-repo-check",
                       "--ignore-user-config", "--sandbox", "read-only", "--disable", "shell_tool",
                       "-c", 'web_search="disabled"', "-C", tmp, "-m", self.model,
                       "-c", f'model_reasoning_effort="{self.effort}"',
                       "--output-schema", str(schema), "--output-last-message", str(output), "--json"]
            for _, path in images:
                command.extend(["--image", str(path.resolve())])
            prompt = system_prompt("h1")
            prompt += ("\nReturn only the structured response. Put one JSON object serialized as a string "
                       "in arguments_json. The harness owns execution.\nTools: " + json.dumps(tool_schemas(1)))
            prompt += "\nContext: " + context_text(context)
            prompt += "\nImages in order: " + json.dumps([label for label, _ in images])
            process = None
            try:
                process = subprocess.Popen([*command, "-"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                           stderr=subprocess.PIPE, text=True, start_new_session=True)
                stdout, stderr = process.communicate(prompt, timeout=remaining)
                if process.returncode:
                    raise InfrastructureError(f"Codex exited {process.returncode}; see teacher_calls")
                usage = {}
                for line in stdout.splitlines():
                    try:
                        event = json.loads(line)
                    except ValueError:
                        continue
                    if event.get("type") == "turn.completed":
                        usage = event.get("usage") or {}
                metadata["usage"] = usage
                text = output.read_text()
                metadata["visible_response_characters"] = len(text)
                return VLMResponse(text=text, model=self.model, provider="codex",
                                   latency_s=time.monotonic()-started,
                                   input_tokens=usage.get("input_tokens", 0),
                                   output_tokens=usage.get("output_tokens", 0))
            except (OSError, subprocess.TimeoutExpired) as exc:
                metadata["error"] = type(exc).__name__
                raise InfrastructureError(f"Astra request failed: {type(exc).__name__}") from exc
            finally:
                if process is not None and process.poll() is None:
                    os.killpg(process.pid, signal.SIGTERM)
                    try:
                        process.wait(timeout=3)
                    except subprocess.TimeoutExpired:
                        os.killpg(process.pid, signal.SIGKILL)
                        process.wait()
                metadata["elapsed_s"] = time.monotonic()-started
                # No hidden reasoning is copied into either metadata or training decisions.
                (logs / f"call-{self.calls:03d}.json").write_text(json.dumps(metadata, indent=2))
