"""X-Harness transport with explicit Qwen inference settings."""
import json
from x_harness.harness.vlm import OpenAIClient
from .protocol import system_prompt, context_text, tool_schemas
from x_harness.core.errors import ProgramError


class QwenClient(OpenAIClient):
    def __init__(self, *args, profile="h1", **kwargs):
        super().__init__(*args, **kwargs)
        self.profile = profile

    def request(self, messages, system, effort, max_tokens):
        url, headers, body = super().request(messages, system, effort, max_tokens)
        body.update(temperature=0, top_p=1,
                    chat_template_kwargs={"enable_thinking": False})
        if self.profile == "h1":
            body.update(tools=tool_schemas(1), tool_choice="auto")
        else:
            body["response_format"] = {"type": "json_object"}
        return url, headers, body

    def parse(self, data):
        reply = super().parse(data)
        if self.profile == "h1":
            message = (data.get("choices") or [{}])[0].get("message") or {}
            calls = message.get("tool_calls") or []
            if len(calls) != 1 or calls[0].get("type") != "function":
                raise ProgramError("Return exactly one native function call")
            function = calls[0].get("function") or {}
            reply["text"] = json.dumps({"decision": reply["text"], "tool": function.get("name"),
                                        "arguments_json": function.get("arguments")}, ensure_ascii=False)
        return reply


class Planner:
    def __init__(self, model, url, max_tokens=None, profile="h1"):
        self.profile = profile
        max_tokens = max_tokens or (768 if profile == "h1" else 1024)
        self.client = QwenClient(model, api="chat", base_url=url, api_key="EMPTY",
                                 max_tokens=max_tokens, max_images=6, retries=0, profile=profile)

    def generate(self, context, images, timeout):
        parts = [context_text(context)]
        for label, path in images:
            parts.extend([label, {"jpeg": path.read_bytes()}])
        return self.client.generate(parts, system=system_prompt(self.profile), timeout=timeout)


class CodexPlanner:
    """Isolated Codex transport returning the same JSON decision as local VLMs."""
    def __init__(self, model, effort=None, profile="h1"):
        self.model, self.effort, self.profile = model, effort, profile

    def generate(self, context, images, timeout):
        import subprocess
        import tempfile
        import time
        from pathlib import Path
        from x_harness.harness.vlm import VLMResponse
        from x_harness.core.errors import InfrastructureError
        from .protocol import Decision, H1Response
        with tempfile.TemporaryDirectory(prefix="h4-codex-") as folder:
            schema, output = Path(folder) / "schema.json", Path(folder) / "reply.txt"
            schema.write_text(json.dumps((H1Response if self.profile == "h1" else Decision).model_json_schema()))
            cmd = ["codex", "exec", "--ephemeral", "--skip-git-repo-check",
                   "--ignore-user-config", "--sandbox", "read-only", "--disable", "shell_tool",
                   "-c", 'web_search="disabled"', "-C", folder, "-m", self.model,
                   "--output-last-message", str(output)]
            if self.profile == "h1":
                cmd += ["--output-schema", str(schema)]
            if self.effort:
                cmd += ["-c", f'model_reasoning_effort="{self.effort}"']
            for _, path in images:
                cmd += ["--image", str(path.resolve())]
            prompt = system_prompt(self.profile)
            if self.profile == "h1":
                prompt += ("\nReturn only the structured response. Put one JSON object serialized as a string "
                           "in arguments_json. The harness owns execution.\nTools: " + json.dumps(tool_schemas(1)))
            prompt += "\nContext: " + context_text(context)
            prompt += "\nImages in order: " + json.dumps([label for label, _ in images])
            start = time.monotonic()
            try:
                p = subprocess.run([*cmd, "-"], input=prompt, capture_output=True, text=True, timeout=timeout)
                if p.returncode:
                    raise InfrastructureError(f"Codex exited {p.returncode}")
                return VLMResponse(text=output.read_text(), latency_s=time.monotonic()-start,
                                   model=self.model, provider="codex")
            except (OSError, subprocess.TimeoutExpired) as exc:
                raise InfrastructureError(f"Codex request failed: {type(exc).__name__}") from exc
