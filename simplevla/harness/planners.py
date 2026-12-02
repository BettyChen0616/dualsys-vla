"""Planner transports for an OpenAI-compatible server and the Codex CLI."""

import base64
import json
import os
from pathlib import Path
import subprocess
import tempfile

from simplevla.harness.protocol import ProtocolError, TOOLS, system_prompt, tool_schemas


class ChatPlanner:
    def __init__(self, model: str, url: str, harness_version=1):
        from openai import OpenAI

        # Same endpoint convention as VLN. vLLM can use a placeholder key.
        self.client = OpenAI(
            base_url=url, api_key=os.getenv("OPENAI_API_KEY") or "EMPTY", max_retries=0
        )
        self.model = model
        self.system = system_prompt(harness_version)
        self.tools = tool_schemas(harness_version)

    def __call__(self, context, images, timeout):
        from openai import APITimeoutError

        parts = [{"type": "text", "text": json.dumps(context, ensure_ascii=False)}]
        for label, path in images:
            parts.append({"type": "text", "text": label})
            encoded = base64.b64encode(path.read_bytes()).decode("ascii")
            parts.append(
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{encoded}"}}
            )
        try:
            msg = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": self.system},
                    {"role": "user", "content": parts},
                ],
                tools=self.tools,
                tool_choice="auto",
                max_tokens=768,
                temperature=0,
                timeout=timeout,
            ).choices[0].message
        except APITimeoutError as exc:
            # The rollout distinguishes an expired episode budget from an early
            # infrastructure timeout. The SDK exception is not builtin TimeoutError.
            raise TimeoutError("planner API request timed out") from exc
        calls = msg.tool_calls or []
        if len(calls) != 1 or calls[0].type != "function":
            raise ProtocolError("return exactly one function call")
        return msg.content or "", calls[0].function.name, calls[0].function.arguments


class CodexPlanner:
    """One isolated structured request per turn, with explicitly attached frames."""

    def __init__(self, model: str, harness_version=1, reasoning_effort=None):
        self.model = model
        self.system = system_prompt(harness_version)
        self.tools = tool_schemas(harness_version)
        self.reasoning_effort = reasoning_effort

    def __call__(self, context, images, timeout):
        with tempfile.TemporaryDirectory(prefix="simplevla-codex-") as folder:
            schema = Path(folder) / "response.json"
            output = Path(folder) / "answer.json"
            schema.write_text(
                json.dumps(
                    {
                        "type": "object",
                        "properties": {
                            "decision": {"type": "string"},
                            "tool": {"type": "string", "enum": list(TOOLS)},
                            "arguments_json": {"type": "string"},
                        },
                        "required": ["decision", "tool", "arguments_json"],
                        "additionalProperties": False,
                    }
                ),
                encoding="utf-8",
            )
            command = [
                "codex", "exec", "--ephemeral", "--skip-git-repo-check",
                "--ignore-user-config", "--sandbox", "read-only", "--disable", "shell_tool",
                "-c", 'web_search="disabled"', "-C", folder, "-m", self.model,
                "--output-schema", str(schema), "--output-last-message", str(output),
            ]
            if self.reasoning_effort:
                command.extend(("-c", f'model_reasoning_effort="{self.reasoning_effort}"'))
            for _, path in images:
                command.extend(("--image", str(path.resolve())))
            prompt = (
                f"{self.system}\nReturn only the structured response. Put one JSON object "
                "serialized as a string in arguments_json. The harness owns execution.\n"
                f"Tools: {json.dumps(self.tools)}\n"
                f"Context: {json.dumps(context, ensure_ascii=False)}\n"
                f"Images in order: {json.dumps([label for label, _ in images])}"
            )
            result = subprocess.run(
                [*command, "-"], input=prompt, text=True, capture_output=True, timeout=timeout
            )
            if result.returncode:
                lines = [line for line in result.stderr.splitlines() if "error" in line.lower()]
                detail = lines[-1][:300] if lines else f"exit {result.returncode}"
                raise RuntimeError(f"Codex planner failed: {detail}")
            try:
                response = json.loads(output.read_text(encoding="utf-8"))
                decision, name, arguments = (
                    response["decision"], response["tool"], response["arguments_json"]
                )
            except (OSError, ValueError, KeyError, TypeError) as exc:
                raise ProtocolError("Codex returned no structured tool decision") from exc
            if not all(isinstance(value, str) for value in (decision, name, arguments)):
                raise ProtocolError("Codex decision, tool and arguments_json must be strings")
            return decision, name, arguments
