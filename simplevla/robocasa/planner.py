"""Keep H1 native function calls while supplying the RoboCasa tool semantics."""
from pathlib import Path
from simplevla.harness_v4.planner import Planner, QwenClient
from simplevla.harness_v4.protocol import context_text
from simplevla.harness.protocol import tool_schemas as native_tool_schemas


SYSTEM = Path(__file__).with_name("system_prompt.txt").read_text()


def tool_schemas():
    schemas = native_tool_schemas(1)
    descriptions = {
        "sam": "Locate up to three visible objects in front or wrist. Returns visible surface coordinates in WORLD meters; does not move the robot.",
        "move_to": "Move the arm to WORLD x/y/z, keeping base and orientation fixed. Horizontal limit 0.30m. Keep finger width during travel; apply requested open/close only after arrival.",
        "vla": "Run frozen RLDX-1 for duration_s simulation seconds, rounded up to 8-step chunks. The instruction describes current intent; policy conditioning uses the original full live task, recorded as effective_instruction. Includes whole-body navigation and contact.",
        "stop": "End this episode after visually checking task completion, or when recovery is unavailable.",
    }
    for schema in schemas:
        schema["function"]["description"] = descriptions[schema["function"]["name"]]
    return schemas


class RoboCasaClient(QwenClient):
    def request(self, messages, system, effort, max_tokens):
        url, headers, body = super().request(messages, system, effort, max_tokens)
        body["tools"] = tool_schemas()
        return url, headers, body


class RoboCasaPlanner(Planner):
    def __init__(self, model, url, profile="h1", system=SYSTEM):
        self.profile = profile
        self.system = system
        self.client = RoboCasaClient(model, api="chat", base_url=url, api_key="EMPTY",
                                    max_tokens=768, max_images=6, retries=0, profile=profile)

    def generate(self, context, images, timeout):
        parts = [context_text(context)]
        for label, path in images:
            parts.extend([label, {"jpeg": path.read_bytes()}])
        return self.client.generate(parts, system=self.system, timeout=timeout)
