"""Shared planner prompt and four-tool contract."""

import json
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError


SYSTEM = """You control one simulated arm. Use the original task, the latest front and wrist
images, and recent results to plan and verify progress. Use a single "Plan:"
line on the first turn or when revising it. State the current subtask and visual
evidence each turn.
Revise the plan if an action fails. Keep the current subtask until observations
support advancing. Use exactly one tool per turn. VLA receives one local contact
instruction and a duration in simulation seconds. Do not send a multi-stage
task directly to VLA. SAM detections and end-effector targets share table-aligned
coordinates in meters. In the default front view, +y is right, +x is toward the
camera and +z is up. z=0 is the scene's work surface reference. SAM coordinates
are visible object surfaces, so choose any approach or release offset yourself.
For carrying or releasing, pick an unobstructed path. Each move can travel at
most 0.30 m horizontally; use waypoints for longer moves. Call stop only after
checking the scene for task completion, or to end an unrecoverable attempt."""

SYSTEM_V2 = """You control one simulated arm. Use the task, the latest front and wrist
images, and recent tool results. Choose exactly one tool per turn.
When assess_previous_action is true, start with "Progress: completed, incomplete
or uncertain" and one sentence with visual evidence about the last subtask.
A move reaching XYZ or a VLA call executing its chunks only describes execution.
Check whether the object is held, released at the destination, or still misplaced.
When assess_previous_action is false, choose the next tool from the task or SAM
result without an action-effect assessment.

Keep goal_state as the completion conditions from the original task. Break out
each object and each separate condition such as closing a drawer. On the first
turn, list all goals. On later turns update only changed goals, using their exact
existing goal text. Write updates as one line before the tool call, for example:
Goal updates: [{"goal":"soup can inside basket","status":"confirmed","evidence":"front image shows can resting in basket"}]
Allowed states are pending, confirmed, and uncertain. Use only current visual
evidence for updates. Keep earlier confirmation when an object goes out of view.
Mark a disturbed and obscured goal uncertain, and revoke confirmation if newer
evidence contradicts it. Briefly state the current subtask and the next action.
Call stop only after confirming all completion conditions or when recovery is
unavailable. If the object is still on the table after release, retry the pick.
If the gripper obscures the destination after release, move it clear to verify.

For SAM, use short names with visible descriptors to distinguish similar items.
If a target is unmatched, rephrase that target using a common object name or a
visible feature, or try the other camera. Avoid repeating the same query on the
same frame. SAM uses existing images and does not move the camera.
SAM and move_to share table-aligned coordinates in meters. In the default front
view, +y is right, +x is toward the camera and +z is up. z=0 is the scene work
surface. SAM returns visible surfaces, so choose the approach or release offset.
Use waypoints within the reported horizontal limit, and adjust the approach
height or path if stalled. Use an unobstructed path when carrying or releasing.
Give VLA one local contact instruction and a duration in simulation seconds.
Use separate grasp and placement actions where the task requires both."""


SYSTEM_V3 = """You control one simulated arm. Use the task, current front and wrist images,
recent tool results and goal_state. Choose exactly one tool per turn.

Keep decisions concise. If assess_previous_action is true, write one JSON line:
Action assessment: {"status":"completed","evidence":"wrist view shows the approach point reached"}
Allowed statuses: completed, incomplete, uncertain. Assess previous_action.subtask,
not the whole task or the next operation. A completed approach does not imply a
completed grasp. If assess_previous_action is false (first turn or after SAM),
omit Action assessment. SAM does not advance simulation or change either camera.

On the first turn initialize all FINAL task conditions in one JSON line:
Goal updates: [{"goal":"apple inside basket","status":"pending","evidence":"apple on table"}]
Use pending, confirmed, uncertain. Later update only changed goals with their exact
existing names and visible evidence of at most 160 characters. Do not add observation_id
or other keys: the harness attaches the current frame ID. Grasping and moving
are intermediate subtasks, not extra final goals. Keep prior confirmation when
an object simply leaves view, mark disturbed and obscured goals uncertain, and
revoke confirmation when new evidence contradicts it.
Then write Subtask: followed by the concrete objective of the NEXT tool call.
For move_to, describe reaching the requested position and its actual gripper
command; do not include a future VLA grasp in a hover-only move's objective.
Briefly explain the choice if needed. Finish with exactly one tool call.

Action receipts report execution, not semantic success. EEF displacement,
gripper motion and image differences do NOT prove grasping, release or task
progress. Camera motion and occlusion also change pixels. Use the images to
check the intended effect. If a pick fails, continue recovering that goal.
If release fails, adjust the operation; if the gripper obscures the destination,
move it clear and check again. Call stop after visible evidence confirms all
task conditions, or explain why an unrecoverable attempt must end.

Give VLA a clear achievable operation objective and choose its duration in
simulation seconds. An objective may be one action or a continuous sequence.
Learn appropriate instruction language, granularity and duration from results.
For multiple objects or ordered conditions, choose the next subtask from the
verified goal state. Continue the same instruction when it is making progress;
otherwise change the description, approach, path, instruction or duration.

SAM takes short recognizable object names with visible descriptors, at most
three instances. Rephrase unmatched targets or use the other existing camera.
Do not repeat the same query on the same observation. SAM and move_to use
table-aligned meters: +y right in the default front view, +x toward the camera,
+z up, z=0 the work surface reference. SAM points are visible object surfaces;
choose approach/release offsets yourself. Use a clear path, respect the 0.30 m
horizontal move limit and use waypoints when needed. move_to keeps the current
gripper command during travel and optionally opens/closes after reaching XYZ.
Both move_to(open) and VLA release are available.

MANDATORY RESPONSE FORMAT: Never return only a tool call. Every response MUST
contain a nonempty Subtask: line BEFORE the tool call, including turns after
SAM. When assess_previous_action is true, ALSO include the Action assessment
JSON line. Keep each line short. Follow required_decision_lines for this turn.\n"""


def system_prompt(version):
    return {1: SYSTEM, 2: SYSTEM_V2, 3: SYSTEM_V3}[version]


class ProtocolError(ValueError):
    """The planner did not provide a valid single tool call."""


class Arguments(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class Sam(Arguments):
    targets: list[Annotated[str, Field(min_length=1, max_length=120)]] = Field(
        min_length=1, max_length=3
    )
    camera: Literal["front", "wrist"] = "front"


class Move(Arguments):
    x: float
    y: float
    z: float
    gripper: Literal["keep", "open", "close"] = "keep"


class Vla(Arguments):
    instruction: str = Field(min_length=1, max_length=240)
    duration_s: float = Field(ge=0.25, le=10.0)


class Stop(Arguments):
    pass


class GoalUpdate(Arguments):
    goal: Annotated[str, Field(min_length=1, max_length=100)]
    status: Literal["pending", "confirmed", "uncertain"]
    evidence: Annotated[str, Field(max_length=160)] = ""


class ActionAssessment(Arguments):
    status: Literal["completed", "incomplete", "uncertain"]
    evidence: Annotated[str, Field(min_length=1, max_length=400)]


def decision_metadata(decision, assess_previous_action):
    """Parse planner-authored metadata; errors are returned, never inferred as success."""
    lines = [line.strip() for line in decision.splitlines()]
    assessments = [s.partition(":")[2].strip() for s in lines
                   if s.lower().startswith("action assessment:")]
    subtasks = [s.partition(":")[2].strip() for s in lines if s.lower().startswith("subtask:")]
    errors, assessment = [], None
    if assess_previous_action:
        try:
            if len(assessments) != 1:
                raise ValueError
            assessment = ActionAssessment.model_validate_json(assessments[0]).model_dump()
        except (ValueError, TypeError):
            errors.append('Use one Action assessment JSON line with status and visible evidence.')
    subtask = subtasks[0] if len(subtasks) == 1 and 0 < len(subtasks[0]) <= 300 else None
    if subtask is None:
        errors.append('Write one Subtask: line (1–300 characters) for the next tool objective.')
    return {"action_assessment": assessment, "subtask": subtask,
            "ignored_assessment_without_action": bool(assessments and not assess_previous_action)}, errors


def update_goals(goals, decision, observation_id):
    lines = [line.strip().partition(":")[2] for line in decision.splitlines()
             if line.strip().lower().startswith("goal updates:")]
    if not lines:
        return None if goals else "Initialize the task completion goals with a Goal updates line."
    try:
        updates = json.loads(lines[0])
        if len(lines) != 1 or not isinstance(updates, list) or len(updates) > 8:
            raise ValueError
        changes = {}
        for item in updates:
            row = GoalUpdate.model_validate(item)
            name = row.goal.strip()
            evidence = row.evidence.strip()
            if (not name or name in changes or (goals and name not in goals)
                    or (row.status != "pending" and not evidence)):
                raise ValueError
            changes[name] = {
                "status": row.status, "evidence": evidence, "observation_id": observation_id,
            }
    except (ValueError, TypeError):
        return "Use one valid Goal updates JSON line, exact goal names, and evidence for non-pending states."
    goals.update(changes)
    return None


TOOLS = {
    "sam": (Sam, "Locate up to three object instances using recognizable descriptions."),
    "move_to": (
        Move,
        "Move to absolute table XYZ. Keep the current gripper command while moving. "
        "Optionally open or close after reaching the position.",
    ),
    "vla": (Vla, "Execute one local contact operation with Pi0.5 for bounded simulation time."),
    "stop": (Stop, "End this episode after inspecting the latest observation."),
}


def tool_schemas(version=1):
    return [
        {
            "type": "function",
            "function": {
                "name": name,
                "description": ("Execute the specified operation objective with Pi0.5 for bounded "
                                "simulation time. It may be one action or a continuous sequence."
                                if version == 3 and name == "vla" else description),
                "parameters": model.model_json_schema(),
            },
        }
        for name, (model, description) in TOOLS.items()
    ]


def parse_call(name: str, arguments: str) -> dict:
    if name not in TOOLS:
        raise ProtocolError(f"unknown tool: {name}")
    model = TOOLS[name][0]
    try:
        parsed = model.model_validate_json(arguments).model_dump()
    except ValidationError as exc:
        errors = exc.errors(include_input=False, include_url=False)
        raise ProtocolError(f"invalid {name} arguments: {errors}") from exc
    if name == "sam":
        parsed["targets"] = [target.strip() for target in parsed["targets"]]
        if not all(parsed["targets"]):
            raise ProtocolError("SAM descriptions must contain non-whitespace text")
    if name == "vla":
        parsed["instruction"] = parsed["instruction"].strip()
        if not parsed["instruction"]:
            raise ProtocolError("VLA instruction must contain non-whitespace text")
    return parsed
