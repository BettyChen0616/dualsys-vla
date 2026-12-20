"""External benchmark/task instructions; no new agent tools or scripted plans."""
from pathlib import Path

from .configuration import ROOT, load
from simplevla.harness_v4.memory import Memory


def task_prompt(task_name):
    guidance = load(ROOT / "configs/robocasa/task_guidance.json")
    return (
        f"Task family: {task_name}\n"
        "The live task language in each observation is authoritative: object names, "
        "fixture choices and locations vary by seed. The following is an adapted "
        "strategy prior, not evidence of the current scene or a script to replay.\n"
        + guidance[task_name]
        + "\nUse only sam, move_to, vla and stop. Explain a relevant technique in the "
        "visible decision only when it motivates this turn's actual action. Keep "
        "completed subgoals in the Plan line; do not claim unobserved completion."
    )


def system_prompt(task_name, max_turns, episode_seconds):
    base = Path(__file__).with_name("system_prompt.txt").read_text()
    return (base + f"\nEpisode limits: {max_turns} planner turns and {episode_seconds:g} wall-clock seconds.\n\n"
            + task_prompt(task_name))


class RoboCasaMemory(Memory):
    def context(self, task):
        context, images = super().context(task)
        observation = self.observations[-1][0]
        context["coordinate_frame"] = "world"
        context["current_observation"].update({key: observation[key] for key in
            ("base_xyz_m", "base_quat_xyzw", "gripper_opening_m", "vla_history_reseed_required") if key in observation})
        return context, images
