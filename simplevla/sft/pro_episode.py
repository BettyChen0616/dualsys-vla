"""One collection episode using the independently verified PRO scene package."""
import os
from pathlib import Path
import sys


def install_scene_guard(bank):
    sys.path.insert(0, str(bank / "packages"))
    from simplevla.eval import captain_pro
    # The bank's BDDL files were strictly parsed and any punctuation repairs
    # frozen in preflight.json. Do not apply the installed-fork hash repairs.
    def checked_scene(source, suite, task, resources):
        import hashlib
        import json
        from liberopro.liberopro.envs import bddl_utils
        expected = next(row["bddl_sha256"] for row in json.loads((bank / "tasks.json").read_text())
                        if (row["suite"], row["task_id"]) == (suite, task))
        if hashlib.sha256(source.read_bytes()).hexdigest() != expected:
            raise ValueError("collection BDDL changed")
        bddl_utils._core_robosuite_parse_problem(str(source))
        return source
    captain_pro.scene_file = checked_scene


def main():
    if "--codex-budget-dir" in sys.argv:
        import signal
        # Let a quota stop unwind the planner's finally block and terminate its Codex subprocess.
        signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    bank = Path(os.environ["SIMPLEVLA_PRO_BANK"]).resolve()
    install_scene_guard(bank)
    from simplevla.harness_v4.rollout import main as rollout
    rollout()


if __name__ == "__main__":
    main()
