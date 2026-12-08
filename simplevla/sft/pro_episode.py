"""One collection episode using the independently verified PRO scene package."""
import os
from pathlib import Path
import sys


def main():
    bank = Path(os.environ["SIMPLEVLA_PRO_BANK"]).resolve()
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
    from simplevla.harness_v4.rollout import main as rollout
    rollout()


if __name__ == "__main__":
    main()
