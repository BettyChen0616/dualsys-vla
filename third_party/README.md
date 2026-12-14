# Frozen verl source delivery

`verl-base.bundle` contains the complete Git base at `60c9749c82cedacf968ba28acdef2f4ba023e5e7`. It is a single-root-commit source repository, not a link to an unavailable local fork. Upstream licenses remain in the source files.

Run `python3 scripts/deploy/bootstrap.py` from the repository root. The selected deployment profile applies either `verl_3090/verl-3090.patch` or `verl_a800/verl-a800.patch`, and verifies all 1,033 tracked file hashes and modes. On A800, bootstrap also applies `verl_a800/async-checkpoint.patch` to the original A800 source. This adds the same three native snapshot callbacks as on 3090. The final FSDP checkpoint manager hash is pinned separately in `verl-sources.json`. The result lives at `code/verl`, with the base Git HEAD and the expected working-tree patch intact; RL preflight binds both.

`verl-sources.json` pins the bundle, patches and per-file manifests. `verl_a800/` additionally retains the original A800 source archive and handoff evidence. A800 numerical evidence is historical and is not a substitute for acceptance on a new machine.

Use separate project clones for different hardware branches. Bootstrap refuses an existing dependency that differs from the selected profile, instead of discarding local changes.
