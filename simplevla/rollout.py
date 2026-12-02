"""Compatibility entry point for the single-episode CLI."""

from simplevla.harness.rollout import main


if __name__ == "__main__":
    raise SystemExit(main())
