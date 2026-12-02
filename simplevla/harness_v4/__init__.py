"""Four-tool full-online harness built on the pinned X-Harness checkout."""
from pathlib import Path
import sys

UPSTREAM_COMMIT = "075a32b508b4c8877abf559e5288e91bf0e567c2"
UPSTREAM = Path(__file__).resolve().parents[2] / "code/x-as-policies"
if not (UPSTREAM / "x_harness").is_dir():
    raise ImportError(f"X-Harness checkout required at {UPSTREAM} ({UPSTREAM_COMMIT})")
if str(UPSTREAM) not in sys.path:
    sys.path.insert(0, str(UPSTREAM))
