"""Command-line entry point for CET433 P2-M01B."""

from pathlib import Path
import sys

if __name__ == "__main__":
    # With -P, import only from the known source tree and the isolated environment.
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from phase2.replay import main

    raise SystemExit(main())
