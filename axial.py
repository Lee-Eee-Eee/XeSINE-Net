"""Recalculate the one-dimensional example without changing the archive."""

import argparse
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "code"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=("control", "sweep"))
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.experiment == "control":
        import run_xenon_control_check as experiment
    else:
        import run_xenon_topic19_sweep as experiment
    target = args.out or ROOT / "replay_output" / f"axial_{args.experiment}"
    if target.resolve().is_relative_to((ROOT / "results").resolve()):
        parser.error("Choose an output outside the frozen results directory.")
    experiment.OUT = target
    if args.experiment == "sweep":
        experiment.REPORT = target / "physics_sweep.md"
    experiment.main()


if __name__ == "__main__":
    main()
