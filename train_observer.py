"""Refit the attention observer from the exported 44-case cache."""

import argparse
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "research/publication197"))


def main():
    import corr_assimilation197 as fit

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=fit.SEEDS, default=fit.SEEDS[0])
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--out", type=Path, default=ROOT / "retrained")
    parser.add_argument("--check-only", action="store_true", help="Read and validate the fit cache.")
    args = parser.parse_args()
    fit.torch.set_num_threads(1)
    fit.torch.set_num_interop_threads(1)
    identity = fit.signature()
    rows = fit.training_data(args.workers)
    print(f"Validated 44 training cases and {len(fit.EXPECTED_VIEWS)} views each.")
    if not args.check_only:
        args.out.mkdir(parents=True, exist_ok=True)
        fit.MODELS = args.out
        fit.train(("XeSINE-Corr", "Corr-Diag-s3", args.seed), rows, identity)


if __name__ == "__main__":
    main()
