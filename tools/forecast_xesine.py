"""Forecast I/Xe and relative power from group-2 neutron flux or legacy local power."""
import argparse
import json
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "research/ao_turning_pilot"))


def forecast(request, **modes):
    history = request["history"]
    if "regional_thermal_flux_n_cm2_s" in history:
        from forecast150 import forecast as predict
    elif "regional_power" in history:
        from forecast147 import forecast as predict
    else:
        raise ValueError("Supply history.regional_thermal_flux_n_cm2_s (absolute group-2 flux) "
                         "or history.regional_power (legacy relative power)")
    return predict(request, **modes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="observation history, known load plan and reporting times")
    parser.add_argument("output", type=Path, help="new .npz file for fields, times and geometry")
    parser.add_argument("--query-h", type=float, nargs="+", help="override reporting leads, in hours")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--physics-only", action="store_true", help="use the physical forecast without CfC")
    mode.add_argument("--fixed-scan-ridge", action="store_true",
                      help="use the calibrated 16-position scan observer and physical forecast")
    mode.add_argument("--fixed-scan-cfc", action="store_true",
                      help="use the calibrated 16-position observer and its separately trained CfC")
    parser.add_argument("--extrapolate-cfc", action="store_true",
                        help="research comparison: continue CfC beyond its 12-hour training horizon; "
                             "default forecasts continue from the corrected 12-hour state with physics")
    args = parser.parse_args()
    if args.output.suffix.lower() != ".npz" or args.input.resolve() == args.output.resolve():
        parser.error("select a new output .npz path distinct from the input")
    if args.output.exists():
        parser.error(f"output file already exists: {args.output}")
    torch.set_num_threads(1)
    try:
        request = json.loads(args.input.read_text(encoding="utf-8-sig"))
        if args.query_h is not None:
            request["query_h"] = args.query_h
        predictions = forecast(request, physics_only=args.physics_only, fixed_scan_ridge=args.fixed_scan_ridge,
                               fixed_scan_cfc=args.fixed_scan_cfc, extrapolate_cfc=args.extrapolate_cfc)
        with NamedTemporaryFile(dir=args.output.parent, prefix=".xesine-", suffix=".tmp", delete=False) as dest:
            temp = Path(dest.name)
        try:
            with temp.open("wb") as stream:
                np.savez_compressed(stream, **predictions)
            # On Windows rename already refuses an existing target and also works on removable media.
            if os.name == "nt":
                temp.rename(args.output)
            else:
                os.link(temp, args.output)
        finally:
            temp.unlink(missing_ok=True)
    except (KeyError, ValueError, TypeError, OSError, ArithmeticError) as error:
        parser.error(str(error))
    print(f"{predictions['estimator']} / {predictions['propagation']} — "
          f"{len(predictions['lead_h'])} reporting times — {args.output}")


if __name__ == "__main__":
    main()
