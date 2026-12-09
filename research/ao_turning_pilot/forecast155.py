"""Run the stage-155 selected observer and physical 3-D iodine/xenon/power forecast."""
import argparse
from functools import lru_cache, partial
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch

from forecast147 import forecast_with_observer, observation
from forecast150 import FLUX_KEY, fingerprints, fixed_parameters
from observer142 import SpatialGRU
from runtime147 import HERE, PUBLIC_SCALER, public_history, restore, spatial_inventory, verified


DEFAULT_SEED = 14207


@lru_cache(maxsize=2)
def receipt(filename):
    return json.loads((HERE / filename).read_bytes())


@lru_cache(maxsize=6)
def selected_spatial(layout, seed):
    choice = receipt("select_balanced155.json")["choices"][str(seed)][f"L{layout}"]
    net = restore(SpatialGRU(), HERE / choice["weights_file"], choice["weight_sha256"])
    scale = {}
    for filename, sha, keys in (
        ("flux_spatial150.npz", fingerprints()["flux_spatial150.npz"], ("eq_region", "local_mean", "local_sd")),
        ("network_scalers141.npz", PUBLIC_SCALER, ("mean", "scale", "geom_mean", "geom_scale")),
    ):
        with np.load(verified(HERE / filename, sha), allow_pickle=False) as params:
            scale.update({k: params[f"L{layout}_{k}"] for k in keys})
    return net, scale


@lru_cache(maxsize=2)
def selected_scan(layout):
    source = receipt("balanced_ridge_selection155.json")
    alpha = source["folds"][f"L{layout}"]["selected_alpha"]
    filename = "balanced_ridge155.npz"
    with np.load(verified(HERE / filename, source["source_sha256"][filename]), allow_pickle=False) as params:
        coefficients = params[f"L{layout}_a{round(100*alpha):03d}"]
    return dict(fixed_parameters(layout), weights=coefficients[:-1], offset=coefficients[-1])


def forecast(request, observer=None, *, seed=DEFAULT_SEED, xe_detail=False):
    """Use the same named thermal-flux history, geometry, units and output clock as the released API."""
    layout = request["layout"]
    if type(layout) is not int or layout not in (0, 1):
        raise ValueError("A calibrated layout (0 or 1) is required")
    if observer is None:
        observer = "ridge" if request.get("estimator") == "scan16" else "gru"
    if observer not in ("gru", "ridge"):
        raise ValueError("Choose a GRU or Ridge observer")
    if observer == "gru" and request.get("estimator") == "scan16":
        raise ValueError("A scan16 request specifies the fixed Ridge observer")

    source = request["history"]
    if FLUX_KEY not in source or "regional_power" in source:
        raise ValueError("Supply a single local observable: absolute group-2 thermal flux")
    readings = np.asarray(source[FLUX_KEY], dtype=float)
    if readings.shape == (17, 0):
        readings = readings.reshape(17, 0, len(source.get("height_bands", ("lower", "middle", "upper"))))
    if readings.ndim != 3 or readings.shape[0] != 17:
        raise ValueError("Expected thermal flux with dimensions (17, assemblies, height bands)")
    load = public_history(source)[2]
    history = dict(source, **{FLUX_KEY: readings / load[:, None, None]})

    spatial_hashes = [None, None]
    ridge_hash = ""
    if observer == "ridge":
        selection = receipt("balanced_ridge_selection155.json")
        alpha = selection["folds"][f"L{layout}"]["selected_alpha"]
        ridge_hash = selection["source_sha256"]["balanced_ridge155.npz"]
    else:
        choice = receipt("select_balanced155.json")["choices"][str(seed)][f"L{layout}"]
        alpha = choice["alpha"]
        spatial_hashes[layout] = choice["weight_sha256"]
    spatial = partial(spatial_inventory, calibration=lambda held: selected_spatial(held, seed), reading_key=FLUX_KEY)
    initial_observer = partial(observation, scan_parameters=selected_scan, spatial_state=spatial, reading_key=FLUX_KEY)
    detail_metadata = {}
    if xe_detail:
        from xe_detail155 import add_detail, coefficient
        sample = dict(source)
        if "scan_phase" in request:
            sample.setdefault("scan_phase", request["scan_phase"])
        sha = receipt("xe_detail_fit155.json")["source_sha256"]["xe_detail155.npz"]
        verified(HERE / "xe_detail155.npz", sha)
        amplitude = coefficient(layout, sample)
        detail_metadata = dict(xe_detail_coefficient=float(amplitude), xe_detail_sha256=sha)

    def observe(inputs, fixed):
        state, physics, counts = initial_observer(inputs, fixed)
        if xe_detail:
            state = add_detail(layout, state, amplitude)
        return state, physics, counts

    result = forecast_with_observer(dict(request, history=history), observe=observe, spatial_hashes=spatial_hashes,
                                    ridge_hash=ridge_hash, physics_only=True, fixed_scan_ridge=observer == "ridge")
    result.update(research_stage=155, local_observable=FLUX_KEY, paired_loss_fraction=alpha,
                  observer_seed=seed if observer == "gru" else -1, xe_detail=bool(xe_detail), **detail_metadata)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path, help="new .npz with 3-D fields, times, geometry and selected weight")
    parser.add_argument("--observer", choices=("gru", "ridge"))
    parser.add_argument("--xe-detail", action="store_true",
                        help="add one fitted initial-Xe spatial mode estimated from a registered complete scan")
    parser.add_argument("--query-h", type=float, nargs="+", help="forecast times in hours after issue")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.output.suffix.lower() != ".npz" or args.output.exists():
        parser.error("Specify a new .npz output file")
    try:
        request = json.loads(args.input.read_text(encoding="utf-8-sig"))
        if args.query_h is not None:
            request["query_h"] = args.query_h
        result = forecast(request, args.observer, xe_detail=args.xe_detail)
        with NamedTemporaryFile(dir=args.output.parent, delete=False, suffix=".npz") as stream:
            pending = Path(stream.name)
        try:
            np.savez_compressed(pending, **result)
            if os.name == "nt":
                pending.rename(args.output)
            else:
                os.link(pending, args.output)
        finally:
            pending.unlink(missing_ok=True)
    except (ValueError, KeyError, TypeError, OSError, ArithmeticError) as exc:
        parser.error(str(exc))
    print(f"XeSINE-Net 155 / {result['estimator']} / paired fraction {result['paired_loss_fraction']:g}: {args.output}")


if __name__ == "__main__":
    main()
