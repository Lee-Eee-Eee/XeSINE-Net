"""Split the 0/3-channel forecast error into layer means and within-layer departures."""

import argparse
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np


HERE = Path(__file__).resolve().parent
COMPONENTS = ("total", "layer_mean", "within_layer")


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def mean_squares(pred, ref):
    # The same layout equilibrium is used in both log anomalies; it cancels.
    if not np.all(pred > 0) or not np.all(ref > 0):
        raise ValueError("Log concentration requires positive values.")
    e = 100 * np.log(pred / ref)
    m = e.mean(axis=-1, keepdims=True)
    cells = (-3, -2, -1)  # hours, layers, assemblies; retain seed and case
    total = np.mean(e**2, axis=cells)
    layer = np.mean(m**2, axis=cells)
    within = np.mean((e - m)**2, axis=cells)
    np.testing.assert_allclose(layer + within, total, rtol=2e-13, atol=2e-16)
    return np.stack([total, layer, within], axis=-1)


def summary(pair):
    # pair: [channel budget, total/layer/within], pooled mean squares.
    reduction = pair[0] - pair[1]
    return {
        "rms_percent_log": {str(b): dict(zip(COMPONENTS, np.sqrt(row).tolist())) for b, row in zip((0, 3), pair)},
        "mse_reduction_squared_percent_log": dict(zip(COMPONENTS, reduction.tolist())),
        "contribution_pct_of_total_0ch_mse": dict(zip(COMPONENTS, (100 * reduction / pair[0, 0]).tolist())),
        "contribution_pct_of_total_mse_reduction": dict(zip(COMPONENTS, (100 * reduction / reduction[0]).tolist())) if reduction[0] != 0 else None,
    }


def cohort_scores(contents):
    case_data = {}
    by_group = {}
    for cid, (group, pair) in sorted(contents.items()):
        case_data[cid] = dict(group=group, **summary(pair))
        by_group.setdefault(group, []).append(pair)
    pooled = {g: np.mean(values, axis=0) for g, values in by_group.items()}
    return {
        "pooled": summary(np.mean(list(pooled.values()), axis=0)),
        "groups": {g: summary(pair) for g, pair in pooled.items()},
        "cases": case_data,
        "increased_error_groups": {k: [g for g, a in pooled.items() if a[1, j] > a[0, j]] for j, k in enumerate(COMPONENTS)},
        "increased_error_cases": {k: [c for c, (_, a) in contents.items() if a[1, j] > a[0, j]] for j, k in enumerate(COMPONENTS)},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fields-dir", type=Path, default=Path(tempfile.gettempdir()) / "xesine_compare136")
    fields = parser.parse_args().fields_dir
    receipt = HERE / "frozen_observation136.json"
    replay = json.loads(receipt.read_bytes())
    results, hashes = {}, {}
    for cohort in ("archive", "variable"):
        contents = {}
        for held in (0, 1):
            path = fields / f"{cohort}_L{held}.npz"
            hashes[path.name] = sha(path)
            assert hashes[path.name] == replay["audits"][f"L{held}"]["cache_sha256"][path.name]
            with np.load(path, allow_pickle=False) as f:
                np.testing.assert_array_equal(f["time_h"], np.arange(13))
                np.testing.assert_array_equal(f["seed"], replay["audits"][f"L{held}"]["seeds"])
                ref = f["xe_ref"][None, :, 1:].astype(np.float64)
                assert ref.shape[2:] == (12, 29, 157)
                paired = np.stack([mean_squares(f[f"xe_{b}"][:, :, 1:], ref).mean(axis=0) for b in (0, 3)], axis=1)
                for cid, group, pair in zip(f["ids"], f["group"], paired, strict=True):
                    assert str(cid) not in contents
                    contents[str(cid)] = str(group), pair
        results[cohort] = cohort_scores(contents)
    report = dict(
        quantity="Cell log error e=100*log(X_pred/X_ref). Equal error for the log anomalies of both fields relative to the same layout equilibrium. RMS of e is approximately relative percent error for small discrepancies.",
        partition="Mean over 157 assemblies at each of 29 heights, for each hour and case/seed. e=m+(e-m). Sum of mean squared layer-mean errors and mean squared within-layer errors equals total MSE.",
        weighting="Each of the 12 forecast hours and all fuel cells have equal weight. Pool squared errors over seeds, cases within each G group, and then give all G groups equal weight. Take square root only after pooling. Variable-history cohort kept separate.",
        reductions="Positive means adding the three virtual channels reduced error. Within-layer errors include every departure from the layer's mean log error and do not isolate an independent radial oscillation mode.",
        source_sha256={receipt.name:sha(receipt), Path(__file__).name:sha(Path(__file__)), **hashes},
        cohorts=results,
    )
    out = HERE / "spatial_error136.json"
    partial = out.with_suffix(".tmp")
    partial.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    partial.replace(out)
    for name, scores in results.items():
        print(name, scores["pooled"], scores["increased_error_groups"], scores["increased_error_cases"])


if __name__ == "__main__":
    main()
