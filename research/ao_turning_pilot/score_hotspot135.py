"""Compare the evolving Xe-135 high-concentration region with two static maps."""

import hashlib
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def score(forecast, reference, threshold, volume, heights):
    observed = reference >= threshold
    predicted = forecast >= threshold
    intersection = float(volume[observed & predicted].sum())
    ref_volume = float(volume[observed].sum())
    pred_volume = float(volume[predicted].sum())
    total = pred_volume + ref_volume
    diff = forecast.astype(float) - reference
    return {
        "hot_dice": 2 * intersection / total if total else None,
        "hot_ref_volume_fraction": ref_volume,
        "hot_pred_volume_fraction": pred_volume,
        "hot_ref_z_cm": float(np.sum(heights[observed] * volume[observed]) / ref_volume) if ref_volume else None,
        "hot_pred_z_cm": float(np.sum(heights[predicted] * volume[predicted]) / pred_volume) if pred_volume else None,
        "xe_mse_volume_weighted": float(np.sum(diff ** 2 * volume)),
    }


def run():
    source = HERE / "long_fields135.npz"
    with np.load(source, allow_pickle=False) as pack:
        times, ref, pred, eq, z = (pack[key] for key in ("time_h", "xe_ref", "xe_pred", "xe_eq", "z_edges_cm"))
    np.testing.assert_array_equal(times, np.arange(73))
    assert ref.shape == pred.shape == (73, 29, 157) and eq.shape == ref.shape[1:]
    assert all(np.isfinite(field).all() and np.min(field) > 0 for field in (ref, pred, eq))
    np.testing.assert_allclose(pred[0], ref[0], rtol=1e-5, atol=0)
    dz = np.diff(z).astype(float)
    assert len(dz) == ref.shape[1] and np.all(dz > 0)
    volume = np.broadcast_to(dz[:, None] / (dz.sum() * ref.shape[2]), eq.shape)
    heights = np.broadcast_to(((z[1:] + z[:-1]) / 2)[:, None], eq.shape)
    threshold = float(np.percentile(ref.astype(float), 95))
    rows = []
    for hour, truth, forecast in zip(times, ref, pred):
        methods = {"model": forecast, "hold_initial": ref[0], "static_equilibrium": eq}
        rows.append({"hour": int(hour), **{name: score(field, truth, threshold, volume, heights)
                                          for name, field in methods.items()}})
    windows = {}
    for start, end in ((1, 12), (13, 24), (25, 48), (49, 72), (1, 72)):
        window = {}
        for name in methods:
            subset = [row[name] for row in rows[start:end + 1]]
            dice = [row["hot_dice"] for row in subset if row["hot_dice"] is not None]
            window[name] = {"mean_hourly_dice": float(np.mean(dice)) if dice else None,
                            "scored_hours_dice": len(dice),
                            "volume_weighted_xe_rmse_atoms_cm3": float(np.sqrt(np.mean([
                                row["xe_mse_volume_weighted"] for row in subset])) * 1e24)}
        windows[f"{start}-{end}h"] = window
    result = {"source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
              "threshold_definition": "95th percentile over all 73 native reference frames and all active cells, with equal sample weights; fixed for scoring only",
              "threshold_atoms_cm3": threshold * 1e24,
              "metrics": "Physical volume weighted by layer thickness; normalized to active core volume. Dice is undefined when both regions are empty. Time windows exclude hour 0.",
              "windows": windows, "hourly": rows}
    (HERE / "hotspot_score135.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(windows, indent=2))


if __name__ == "__main__":
    run()
