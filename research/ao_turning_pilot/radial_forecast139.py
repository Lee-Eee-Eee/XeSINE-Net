"""Score the frozen original prefix forecasts on full-height center/outer power balance."""
import json
from pathlib import Path

import numpy as np

from spatial_signal139 import ANCHORS, HERE, R, digest, geometry, traces


SEEDS = (13711, 13729, 13747)
METHODS = ("model", "persistence")
VARIABLE_CHECKS = {
    "q_gru_physics": "Frozen GRU and load-conditioned physical evolution without an output head.",
    "q_prefix": "Refitted prefix head with legacy load scaling.",
    "q_prefix_physical_units": "Refitted prefix head using fixed physical scaling (p-1)/0.20."}


def contrast(q, weights):
    a = np.asarray(q, dtype=np.float64)
    if a.shape[-1] != 29 * 157 or not np.all(a > 0):
        raise ValueError("Expected positive full-core fields in ascending native region order")
    regions = a.reshape(*a.shape[:-1], 29, 157).sum(-2)
    return traces(regions, weights)[..., 2]


def score(curve, truth):
    errors = np.abs(curve - truth)
    return {"mae_pp": float(errors.mean()), "amplitude_pp": float(np.ptp(curve)),
            "amplitude_error_pp": float(abs(np.ptp(curve) - np.ptp(truth))),
            "worst_hour": int(np.argmax(errors) + 1), "worst_error_pp": float(errors.max())}


def case_row(cid, group, layout, truth, pred):
    assert truth.shape == (13,) and pred.shape == (3, 12)
    target = truth[1:]
    baseline = score(np.full_like(target, truth[0]), target)
    per_seed = {str(seed): {"curve_h1_12": v.tolist(), **score(v, target)}
                for seed, v in zip(SEEDS, pred, strict=True)}
    avg = {k: float(np.mean([s[k] for s in per_seed.values()]))
           for k in ("mae_pp", "amplitude_pp", "amplitude_error_pp")}
    return {"case": cid, "group": group, "layout": layout, "reference_h0_12": truth.tolist(),
            "reference_amplitude_pp": float(np.ptp(target)), "persistence": baseline,
            "model": avg, "model_per_seed": per_seed}


def summary(rows):
    groups = {}
    for group in sorted({r["group"] for r in rows}):
        subset = [r for r in rows if r["group"] == group]
        g = {"cases": [r["case"] for r in subset],
             "reference_amplitude_pp": float(np.mean([r["reference_amplitude_pp"] for r in subset]))}
        for m in METHODS:
            g[m] = {k: float(np.mean([r[m][k] for r in subset]))
                    for k in ("mae_pp", "amplitude_pp", "amplitude_error_pp")}
        groups[group] = g
    out = {"n_windows": len(rows), "n_groups": len(groups), "by_group": groups}
    for m in METHODS:
        worst = max(rows, key=lambda r: r[m]["mae_pp"])
        worst_group = max(groups, key=lambda g: groups[g][m]["mae_pp"])
        out[m] = {k: float(np.mean([g[m][k] for g in groups.values()]))
                  for k in ("mae_pp", "amplitude_pp", "amplitude_error_pp")}
        out[m].update({"worst_window": worst["case"], "worst_window_mae_pp": worst[m]["mae_pp"],
                       "worst_group": worst_group, "worst_group_mae_pp": groups[worst_group][m]["mae_pp"]})
    out["model_better_window_count"] = sum(r["model"]["mae_pp"] < r["persistence"]["mae_pp"] for r in rows)
    out["model_better_groups"] = [k for k, g in groups.items() if g["model"]["mae_pp"] < g["persistence"]["mae_pp"]]
    out["model_better_amplitude_groups"] = [k for k, g in groups.items()
                                             if g["model"]["amplitude_error_pp"] < g["persistence"]["amplitude_error_pp"]]
    out["reference_amplitude_pp"] = float(np.mean([g["reference_amplitude_pp"] for g in groups.values()]))
    return out


def main():
    weights, geometry_record = geometry()
    hold = R / "load_holdout_response"
    variable = R / "variable_window"
    seal = hold / "prediction_manifest.json"
    spatial = HERE / "spatial_signal139.json"
    outer = R / "fixed_observation/input/outer_truth.npz"
    files = [Path(__file__), spatial, HERE / "spatial_signal139.py", HERE / "spatial_scope134.py",
             seal, outer, hold / "run_holdout.py", variable / "run.py", variable / "heads.py",
             R / "sensor_geometry136/geometry_mapping.json", R / "closeout144/frozen_manifest144.json"]
    frozen = json.loads(seal.read_bytes())["folds"]
    held_rows, var_rows = [], []
    checks = {k: [] for k in VARIABLE_CHECKS}
    variable_input_checks = {}
    geometry_data = json.loads((R / "sensor_geometry136/geometry_mapping.json").read_bytes())
    cells = sorted(geometry_data["assemblies"], key=lambda a: a["radial_channel_index_0"])
    xy = np.asarray([(c["x_cm"], c["y_cm"]) for c in cells])
    inner = np.linalg.norm(xy - (xy.max(0) + xy.min(0))/2, axis=1) <= 107.5
    assert sum(inner) == 81
    files.append(R.parent / "docs/126_预报窗内变负荷与误差拆解.md")
    with np.load(outer, allow_pickle=False) as truth:
        refs = {str(cid): (str(group), int(layout), values) for cid, group, layout, values in
                zip(truth["ids"], truth["group"], truth["layout"], contrast(truth["q"], weights), strict=True)}
    for layout in (0, 1):
        a = hold / f"predictions_L{layout}.npz"
        b = variable / "results" / f"L{layout}" / "predictions.npz"
        receipt = b.with_name("score.json")
        files.extend((a, b, receipt))
        assert digest(a) == frozen[str(layout)]["predictions_sha256"]
        with np.load(a, allow_pickle=False) as estimates:
            assert estimates["ids"].tolist() == frozen[str(layout)]["ids"]
            pred = contrast(estimates["gru_prefix"], weights)
            for i, cid in enumerate(estimates["ids"].tolist()):
                group, expected_layout, values = refs[cid]
                assert expected_layout == layout and group == str(estimates["group"][i])
                held_rows.append(case_row(cid, group, layout, values, pred[:, i]))
        meta = {d["id"]: d for d in json.loads(receipt.read_bytes())["cases"]}
        with np.load(b, allow_pickle=False) as estimates:
            fields = {k: estimates[k] for k in ("q_old_prefix", *VARIABLE_CHECKS)}
            contrasts = {k: contrast(v, weights) for k, v in fields.items()}
            target = estimates["truth_q"]
            for i, cid in enumerate(estimates["ids"].tolist()):
                raw = variable / "input" / cid / "trajectory.npz"
                files.append(raw)
                anchor = ANCHORS[cid]
                assert digest(raw) == meta[cid]["trajectory_sha256"] and meta[cid]["anchor_h"] == anchor
                with np.load(raw, allow_pickle=False) as archive:
                    times = archive["time_h"]
                    idx = [np.flatnonzero(np.isclose(times, anchor+t, rtol=0, atol=1e-8))[-1] for t in range(13)]
                    q = archive["power"][idx].astype(np.float64)
                np.testing.assert_allclose(q[1:]/q[1:].mean(-1, keepdims=True), target[i], rtol=2e-6)
                group = cid.split("_")[0]
                truth_curve = contrast(q, weights)
                var_rows.append(case_row(cid, group, layout, truth_curve, contrasts["q_old_prefix"][:, i]))
                for key in checks:
                    checks[key].append(case_row(cid, group, layout, truth_curve, contrasts[key][:, i]))
                scales = {}
                for key, v in {"truth_q": target[i], **{k:x[:,i] for k,x in fields.items()}}.items():
                    maps = v.astype(np.float64)
                    per_map_mean = maps.mean(-1)
                    np.testing.assert_allclose(per_map_mean, 1., atol=2e-6)
                    regions = maps.reshape(*maps.shape[:-1], 29, 157).sum(-2)
                    by_sets = 100*(regions[...,inner].mean(-1)-regions[...,~inner].mean(-1))/regions.mean(-1)
                    weighted = truth_curve[1:] if key == "truth_q" else contrasts[key][:, i]
                    max_difference = float(np.max(abs(by_sets - weighted)))
                    np.testing.assert_allclose(by_sets, weighted, atol=1e-10, rtol=0)
                    scales[key] = {"regional_min":float(maps.min()),"regional_max":float(maps.max()),
                                   "min_map_mean":float(per_map_mean.min()),"max_map_mean":float(per_map_mean.max()),
                                   "independent_mean_groups_max_diff_pp":max_difference}
                variable_input_checks[cid] = {"end_load_fraction":meta[cid]["end_power"],
                                              "interval_load_fraction":meta[cid]["interval_power"],"fields":scales}
    assert len({r["case"] for r in held_rows}) == len(refs) == 32
    assert {r["case"] for r in var_rows} == set(ANCHORS)
    previous = json.loads(spatial.read_bytes())["rows"]
    cohorts = {"archived_full_core_hold_12h": held_rows, "variable_full_core_12h": var_rows}
    for k, rows in cohorts.items():
        amplitude = {r["case"]: r["traces"]["full_core"]["inner_minus_outer"]["range_pp"] for r in previous[k]}
        for row in rows:
            np.testing.assert_allclose(np.ptp(row["reference_h0_12"]), amplitude[row["case"]], atol=1e-10)
    result = {
        "geometry": geometry_record, "definition": "From 29 integrated regional powers per assembly, sum all heights. 100 times the difference between mean inner and mean outer assembly powers divided by the all-assembly mean. Unit: percentage points.",
        "version": "Original frozen GRU initial-state encoder, physical propagation and original power response prefix head, checked via closeout144/frozen_manifest144.json. Both archive generators use run_holdout.checkpoint_pairs(held). Holdout: gru_prefix, previously analyzed in spatial_scope134.py. Variable load: q_old_prefix, replay of the same original head via variable_window/heads.py. Seeds 13711, 13729, 13747. These are original archived forecasts; coverage139 layouts and models were not used.",
        "baseline": "Hold the actual full-field contrast at issue hour 0 constant through hours 1 to 12; this gives persistence access to complete issue-time truth.",
        "aggregation": "MAE is absolute curve error averaged over future hours 1 through 12. Amplitude is max minus min of those 12 values, excluding the shared issue hour; score is absolute amplitude error. Average scalar errors over seeds, windows within a prior-history group, then groups with equal weights. Do not average predicted curves before scoring. Worst window refers to seed-averaged MAE. Counts use strict improvement over paired persistence.",
        "summary": {k: summary(v) for k,v in cohorts.items()}, "cases": cohorts,
        "variable_same_input_model_checks": {
            "description": "All four variants use the same frozen no-plan GRU initial stock, same physics, same scheduled load, same observation channels, layouts, frames and seeds. Each run uses the 17 recorded half-hours of three virtual local reads plus measured boron and load history. Future end-of-hour and interval-mean load are fractions of rated power. They vary in these four tests and equal 1 for the 32 main windows. Each archived regional power field has spatial mean one. Study 126 already reported failure of original-scale load correction extrapolation; for the fixed-scale correction use q_prefix_physical_units, distinct from q_prefix. This comparison diagnoses which archived field preserves the radial curve.",
            "members":VARIABLE_CHECKS,"summary":{k:summary(v) for k,v in checks.items()},
            "cases":checks,"input_checks":variable_input_checks},
        "source_sha256": {p.relative_to(R.parent).as_posix(): digest(p) for p in files}}
    dst = HERE / "radial_forecast139.json"
    tmp = dst.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    tmp.replace(dst)
    for k, g in result["summary"].items():
        print(k, {m:g[m] for m in METHODS}, g["model_better_window_count"], g["model_better_groups"],
              g["model_better_amplitude_groups"], g["reference_amplitude_pp"])


if __name__ == "__main__":
    main()
