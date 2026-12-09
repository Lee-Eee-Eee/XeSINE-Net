"""Paired stress test of local power readings before issue, on two archived cohorts."""
import hashlib
import json
from pathlib import Path

from channel_choice137 import (FIXED, HERE, R, SEQUENCE, NativePhysics138, cohort_inputs, digest,
                               features, fit_ridge, forecast, get_history, packed, rel, take, write_json)
from datasets import CHANNELS, PUBLIC_FIELDS
import numpy as np
import torch


BUDGETS = (0, 1, 2, 3, 6)
LEVELS = {"low": (.0025, 2), "high": (.01, 6)}
SEEDS = (13801, 13807, 13811, 13819, 13829, 13831)
MECHANISMS = ("common_drift", "independent", "gain_H08", "loss_H08", "loss_E05", "combined")
OUT = HERE / "observation_stress138.json"


def scenarios():
    yield "clean", "none", 0
    for mechanism in MECHANISMS:
        for level in LEVELS:
            if mechanism in ("independent", "combined"):
                draws = SEEDS
            elif mechanism in ("loss_H08", "loss_E05"):
                draws = (0,)
            else:
                draws = (-1, 1)
            for draw in draws:
                yield mechanism, level, draw


def noise(case, draw, shape):
    key = int.from_bytes(hashlib.sha256(f"{case}-{draw}".encode()).digest()[:8], "little")
    rng = np.random.default_rng(key)
    return rng.normal(size=shape), rng.choice([-1., 1.], size=2)


def corrupt(data, mechanism, level, draw):
    if mechanism == "clean":
        return data
    amplitude, missing_count = LEVELS[level]
    # Dimensionless proxy proportional to a raw power reading. It is not a detector current.
    # all_obs is the normalized nodal-power shape relative to its known equilibrium shape minus 1.
    # Multiplication by core load recovers local power in that channel's full-load equilibrium units.
    load = data["power"].astype(float)[..., None]
    raw = ((data["all_obs"] + 1.) * load).copy()
    ramp = np.linspace(0., 1., raw.shape[1])[:, None]
    for i, cid in enumerate(data["ids"]):
        if mechanism in ("independent", "combined"):
            white, sign = noise(cid, draw, raw.shape[1:])
        else:
            sign = (draw, draw)
        if mechanism in ("common_drift", "combined"):
            raw[i] *= 1 + sign[0] * amplitude * ramp
        if mechanism in ("gain_H08", "combined"):
            raw[i, :, CHANNELS[0]] *= 1 + sign[1] * amplitude
        if mechanism in ("independent", "combined"):
            raw[i] *= 1 + amplitude * white
        if mechanism in ("loss_H08", "loss_E05", "combined"):
            failed = CHANNELS[0] if mechanism == "loss_H08" else CHANNELS[1]
            raw[i, -missing_count:, failed] = raw[i, -missing_count-1, failed]
    assert np.isfinite(raw).all() and np.min(raw) > 0
    return dict(data, all_obs=raw / load - 1.)


def frozen_estimators(held, sensors, geometry):
    directory = SEQUENCE / f"L{held}"
    dev = packed(directory / "training_data.npz")
    art = packed(directory / "artifacts.npz")
    model = NativePhysics138(art, packed(directory/"response.npz")).eval()
    fit, val = dev["fit"], dev["selection"]
    idx = np.r_[fit, val]
    np.testing.assert_array_equal(idx, np.arange(80))
    train = get_history(sensors, art, geometry, dev["ids"][idx])
    for key in PUBLIC_FIELDS:
        np.testing.assert_array_equal(train[key], dev[key][idx])
    train.update(fit=fit, selection=val)
    assert set(train["group"][fit]).isdisjoint(train["group"][val]) and held not in train["layout"]
    estimators, metadata = {}, {}
    for budget in BUDGETS:
        design = features(train, train, art, CHANNELS[:budget])
        predict, record = fit_ridge(design, dev["curr_standardized"][idx], fit, val)
        estimators[budget] = predict
        metadata[str(budget)] = dict(channels=list(CHANNELS[:budget]), alpha=record["alpha"])
    return model, art, train, estimators, metadata


def evaluate(initial, future, truth):
    pred = future[:, :, 1]
    ref = truth[1][:, :, 1].astype(float)
    concentration = rel(pred, ref)
    start = rel(initial[:, 1], truth[0][:, 1])
    logs = 100 * np.log(pred/ref).reshape(len(pred), 12, 29, 157)
    layer = logs.mean(-1, keepdims=True)
    within_mse = ((logs-layer)**2).mean((1, 2, 3))
    view, target = (v.reshape(len(v), 12, 29, 157) for v in (pred, ref))
    peak, true_peak = (v.max((2, 3)) for v in (view, target))
    level, true_level = (v.max(-1).argmax(-1) for v in (view, target))
    return np.column_stack([concentration.mean(1), start, np.mean(100*np.abs(peak/true_peak-1), axis=1),
                            np.mean(level == true_level, axis=1), within_mse])


def score_cohort(held, name, model, art, train, methods, sensors, geometry):
    data, truth = cohort_inputs(held, sensors, art, geometry, name)
    assert set(data["group"]).isdisjoint(train["group"])
    if truth is None:
        with np.load(FIXED / "input/outer_truth.npz", allow_pickle=False) as f:
            ix = take(f, data["ids"], ("ix",))["ix"]
        truth = ix[:, 0], ix[:, 1:]
    rows = []
    clean = {}
    peak_known = np.argmax(truth[1][:, :, 1].reshape(len(data["ids"]),12,29,157).max(-1),axis=-1)
    assert peak_known.shape == (len(data["ids"]), 12)
    for mechanism, level, draw in scenarios():
        changed = corrupt(data, mechanism, level, draw)
        values = {}
        for budget, predict in methods.items():
            coding = predict(features(train, changed, art, CHANNELS[:budget]))
            if mechanism == "clean":
                clean[budget] = [coding.copy(), None]
            if clean[budget][1] is not None and np.array_equal(coding, clean[budget][0]):
                scored = clean[budget][1]
            else:
                initial, future = forecast(model, data, coeff=coding)
                assert np.all(np.isfinite(future)) and np.min(future[:,:,:2]) > 0, (name, mechanism, level, draw, budget)
                scored = evaluate(initial, future, truth)
                if mechanism == "clean":
                    clean[budget][1] = scored
            values[str(budget)] = scored.tolist()
        rows.append(dict(cohort=name, held=held, mechanism=mechanism, level=level, draw=draw, by_budget=values))
    return rows, dict(ids=data["ids"].tolist(), groups=data["group"].tolist())


def summarize(rows, cases):
    bins = {}
    for row in rows:
        name, fold = row["cohort"], str(row["held"])
        groups = cases[fold][name]["groups"]
        for budget, scores in row["by_budget"].items():
            slot = bins.setdefault((name, row["mechanism"], row["level"], budget), {})
            for group, sample in zip(groups, scores, strict=True):
                slot.setdefault(group, []).append(sample)
    report = {}
    for (name, mode, level, budget), grouped in bins.items():
        stack = np.concatenate(list(grouped.values()))
        eq_group = np.mean([np.mean(v, axis=0) for v in grouped.values()], axis=0)
        target = report.setdefault(name, {}).setdefault(f"{mode}_{level}", {})
        target[budget] = {"future_xe_pct": float(eq_group[0]), "initial_xe_pct": float(eq_group[1]),
                          "peak_abs_pct": float(eq_group[2]), "strict_layer_match_pct": float(eq_group[3]*100),
                          "within_log_rms_pct": float(np.sqrt(eq_group[4])),
                          "p90_case_draw_future_xe_pct": float(np.quantile(stack[:, 0], .9)),
                          "group_future_xe_pct": {g:float(np.mean(v, axis=0)[0]) for g,v in sorted(grouped.items())}}
    return report


def main():
    torch.set_num_threads(1)
    sensors = packed(FIXED / "input/observations.npz")
    geometry_file = R / "sensor_geometry136/geometry136.npz"
    geometry = packed(geometry_file)["response_matrix"]
    original = json.loads((HERE / "channel_choice137.json").read_bytes())
    files = [Path(__file__), HERE/"channel_choice137.py", FIXED/"datasets.py", FIXED/"baseline_experiment.py",
             R/"sequence_encoder_pilot/run_pilot.py", R/"variable_window/run.py", R/"sensor_physics137/model137.py",
             R/"sensor_physics137/model138.py", FIXED/"input/observations.npz", FIXED/"input/outer_truth.npz",
             geometry_file, HERE/"channel_choice137.json"]
    rows, cases, settings = [], {}, {}
    for held in (0, 1):
        folder = SEQUENCE / f"L{held}"
        files.extend(folder / f for f in ("training_data.npz", "artifacts.npz", "response.npz"))
        files.append(R/"load_holdout_response/input"/f"L{held}"/"outer_inputs.npz")
        model, art, train, methods, metadata = frozen_estimators(held, sensors, geometry)
        settings[str(held)] = dict(models=metadata, fit_ids=train["ids"][train["fit"]].tolist(),
                                   selection_ids=train["ids"][train["selection"]].tolist())
        cases[str(held)] = {}
        for cohort in ("archive", "variable"):
            result, ids = score_cohort(held, cohort, model, art, train, methods, sensors, geometry)
            rows += result
            cases[str(held)][cohort] = ids
            print(f"Scored L{held} {cohort}, {len(result)} scenario/draw combinations", flush=True)
            if cohort == "variable":
                for cid in ids["ids"]:
                    files.extend(R/"variable_window/input"/cid/f for f in ("trajectory.npz", cid.split("_")[0]+".json", "audit.json"))
    summary = summarize(rows, cases)
    for cohort in ("archive", "variable"):
        for budget, variant in (("0","zero"),("2","two"),("3","current")):
            np.testing.assert_allclose(summary[cohort]["clean_none"][budget]["future_xe_pct"],
                                       original["summary"][cohort][variant]["future_xe_pct"], atol=5e-7, rtol=0)
    report = {"design": "All local channels in the indicated fixed subset. Fit and choose clean Ridge on 64/16 training/validation cases; lock before testing. 17 half-hour observations at issue times -8..0. No future measurement or corrupt future load.",
              "amplitudes": {"low": .0025, "high": .01}, "missing_final_halfhour_samples": {"low":2,"high":6},
              "corruption_units": "Fraction of raw local power proxy y = core_load * (1 + normalized_shape_anomaly). Core independent load meter and equilibrium calibration are held exact. Re-normalize disturbed y by core_load. Boron history and known future plan untouched.",
              "scenarios": {"common_drift":"Slow gain error shared by all local readouts, linear ramp from zero to +/- amplitude during the 8 h history.",
                            "independent":"White multiplicative Gaussian readout errors on every channel and time, SD as indicated, paired across budgets and severity by case and draw.",
                            "gain_H08":"Constant positive or negative calibration gain error on upper H08 alone throughout history.",
                            "loss_H08":"Final samples absent on upper H08, held at last available raw reading before renormalization.",
                            "loss_E05":"Final samples absent on lower E05; lower E11 remains available to budgets 3 and 6.",
                            "combined":"Apply common ramp, H08 gain, independent noise, then E05 loss. Signs independent per case/draw. Other masks unchanged."},
              "weighting": "Future error = per-hour relative Xe L2 averaged over 1..12h; groups equally weighted after averaging windows, layouts and draws. Tail p90 is over case/draw means, not a confidence interval. Log within-layer RMS is pooled. Two signs are balanced for signed fixed-error tests; six realizations for noise and combined tests.",
              "interpretation": "Sensitivity scenarios chosen without channel response/calibration or plant noise records. Partial-area idealized instantaneous power is the clean input. Samples at 30 minutes cannot resolve fast detector response. Hold-last-value is the explicit test policy, not inherent to the hardware.",
              "seeds": SEEDS, "settings":settings, "cases":cases, "score_columns":["future_xe_relative_l2_pct","initial_xe_relative_l2_pct","peak_xe_abs_pct","strict_layer_correct_fraction","within_layer_squared_log_pct"],
              "summary":summary, "rows":rows, "sha256":{p.relative_to(R.parent).as_posix():digest(p) for p in files}}
    write_json(OUT, report)


if __name__ == "__main__":
    main()
