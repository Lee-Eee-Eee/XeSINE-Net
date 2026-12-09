"""Evaluate a frozen spatial observer with the existing 141 four-history comparison."""
import argparse
import hashlib
import json
from pathlib import Path

from channel_choice137 import FIXED, HERE, R, digest, packed, write_json
from coverage139 import layout_order
from field_forecast141 import METRICS, SOURCE, compute_forecast, diagnostics, evaluate
from hotspot_events140 import compare, maxima
from scan_start141 import infer_scan, prepare_scan, public_example
from scan_timing139 import mask_for
from scan_transfer141 import CACHE, IDS, native_histories, zero_estimate, zero_models
from spatial_signal139 import geometry
import numpy as np
import torch


CONDITIONS = {
    "spatial_16": 16,
    "spatial_4": 4,
    "spatial_48": 48,
    "spatial_16_outage": 16,
    "spatial_public_only": 16,
}
LOAD_GROUPS = {"maintain_full": ("G26", "G27"), "dip_to_80": ("G04", "G16")}
METHODS = (*CONDITIONS, "ridge_scan16", "ridge_public_only")
BASELINES = {"ridge_scan16": "scan", "ridge_public_only": "zero"}


def local_readouts(case, native, order):
    """Each physical position/time receives the identical noise across conditions."""
    seed = int.from_bytes(hashlib.sha256(f"scan139_{case}_0".encode()).digest()[:8], "little")
    noise = np.random.default_rng(seed).normal(size=(17, 157, 3))
    noisy = native * (1. + .0025 * noise)
    samples = {}
    for name, count in CONDITIONS.items():
        readings = noisy[:, order[:count]].copy()
        readings[~mask_for(count, 0)] = np.nan
        if name == "spatial_16_outage":
            # First in the pre-existing geometric order; leave the original scan clock intact.
            readings[:, 0] = np.nan
        if name == "spatial_public_only":
            readings[:] = np.nan
        samples[name] = readings
    return samples


def score_values(values):
    return dict(zip(METRICS, map(float, values), strict=True))


def average_scores(rows):
    return {key: float(np.mean([row[key] for row in rows])) for key in rows[0]}


def grouped(cases, method, interval):
    by_group = {}
    for group in sorted({row["group"] for row in cases}):
        selected = [row["scores"][method][interval] for row in cases if row["group"] == group]
        by_group[group] = average_scores(selected)
    return {
        "by_group": by_group,
        "by_plan": {load: average_scores([by_group[g] for g in groups]) for load, groups in LOAD_GROUPS.items()},
        "group_equal": average_scores(list(by_group.values())),
    }


def verify_baselines(baseline, case, scores):
    for method, old_key in BASELINES.items():
        old_scores = baseline[case]["scores"][old_key]
        for key, value in scores[method]["hours_1_12"].items():
            np.testing.assert_allclose(value, old_scores[key], rtol=1e-9, atol=1e-10,
                                       err_msg=f"Stage 141 replay mismatch: {case}/{method}/{key}")


def main():
    from observer142 import infer_spatial

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--host", default="grid")
    args = cli.parse_args()
    torch.set_num_threads(1)
    manifest = HERE / "archive_window141.json"
    previous = HERE / "scan_transfer141.json"
    archive = {r["case"]: r for r in json.loads(manifest.read_bytes())["cases"] if r["case"] in IDS}
    prior = json.loads(previous.read_bytes())
    old_cases = {r["case"]: r for r in prior["cases"]}
    assert set(IDS) == set(archive) == set(old_cases)
    model_receipt = HERE / "train_observer142.json"
    training = json.loads(model_receipt.read_bytes())
    held_groups = {row["group"] for row in archive.values()}
    model_files = [model_receipt, HERE/"observer142_scalers.npz", HERE/"network_scalers141.npz"]
    for fold in (0, 1):
        model_file = HERE / f"observer142_L{fold}.pt"
        metadata = training["folds"][f"L{fold}"]
        assert held_groups.isdisjoint(metadata["fit_groups"]) and held_groups.isdisjoint(metadata["selection_groups"])
        assert metadata["weight_sha256"] == digest(model_file)
        model_files.append(model_file)
    history = native_histories(args.host, archive)
    assert digest(manifest) == prior["sha256"][manifest.name] and digest(CACHE) == prior["sha256"][CACHE.name]
    order, cells = layout_order()
    names = [cells[j]["coordinate"] for j in order]
    weights, _ = geometry()
    inputs = packed(FIXED / "input/observations.npz")
    geom = packed(R / "sensor_geometry136/geometry136.npz")
    ridge_models, _ = zero_models(inputs, geom["response_matrix"])
    rows = []
    case_groups, truth_peaks = {}, {}
    pred_peaks = {k: {} for k in METHODS}
    hashes = {}
    for i, cid in enumerate(IDS):
        record = archive[cid]
        layout = record["layout"]
        case_groups[cid] = record["group"]
        assert record["held"] == layout and layout in (0, 1)
        local = local_readouts(cid, history["region_power"][i], order)
        public = public_example(cid, history, history, order[:16])
        legacy_local = public.pop("regional_power")
        np.testing.assert_array_equal(local["spatial_16"], np.asarray(legacy_local, dtype=float))
        starts = {}
        for method, values in local.items():
            estimate = infer_spatial(**public, regional_power=values,
                                     assemblies=names[:CONDITIONS[method]])["initial_ix"]
            starts[method] = np.asarray(estimate)[0]
        starts["ridge_scan16"] = infer_scan(**public, regional_power=legacy_local)["initial_ix"][0]
        starts["ridge_public_only"] = zero_estimate(layout, ridge_models, public["boron_ppm"], public["load_fraction"])
        model = prepare_scan(layout)["physics"]
        reference_file = SOURCE / record["cache_name"]
        hashes[cid] = digest(reference_file)
        assert hashes[cid] == record["cache_sha256"]
        with np.load(reference_file, allow_pickle=False) as src:
            end = src["future_power"][:12]
            mean = src["future_interval_power"][:12]
            forecasts = {key: compute_forecast(model, start, end, mean, layout, public["load_fraction"][-1])
                         for key, start in starts.items()}
            truth = np.concatenate([src["ix"][:13], src["q"][:13, None, :]], axis=1)
        truth_peaks[cid] = maxima(truth[:, 1])
        ref_diag = diagnostics(truth, weights, geom["ao_weights"])
        scores = {}
        for key, prediction in forecasts.items():
            per_hour = evaluate(prediction, truth, ref_diag, weights, geom["ao_weights"])
            pred_peaks[key][cid] = maxima(prediction[:, 1])
            scores[key] = {"issue": score_values(per_hour[0]), "hours_1_12": score_values(per_hour[1:].mean(0))}
        verify_baselines(old_cases, cid, scores)
        rows.append(dict(case=cid, group=case_groups[cid], layout=layout, scores=scores))

    summary, events = {}, {}
    for key in METHODS:
        summary[key] = {period: grouped(rows, key, period) for period in ("issue", "hours_1_12")}
        events[key] = {}
        for threshold in (0., .1):
            result = compare(truth_peaks, pred_peaks[key], case_groups, threshold)
            event = result["per_event_by_tolerance_h"]["1"]
            if key in BASELINES:
                assert event == prior["events"][BASELINES[key]][str(threshold)]["at_1h"]
            events[key][str(threshold)] = dict(at_1h=event, by_group=result["group_event_counts_at_1h"],
                                               by_case=result["cases"])
    package = [Path(__file__), HERE/"observer142.py", previous, manifest, CACHE,
               HERE/"field_forecast141.py", HERE/"scan_start141.py", HERE/"scan_weights141.npz", *model_files]
    receipt = dict(
        protocol="Fixed 16 previously examined supplemental windows (4 equal-weight operation-history groups, two layouts). "
                 "Forecast 12 hours using the same frozen physical model and prescribed hourly plan. A single independent "
                 "0.25% readout-noise realization, paired by case/time/physical position, and phase-zero scanning "
                 "at up to 6 assemblies per half-hour. Prior 16-location readings, reference files, both baseline "
                 "scores and layer-event matches are verified against stage 141. No external threshold/model selection.",
        positions=names, outage_assembly=names[0], sample_count_per_window={k:int(np.isfinite(v).sum()) for k,v in local.items()},
        scoring="Per-node relative L2 for each field, then mean over hours 1..12, cases within a group, equal weight "
                "per group. Report issue-time errors separately. Layer transitions matched within +/-1 hour and same direction. "
                "A zero local budget masks all three bands at every time; boron and total load histories remain.",
        metrics=list(METRICS), summary=summary, events=events, cases=rows, reference_sha256=hashes,
        source_sha256={s.name:digest(s) for s in package},
    )
    write_json(HERE / "eval_observer142.json", receipt)
    for key in METHODS:
        scores = summary[key]["hours_1_12"]["group_equal"]
        print(key, {k:round(scores[k], 5) for k in (*METRICS[:3], METRICS[4], METRICS[6])})


if __name__ == "__main__":
    main()
