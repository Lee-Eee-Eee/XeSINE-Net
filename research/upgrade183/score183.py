"""Select on development data, then audit the choice on the already-opened histories."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys

import numpy as np
import torch

from state183 import HERE, RESEARCH, VARIANTS, make_heads

sys.path.insert(0, str(RESEARCH / "diagnostics172"))
from decompose172 import LEADS, OBS, PRED, REF, read_data
from evaluate171 import (GEOMETRY, WEIGHTS, LoadPlan, assemble_heads, digest, from_public,
                         geometry, physical_model, power_score, replay, signal_axes,
                         transverse_geometry, verify_lock)
from score167 import event_stats, rated_comparison

PROTOCOL = HERE / "protocol183.json"
HOLDOUT = RESEARCH / "holdout171"
HANDOVER = 12.
CAP = .5
BASELINES = ("physics", "tail_ridge164", "tail_mlp164", "tail_fixed_gate164", "tail_cfc164")


def refined_clock(clock):
    extra = []
    for left, right in zip(clock[:-1], clock[1:], strict=True):
        if left >= HANDOVER and right - left > CAP:
            pieces = int(np.ceil((right - left) / CAP))
            extra.extend(np.linspace(left, right, pieces+1)[1:-1])
    return np.union1d(clock, extra)


def rmse(time, difference):
    return float(np.sqrt(np.trapezoid(difference**2, time) / np.ptp(time)))


def statistical_summary(rows):
    metrics = {}
    for method in next(iter(rows.values()))["methods"]:
        cases = [row["methods"][method] for row in rows.values()]
        ratings = {}
        for mode in ("native", "refined"):
            scores = [row[mode] for row in cases]
            peaks = [m for row in scores for m in row["cycles"]]
            ratings[mode] = dict(
                late_rmse_median_pp=float(np.median([s["late_rmse_pp"] for s in scores])),
                matched_cycles=len(peaks), false_cycles=sum(s["false_cycle"] for s in scores),
                missing_cycles=sum(s["missed_cycles"] for s in scores),
                last_extremum_error_median_h=(
                    float(np.median([m["last_extremum_error_h"] for m in peaks])) if peaks else None
                ),
                amplitude_ratio_error_median=(
                    float(np.median([m["amplitude_ratio_error"] for m in peaks])) if peaks else None
                ),
            )
            for label, varying in (("varying", True), ("rated", False)):
                selected = [row["methods"][method][mode]["q24_pct"] for row in rows.values()
                            if bool(row["rated_at_h"]) == varying]
                ratings[mode][f"q24_{label}_median_pct"] = float(np.median(selected))
        metrics[method] = dict(**ratings,
                               drift_late_median_pp=float(np.median([s["drift_late_pp"] for s in cases])))
    return metrics


def compare(rows, methods):
    random = np.random.default_rng(18300)
    pairs = len(rows)
    indices = random.integers(pairs, size=(10000, pairs))
    baselines = ["tail_mlp164", "tail_fixed_gate164"]
    if "stateless_same_views" in next(iter(rows.values()))["methods"]:
        baselines.append("stateless_same_views")
    results = {}
    for method in methods:
        results[method] = {}
        for model in baselines:
            comparisons = {}
            for clock in ("native", "refined"):
                delta = np.array([c["methods"][model][clock]["late_rmse_pp"]
                                  - c["methods"][method][clock]["late_rmse_pp"] for c in rows.values()])
                comparisons[clock] = dict(n=pairs, improved=int((delta > 0.).sum()),
                                          median_reduction_pp=float(np.median(delta)),
                                          descriptive_95pp=np.quantile(np.median(delta[indices], axis=1),
                                                                      [.025, .975]).tolist())
            results[method][model] = comparisons
    return results


def measured_cycles(clock, rated, truth, estimate):
    cycles = rated_comparison(event_stats(clock[rated], truth[rated]),
                              event_stats(clock[rated], estimate[rated]))
    pairs = []
    for match in cycles["matched_cycles"]:
        predicted, native = match["predicted"], match["reference"]
        p1, p2 = predicted["peak_to_trough_pp"]
        t1, t2 = native["peak_to_trough_pp"]
        pairs.append(dict(
            last_extremum_error_h=abs(predicted["events"][-1]["lead_h"] - native["events"][-1]["lead_h"]),
            amplitude_ratio_error=abs(p2/p1 - t2/t1),
        ))
    return dict(cycles=pairs, false_cycle=cycles["false_cycle_in_negative_case"],
                missed_cycles=cycles["missed_cycles"])


def execute_case(case, row, request, time, truth, cached, baseline, new, geometry_args):
    ao, edges, xy = geometry_args
    layout = request["layout"]
    issue, _ = from_public(request, "ridge")
    state = issue[0, :2]
    plan = LoadPlan(request["plan"], float(request["history"]["load_fraction"][-1]))
    last = float(row["last_load_change_h_after_issue"])
    rated = time >= last
    late = time >= 28.
    dense = refined_clock(time)
    on_native = np.searchsorted(dense, time)
    events = np.searchsorted(time, last+LEADS)
    np.testing.assert_array_equal(time[events], last+LEADS)
    assert HANDOVER in time and last <= HANDOVER
    eq = signal_axes(physical_model(layout).eq_ix[layout, 1:2].numpy(), edges, xy)[0]
    native_axis = signal_axes(truth[0][:, 1], edges, xy) - eq
    methods = {}

    for label, head in {**{k: baseline.get(k) for k in BASELINES}, **new}.items():
        raw = replay(time, state, layout, plan, head)
        fine = replay(dense, state, layout, plan, head)[on_native]
        np.testing.assert_array_equal(raw[time <= HANDOVER], fine[time <= HANDOVER])
        if cached is not None:
            archived = {"physics": 0, "tail_mlp164": 1, "tail_fixed_gate164": 2}
            if label in archived:
                np.testing.assert_array_equal(raw[events, 2], cached[1][archived[label]])
        axes = [signal_axes(arr[:, 1], edges, xy) - eq for arr in (raw, fine)]
        reports = {}
        for mode, prediction, axis in zip(("native", "refined"), (raw, fine), axes, strict=True):
            reports[mode] = dict(
                late_rmse_pp=rmse(time[late], axis[late]-native_axis[late]),
                q24_pct=power_score(prediction[events, 2], truth[1][events], ao)["24"][
                    "redistribution_error_pct_of_native_change"],
                **measured_cycles(time, rated, native_axis, axis)
            )
        methods[label] = dict(**reports, drift_late_pp=rmse(time[late], axes[1][late]-axes[0][late]),
                             native_axis_pp=axes[0].tolist(), refined_axis_pp=axes[1].tolist())
    print(case, *[f"{k}:{methods[k]['native']['late_rmse_pp']:.5f}" for k in new], flush=True)
    return dict(group=row["group"], layout=layout, rated_at_h=last, time_h=time.tolist(),
                reference_axis_pp=native_axis.tolist(), methods=methods)


def score(args, pool=None):
    verify_lock(HOLDOUT / "protocol171.json")
    archive = json.loads((HOLDOUT / "results171.json").read_bytes())["provenance"]
    if args.scope == "opened171":
        for path, label in ((PRED, "prediction_sha256"), (REF, "references_sha256"),
                            (OBS, "observations_sha256")):
            if digest(path) != archive[label]:
                raise ValueError(f"Archive changed since stage 171: {path.name}")
    selection = None
    chosen = VARIANTS
    if args.scope == "opened171":
        if args.selection is None:
            raise ValueError("Lock the choice against the 12 development cases first")
        selection = json.loads(args.selection.read_bytes())
        if (selection["scope"] != "development" or len(selection["cases"]) != 12
                or selection["weights_sha256"] != digest(args.weights)
                or selection["protocol_sha256"] != digest(PROTOCOL)
                or selection["stateless_weights_sha256"] != (
                    digest(args.stateless) if args.stateless else None)):
            raise ValueError("Incompatible development receipt")
        chosen = (selection["chosen_new_variant"],)

    baseline = assemble_heads(*WEIGHTS)
    heads = make_heads(args.weights)
    controls = {}
    if args.stateless:
        from stateless183 import make_stateless_heads
        controls = make_stateless_heads(args.stateless)
    with np.load(GEOMETRY, allow_pickle=False) as data:
        geometry_args = data["ao_weights"], geometry()[2], transverse_geometry()[0]
    cases = {}
    for row in read_data(args.scope):
        layout = row[2]["layout"]
        selected = {name: heads[layout][name] for name in chosen}
        if controls:
            selected["stateless_same_views"] = controls[layout]
        inputs = (*row, baseline[layout], selected, geometry_args)
        cases[row[0]] = execute_case(*inputs) if pool is None else pool.submit(execute_case, *inputs)
    if pool is not None:
        cases = {name: task.result() for name, task in cases.items()}
    summary = statistical_summary(cases)
    result = dict(scope=args.scope, cases=cases, summary=summary, paired=compare(cases, chosen),
                  weights_sha256=digest(args.weights), protocol_sha256=digest(PROTOCOL),
                  stateless_weights_sha256=digest(args.stateless) if args.stateless else None,
                  script_sha256=digest(Path(__file__)))
    if selection is None:
        criteria = {key: float(np.mean([summary[key][m]["late_rmse_median_pp"]
                                       for m in ("native", "refined")])) for key in VARIANTS}
        result.update(chosen_new_variant=min(criteria, key=criteria.get),
                      development_selection_values_pp=criteria)
    else:
        result.update(chosen_new_variant=chosen[0], development_receipt_sha256=digest(args.selection))
    with args.out.open("x", encoding="utf-8") as out:
        json.dump(result, out, indent=2, allow_nan=False)
        out.write("\n")
    print(json.dumps({k: (v["native"]["late_rmse_median_pp"], v["refined"]["late_rmse_median_pp"],
                         v["drift_late_median_pp"]) for k,v in summary.items()}, indent=2))
    print("chosen new variant", result["chosen_new_variant"])


def limit_torch_threads():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scope", choices=("development", "opened171"), required=True)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--stateless", type=Path)
    p.add_argument("--selection", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=1)
    args = p.parse_args()
    if args.out.exists():
        p.error("Use a new results pathname")
    if args.workers < 1:
        p.error("Choose at least one worker")
    limit_torch_threads()
    if args.workers == 1:
        score(args)
    else:
        with ProcessPoolExecutor(max_workers=args.workers, initializer=limit_torch_threads) as pool:
            score(args, pool)
