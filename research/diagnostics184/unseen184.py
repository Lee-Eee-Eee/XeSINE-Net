"""Lock, forecast and score the prospective operation-history validation."""

import argparse
from hashlib import sha256
from io import BytesIO
import json
from math import comb
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from lag184 import BASE_MLP, HERE, PROTOCOL, RESEARCH, WEIGHTS, digest, load_heads, verify_lock
from capacity184 import capacity_heads
from score183 import (GEOMETRY, LoadPlan, assemble_heads, from_public, geometry, limit_torch_threads,
                      event_stats, physical_model, rated_comparison, refined_clock, replay, rmse, signal_axes,
                      transverse_geometry)
from evaluate171 import make_request
from state183 import make_heads
from stateless183 import make_stateless_heads

RULES = HERE / "validation_protocol184.json"
ROSTER = HERE / "split184.json"
DEVELOPMENT = HERE / "development184.json"
LAG_WEIGHTS = HERE / "lag184.pt"
CAPACITY_WEIGHTS = HERE / "capacity184.pt"
ORIGINAL_SSM = RESEARCH / "upgrade183/weights183.pt"
PROJECT = RESEARCH.parent


def read(path):
    return json.loads(path.read_bytes())


def write(path, payload):
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(payload, stream, indent=2, allow_nan=False)
        stream.write("\n")


def roster():
    source = read(ROSTER)
    all_rows = {entry["case"]: entry for entry in source["cases"]}
    primary = {key: entry for key, entry in sorted(all_rows.items()) if entry["numerical_role"] == "primary"}
    by_group = {row["group"]: [] for row in primary.values()}
    for entry in primary.values():
        by_group[entry["group"]].append(entry)
    if len(all_rows) != 20 or len(primary) != 16 or len(by_group) != 8:
        raise ValueError("Unexpected prospective roster")
    histories = set()
    varying = 0
    for models in by_group.values():
        if ({row["layout"] for row in models} != {"L0", "L1"}
                or models[0]["history_sha256"] != models[1]["history_sha256"]
                or models[0]["profile"] != models[1]["profile"]):
            raise ValueError("Each profile group must occur once per loading")
        histories.add(models[0]["history_sha256"])
        varying += models[0]["last_load_change_h_after_issue"] > 0.
    if len(histories) != 8 or varying != 4:
        raise ValueError("The paired history groups are not unique and balanced")
    for row in (item for k, item in all_rows.items() if k not in primary):
        matched = primary[row["reference_for"]]
        if any(row[key] != matched[key] for key in ("group", "layout", "history_sha256", "issue_h", "stop_h")):
            raise ValueError("Numerical repeat does not match a primary history")
    return primary, all_rows


def lock_content():
    verify_lock(RESEARCH / "holdout171/protocol171.json")
    primary, all_rows = roster()
    dev = read(DEVELOPMENT)
    chosen = dev["selected"]
    if (len(dev["cases"]) != 12 or chosen not in ("mlp", "real", "rotating")
            or dev["protocol_sha256"] != digest(PROTOCOL)
            or dev["weights_sha256"] != digest(LAG_WEIGHTS)
            or dev["stationary_weights_sha256"] != digest(BASE_MLP)):
        raise ValueError("Incompatible development selection receipt")
    files = [RULES, ROSTER, HERE / "launch184.json", DEVELOPMENT, LAG_WEIGHTS, CAPACITY_WEIGHTS, BASE_MLP,
             ORIGINAL_SSM, Path(__file__), HERE / "lag184.py", HERE / "dev184.py", PROTOCOL,
             HERE / "benchmark_eim184.py", HERE / "capacity184.py", HERE / "archive184.py",
             RESEARCH / "holdout171/protocol171.json",
             *(RESEARCH / "upgrade183" / name for name in ("score183.py", "eim183.py", "eim183.json",
                                                          "state183.py", "stateless183.py"))]
    launch = read(HERE / "launch184.json")
    if launch["roster_sha256"] != digest(ROSTER):
        raise ValueError("Launch receipt does not bind the prospective roster")
    return dict(phase="validation_frozen", locked_split_sha256=digest(ROSTER), case_ids=list(primary),
                complete_reference_ids=sorted(all_rows), selected_model="mlp" if chosen == "mlp" else "centered_" + chosen,
                inputs_sha256={path.relative_to(PROJECT).as_posix(): digest(path) for path in files})


def expect_lock(path):
    lock = read(path)
    if lock != lock_content():
        raise ValueError("Inputs differ from the prereveal lock")
    return lock


def collection(archive, phase, rows, protocol):
    record = json.loads(archive.read("collection.json"))
    if (record["phase"] != phase or set(record["case_ids"]) != set(rows)
            or set(record["cases"]) != set(rows) or record["protocol_sha256"] != digest(protocol)
            or record["locked_split_sha256"] != digest(ROSTER)):
        raise ValueError("Archive phase or roster differs from the frozen protocol")
    return record


def member(archive, name, kind):
    audit = json.loads(archive.read(f"{name}/audit.json"))
    raw = archive.read(f"{name}/{kind}.npz")
    if sha256(raw).hexdigest() != audit[f"{kind}_sha256"] or audit["status"] != "passed":
        raise ValueError(f"{name}: failed {kind} qualification")
    return raw, audit


def predict_case(clock, row, request, heads, eim, eim_predict, plan_support):
    layout = request["layout"]
    initial, _ = from_public(request, "ridge")
    plan = LoadPlan(request["plan"], float(request["history"]["load_fraction"][-1]))
    start = row["last_load_change_h_after_issue"]
    if plan.starts[-1] != start or plan.terminal != 1. or clock[0] != 0. or clock[-1] != 72.:
        raise ValueError("Invalid forecast clock or final rated period")
    times = np.array([start, start+24.])
    at = np.searchsorted(clock, times)
    np.testing.assert_array_equal(clock[at], times)
    edges, xy = geometry()[2], transverse_geometry()[0]
    eq = signal_axes(physical_model(layout).eq_ix[layout, 1:2].numpy(), edges, xy)[0]
    fine = refined_clock(clock)
    axis, fine_axis, power, fine_power = [], [], [], []
    for head in heads[layout].values():
        native = replay(clock, initial[0, :2], layout, plan, head)
        refined = replay(fine, initial[0, :2], layout, plan, head)[np.searchsorted(fine, clock)]
        np.testing.assert_array_equal(native[clock <= 12.], refined[clock <= 12.])
        for index, fields in enumerate((native, refined)):
            (axis if index == 0 else fine_axis).append(signal_axes(fields[:, 1], edges, xy) - eq)
            (power if index == 0 else fine_power).append(fields[at, 2])
    matched_plan = plan_support(eim, layout, request["plan"])
    methods = list(heads[layout])
    eim_status = "qualified"
    try:
        other = eim_predict(eim, request, clock)
    except ArithmeticError as exc:
        eim_status = str(exc)
    else:
        axis.append(signal_axes(other[:, 1], edges, xy) - eq)
        power.append(other[at, 2])
        methods.append("space_time_ls")
    fields = dict(time_h=clock, return_h=start, power_sample_h=times, qe=np.stack(power),
                  qe_refined=np.stack(fine_power), xe_axial_pp=np.stack(axis),
                  xe_axial_refined_pp=np.stack(fine_axis),
                  methods=methods, eim_status=eim_status,
                  nearest_training_plan_rms_pct_rated=matched_plan["nearest"]["load_difference_rms_pct_rated"])
    stream = BytesIO()
    np.savez(stream, **fields)
    return stream.getvalue()


def prediction_receipt(protocol, observations, predictions):
    primary, _ = roster()
    return dict(phase="forecasts_frozen", case_ids=list(primary), protocol_sha256=digest(protocol),
                prediction_sha256=digest(predictions), observations_sha256=digest(observations))


def forecast(args):
    from benchmark_eim184 import fit_frozen, plan_support, predict

    lock = expect_lock(args.lock)
    primary, _ = roster()
    old = assemble_heads(*WEIGHTS)
    stateless = make_stateless_heads(BASE_MLP)
    capacity = capacity_heads(CAPACITY_WEIGHTS)
    original = make_heads(ORIGINAL_SSM)
    selected = lock["selected_model"]
    centered = load_heads(LAG_WEIGHTS) if selected != "mlp" else None
    heads = {layout: {"static": None, "mlp": stateless[layout], "fixed_cfc": old[layout]["tail_fixed_gate164"],
                      "rotating183": original[layout]["rotating"],
                      "mlp_capacity_matched": capacity[layout]} for layout in (0, 1)}
    if centered is not None:
        for layout in heads:
            heads[layout][selected] = centered[layout][selected.removeprefix("centered_")]
    eim = fit_frozen()
    temporary = args.out.with_suffix(".partial.zip")
    with ZipFile(args.observations) as source, ZipFile(temporary, "x", ZIP_DEFLATED) as out:
        collection(source, "observations", primary, args.lock)
        for name, row in primary.items():
            raw, audit = member(source, name, "observation")
            request = make_request(row, raw)
            clock = np.asarray(audit["future_time_h"], dtype=float)
            if np.any(np.diff(clock) <= 0.):
                raise ValueError(f"{name}: nonmonotonic prediction clock")
            content = predict_case(clock, row, request, heads, eim, predict, plan_support)
            out.writestr(f"{name}.npz", content)
            print(f"{name}: forecast frozen", flush=True)
    temporary.rename(args.out)
    write(args.receipt, prediction_receipt(args.lock, args.observations, args.out))


def score_case(pred, reference, row, repeat=False):
    time, start = pred["time_h"], float(pred["return_h"])
    use = reference["time_h"] >= 0.
    native_clock = reference["time_h"][use]
    if repeat:
        at = np.searchsorted(native_clock, time)
        np.testing.assert_array_equal(native_clock[at], time)
    else:
        at = np.arange(len(time))
        np.testing.assert_array_equal(native_clock, time)
    ix = reference["ix"][use][at]
    q = reference["power"][use][at]
    q = q / q.mean(axis=-1, keepdims=True)
    layout = int(row["layout"][-1])
    edges, xy = geometry()[2], transverse_geometry()[0]
    eq = signal_axes(physical_model(layout).eq_ix[layout, 1:2].numpy(), edges, xy)[0]
    axial_reference = signal_axes(ix[:, 1], edges, xy) - eq
    targets = q[np.searchsorted(time, pred["power_sample_h"])]
    true_change = targets[1] - targets[0]
    change_size = np.linalg.norm(true_change)
    scale = np.linalg.norm(targets[0])
    late = time >= 28.
    rated = time >= start
    native_events = event_stats(time[rated], axial_reference[rated])
    methods = {}
    for k, method in enumerate(pred["methods"].tolist()):
        native = (pred["xe_axial_pp"][k], pred["qe"][k])
        branches = {"native": native}
        if k < len(pred["xe_axial_refined_pp"]):
            branches["refined"] = (pred["xe_axial_refined_pp"][k], pred["qe_refined"][k])
        methods[method] = {}
        for clock, (axis, power) in branches.items():
            change_error = np.linalg.norm((power[1] - power[0]) - true_change)
            methods[method][clock] = dict(
                late_rmse_pp=rmse(time[late], axis[late] - axial_reference[late]),
                q24_redistribution_pct=float(100. * change_error / change_size) if change_size > 0. else None,
                q24_motion_error_relative_to_return_pct=float(100. * change_error / scale),
                endpoint_power_shape_pct=float(100. * np.linalg.norm(power[1] - targets[1]) / np.linalg.norm(targets[1])),
                return_power_shape_pct=float(100. * np.linalg.norm(power[0] - targets[0]) / scale),
                **score_events(native_events, event_stats(time[rated], axis[rated])),
            )
        if "refined" in branches:
            methods[method]["clock_drift_pp"] = rmse(time[late], branches["refined"][0][late] - native[0][late])
    return dict(group=row["group"], layout=row["layout"], rated_at_h=start, eim_status=str(pred["eim_status"]),
                nearest_training_plan_rms_pct_rated=float(pred["nearest_training_plan_rms_pct_rated"]),
                true_q24_redistribution_pct_of_return=float(100. * change_size / scale),
                time_h=time.tolist(), reference_axis_pp=axial_reference.tolist(), methods=methods)


def score_events(reference, forecast):
    matches = rated_comparison(reference, forecast)
    paired = []
    for item in matches["matched_cycles"]:
        truth, estimate = item["reference"], item["predicted"]
        anchors = [e["lead_h"] for e in truth["events"]]
        a, b = truth["peak_to_trough_pp"]
        c, d = estimate["peak_to_trough_pp"]
        paired.append(dict(reference_extrema_h=anchors,
                           reference_kinds=[e["kind"] for e in truth["events"]],
                           last_extremum_error_h=abs(estimate["events"][-1]["lead_h"] - anchors[-1]),
                           amplitude_ratio_error=abs(d/c - b/a)))
    return dict(cycles=paired, reference_cycle_count=len(reference["cycles"]),
                missed_cycles=matches["missed_cycles"], unmatched_cycles=matches["unmatched_cycles"],
                false_cycle=matches["false_cycle_in_negative_case"])


def paired_events(cases, candidate, comparator, clock):
    metrics = ("last_extremum_error_h", "amplitude_ratio_error")
    def index_cycles(data):
        return {(tuple(e["reference_extrema_h"]), tuple(e["reference_kinds"])): e for e in data["cycles"]}

    pairs = []
    coverage = dict(common_cases=0, reference_cycles=0, reference_negative_cases=0,
                    candidate_missed_cycles=0, comparator_missed_cycles=0,
                    candidate_false_cases=0, comparator_false_cases=0,
                    candidate_unmatched_cycles=0, comparator_unmatched_cycles=0)
    for case, row in cases.items():
        models = row["methods"]
        if candidate not in models or comparator not in models:
            continue
        new, old = models[candidate][clock], models[comparator][clock]
        coverage["common_cases"] += 1
        coverage["reference_cycles"] += new["reference_cycle_count"]
        coverage["reference_negative_cases"] += new["reference_cycle_count"] == 0
        for label, method in (("candidate", new), ("comparator", old)):
            coverage[f"{label}_missed_cycles"] += method["missed_cycles"]
            coverage[f"{label}_unmatched_cycles"] += method["unmatched_cycles"]
            coverage[f"{label}_false_cases"] += method["false_cycle"]
        a, b = index_cycles(new), index_cycles(old)
        for key in sorted(a.keys() & b.keys()):
            pairs.append(dict(case=case, group=row["group"], reference_extrema_h=list(key[0]),
                              reference_kinds=list(key[1]),
                              reductions={m: b[key][m] - a[key][m] for m in metrics}))
    groups = sorted({p["group"] for p in pairs})
    changes = {metric: {group: float(np.mean([p["reductions"][metric] for p in pairs if p["group"] == group]))
                        for group in groups} for metric in metrics}
    results = {metric: dict(median_reduction=float(np.median(list(delta.values()))) if delta else None,
                            positive_groups=sum(value > 0. for value in delta.values()), group_reductions=delta)
               for metric, delta in changes.items()}
    eligible = len(groups) >= 4 and all(coverage[f"candidate_{key}"] <= coverage[f"comparator_{key}"]
                                       for key in ("missed_cycles", "false_cases", "unmatched_cycles"))
    return dict(common_matched_groups=groups, common_matched_cycles=len(pairs), coverage=coverage,
                interpretable_event_comparison=eligible, differences=results, pairs=pairs)


def measure_comparison(cases, candidate, comparator, clock):
    groups = {row["group"]: [] for row in cases.values()}
    for row in cases.values():
        methods = row["methods"]
        if comparator in methods and candidate in methods:
            delta = methods[comparator][clock]["late_rmse_pp"] - methods[candidate][clock]["late_rmse_pp"]
            groups[row["group"]].append(delta)
    incomplete = sorted(name for name, values in groups.items() if len(values) != 2)
    average = {name: float(np.mean(values)) for name, values in sorted(groups.items()) if len(values) == 2}
    if not average:
        return dict(n_groups=0, incomplete_groups=incomplete)
    vals = np.asarray(list(average.values()))
    positive, negative = int((vals > 0.).sum()), int((vals < 0.).sum())
    n = positive + negative
    p = sum(comb(n, n_win) for n_win in range(positive, n + 1)) / (2. ** n)
    sample = np.random.default_rng(18400).choice(vals, size=(10000, len(vals)), replace=True)
    return dict(group_reductions_pp=average, median_reduction_pp=float(np.median(vals)),
                descriptive_bootstrap95_pp=np.quantile(np.median(sample, axis=1), [.025, .975]).tolist(),
                positive=positive, zero=len(vals)-n, n_groups=len(vals), one_sided_sign_p=p,
                incomplete_groups=incomplete)


def overall(cases, choices):
    summary = {}
    for method in choices:
        results = {}
        for clock in ("native", "refined") if method != "space_time_ls" else ("native",):
            pool = [row for row in cases.values() if method in row["methods"]]
            output = {}
            for label, subset in (("all", pool), ("rated", [row for row in pool if not row["rated_at_h"]]),
                                  ("varying", [row for row in pool if row["rated_at_h"]])):
                scores = [row["methods"][method][clock] for row in subset]
                events = [event for metrics in scores for event in metrics["cycles"]]
                values = dict(n_cases=len(scores), matched_cycles=len(events),
                              missed_cycles=sum(s["missed_cycles"] for s in scores),
                              false_cycles=sum(s["false_cycle"] for s in scores))
                for item in ("late_rmse_pp", "q24_redistribution_pct", "q24_motion_error_relative_to_return_pct",
                             "endpoint_power_shape_pct", "return_power_shape_pct"):
                    data = [m[item] for m in scores if m[item] is not None]
                    values[f"median_{item}"] = float(np.median(data)) if data else None
                for item in ("last_extremum_error_h", "amplitude_ratio_error"):
                    values[f"median_{item}"] = float(np.median([e[item] for e in events])) if events else None
                output[label] = values
            results[clock] = output
        summary[method] = results
    return summary


def score(args):
    lock = expect_lock(args.lock)
    primary, all_rows = roster()
    receipt = prediction_receipt(args.lock, args.observations, args.predictions)
    if read(args.receipt) != receipt:
        raise ValueError("Prediction archives do not match the forecast receipt")
    cases, repeats = {}, {}
    with ZipFile(args.references) as ref, ZipFile(args.predictions) as forecasts:
        archive = collection(ref, "references", all_rows, args.lock)
        for key in ("prediction_sha256", "observations_sha256"):
            if archive[key] != receipt[key]:
                raise ValueError(f"Reference archive is not bound to {key}")
        if archive["prediction_receipt_sha256"] != digest(args.receipt):
            raise ValueError("Reference collection differs from the signed predictions")
        for name, row in all_rows.items():
            is_repeat = name not in primary
            original = row["reference_for"] if is_repeat else name
            raw, _ = member(ref, name, "trajectory")
            with np.load(BytesIO(raw), allow_pickle=False) as truth, np.load(
                    BytesIO(forecasts.read(f"{original}.npz")), allow_pickle=False) as prediction:
                result = score_case(prediction, truth, row, repeat=is_repeat)
                (repeats if is_repeat else cases)[name] = result
    for name, other in repeats.items():
        main = cases[all_rows[name]["reference_for"]]
        time = np.asarray(main["time_h"])
        late = time >= 28.
        delta = np.asarray(other["reference_axis_pp"]) - main["reference_axis_pp"]
        other["reference_to_primary_late_pp"] = rmse(time[late], delta[late])
        np.testing.assert_allclose(delta[time <= 12.], 0., rtol=0., atol=1e-10)
    choice = lock["selected_model"]
    primary_result = measure_comparison(cases, choice, "static", "native")
    repeat_check = measure_comparison(repeats, choice, "static", "native")
    choices = sorted({method for row in cases.values() for method in row["methods"]} | {"space_time_ls"})
    comparisons = {method: dict(native=measure_comparison(cases, method, "mlp", "native"))
                   for method in choices if method != "mlp"}
    for method in comparisons:
        if method != "space_time_ls":
            comparisons[method]["refined"] = measure_comparison(cases, method, "mlp", "refined")
    capacity_comparison = {clock: measure_comparison(cases, choice, "mlp_capacity_matched", clock)
                           for clock in ("native", "refined")}
    event_comparisons = {method: {clock: paired_events(cases, choice, method, clock)
                                 for clock in ("native", "refined") if method != "space_time_ls" or clock == "native"}
                         for method in choices if method != choice}
    late_architecture_gate = choice.startswith("centered_") and all(
        arm["native"]["one_sided_sign_p"] <= .05 and all(
            arm[clock]["median_reduction_pp"] > 0. for clock in ("native", "refined"))
        for arm in (comparisons.get(choice, {}), capacity_comparison))
    write(args.out, dict(stage=184, lock_sha256=digest(args.lock), predictions=receipt,
                         references_sha256=digest(args.references), chosen=choice,
                         primary=primary_result, numerical_repeats=repeat_check,
                         physical_claim_gate=(primary_result["median_reduction_pp"] > 0.
                                              and primary_result["one_sided_sign_p"] <= .05
                                              and repeat_check["positive"] == 2),
                         late_architecture_gate=late_architecture_gate, comparison_to_mlp=comparisons,
                         selected_vs_capacity_control=capacity_comparison,
                         selected_vs_space_time=measure_comparison(cases, choice, "space_time_ls", "native"),
                         paired_events=event_comparisons,
                         summary=overall(cases, choices), cases=cases, repeats=repeats))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    for name in ("freeze", "forecast", "score"):
        sub = modes.add_parser(name)
        sub.add_argument("--out", type=Path, required=True)
        if name != "freeze":
            for filename in ("lock", "observations", "receipt"):
                sub.add_argument("--" + filename, type=Path, required=True)
        if name == "score":
            for filename in ("predictions", "references"):
                sub.add_argument("--" + filename, type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists() or (args.mode == "forecast" and args.receipt.exists()):
        parser.error("Use fresh output paths")
    limit_torch_threads()
    if args.mode == "freeze":
        write(args.out, lock_content())
    elif args.mode == "forecast":
        forecast(args)
    else:
        score(args)
