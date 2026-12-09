"""Score issue-time 72 h forecasts on the exposed stage-164 validation split."""

import argparse
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
MODULAR = HERE.parent / "modular164"
sys.path.insert(0, str(MODULAR))

from cases164 import load_cases
from observer164 import observation_request
from score164 import (
    GRID_SIZE, LATE_CURVE_H, LATE_TURN_H, PAIR_TOLERANCE_H, SIGNALS,
    compare_signal, digest, from_public, geometry, median, paired_result,
    physical_model, predictions, signals, step, summary_signal,
    transverse_geometry, write_score, xenon_change_errors,
)
from forecast147 import LoadPlan
from long_peaks154 import alignment
from recovery_score158 import MIN_LEG_H, SWING_PP, event_stats, match_cycles

HORIZON_H = 72.
RATED_POWER_MW = 2750.
FIELD_NAMES = ("iodine", "xenon", "relative_power")


@torch.inference_mode()
def replay(clock, initial, layout, plan, head, max_step_h=None):
    """Share the midpoint nuclide solver and the native/plan clock across heads."""
    physics = physical_model(layout)
    inventory = torch.as_tensor(initial, dtype=torch.float64).clone()
    if inventory.shape != (2, GRID_SIZE):
        raise ValueError("Expected native iodine and xenon fields at issue")
    decay = physics.lam[layout]
    anchors = np.union1d(clock, plan.starts)
    if max_step_h is not None:
        pieces = [np.linspace(left, right, int(np.ceil((right - left) / max_step_h)) + 1)[:-1]
                  for left, right in zip(anchors[:-1], anchors[1:], strict=True)]
        anchors = np.concatenate((*pieces, anchors[-1:]))
    sampled_at = set(clock)
    if head is None:
        def evaluate(ix, load, elapsed_h):
            return physics.closure(ix, ix.new_tensor(load), layout)[:3]

        begin = preview = evaluate
    else:
        head.reset()
        begin, preview = head.begin, head.preview

    def snapshot(ix, load, elapsed_h):
        relative_q, _, _ = preview(ix, load, elapsed_h)
        return torch.cat((ix, relative_q.unsqueeze(0)))

    fields = [snapshot(inventory, plan.endpoint(clock[0]), 0.)]
    elapsed = 0.
    for left, right in zip(anchors[:-1], anchors[1:], strict=True):
        interval = float(right - left)
        load = float(plan.interval(left, right))
        _, source, capture = begin(inventory, load, elapsed)
        midpoint = step(inventory, source, capture, decay, 1800. * interval)
        _, source, capture = preview(midpoint, load, interval / 2.)
        inventory = step(inventory, source, capture, decay, 3600. * interval)
        if right in sampled_at:
            fields.append(snapshot(inventory, plan.endpoint(right), interval))
        elapsed = interval
    result = torch.stack(fields).numpy()
    if not np.isfinite(result).all() or np.any(result <= 0.):
        raise ArithmeticError("Rollout produced invalid concentration or power fields")
    np.testing.assert_allclose(result[:, 2].mean(axis=-1), 1., atol=1e-9, rtol=0.)
    return result


def field_errors(clock, estimate, truth, volumes):
    numerator = np.sum((estimate - truth) ** 2 * volumes, axis=-1)
    denominator = np.sum(truth ** 2 * volumes, axis=-1)
    error = 100. * np.sqrt(np.trapezoid(numerator, clock, axis=0) /
                           np.trapezoid(denominator, clock, axis=0))
    return dict(zip(FIELD_NAMES, error.tolist(), strict=True))


def rated_comparison(truth, forecast):
    turns = alignment(truth["events"], forecast["events"], PAIR_TOLERANCE_H)
    matches = match_cycles(truth["cycles"], forecast["cycles"], turns["matched"])
    return dict(
        events=forecast["events"], cycles=forecast["cycles"], matched_cycles=matches,
        missed_cycles=len(truth["cycles"]) - len(matches),
        unmatched_cycles=len(forecast["cycles"]) - len(matches),
        false_cycle_in_negative_case=not truth["cycles"] and bool(forecast["cycles"]),
    )


def rated_tail_stats(clock, curve, rated):
    return event_stats(clock[rated], np.asarray(curve["departure_pp"])[rated])


def score_starts(clock, truth, layout, plan, rated, inputs, heads, max_step_h=None):
    edges = geometry()[2]
    volumes = np.repeat(np.diff(edges), 157)
    transverse, _ = transverse_geometry()
    equilibrium = signals(physical_model(layout).eq_ix[layout, 1:].numpy(), edges, transverse)
    reference = predictions(clock, truth[:, 1], equilibrium, edges, transverse)
    rated_reference = {key: rated_tail_stats(clock, trace, rated)
                       for key, trace in reference.items()}
    late = clock >= LATE_CURVE_H
    starts = {}
    for start, initial in inputs.items():
        initial_rms = 100. * np.sqrt(
            np.sum((truth[0, :2] - initial) ** 2 * volumes, axis=-1) /
            np.sum(truth[0, :2] ** 2 * volumes, axis=-1)
        )
        methods = {}
        for name, head in {"physics": None, **heads}.items():
            estimate = replay(clock, initial, layout, plan, head, max_step_h)
            np.testing.assert_array_equal(estimate[0, :2], initial)
            traces = predictions(clock, estimate[:, 1], equilibrium, edges, transverse)
            methods[name] = dict(
                xenon_change_errors(clock, estimate[:, 1], truth[:, 1], edges),
                late_xenon_change=xenon_change_errors(
                    clock[late], estimate[late, 1], truth[late, 1], edges),
                full_field_relative_rms_pct=field_errors(clock, estimate, truth, volumes),
                late_field_relative_rms_pct=field_errors(
                    clock[late], estimate[late], truth[late], volumes),
                signals={key: compare_signal(clock, reference[key], traces[key]) for key in SIGNALS},
                rated_cycles={key: rated_comparison(
                    rated_reference[key], rated_tail_stats(clock, traces[key], rated))
                    for key in SIGNALS},
            )
        starts[start] = dict(
            initial_relative_rms_pct=dict(zip(FIELD_NAMES[:2], initial_rms.tolist(), strict=True)),
            methods=methods,
        )
    for trace in rated_reference.values():
        del trace["departure_pp"]
    return reference, rated_reference, starts


def score_case(case, record, heads, received, max_step_h=None):
    if (record.source.get("role"), record.row.get("role")) != ("validation", "validation"):
        raise ValueError(f"{case}: score167 uses only the exposed frozen validation split")
    request = observation_request(record.row, received / case, [0.])
    if request["case_id"] != case or request["layout"] != record.layout:
        raise ValueError(f"{case}: observation and reference case differ")
    use = record.time_h >= 0.
    clock = np.asarray(record.time_h[use], dtype=np.float64)
    if clock[0] != 0. or clock[-1] != HORIZON_H or not np.all(np.diff(clock) > 0.):
        raise ValueError(f"{case}: expected increasing native lead times covering +0 to +72 h")
    plan = LoadPlan(request["plan"], request["history"]["load_fraction"][-1])
    rated_h = float(record.row["last_load_change_h_after_issue"])
    rated = clock >= rated_h
    if plan.horizon != HORIZON_H or plan.starts[-1] != rated_h or clock[rated][0] != rated_h:
        raise ValueError(f"{case}: known plan and native rated-power handover disagree")
    loads = np.array([plan.endpoint(t) for t in clock])
    np.testing.assert_allclose(loads, np.asarray(record.fields["power_mw"])[use] / RATED_POWER_MW,
                               rtol=0., atol=1e-7)
    np.testing.assert_allclose(loads[rated], 1., rtol=0., atol=1e-7)
    truth = np.concatenate((np.asarray(record.fields["ix"])[use],
                            np.asarray(record.fields["q"])[use, None]), axis=1)
    if not np.isfinite(truth).all() or np.any(truth <= 0.):
        raise ValueError(f"{case}: invalid DONJON reference fields")
    observed, receipt = from_public(request, "ridge")
    inputs = {"true_issue": truth[0, :2], "ridge_issue": observed[0, :2]}
    reference, rated_reference, starts = score_starts(
        clock, truth, record.layout, plan, rated, inputs, heads, max_step_h)
    starts["ridge_issue"]["observation"] = receipt
    return dict(
        layout=record.layout, group=record.group, source=record.source,
        native_time_h=clock.tolist(), known_load_fraction=loads.tolist(),
        last_load_change_h=rated_h, plan=request["plan"],
        reference=reference, rated_reference=rated_reference, starts=starts,
    )


def summarize_rated(windows, name, signal):
    truth = [r["rated_reference"][signal] for r in windows]
    outputs = [r["methods"][name]["rated_cycles"][signal] for r in windows]
    matches = [pair for row in outputs for pair in row["matched_cycles"]]
    return dict(
        native_cycles=sum(len(row["cycles"]) for row in truth),
        native_cycle_cases=sum(bool(row["cycles"]) for row in truth),
        forecast_cycles=sum(len(row["cycles"]) for row in outputs),
        matched_cycles=len(matches),
        missed_cycles=sum(row["missed_cycles"] for row in outputs),
        unmatched_cycles=sum(row["unmatched_cycles"] for row in outputs),
        false_cycle_cases=sum(row["false_cycle_in_negative_case"] for row in outputs),
        median_abs_period_error_h=median([abs(pair["period_error_h"]) for pair in matches]),
        median_abs_cycle_swing_error_pp=median(
            [abs(error) for pair in matches for error in pair["swing_error_pp"]]),
    )


def summarize_method(windows, name):
    outputs = [row["methods"][name] for row in windows]
    change_keys = ("layer_mean_change_nrmse_pct", "within_layer_change_nrmse_pct")
    rms_keys = ("full_field_relative_rms_pct", "late_field_relative_rms_pct")
    return dict(
        ((key, median([row[key] for row in outputs])) for key in change_keys),
        late_xenon_change={key: median([row["late_xenon_change"][key] for row in outputs])
                           for key in change_keys},
        **{key: {field: median([row[key][field] for row in outputs]) for field in FIELD_NAMES}
           for key in rms_keys},
        signals={signal: summary_signal(windows, name, signal) for signal in SIGNALS},
        rated_cycles={signal: summarize_rated(windows, name, signal) for signal in SIGNALS},
    )


def aggregate(cases):
    result = {}
    for start in ("true_issue", "ridge_issue"):
        windows = [dict(row["starts"][start], reference=row["reference"],
                        rated_reference=row["rated_reference"]) for row in cases.values()]
        names = windows[0]["methods"].keys()
        pairs = [("physics", name) for name in names if name != "physics"]
        if {"fixed_gate", "cfc"} <= names:
            pairs.append(("fixed_gate", "cfc"))
        result[start] = dict(
            n=len(windows), methods={name: summarize_method(windows, name) for name in names},
            median_initial_relative_rms_pct={
                field: median([w["initial_relative_rms_pct"][field] for w in windows])
                for field in FIELD_NAMES[:2]
            },
            paired={f"{base}_vs_{candidate}": paired_result(windows, base, candidate, "axial")
                    for base, candidate in pairs},
        )
    return result


def score_cases(validation, heads_by_layout, received=MODULAR / "received", max_step_h=None):
    if not validation:
        raise ValueError("No validation cases to score")
    cases = {}
    for case, record in validation.items():
        row = score_case(case, record, heads_by_layout[record.layout], received, max_step_h)
        cases[case] = row
        print(case, {name: round(scores["signals"]["axial"]["late_rmse_pp"], 5)
                     for name, scores in row["starts"]["true_issue"]["methods"].items()}, flush=True)
    return dict(cases=cases, aggregate=aggregate(cases))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, help="Direct heads fit on the frozen training split")
    parser.add_argument("--max-step-h", type=float, help="Stress test finer internal steps at the same output times")
    parser.add_argument("--lag", type=Path, help="Optional one-lag linear closure")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--case", action="append", help="Restrict a smoke run to exposed cases")
    parser.add_argument("--received", type=Path, default=MODULAR / "received")
    args = parser.parse_args()
    if args.max_step_h is not None and not 0.125 <= args.max_step_h <= 1.:
        parser.error("Choose a finite max internal step from 0.125 to 1 h")
    if args.out.exists():
        parser.error("Score receipt already exists")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    cases = load_cases("validation", received=args.received, include=args.case, full=True)
    layouts = {record.layout for record in cases.values()}
    heads = {layout: {} for layout in layouts}
    provenance = {Path(__file__).name: digest(Path(__file__))}
    if args.weights:
        from heads167 import load_heads

        heads = {layout: load_heads(args.weights, layout) for layout in layouts}
        provenance[args.weights.name] = digest(args.weights)
    if args.lag:
        from lag167 import load_lag

        for layout in layouts:
            heads[layout]["linear_lag"] = load_lag(args.lag, layout)
        provenance[args.lag.name] = digest(args.lag)
    result = score_cases(cases, heads, args.received, args.max_step_h)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_score(args.out, dict(
        validation_scope="visible_validation_12" if args.case is None else "visible_subset_smoke",
        scoring=dict(
            start_h=0., stop_h=HORIZON_H, late_curve_start_h=LATE_CURVE_H,
            late_turn_start_h=LATE_TURN_H, integration_clock="native_endpoints_plus_load_events",
            max_internal_step_h=args.max_step_h,
            load_for_rates="known plan on integration interval",
            load_for_power="known plan at native output endpoint",
            minimum_prominence_and_swing_pp=SWING_PP,
            minimum_turn_separation_h=MIN_LEG_H, event_pair_tolerance_h=PAIR_TOLERANCE_H,
            rated_cycle_window="last planned load change through +72 h",
        ),
        provenance=provenance, **result,
    ))


if __name__ == "__main__":
    main()
