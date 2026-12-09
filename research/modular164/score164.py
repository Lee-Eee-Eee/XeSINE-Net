"""Compare same-input rate heads on audited nominal tails of development cases."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parent
sys.path.insert(0, str(RESEARCH / "modular163"))
from rate163 import fit_rate_head, load_cases as load_pilot, xenon_change_errors
from closure_replay160 import digest, event_stats, geometry, physical_model, step, time_rmse, write_score
from long_peaks154 import alignment, summaries, transverse_geometry
from recovery_score158 import from_public, match_cycles


METHODS = ("physics", "ridge", "cfc", "fixed_gate")
SIGNALS = ("axial", "inner_outer", "NE_minus_SW", "NW_minus_SE")
LATE_TURN_H = 32.
LATE_CURVE_H = 28.
PAIR_TOLERANCE_H = 12.
HIT_TOLERANCE_H = 1.
GRID_SIZE = 29 * 157


def handover_h(case):
    return 28. if case == "S01_L0" else 12.


@torch.inference_mode()
def replay(clock, initial, layout, correction):
    """Integrate on native endpoint times; the midpoint call previews memory."""
    model = physical_model(layout)
    inventory = torch.as_tensor(initial, dtype=torch.float64).clone()
    if inventory.shape != (2, GRID_SIZE):
        raise ValueError("Expected local iodine and xenon fields in physical-model units")
    decay = model.lam[layout]
    rated = inventory.new_tensor(1.)
    elapsed = 0.
    if correction is not None:
        correction.reset()
    outputs = [inventory]
    for interval in np.diff(clock):
        _, source, capture, _ = model.closure(inventory, rated, layout)
        if correction is not None:
            source, capture = correction.begin(model, inventory, source, capture, layout, elapsed)
        mid = step(inventory, source, capture, decay, 1800. * interval)
        _, source, capture, _ = model.closure(mid, rated, layout)
        if correction is not None:
            source, capture = correction.midpoint(model, mid, source, capture, layout, interval / 2.)
        inventory = step(inventory, source, capture, decay, 3600. * interval)
        outputs.append(inventory)
        elapsed = interval
    result = torch.stack(outputs).numpy()
    if not np.isfinite(result).all() or np.any(result <= 0.):
        raise ArithmeticError("Rollout produced invalid concentrations")
    return result


def signals(values, edges, transverse):
    """The four xenon spatial contrasts used in the earlier 72 h work."""
    density = np.asarray(values).reshape(-1, len(edges) - 1, 157)
    result = summaries(density, edges, transverse)
    integrated = np.average(density, axis=1, weights=np.diff(edges))
    contrasts = 100. * (integrated @ transverse[:2].T) / integrated.sum(axis=1, keepdims=True)
    result["NE_minus_SW"], result["NW_minus_SE"] = contrasts.T
    return result


def predictions(clock, values, equilibrium, edges, transverse):
    field = signals(values, edges, transverse)
    return {name: event_stats(clock, field[name] - float(equilibrium[name].item()))
            for name in SIGNALS}


def compare_signal(clock, truth, forecast):
    labels = [event for event in truth["events"] if event["lead_h"] >= LATE_TURN_H]
    outputs = [event for event in forecast["events"] if event["lead_h"] >= LATE_TURN_H]
    late = alignment(labels, outputs, PAIR_TOLERANCE_H)
    complete = alignment(truth["events"], forecast["events"], PAIR_TOLERANCE_H)
    cycles = match_cycles(truth["cycles"], forecast["cycles"], complete["matched"])
    error = np.subtract(forecast["departure_pp"], truth["departure_pp"])
    tail = clock >= LATE_CURVE_H
    return dict(
        rmse_pp=time_rmse(error, clock),
        late_rmse_pp=time_rmse(error[tail], clock[tail]),
        late_turns=late,
        matched_cycles=cycles,
        missed_cycles=len(truth["cycles"]) - len(cycles),
        unmatched_cycles=len(forecast["cycles"]) - len(cycles),
        false_cycle_in_negative_case=not truth["cycles"] and bool(forecast["cycles"]),
        curve=forecast,
    )


def score_tail(clock, truth, initial, layout, heads):
    edges = geometry()[2]
    transverse, _ = transverse_geometry()
    equilibrium = signals(physical_model(layout).eq_ix[layout, 1:].numpy(), edges, transverse)
    reference = predictions(clock, truth[:, 1], equilibrium, edges, transverse)
    initial = np.asarray(initial, dtype=np.float64)
    volumes = np.repeat(np.diff(edges), 157)
    initial_relative_rms = 100. * np.sqrt(
        np.sum((truth[0] - initial)**2 * volumes, axis=-1) /
        np.sum(truth[0]**2 * volumes, axis=-1)
    )
    result = dict(reference=reference, initial_relative_rms_pct={
        "iodine": initial_relative_rms[0], "xenon": initial_relative_rms[1]
    }, methods={})
    for name, head in {"physics": None, **heads}.items():
        fields = replay(clock, initial, layout, head)
        np.testing.assert_array_equal(fields[0], initial)
        forecast = predictions(clock, fields[:, 1], equilibrium, edges, transverse)
        result["methods"][name] = dict(
            xenon_change_errors(clock, fields[:, 1], truth[:, 1], edges),
            signals={key: compare_signal(clock, reference[key], forecast[key]) for key in SIGNALS},
        )
    return result


def score_case(case, record, heads, request=None, observers=()):
    clock = np.asarray(record.time_h, dtype=np.float64)
    handover = handover_h(case)
    keep = clock >= handover
    tail = clock[keep]
    if len(tail) < 2 or tail[0] != handover or tail[-1] != 72. or np.any(np.diff(tail) <= 0.):
        raise ValueError(f"{case}: expected a unique rated-power clock starting at +{handover:g} h")
    if "power_mw" in record.fields:
        np.testing.assert_allclose(np.asarray(record.fields["power_mw"])[keep], 2750.,
                                   rtol=5e-6, atol=0.)
    truth = np.asarray(record.fields["ix"])[keep]
    if not np.isfinite(truth).all() or np.any(truth <= 0.):
        raise ValueError(f"{case}: invalid reference fields")
    result = dict(layout=record.layout, handover_h=handover, native_time_h=tail.tolist(),
                  source=record.source, starts={})
    if hasattr(record, "row"):
        result.update(group=record.group, conditions={key: record.row[key] for key in (
            "future_min_fraction", "added_rest_h", "last_load_change_h_after_issue"
        )})
    result["starts"]["true_tail"] = score_tail(tail, truth, truth[0], record.layout, heads)
    if request is not None:
        if request["layout"] != record.layout or request["case_id"] != case:
            raise ValueError("Observer request and reference belong to different histories")
        # Only pre-issue measurements and the known plan are passed to the frozen observer.
        inputs = dict(request, query_h=[0., handover])
        for observer in observers:
            baseline, receipt = from_public(inputs, observer)
            branch = score_tail(tail, truth, baseline[-1, :2], record.layout, heads)
            branch["observation"] = receipt
            result["starts"][f"{observer}_issue"] = branch
    return result


def median(values):
    return float(np.median(values)) if len(values) else None


def summary_signal(windows, name, signal):
    metrics = [row["methods"][name]["signals"][signal] for row in windows]
    truth = [row["reference"][signal] for row in windows]
    comparisons = [row["late_turns"]["matched"] for row in metrics]
    cycles = [cycle for row in metrics for cycle in row["matched_cycles"]]
    result = dict(
        median_rmse_pp=median([row["rmse_pp"] for row in metrics]),
        median_late_rmse_pp=median([row["late_rmse_pp"] for row in metrics]),
        native_cycles=sum(len(row["cycles"]) for row in truth),
        native_cycle_cases=sum(bool(row["cycles"]) for row in truth),
        missed_cycles=sum(row["missed_cycles"] for row in metrics),
        unmatched_cycles=sum(row["unmatched_cycles"] for row in metrics),
        false_cycle_cases=sum(row["false_cycle_in_negative_case"] for row in metrics),
        median_abs_period_error_h=median([abs(row["period_error_h"]) for row in cycles]),
        median_abs_cycle_swing_error_pp=median([
            abs(error) for row in cycles for error in row["swing_error_pp"]
        ]),
    )
    for kind in ("peak", "trough"):
        events = [row for group in comparisons for row in group if row["reference"]["kind"] == kind]
        result[f"late_{kind}s"] = dict(
            reference=sum(e["kind"] == kind and e["lead_h"] >= LATE_TURN_H
                          for row in truth for e in row["events"]),
            matched=len(events),
            within_1h=sum(abs(row["time_error_h"]) <= HIT_TOLERANCE_H for row in events),
            median_abs_timing_error_h=median([abs(row["time_error_h"]) for row in events]),
            median_signed_timing_error_h=median([row["time_error_h"] for row in events]),
            median_abs_amplitude_error_pp=median([abs(row["amplitude_error_pp"]) for row in events]),
            misses=sum(e["kind"] == kind for row in metrics for e in row["late_turns"]["misses"]),
            false_alarms=sum(e["kind"] == kind for row in metrics for e in row["late_turns"]["false_alarms"]),
        )
    return result


def paired_result(windows, baseline, candidate, key):
    # Restrict timings to the same reference peaks for both models.
    before, after = [], []
    for row in windows:
        branch_before = row["methods"][baseline]["signals"][key]
        branch_after = row["methods"][candidate]["signals"][key]
        matched = [{item["reference"]["index"]: abs(item["time_error_h"])
                    for item in branch["late_turns"]["matched"] if item["reference"]["kind"] == "peak"}
                   for branch in (branch_before, branch_after)]
        for event in sorted(matched[0].keys() & matched[1].keys()):
            before.append(matched[0][event])
            after.append(matched[1][event])
    return dict(
        common_matched_peaks=len(before),
        baseline_median_abs_timing_h=median(before),
        candidate_median_abs_timing_h=median(after),
        peak_timing_improved=sum(b < a for a, b in zip(before, after, strict=True)),
        rmse_improved_cases=sum(
            case["methods"][candidate]["signals"][key]["rmse_pp"] <
            case["methods"][baseline]["signals"][key]["rmse_pp"] for case in windows
        ),
        late_rmse_improved_cases=sum(
            case["methods"][candidate]["signals"][key]["late_rmse_pp"] <
            case["methods"][baseline]["signals"][key]["late_rmse_pp"] for case in windows
        ),
    )


def aggregate(cases):
    starts = sorted({start for row in cases.values() for start in row["starts"]})
    out = {}
    for start in starts:
        windows = [row["starts"][start] for row in cases.values() if start in row["starts"]]
        methods = windows[0]["methods"]
        scores = {
            name: dict(
                signals={signal: summary_signal(windows, name, signal) for signal in SIGNALS},
                layer_mean_change_nrmse_pct=median([
                    row["methods"][name]["layer_mean_change_nrmse_pct"] for row in windows
                ]),
                within_layer_change_nrmse_pct=median([
                    row["methods"][name]["within_layer_change_nrmse_pct"] for row in windows
                ]),
            ) for name in methods
        }
        pairs = {(base, candidate) for base, candidate in (
            ("physics", "ridge"), ("physics", "cfc"), ("ridge", "cfc"), ("fixed_gate", "cfc")
        ) if base in methods and candidate in methods}
        out[start] = dict(
            n=len(windows), methods=scores,
            median_initial_relative_rms_pct={
                item: median([row["initial_relative_rms_pct"][item] for row in windows])
                for item in ("iodine", "xenon")
            },
            paired={f"{base}_vs_{candidate}": paired_result(windows, base, candidate, "axial")
                    for base, candidate in sorted(pairs)},
        )
    return out


def score_cases(validation, heads_by_layout, requests=None, observers=("ridge",)):
    if not validation:
        raise ValueError("No cases to score")
    cases = {}
    for case, record in validation.items():
        if record.source.get("role") == "test":
            raise ValueError(f"{case}: sealed test sets cannot enter development")
        request = requests[case] if requests is not None else None
        cases[case] = score_case(case, record, heads_by_layout[record.layout], request, observers)
        screened = cases[case]["starts"]["true_tail"]["methods"]
        print(case, {key: round(row["signals"]["axial"]["rmse_pp"], 5)
                     for key, row in screened.items()}, flush=True)
    return dict(cases=cases, aggregate=aggregate(cases))


def verify_fit(weights_path):
    from cases164 import frozen_rows

    reference = frozen_rows("train_development")
    bundle = torch.load(weights_path, map_location="cpu", weights_only=True)
    if bundle["fit_scope"] != "frozen_train_44" or set(bundle["cases"]) != reference.keys():
        raise ValueError("Validation requires the complete frozen 44-history training bundle")
    for case, proof in bundle["cases"].items():
        row = reference[case]
        if not row.get("already_examined_at_72h", False) and (
            proof["status"], proof["role"], proof["group"], proof["locked_split_sha256"]
        ) != ("passed", row["role"], row["group"], row["lock_sha256"]):
            raise ValueError(f"Training audit scope differs from the frozen split: {case}")


class PilotAdapter:
    """Use the frozen old development fit for a scorer smoke test."""

    def __init__(self, head):
        self.head = head

    def reset(self):
        pass

    def begin(self, model, inventory, source, capture, layout, elapsed_h):
        return self.head.correct(model, inventory, source, capture, layout)

    midpoint = begin


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pilot-case", help="Test the scorer on one of the 12 explored stage-163 histories")
    parser.add_argument("--observers", nargs="*", choices=("ridge", "gru"), default=("ridge",))
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)

    provenance = {Path(__file__).name: digest(Path(__file__))}
    if args.pilot_case:
        pilot = load_pilot()
        record = pilot[args.pilot_case]
        if args.weights is None:
            heads = {"ridge": PilotAdapter(fit_rate_head(pilot, args.pilot_case))}
        else:
            from heads164 import load_heads

            heads = load_heads(args.weights, record.layout)
            provenance[args.weights.name] = digest(args.weights)
        result = score_cases({args.pilot_case: record}, {record.layout: heads})
        protocol = "single_exposed_history_scorer_smoke"
    else:
        if args.weights is None:
            parser.error("--weights is required to score the registered validation split")
        from cases164 import load_cases
        from heads164 import load_heads
        from observer164 import observation_request

        verify_fit(args.weights)
        cases = load_cases("validation")
        if len(cases) != 12:
            raise ValueError(f"Expected 12 qualified validation cases, found {len(cases)}")
        splits = [RESEARCH / f"xenon_split{stage}/xenon_split{stage}.json" for stage in (161, 162)]
        rows = {row["case"]: row for path in splits for row in json.loads(path.read_bytes())["cases"]
                if row["role"] == "validation"}
        if set(rows) != set(cases):
            raise ValueError("Collected validation IDs differ from the frozen split")
        layouts = sorted({record.layout for record in cases.values()})
        heads = {layout: load_heads(args.weights, layout) for layout in layouts}
        requests = {case: observation_request(rows[case], HERE / "received" / case, [0., handover_h(case)])
                    for case in cases} if args.observers else None
        result = score_cases(cases, heads, requests, args.observers)
        provenance.update({path.name: digest(path) for path in (
            *splits, args.weights, HERE / "cases164.py", HERE / "heads164.py", HERE / "observer164.py"
        )})
        protocol = "registered_validation_native_intervals"
    write_score(args.out, dict(
        protocol=protocol, source_sha256=provenance, native_tail_only=True,
        late_turn_start_h=LATE_TURN_H, late_curve_start_h=LATE_CURVE_H,
        turn_pair_tolerance_h=PAIR_TOLERANCE_H,
        timing_hit_tolerance_h=HIT_TOLERANCE_H,
        **result,
    ))


if __name__ == "__main__":
    main()
