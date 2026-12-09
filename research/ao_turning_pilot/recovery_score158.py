"""Score a frozen constant-load recovery on DONJON's own clock. No fitting."""
import argparse
from functools import lru_cache
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile, gettempdir
import time

import numpy as np
from scipy.signal import find_peaks
import torch

from acceptance147 import checked_path, digest, read, request_for
from flux_scores150 import DATA, HERE, flux_request, matched_noise
from forecast155 import DEFAULT_SEED, forecast
from long147 import exact_rows, prepare, reference
from long_peaks154 import TOLERANCE, alignment, summaries, transverse_geometry
from persistence148 import physical_from_start
from runtime147 import geometry, physical_model
from subhour_reference146 import NATIVE


CASE_S01 = "S01_L0"
NATIVE_CASES = (CASE_S01, "F042_L0", "F055_L1")
SOURCE_S01 = Path(gettempdir()) / "rep900-S01-L0-audit-recovery-20261119"
HORIZON_H = 72.
SWING_PP = .02
SENSITIVITY_PP = (.01, .05)
MIN_LEG_H = 1.
LOAD_LIMIT = 5e-6  # Stage 82's whole-core heat / scheduled-power relative tolerance.
FIELDS = ("I", "Xe", "q")
GRID = 29 * 157


@lru_cache(maxsize=None)
def archived_case(case):
    return next(row for row in read("archive_window141.json")["cases"] if row["case"] == case)


def saved_history(case, leads, s01_root):
    row = archived_case(case)
    if case == CASE_S01:
        old, _, _, _, _ = prepare(s01_root)
    else:
        with np.load(checked_path(case), allow_pickle=False) as pack:
            old = request_for(row, pack, np.asarray(leads))
    with np.load(DATA, allow_pickle=False) as obs, np.load(HERE / "flux_ridge150.npz", allow_pickle=False) as cal:
        position = obs["ids"].tolist().index(case)
        assert obs["raw_sha256"][position] == row["provenance"]["trajectory_sha256"]
        np.testing.assert_array_equal(cal["coordinates"], old["history"]["assemblies"])
        np.testing.assert_allclose(obs["time_h"][position], old["history"]["time_h"], rtol=0, atol=1e-7)
        np.testing.assert_allclose(obs["load_fraction"][position], old["history"]["load_fraction"], rtol=0, atol=2e-6)
        sites = cal["native_indices"]
        observed = matched_noise(case, obs["region_flux"][position], sites, sites)
    assert np.isfinite(observed).sum() == 276
    request = flux_request(old, observed)
    hold = float(row["history_load"][-1])
    np.testing.assert_allclose(request["history"]["load_fraction"][-1], hold, rtol=0, atol=2e-6)
    np.testing.assert_allclose(row["future_hourly_end_load"], hold, rtol=0, atol=2e-6)
    np.testing.assert_allclose(row["future_hourly_interval_mean_load"], hold, rtol=0, atol=2e-6)
    end = max(float(max(leads)), HORIZON_H)
    request.update(query_h=np.asarray(leads).tolist(),
                   plan=dict(segments=[[0., end, hold]], terminal_load_fraction=hold))
    return request


def from_public(request, method):
    product = forecast(request, method, seed=DEFAULT_SEED)
    np.testing.assert_array_equal(product["lead_h"], request["query_h"])
    assert np.sum(product["local_readings_per_frame"]) == 276 and product["propagation"] == "physical"
    keys = ("iodine135_atoms_cm3", "xenon135_atoms_cm3", "power_relative_to_core_mean")
    values = np.stack([product[key].reshape(len(product["lead_h"]), GRID) for key in keys], axis=1)
    values[:, :2] /= 1e24
    return values, dict(observer_sha256=product["observer_sha256"],
                        observer_seed=product["observer_seed"], paired_loss_fraction=product["paired_loss_fraction"])


def qualification_reference(case, s01_root):
    """Re-open only source-hashed archive snapshots to verify the issue state."""
    row = archived_case(case)
    issue = float(row["issue_native_clock_h"])
    if case == CASE_S01:
        request, paths, _, _, _ = prepare(s01_root)
        with np.load(paths["trajectory"], allow_pickle=False) as src:
            clock_h = src["time_h"]
            requested = np.unique(clock_h[clock_h >= issue])
        request["query_h"] = requested - issue
        fields, _ = reference(request, paths)
        return requested - issue, fields
    with np.load(NATIVE / f"{case}.npz", allow_pickle=False) as src, np.load(checked_path(case), allow_pickle=False) as saved:
        assert str(src["source_sha256"]) == row["provenance"]["trajectory_sha256"]
        leads = src["time_h"].astype(float)
        within = np.isclose(leads, np.round(leads), rtol=0, atol=1e-8)
        leads = leads[within]
        np.testing.assert_array_equal(leads, np.arange(13.))
        output = saved["reference"].astype(float)
        np.testing.assert_allclose(output[:, :2], src["ix"][within], rtol=1e-7, atol=0)
    return leads, output


def load_trace(path, issue_h, hold_fraction):
    with np.load(path, allow_pickle=False) as archive:
        absolute = np.asarray(archive["time_h"], dtype=float)
        assert absolute.ndim == 1 and np.isfinite(absolute).all() and (np.diff(absolute) >= 0).all()
        clock = np.unique(absolute[absolute >= issue_h - 1e-8])
        indices = exact_rows(absolute, clock)
        power_mw = np.asarray(archive["power_mw"][indices], dtype=float)
        power_kw = np.asarray(archive["power"][indices], dtype=float)
        ix = np.asarray(archive["ix"][indices], dtype=float)
    np.testing.assert_allclose(power_mw, 2750. * hold_fraction, rtol=LOAD_LIMIT, atol=0)
    heat_balance = np.abs(power_kw.sum(axis=1) / (2750e3 * hold_fraction) - 1)
    assert ix.shape == (len(clock), 2, GRID) and power_kw.shape == (len(clock), GRID)
    assert np.isfinite(ix).all() and (ix > 0).all() and np.isfinite(power_kw).all() and (power_kw > 0).all()
    fields = np.concatenate((ix, (power_kw / power_kw.mean(axis=1, keepdims=True))[:, None]), axis=1)
    return clock - issue_h, fields, float(heat_balance.max())


def stitch_and_check(leads, truth, archive_leads, archive_truth, *, start="issue", dt=.5, tol=1e-6):
    """Both direct issue replays and certified exact terminal continuations use this check."""
    expected = 0. if start == "issue" else float(archive_leads[-1])
    np.testing.assert_allclose(leads[0], expected, atol=1e-8, rtol=0)
    pos = exact_rows(archive_leads, [expected])[0]
    start_error = 100*np.linalg.norm(truth[0] - archive_truth[pos], axis=-1)/np.linalg.norm(archive_truth[pos], axis=-1)
    np.testing.assert_allclose(truth[0], archive_truth[pos], rtol=tol, atol=0)
    if start != "issue":
        # S01 has a half-hour archive; the F cases have hourly native post-issue snapshots.
        np.testing.assert_array_equal(archive_leads, np.arange(round(expected / dt) + 1) * dt)
        leads, truth = np.r_[archive_leads[:pos], leads], np.concatenate((archive_truth[:pos], truth))
    assert leads[-1] == HORIZON_H and np.max(np.diff(leads)) <= dt + 1e-8
    return leads, truth, start_error.tolist()


def raw_signals(values, edges, transverse):
    result = {}
    widths = np.diff(edges)
    for field, index in [("Xe", 1), ("q", 2)]:
        density = values[:, index].reshape(-1, 29, 157)
        if field == "q":
            # DONJON records cell-integrated power. Undo layer thickness before using the Xe weights.
            density = density / widths[None, :, None]
        views = summaries(density, edges, transverse)
        integrated = np.average(density, axis=1, weights=widths)
        contrasts = 100 * (integrated @ transverse[:2].T) / integrated.sum(axis=1, keepdims=True)
        views["NE_minus_SW"], views["NW_minus_SE"] = contrasts.T
        for key, signal in views.items():
            result[f"{field}_{key}"] = signal
    return result


def extrema(leads, values, threshold):
    result = []
    for kind, sign in (("peak", 1), ("trough", -1)):
        locations, props = find_peaks(sign * values, prominence=threshold)
        result.extend(dict(index=int(i), kind=kind, lead_h=float(leads[i]),
                           departure_pp=float(values[i]), prominence_pp=float(p))
                      for i, p in zip(locations, props["prominences"], strict=True))
    return sorted(result, key=lambda event: event["index"])


def cycles(events, threshold):
    """Two same-kind sampled extrema with an intervening opposite turn and two resolved legs."""
    complete = []
    for a, b, c in zip(events[:-2], events[1:-1], events[2:]):
        if a["kind"] != c["kind"] or a["kind"] == b["kind"]:
            continue
        dt = [b["lead_h"] - a["lead_h"], c["lead_h"] - b["lead_h"]]
        swings = [abs(q["departure_pp"] - p["departure_pp"]) for p, q in ((a, b), (b, c))]
        if min(dt) < MIN_LEG_H or min(swings) < threshold:
            continue
        low, high = min(x["departure_pp"] for x in (a, b, c)), max(x["departure_pp"] for x in (a, b, c))
        complete.append(dict(events=[a, b, c], period_h=float(sum(dt)),
                             peak_to_trough_pp=swings, spans_loading_equilibrium=low <= -threshold/2 <= threshold/2 <= high))
    return complete


def event_stats(leads, trace):
    events = extrema(leads, trace, SWING_PP)
    repeats = cycles(events, SWING_PP)
    valid = np.flatnonzero(np.abs(trace) >= SWING_PP / 2)
    changes = [dict(bracket_h=leads[[a, b]].tolist(), direction="up" if trace[b] > 0 else "down")
               for a, b in zip(valid[:-1], valid[1:]) if np.signbit(trace[a]) != np.signbit(trace[b])]
    largest = np.argmax(np.abs(trace))
    return dict(departure_minmax_pp=[float(trace.min()), float(trace.max())],
                largest_departure=dict(lead_h=float(leads[largest]), pp=float(trace[largest])),
                range_pp=float(np.ptp(trace)), departure_pp=trace.tolist(), events=events, cycles=repeats,
                equilibrium_crossings=changes,
                cycle_count_sensitivity={str(t): len(cycles(extrema(leads, trace, t), t)) for t in SENSITIVITY_PP})


def match_cycles(actual, predicted, matched):
    mapped = {row["reference"]["index"]: row["predicted"]["index"] for row in matched}
    candidates = {tuple(e["index"] for e in cycle["events"]): cycle for cycle in predicted}
    result = []
    for cycle in actual:
        key = tuple(mapped.get(e["index"]) for e in cycle["events"])
        if key in candidates:
            comparison = candidates[key]
            result.append(dict(reference=cycle, predicted=comparison,
                               period_error_h=comparison["period_h"] - cycle["period_h"],
                               swing_error_pp=[b-a for a, b in zip(cycle["peak_to_trough_pp"], comparison["peak_to_trough_pp"], strict=True)]))
    return result


def scores(leads, fields, layout):
    edges = geometry()[2]
    transverse, shape = transverse_geometry()
    model = physical_model(layout)
    eq = np.concatenate([model.eq_ix[layout].numpy(), model.native_base_q[layout].numpy()[None]], axis=0)[None]
    equilibrium = {k: float(v.item()) for k, v in raw_signals(eq, edges, transverse).items()}
    result = {}
    for method, values in fields.items():
        entries = {}
        for key, signal in raw_signals(values, edges, transverse).items():
            departure = signal - equilibrium[key]
            item = event_stats(leads, departure)
            item["absolute_minmax_pct"] = [float(signal.min()), float(signal.max())]
            item["absolute_changes_sign"] = bool(signal.min() <= -SWING_PP/2 and signal.max() >= SWING_PP/2)
            if method != "native":
                native = result["native"][key]
                item["at_one_hour"] = alignment(native["events"], item["events"], TOLERANCE)
                item["matched_cycles"] = match_cycles(native["cycles"], item["cycles"], item["at_one_hour"]["matched"])
                item["trace_rmse_pp"] = float(np.mean((departure - native["departure_pp"])**2)**.5)
            entries[key] = item
        result[method] = entries
    return result, equilibrium, shape


def decompose(time, field, true_start, estimated, spatial_weights):
    """Write X_est-X_DONJON = (X_true-start-X_DONJON) + (X_est-X_true-start)."""
    norm = lambda val: np.einsum("n,tfn,tfn->tf", spatial_weights, val, val)
    solver_error = true_start - field
    issue_effect = estimated - true_start
    normalizer = norm(field) / 100**2
    parts = dict(total=norm(estimated - field)/normalizer, propagation_at_true_start=norm(solver_error)/normalizer,
                 issue_effect=norm(issue_effect)/normalizer,
                 cross=2*np.einsum("n,tfn,tfn->tf", spatial_weights, solver_error, issue_effect)/normalizer)
    np.testing.assert_allclose(parts["total"], parts["propagation_at_true_start"] + parts["issue_effect"] + parts["cross"],
                               rtol=1e-11, atol=1e-13)
    outputs = {str(int(lead)): {k: v[index].tolist() for k, v in parts.items()}
               for lead in (0., 1., 6., 12., 24., 28., 48., 72.)
               for index in np.flatnonzero(np.isclose(time, lead, atol=1e-8, rtol=0))}
    outputs["time_mean"] = {k: (np.trapezoid(v, time, axis=0) / time[-1]).tolist() for k, v in parts.items()}
    return outputs


def evaluate(case, leads, truth, s01_root):
    request = saved_history(case, leads, s01_root)
    layout = request["layout"]
    predicted = dict(native=truth, true_initial_physics=physical_from_start(request, truth[0, :2]))
    products = {}
    for method in ("gru", "ridge"):
        field, metadata = from_public(request, method)
        rebuilt = physical_from_start(request, field[0, :2])
        np.testing.assert_allclose(rebuilt, field, rtol=1e-12, atol=1e-13)
        predicted[method] = field
        products[method] = metadata
    statistics, eq, radial = scores(leads, predicted, layout)
    spatial = np.repeat(np.diff(geometry()[2]), 157)
    attribution = {method: decompose(leads, truth, predicted["true_initial_physics"], predicted[method], spatial)
                   for method in products}
    return dict(case=case, layout=layout, lead_h=leads.tolist(),
                issue_native_clock_h=float(archived_case(case)["issue_native_clock_h"]),
                hold_load_fraction=request["plan"]["terminal_load_fraction"], observation_count=276,
                observer=products, fields=FIELDS, equilibrium_pct=eq, radial_geometry=radial,
                event_rule=dict(minimum_prominence_and_swing_pp=SWING_PP, minimum_turn_separation_h=MIN_LEG_H,
                                same_kind_match_tolerance_h=TOLERANCE, sensitivity_pp=SENSITIVITY_PP,
                                cycle="Two same-kind internal extrema with one opposite turn between them. "
                                      "Overlapping triplets are separate period estimates of the same motion.",
                                equilibrium_crossing="Bracket with native points on opposite sides of the calibrated "
                                                     "equilibrium and both at least 0.01 pp from it.",
                                method="Discrete native samples, only the final row at repeated times. No interpolation or smoothing."),
                signals=statistics, error_attribution_pct_of_native_norm_squared=attribution)


def smoke(s01_root):
    leads, truth = qualification_reference(CASE_S01, s01_root)
    output = evaluate(CASE_S01, leads, truth, s01_root)
    old = read("long_peaks155.json")
    for ours, theirs in (("native", "reference"), ("gru", "gru_14207"), ("ridge", "ridge")):
        base = old[theirs] if ours == "native" else old["methods"][theirs]["signals"]
        for name in ("axial", "inner_outer"):
            actual = output["signals"][ours][f"Xe_{name}"]["departure_pp"]
            np.testing.assert_allclose(actual, base[name]["departure_pp"], rtol=1e-8, atol=1e-9)
    output["status"] = "archived_development_28h_smoke_passed"
    return output


def archived_forecast(case, s01_root):
    leads, truth = qualification_reference(case, s01_root)
    output = evaluate(case, leads, truth, s01_root)
    output.update(status="archived_constant_load_reference_scored",
                  native_archive_sha256=archived_case(case)["provenance"]["trajectory_sha256"])
    return output


def native_score(case, path, tail_status, replay_status, audit_path, s01_root):
    tail = json.loads(tail_status.read_bytes())
    replay = json.loads(replay_status.read_bytes())
    audit = json.loads(audit_path.read_bytes())
    row = archived_case(case)
    issue = float(row["issue_native_clock_h"])
    for mode, run in [("tail", tail), ("issue_replay", replay)]:
        assert (run["case"], run["mode"], run["status"], run["issue_h"]) == (case, mode, "completed", issue)
        assert run["archive_sha256"] == row["provenance"]["trajectory_sha256"]
        assert run["archive_audit_sha256"] == row["provenance"]["audit_sha256"]
        assert run["end_h"] == run["last_time_h"] and run["energy_closures"] > 0
    for key in ("driver_sha256", "native_core_sha256", "native_extension_sha256", "qualification_sha256", "dt_h"):
        assert tail[key] == replay[key], key
    assert tail["start_h"] == tail["archive_terminal_h"] and tail["end_h"] == issue + HORIZON_H
    assert replay["end_h"] == issue + tail["dt_h"]
    for run, times in [(tail, (tail["start_h"],)), (replay, (issue, replay["end_h"]))]:
        verified = {state["time_h"] for state in run["overlap"]
                    if state.get("state_and_rates_bitwise_equal", state.get("fields_bitwise_equal", False))}
        assert set(times) <= verified
    fingerprints = dict(tail_status_sha256=digest(tail_status), issue_replay_status_sha256=digest(replay_status),
                        native_trajectory_sha256=digest(path))
    assert fingerprints["native_trajectory_sha256"] == tail["trajectory_sha256"]
    assert audit["status"] == "passed" and audit["case"] == case and audit["issue_replay_state_and_rates_bitwise_equal"]
    for key, sha in fingerprints.items():
        assert audit[key] == sha, key
    leads, truth, balance = load_trace(path, issue, row["history_load"][-1])
    archive_leads, archive_truth = qualification_reference(case, s01_root)
    leads, truth, mismatch = stitch_and_check(leads, truth, archive_leads, archive_truth,
                                               start="terminal", dt=tail["dt_h"])
    output = evaluate(case, leads, truth, s01_root)
    output.update(status="qualified_native_72h_scored", independent_qualification_sha256=digest(audit_path),
                  checkpoint_field_error_pct=mismatch, max_post_checkpoint_relative_heat_imbalance=balance,
                  **fingerprints)
    return output


def run_paths(root, case):
    directory = root / case
    return (directory / "tail/trajectory.npz", directory / "tail/status.json",
            directory / "issue_replay/status.json", directory / "tail/audit.json")


def pending_paths(root):
    pending = {}
    for case in NATIVE_CASES:
        trace, tail, replay, audit = run_paths(root, case)
        missing = [path.relative_to(root).as_posix() for path in (trace, tail, replay, audit) if not path.exists()]
        verdicts = {str(path.relative_to(root)): json.loads(path.read_bytes()).get("status")
                    for path in (tail, replay, audit) if path.exists()}
        if missing or any(v not in {"completed", "passed"} for v in verdicts.values()):
            pending[case] = dict(missing=missing, artifact_status=verdicts)
    return pending


def write_score(path, result, *, mutable_status=False):
    """Publish a new complete receipt; an existing receipt is immutable."""
    with NamedTemporaryFile(mode="w", dir=path.parent, encoding="utf8", delete=False) as stream:
        pending = Path(stream.name)
    try:
        with pending.open("w", encoding="utf8") as stream:
            json.dump(result, stream, indent=2, allow_nan=False)
            stream.write("\n")
        if mutable_status:
            pending.replace(path)
        elif os.name == "nt":
            pending.rename(path)
        else:
            os.link(pending, path)
    finally:
        pending.unlink(missing_ok=True)


def print_case(result):
    print(result["case"], result["status"], result["lead_h"][-1], flush=True)
    for signal, row in result["signals"]["native"].items():
        printed = [(event["kind"], event["lead_h"], round(event["departure_pp"], 4)) for event in row["events"]]
        print(signal, round(row["range_pp"], 4), printed, [c["period_h"] for c in row["cycles"]])


def check_collection(root, wait, output):
    status_path = output.with_suffix(".status.json")
    collection_path = root / "collection.json"
    last = None
    deadline = time.monotonic() + 16.5*60*60
    while True:
        pending = pending_paths(root)
        collection = json.loads(collection_path.read_bytes()) if collection_path.exists() else {}
        failed_artifact = any(status not in {"running", "completed", "passed", "prefix_only"}
                              for item in pending.values() for status in item["artifact_status"].values())
        failed = failed_artifact or bool(collection.get("failed"))
        target_state = "native_artifact_failed" if failed else "native_artifacts_pending"
        if not pending and (not wait or collection.get("complete")):
            return
        if wait and time.monotonic() >= deadline:
            target_state = "native_collection_deadline"
        state = dict(status=target_state, cases=pending, collection_failed=collection.get("failed", {}),
                     pid=os.getpid(), collector_receipt=str(collection_path.resolve()), output=str(output.resolve()))
        if state != last:
            if wait:
                write_score(status_path, state, mutable_status=True)
            print(json.dumps(state, indent=2), flush=True)
            last = state
        if not wait or failed or time.monotonic() >= deadline:
            raise SystemExit(4 if failed else 3)
        time.sleep(30)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--s01-root", type=Path, default=SOURCE_S01)
    parser.add_argument("--output", type=Path, required=True, help="New JSON path for the score receipt")
    parser.add_argument("--wait-for-collection", action="store_true", help="Follow one active batch collector to its final receipt")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--archived-smoke", action="store_true")
    mode.add_argument("--archived-reference", metavar="CASE")
    mode.add_argument("--batch", type=Path, metavar="LOCAL_NATIVE_ROOT",
                      help="Read all three qualified native cases from one collected stage-158 tree")
    mode.add_argument("--native", nargs=5, metavar=("CASE", "TRAJECTORY_NPZ", "TAIL_STATUS", "ISSUE_REPLAY_STATUS", "AUDIT_JSON"))
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output path")
    if args.wait_for_collection and args.batch is None:
        parser.error("Waiting for collection requires --batch")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if args.archived_smoke:
        result = smoke(args.s01_root)
    elif args.archived_reference:
        result = archived_forecast(args.archived_reference, args.s01_root)
    elif args.batch is not None:
        check_collection(args.batch, args.wait_for_collection, args.output)
        try:
            result = dict(status="all_qualified_native_72h_scored", cases=[
                native_score(case, *run_paths(args.batch, case), args.s01_root) for case in NATIVE_CASES])
        except Exception as error:
            if args.wait_for_collection:
                write_score(args.output.with_suffix(".status.json"),
                            dict(status="scoring_failed", error=repr(error), pid=os.getpid()), mutable_status=True)
            raise
    else:
        case, *paths = args.native
        result = native_score(case, *map(Path, paths), args.s01_root)
    sources = (Path(__file__).name, "archive_window141.json", "forecast155.py", "forecast147.py",
               "persistence148.py", "runtime147.py", "long147.py", "long_peaks154.py", "flux_data150.npz")
    result["code_and_archive_sha256"] = {name: digest(HERE / name) for name in sources}
    write_score(args.output, result)
    if args.wait_for_collection:
        write_score(args.output.with_suffix(".status.json"),
                    dict(status=result["status"], pid=os.getpid(), output=str(args.output.resolve())), mutable_status=True)
    for case in result.get("cases", [result]):
        print_case(case)


if __name__ == "__main__":
    main()
