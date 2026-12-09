"""Freeze and score a single matched-information test on the 16 reserved histories."""
import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sys
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
RESEARCH = HERE.parent
sys.path[:0] = [str(RESEARCH / folder) for folder in ("direct167", "modular168")]
from compare168 import assemble_heads
from observer164 import FLUX_KEY, fixed_parameters, matched_noise, native_schedule
from observer164 import project, schedule_at, sensor_geometry
from score167 import LoadPlan, digest, event_stats, from_public, geometry, physical_model
from score167 import rated_comparison, replay, signals, transverse_geometry, write_score

LEGACY = RESEARCH / "modular164"
PILOT = RESEARCH / "ao_turning_pilot"
WEIGHTS = (LEGACY / "weights164.pt", LEGACY / "mlp164.pt",
           RESEARCH / "direct167/results/rollout/autoregressive.pt")
GEOMETRY = RESEARCH / "sensor_geometry136/geometry136.npz"
RESOLUTION = PILOT / "resolution144.json"
SPLITS = tuple(RESEARCH / f"xenon_split{k}/xenon_split{k}.json" for k in (161, 162))
CALIBRATIONS = tuple(RESEARCH / f"sequence_encoder_pilot/input/L{k}/{name}"
                     for k in (0, 1) for name in ("artifacts.npz", "response.npz"))
FROZEN = (*WEIGHTS, *SPLITS, Path(__file__), GEOMETRY, RESOLUTION, *CALIBRATIONS,
          PILOT / "balanced_ridge155.npz", PILOT / "balanced_ridge_selection155.json",
          PILOT / "flux_ridge150.npz", PILOT / "sensor_layout148.json",
          PILOT / "forecast155.py", PILOT / "forecast147.py", PILOT / "runtime147.py",
          PILOT / "match_public144.py", PILOT / "observer142.py", PILOT / "location_transfer143.py",
          PILOT / "recovery_score158.py", RESEARCH / "direct167/heads167.py",
          RESEARCH / "direct167/score167.py", RESEARCH / "modular168/compare168.py",
          RESEARCH / "memory170/recovery_forecast170.py", LEGACY / "heads164.py",
          LEGACY / "mlp164.py", LEGACY / "score164.py", LEGACY / "observer164.py",
          RESEARCH / "sensor_physics137/model137.py", RESEARCH / "sensor_physics137/model138.py")
METHODS = ("physics", "tail_mlp164", "tail_fixed_gate164", "direct_cfc167")
LEADS = np.array([0, 4, 12, 24, 48], dtype=float)


def read(path):
    return json.loads(path.read_bytes())


def rows():
    source = [read(path) for path in SPLITS]
    if source[1]["prior_split_sha256"] != digest(SPLITS[0]):
        raise ValueError("Expanded roster differs from its original lock")
    all_cases = [row for manifest in source for row in manifest["cases"]]
    tests = {r["case"]: r for r in all_cases if r["role"] == "test"}
    others = {r["group"] for r in all_cases if r["role"] != "test"}
    if (len(tests) != 16 or len({r["group"] for r in tests.values()}) != 16
            or any(r["group"] in others for r in tests.values())):
        raise ValueError("Test groups are missing or overlap development")
    return dict(sorted(tests.items()))


def lock_record():
    roster = rows()
    first, _, direct = [torch.load(path, map_location="cpu", weights_only=True) for path in WEIGHTS]
    training = set(first["cases"]) | set(direct["training_cases"])
    if training.intersection(roster):
        raise ValueError("Test ID appears in a fitted bundle")
    return dict(
        phase="protocol_frozen", version=171, created_local_date="2026-11-25",
        case_ids=list(roster), held_out_groups={case: r["group"] for case, r in roster.items()},
        methods=list(METHODS), observer="stage 155 fixed Ridge, same 276 simulated readings",
        data_boundary="Same DONJON/REP900 simulator and calibrated L0/L1, 16 unseen histories, "
                      "no other sealed cohort.",
        test_plan=dict(primary="8 varying histories, stage164 fixed-time CfC vs unchanged physics. "
                               "Compare paired power redistribution error at +24 h after return. "
                               "Report medians and pairing, before interpreting other metrics.",
                       redistribution_error="100 * norm((Qhat_t-Qhat_return)-(Q_t-Q_return)) "
                                            "/ norm(Q_t-Q_return), instantaneous relative node power",
                       additional="Stage164 MLP and stage167 direct CfC, +4/+12/+48 h, absolute Q shape, "
                                  "other simulated profiles analyzed separately. Native Q versus +72 h, "
                                  "Xe axial late 28–72 h, free-cycle rule unchanged from stage167."),
        leads_after_last_load_change_h=LEADS.tolist(), bootstrap_seed=17100,
        frozen_sha256={str(path.relative_to(PROJECT).as_posix()): digest(path) for path in FROZEN},
    )


def verify_lock(path):
    lock = read(path)
    if lock != lock_record():
        raise ValueError("Frozen protocol, source, or checkpoint was modified")
    return lock


def check_new(*paths):
    if any(path is None or path.exists() for path in paths):
        raise ValueError("Choose a new output path for each artifact")
    for path in paths:
        path.parent.mkdir(parents=True, exist_ok=True)


def json_member(archive, name):
    return json.loads(archive.read(name))


def collection(archive, roster):
    data = json_member(archive, "collection.json")
    files = {part.split("/")[0] for part in archive.namelist() if "/" in part}
    if files != roster.keys():
        raise ValueError("Archive membership differs from the frozen test roster")
    return data


def make_request(row, raw):
    case = row["case"]
    layout = int(row["layout"][-1])
    with np.load(BytesIO(raw), allow_pickle=False) as archive:
        time, power, boron, flux = (archive[key] for key in ("time_h", "power_mw", "cb_ppm", "flux"))
    issue = row["issue_h"]
    np.testing.assert_array_equal(time, np.arange(-16, 1, dtype=float) / 2.)
    np.testing.assert_array_equal(time + issue, row["observation_h"])
    load = power / 2750.
    planned = [schedule_at(row["profile"], float(t) + issue) for t in time]
    np.testing.assert_allclose(load, planned, rtol=0., atol=1e-7)
    if not (flux.shape == (17, 4553, 2) and np.isfinite(flux).all() and (flux > 0).all()
            and boron.shape == (17,) and np.isfinite(boron).all() and (boron >= 0).all()):
        raise ValueError(f"{case}: bad observation inputs")
    sites, bands, weights = sensor_geometry()
    measured = matched_noise(case, project(flux[..., 1], bands, weights), sites, sites)
    scan = fixed_parameters(layout)
    expected = np.broadcast_to(scan["mask"][..., None], (17, 16, 3))
    np.testing.assert_array_equal(np.isfinite(measured), expected)
    if expected.sum() != 276:
        raise ValueError("Unexpected scan count")
    plan = dict(segments=native_schedule(row["profile"], issue, 0., 72.),
                terminal_load_fraction=schedule_at(row["profile"], row["stop_h"]))
    history = dict(time_h=time, load_fraction=load, boron_ppm=boron,
                   assemblies=scan["coordinates"].tolist(), **{FLUX_KEY: measured})
    return dict(case_id=case, layout=layout, history=history, plan=plan, query_h=[0.])


def signal_axes(field, edges, transverse):
    return signals(field, edges, transverse)["axial"]


def forecast(args):
    verify_lock(args.protocol_lock)
    check_new(args.out, args.prediction_receipt)
    roster = rows()
    edges = geometry()[2]
    transverse = transverse_geometry()[0]
    heads = assemble_heads(*WEIGHTS)
    temporary = args.out.with_suffix(".tmp")
    with ZipFile(args.observations) as source, ZipFile(temporary, "x", ZIP_DEFLATED) as out:
        collection(source, roster)
        for case, row in roster.items():
            audit = json_member(source, f"{case}/audit.json")
            raw = source.read(f"{case}/observation.npz")
            if audit["observation_sha256"] != sha256(raw).hexdigest():
                raise ValueError(f"{case} observation archive checksum mismatch")
            request = make_request(row, raw)
            observed, _ = from_public(request, "ridge")
            layout = request["layout"]
            plan = LoadPlan(request["plan"], float(request["history"]["load_fraction"][-1]))
            clock = np.asarray(audit["future_time_h"], dtype=float)
            if clock[0] != 0. or clock[-1] != 72. or np.any(np.diff(clock) <= 0):
                raise ValueError(f"{case}: invalid declared output clock")
            rated_start = row["last_load_change_h_after_issue"]
            if plan.starts[-1] != rated_start or plan.terminal != 1.:
                raise ValueError(f"{case}: expected a rated final interval")
            probes = rated_start + LEADS
            at = np.searchsorted(clock, probes)
            np.testing.assert_array_equal(clock[at], probes)
            q, axis = [], []
            for method in METHODS:
                fields = replay(clock, observed[0, :2], layout, plan, heads[layout].get(method))
                q.append(fields[at, 2])
                axis.append(signal_axes(fields[:, 1], edges, transverse))
            payload = BytesIO()
            np.savez(payload, time_h=clock, power_sample_h=probes,
                     power_shape=np.stack(q), xe_axial_pp=np.stack(axis))
            out.writestr(f"{case}.npz", payload.getvalue())
            print(f"{case} predicted from observations", flush=True)
    temporary.replace(args.out)
    write_score(args.prediction_receipt, dict(
        phase="forecasts_frozen", case_ids=list(roster), protocol_sha256=digest(args.protocol_lock),
        prediction_sha256=digest(args.out), observations_sha256=digest(args.observations)))


def power_score(estimate, reference, ao):
    truth_delta = reference[1:] - reference[0]
    estimate_delta = estimate[1:] - estimate[0]
    motion = np.linalg.norm(truth_delta, axis=1)
    if (motion <= 0.).any():
        raise ValueError("The normalized redistribution metric requires nonzero reference motion")
    e = np.linalg.norm(estimate[1:] - reference[1:], axis=1)
    delta_ao = 100. * (estimate[1:] @ ao / estimate[1:].sum(-1)
                      - reference[1:] @ ao / reference[1:].sum(-1))
    return {str(int(lead)): dict(
        redistribution_error_pct_of_native_change=float(100. * np.linalg.norm(
            estimate_delta[k]-truth_delta[k]) / motion[k]),
        q_shape_error_pct=float(100. * e[k] / np.linalg.norm(reference[k+1])),
        axial_offset_error_pp=abs(float(delta_ao[k])),
    ) for k, lead in enumerate(LEADS[1:])}


def score(args):
    lock = verify_lock(args.protocol_lock)
    check_new(args.out)
    roster = rows()
    receipt = read(args.prediction_receipt)
    expected = dict(phase="forecasts_frozen", case_ids=list(roster),
                    protocol_sha256=digest(args.protocol_lock),
                    prediction_sha256=digest(args.predictions),
                    observations_sha256=digest(args.observations))
    if receipt != expected:
        raise ValueError("Forecasts or observation bundle differs from the frozen receipt")
    with np.load(GEOMETRY, allow_pickle=False) as geo:
        ao = geo["ao_weights"]
    edges, transverse = geometry()[2], transverse_geometry()[0]
    numerical = read(RESOLUTION)["by_field"]["q"]["normalized_shape_l2_pct"]["primary_twice_max"]
    results = {}
    with ZipFile(args.predictions) as predzip, ZipFile(args.references) as refzip:
        reference_receipt = collection(refzip, roster)
        for case, row in roster.items():
            proof = json_member(refzip, f"{case}/audit.json")
            raw = refzip.read(f"{case}/trajectory.npz")
            with np.load(BytesIO(raw), allow_pickle=False) as arc, np.load(
                    BytesIO(predzip.read(f"{case}.npz")), allow_pickle=False) as pred:
                if (proof["trajectory_sha256"] != sha256(raw).hexdigest()
                        or proof["status"] != "passed"):
                    raise ValueError(f"{case}: missing qualified reference")
                use = arc["time_h"] >= 0.
                clock = arc["time_h"][use]
                np.testing.assert_array_equal(clock, pred["time_h"])
                rated_from = row["last_load_change_h_after_issue"]
                probes = np.searchsorted(clock, pred["power_sample_h"])
                np.testing.assert_array_equal(clock[probes], rated_from + LEADS)
                total = arc["power_mw"][use]
                np.testing.assert_allclose(total[clock >= rated_from], 2750., atol=1e-7, rtol=0.)
                q = arc["power"][use]
                np.testing.assert_allclose(q.sum(-1) / 1000., total, rtol=2e-6, atol=0.)
                q = q / q.mean(-1, keepdims=True)
                layout = int(row["layout"][-1])
                equilibrium = signal_axes(physical_model(layout).eq_ix[layout, 1:2].numpy(),
                                          edges, transverse)[0]
                truth_ax = signal_axes(arc["ix"][use, 1], edges, transverse) - equilibrium
                rated = clock >= rated_from
                late = clock >= 28.
                native_cycles = event_stats(clock[rated], truth_ax[rated])
                drift = 100. * np.linalg.norm(q - q[-1], axis=-1) / np.linalg.norm((q + q[-1])/2., axis=-1)
                # Use integer-hour snapshots for the same numerical-scale check as stage 170.
                whole = rated & (clock == np.floor(clock))
                times = clock[whole]
                settled = np.maximum.accumulate(drift[whole][::-1])[::-1] <= numerical
                recovered_h = float(times[np.flatnonzero(settled)[0]] - rated_from)
                metrics = {}
                for ix, method in enumerate(METHODS):
                    estimate = pred["xe_axial_pp"][ix] - equilibrium
                    rmse = np.sqrt(np.trapezoid((estimate[late]-truth_ax[late])**2, clock[late])
                                   / (clock[-1] - clock[late][0]))
                    metrics[method] = dict(
                        power=power_score(pred["power_shape"][ix], q[probes], ao),
                        xe_late_axial_rmse_pp=float(rmse),
                        rated_cycles=rated_comparison(native_cycles,
                                                      event_stats(clock[rated], estimate[rated])))
            results[case] = dict(group=row["group"], layout=row["layout"], return_h=rated_from,
                reference_sha256=proof["trajectory_sha256"], reference_cycle_count=len(native_cycles["cycles"]),
                native_power_vs_final_pct={str(int(h)): float(drift[k]) for h, k in zip(LEADS, probes)},
                hours_to_remain_under_prior_numerical_screen=recovered_h, methods=metrics)
    varying = [row for row in results.values() if row["return_h"] > 0.]
    already_rated = [row for row in results.values() if row["return_h"] == 0.]
    if not len(varying) == len(already_rated) == 8:
        raise ValueError("Expected 8 histories of each load class")
    field = "redistribution_error_pct_of_native_change"
    def recovery_summary(items):
        return {method: {str(int(t)): {key: float(np.median(
                    [row["methods"][method]["power"][str(int(t))][key] for row in items]))
                for key in ("q_shape_error_pct", field, "axial_offset_error_pp")}
                for t in LEADS[1:]} for method in METHODS}
    primary = np.asarray([r["methods"]["physics"]["power"]["24"][field]
                          - r["methods"]["tail_fixed_gate164"]["power"]["24"][field] for r in varying])
    rng = np.random.default_rng(lock["bootstrap_seed"])
    bootstrap = rng.integers(len(primary), size=(10000, len(primary)))
    summary = dict(
        primary_paired_difference=dict(improved=int(sum(primary > 0.)), n=len(primary),
            median_error_reduction_pp=float(np.median(primary)),
            descriptive_bootstrap_95pp=np.quantile(np.median(primary[bootstrap], axis=1), [.025, .975]).tolist()),
        varying_load=recovery_summary(varying), issued_at_rated=recovery_summary(already_rated),
        native_varying_shape_vs_72h_pct={str(int(h)): float(np.median(
            [r["native_power_vs_final_pct"][str(int(h))] for r in varying])) for h in LEADS},
        native_varying_median_hours_below_prior_numerical_scale=float(np.median(
            [r["hours_to_remain_under_prior_numerical_screen"] for r in varying])),
        native_cycles=sum(r["reference_cycle_count"] for r in results.values()),
        all_16_xe_late_and_cycles={method: dict(
            late_axial_median_rmse_pp=float(np.median([r["methods"][method]["xe_late_axial_rmse_pp"]
                                                    for r in results.values()])),
            matched_cycles=sum(len(r["methods"][method]["rated_cycles"]["matched_cycles"]) for r in results.values()),
            false_cycle_cases=sum(r["methods"][method]["rated_cycles"]["false_cycle_in_negative_case"]
                                  for r in results.values())) for method in METHODS},
    )
    write_score(args.out, dict(summary=summary, cases=results,
        provenance=dict(expected, references_sha256=digest(args.references)),
        reference_collection=reference_receipt))
    print(json.dumps(summary, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("lock", "forecast", "score"))
    parser.add_argument("--protocol-lock", required=True, type=Path)
    for flag in ("out", "observations", "predictions", "prediction-receipt", "references"):
        parser.add_argument(f"--{flag}", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if args.phase == "lock":
        check_new(args.protocol_lock)
        write_score(args.protocol_lock, lock_record())
    elif args.phase == "forecast":
        forecast(args)
    else:
        score(args)


if __name__ == "__main__":
    main()
