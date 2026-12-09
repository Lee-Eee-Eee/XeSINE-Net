"""Cross the frozen 199 initial states with the frozen 164 rate heads."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import sys
from time import perf_counter
from types import SimpleNamespace
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parent
sys.path.insert(0, str(RESEARCH / "publication199"))
from robust_replay199 import (CACHE, NEURAL, _frozen_h4, _preload_physics, atomic_json,
                             data196, np, read, torch)

sys.path[:0] = [str(RESEARCH / name) for name in ("holdout171", "corrections181")]
import evaluate171 as original
from heads164 import HIDDEN, state_features
from late_peaks181 import pair
from model137 import step

ARCHIVE = RESEARCH / "holdout171"
ROBUST = RESEARCH / "publication199/robust_replay199_171.json"
PREVIOUS = RESEARCH / "publication199/oscillation_replay199_171.json"
EIM = RESEARCH / "upgrade183/eim183.json"
TRUE, RIDGE, HUBER, STUDENT = "true", "Ridge171", "Huber-converged", "Student-t3"
AFFINE, FIXED, MLP, ACTUAL, STATIC = "affine", "fixed_gate", "mlp", "cfc", "static"
METHODS = (STATIC, AFFINE, MLP, FIXED, ACTUAL)
DRAW = "noisy_missing_0"
EXAMPLE = "F086_L1"
PAIR_METRICS = ("late_peak_abs_h", "decay_ratio_abs", "late_axial_rmse_pp", "power_pct_return",
                "power_pct_change", "power_native_pct_return", "late_extremum_abs_h", "power48_pct_return")
EPS = 1e-8


@torch.inference_mode()
def propagate(start, fc, clock, physical, correction):
    """Batch independent states without exchanging their recurrent memory."""
    state = torch.as_tensor(start, dtype=torch.float64)
    layout = fc.layout
    decay = physical.lam[layout]
    endpoint_hours = set(fc.hours)
    samples, inventories, power = {}, {}, {}
    memory = () if correction is None else tuple(torch.zeros(len(start), HIDDEN)
                                                for _ in correction.networks)

    def evaluate(load, ix, dt, active, commit):
        nonlocal memory
        _, source, capture, _ = physical.closure(ix, ix.new_tensor(load), layout)
        if correction is None or not active:
            return source, capture

        features = state_features(ix, physical.eq_ix[layout], correction.basis, correction.volume)
        z = (features - correction.center) / correction.scale
        modes = correction.weight[0] + z @ correction.weight[1:]
        if correction.networks:
            f = z.float()
            hours = f.new_full((len(start), 1), dt)
            updates = [net(f, h, hours) for net, h in zip(correction.networks, memory, strict=True)]
            modes = modes + torch.stack([item[0] for item in updates]).mean(0).double() * correction.residual_scale
            if commit:
                memory = tuple(item[1] for item in updates)
        log_factor = modes.reshape(len(start), 2, -1) @ correction.basis.T
        factor = torch.exp(log_factor.clamp(-correction.bounds, correction.bounds))
        s = torch.stack((source[:, 0] * factor[:, 0], source[:, 1]), dim=1)
        c = torch.stack((capture[:, 0], capture[:, 1] * factor[:, 1]), dim=1)
        return s, c

    def save(hour):
        samples[hour] = state[:, 1, :].numpy()
        if hour in endpoint_hours:
            inventories[hour] = state.numpy()
            power[hour] = physical.closure(state, state.new_tensor(fc.plan.endpoint(hour)), layout)[0].numpy()

    save(clock[0])
    saved_hours = set(clock)
    anchors = np.union1d(clock, fc.plan.starts)
    anchors = anchors[anchors <= clock[-1]]
    elapsed = 0.
    was_active = False
    for left, right in zip(anchors[:-1], anchors[1:], strict=True):
        dt, load = float(right-left), fc.plan.interval(left, right)
        active = left >= 12.
        if active and abs(load - 1.) > 1e-7:
            raise ValueError("The frozen rate correction requires rated power from +12 h.")
        source, capture = evaluate(load, state, elapsed if was_active else 0., active, commit=True)
        middle = step(state, source, capture, decay, 1800. * dt)
        source, capture = evaluate(load, middle, dt / 2., active, commit=False)
        state = step(state, source, capture, decay, 3600. * dt)
        if right in saved_hours:
            save(right)
        elapsed = dt
        was_active = active
    arrays = (np.stack([samples[t] for t in clock], axis=1),
              np.stack([inventories[t] for t in fc.hours], axis=1),
              np.stack([power[t] for t in fc.hours], axis=1))
    if any(not np.isfinite(a).all() or (a <= 0).any() for a in arrays):
        raise ArithmeticError("Invalid replay field.")
    return arrays


def spatial_power(q, truth):
    truth_change = truth[1]-truth[0]
    residual = (q[1]-q[0])-truth_change
    return (float(100 * np.linalg.norm(residual) / np.linalg.norm(truth[0])),
            float(100 * np.linalg.norm(residual) / np.linalg.norm(truth_change)))


def one_curve(clock, curve, ref_curve, rated, native):
    comparison = original.rated_comparison(native, original.event_stats(clock[rated], curve[rated]))
    matches, peak_matches = [], []
    for item in comparison["matched_cycles"]:
        ref, est = item["reference"], item["predicted"]
        a, b = ref["peak_to_trough_pp"]
        c, d = est["peak_to_trough_pp"]
        dt = est["events"][-1]["lead_h"]-ref["events"][-1]["lead_h"]
        kinds = [event["kind"] for event in ref["events"]]
        if kinds == ["peak", "trough", "peak"]:
            current = pair(ref["events"], est["events"])
            peak_matches.append(current)
        else:
            current = dict(reference_events=ref["events"], estimate_events=est["events"],
                           amplitude_ratio_error=d/c-b/a)
        matches.append(dict(**current, reference_kinds=kinds, last_extremum_error_h=dt))
    late = clock >= 28.
    rms = np.sqrt(np.trapezoid((curve[late] - ref_curve[late])**2, clock[late]) / np.ptp(clock[late]))
    reduced = dict(late_axial_rmse_pp=float(rms),
                   late_peak_abs_h=(float(np.median([abs(m["late_peak_error_h"]) for m in peak_matches]))
                                    if peak_matches else None),
                   late_extremum_abs_h=(float(np.median([abs(m["last_extremum_error_h"]) for m in matches]))
                                        if matches else None),
                   decay_ratio_abs=(float(np.median([abs(m["amplitude_ratio_error"]) for m in matches]))
                                    if matches else None),
                   matches=len(matches), missed=comparison["missed_cycles"],
                   false_cycles=comparison["unmatched_cycles"],
                   false_in_negative=comparison["false_cycle_in_negative_case"])
    return reduced, matches, comparison["events"]


def parity(actual, expected, label):
    np.testing.assert_allclose(actual, expected, rtol=0., atol=5e-7, err_msg=label)
    return float(np.max(np.abs(np.asarray(actual) - np.asarray(expected))))


def read_example_asset(forecast, q, q_ref, true, eq, case, method, output, xe, clock, volume):
    """Keep the two rated endpoints and two fixed clock snapshots for the main figure."""
    assets = RESEARCH / "publication199/figures/architecture_example199.npz"
    with np.load(assets, allow_pickle=False) as a:
        body = {name: a[name] for name in a.files if name not in ("xe", "q")}
    phase_hours = np.array([10., 26.])
    at = np.searchsorted(clock, phase_hours)
    np.testing.assert_array_equal(clock[at], phase_hours)
    anomaly = 100*(xe[at]/eq[1] - 1.)
    spatial = anomaly - (anomaly @ volume)[:, None]
    np.testing.assert_allclose(spatial @ volume, 0., atol=1e-10)
    np.savez_compressed(output / f"example200_{method}.npz", **body, case=case,
                        xe=(100*(forecast[:, 1]/eq[1]-1)).reshape(2,29,157),
                        xe_ref=(100*(true[:, 1]/eq[1]-1)).reshape(2,29,157),
                        spatial_xe=spatial.reshape(2,29,157), phase_hours=phase_hours,
                        q=(100*np.diff(q, axis=0)).reshape(29,157),
                        q_ref=(100*np.diff(q_ref, axis=0)).reshape(29,157))


def case_replay(name, row, archived, previous, physics, heads, h4, output, cohort, original_rows):
    directory = ARCHIVE if cohort == "171" else RESEARCH / "diagnostics184"
    with ExitStack() as stack:
        refs = stack.enter_context(ZipFile(directory / f"references{cohort}.zip"))
        a = stack.enter_context(np.load(CACHE / f"{cohort}__{name}.npz", allow_pickle=False))
        expected = original.json_member(refs, f"{name}/audit.json")["trajectory_sha256"]
        raw = refs.read(f"{name}/trajectory.npz")
        if sha256(raw).hexdigest() != expected or (cohort == "171" and expected != row["reference_sha256"]):
            raise ValueError(f"Changed reference for {name}")
        pred = None
        if cohort == "171":
            observations = stack.enter_context(ZipFile(directory / "observations171.zip"))
            predictions = stack.enter_context(ZipFile(directory / "predictions171.zip"))
            pred = stack.enter_context(np.load(BytesIO(predictions.read(f"{name}.npz")), allow_pickle=False))
        with np.load(BytesIO(raw), allow_pickle=False) as ref:
            use = ref["time_h"] >= 0
            clock = ref["time_h"][use]
            np.testing.assert_array_equal(a["clock"], clock)
            if pred is not None:
                np.testing.assert_array_equal(clock, pred["time_h"])
            if clock[0] != 0. or clock[-1] != 72.:
                raise ValueError("Expected 72 h after issue")
            truth, fc, q_ref, coords, volume = data196.score_context(a, h4=h4)
            ix_ref = ref["ix"][use]
            np.testing.assert_array_equal(truth, ix_ref[0])
            tags, starts = [TRUE], [truth]
            if pred is not None:
                request = original.make_request(original_rows[name], observations.read(f"{name}/observation.npz"))
                starts.append(original.from_public(request, "ridge")[0][0, :2])
                tags.append(RIDGE)
            views = a["conditions"].tolist()
            for observer in (NEURAL, HUBER, STUDENT):
                for j, view in enumerate(views):
                    delta = archived["coefficient_updates"][observer][j]
                    starts.append(a["prior_issue"][j] * np.exp(np.einsum("m,min->in", delta, a["B_a"])))
                    tags.append(f"{observer}/{view}")
            starts = np.stack(starts)

            core, _ = physics.frozen_operators(fc.layout, torch.device("cpu"))
            eq = core.eq_ix[fc.layout].numpy()
            axial = lambda x: original.signal_axes(x, coords[1], coords[2])
            offset = axial(eq[1:])[0]
            ref_curve = axial(ix_ref[:, 1])-offset
            rated = clock >= fc.hours[0]
            native = original.event_stats(clock[rated], ref_curve[rated])
            if pred is not None:
                assert len(native["cycles"]) == row["reference_cycle_count"]
            else:
                np.testing.assert_allclose(ref_curve, row["reference_axis_pp"], rtol=0., atol=1e-9)
                assert len(native["cycles"]) == row["methods"]["static"]["native"]["reference_cycle_count"]
            endpoint_index = np.searchsorted(clock, fc.hours)
            np.testing.assert_array_equal(clock[endpoint_index], fc.hours)
            hours48 = np.r_[fc.hours, fc.hours[0]+48.]
            index48 = np.searchsorted(clock, hours48)
            np.testing.assert_array_equal(clock[index48], hours48)
            eval48 = SimpleNamespace(layout=fc.layout, plan=fc.plan, hours=hours48)
            ref48 = ref["power"][use][index48][[0, 2]]
            ref48 = ref48/ref48.mean(axis=-1,keepdims=True)
            native_field_power = fc.readout(ix_ref[endpoint_index])
            oracle_power = spatial_power(native_field_power, q_ref)
            power_scale = 100. / np.linalg.norm(q_ref[0])
            readout_error = (np.diff(native_field_power, axis=0) - np.diff(q_ref, axis=0))[0] * power_scale
            pairs = {}
            for l, tag in enumerate(tags):
                err = 100*np.sqrt(np.sum((starts[l]-truth)**2*volume, axis=-1)
                                  / np.sum(truth**2*volume, axis=-1))
                initial_xe = abs(float(axial(starts[l, 1:])[0] - axial(truth[1:])[0]))
                pairs[tag] = dict(issue_axial_xe_pp=initial_xe,
                                  issue_field_error_pct=err.tolist(), rates={})

            max_delta = 0.
            tail_mask = clock >= 28.
            late_scale = np.sqrt(np.trapezoid(ref_curve[tail_mask]**2, clock[tail_mask]) / np.ptp(clock[tail_mask]))
            for mode in METHODS:
                key = f"tail_{'ridge' if mode == AFFINE else mode}164"
                correction = heads[fc.layout][key].correction if mode != STATIC else None
                xe, field_samples, raw_samples = propagate(starts, eval48, clock, core, correction)
                curves = axial(xe.reshape(-1, xe.shape[-1])).reshape(xe.shape[:2]) - offset
                q_samples = fc.readout(field_samples)
                fields, raw_powers, q = field_samples[:, :2], raw_samples[:, :2], q_samples[:, :2]
                propagation_error = (np.diff(q[0], axis=0) - np.diff(native_field_power, axis=0))[0] * power_scale
                true_issue_error = readout_error + propagation_error

                original_method = {STATIC: "physics", MLP: "tail_mlp164", FIXED: "tail_fixed_gate164"}.get(mode)
                if original_method and pred is not None:
                    idx = original.METHODS.index(original_method)
                    q_index = np.searchsorted(pred["power_sample_h"], fc.hours)
                    max_delta = max(max_delta, parity(curves[1]+offset, pred["xe_axial_pp"][idx], f"{name}/{mode}/axial"),
                                    parity(raw_powers[1], pred["power_shape"][idx][q_index], f"{name}/{mode}/power"))

                for i, tag in enumerate(tags):
                    metrics, matches, events = one_curve(clock, curves[i], ref_curve, rated, native)
                    metrics["power_pct_return"], metrics["power_pct_change"] = spatial_power(q[i], q_ref)
                    metrics["power_native_pct_return"], metrics["power_native_pct_change"] = spatial_power(raw_powers[i], q_ref)
                    metrics["power48_pct_return"], metrics["power48_pct_change"] = spatial_power(q_samples[i,[0,2]], ref48)
                    metrics["endpoint_shape_pct"] = float(100*np.linalg.norm(q[i, 1]-q_ref[1])/np.linalg.norm(q_ref[1]))
                    initial_effect = (np.diff(q[i], axis=0) - np.diff(q[0], axis=0))[0] * power_scale
                    metrics["power_vector_terms"] = dict(
                        true_issue_pct=float(np.linalg.norm(true_issue_error)),
                        readout_pct=float(np.linalg.norm(readout_error)),
                        propagation_pct=float(np.linalg.norm(propagation_error)),
                        propagation_readout_cross_pp2=float(2*propagation_error@readout_error),
                        initialization_pct=float(np.linalg.norm(initial_effect)),
                        initialization_cross_pp2=float(2*initial_effect@true_issue_error))
                    np.testing.assert_allclose(np.linalg.norm(true_issue_error+initial_effect),
                                               metrics["power_pct_return"], rtol=0., atol=1e-11)
                    if mode == AFFINE:
                        old = archived["true_issue"] if tag == TRUE else (
                            archived["models"][tag.split("/")[0]][tag.split("/")[1]] if "/" in tag else None)
                        if old is not None:
                            max_delta = max(max_delta, parity(metrics["power_pct_change"], old["q24_pct"], f"{name}/{tag}/199 q24"),
                                            parity(metrics["power_pct_return"], old["q24_over_return_pct"], f"{name}/{tag}/199 q24R"))
                        prior = previous.get("methods", {}).get("True issue" if tag == TRUE else tag)
                        if prior:
                            max_delta = max(max_delta, parity(metrics["late_axial_rmse_pp"], prior["late_axial_rmse_pp"],
                                                            f"{name}/{tag}/199 Xe"))
                    metrics["cycle_errors"] = matches
                    metrics["events"] = events
                    if tag in (f"{NEURAL}/{DRAW}", f"{HUBER}/{DRAW}", TRUE):
                        metrics["curve_pp"] = curves[i].tolist()
                    pairs[tag]["rates"][mode] = metrics
                    if name == EXAMPLE and tag == f"{NEURAL}/{DRAW}":
                        read_example_asset(fields[i], q[i], q_ref, ix_ref[endpoint_index], eq,
                                           name, mode, output, xe[i], clock, volume)
    return dict(return_h=float(fc.hours[0]), reference_cycle_count=len(native["cycles"]),
                reference_events=native["events"],
                reference_peak_cycles=sum(c["events"][-1]["kind"] == "peak" for c in native["cycles"]),
                reference_time_h=clock.tolist(),
                reference_curve_pp=ref_curve.tolist(), late_signal_rms_pp=float(late_scale),
                true_endpoint_h4_pct_return=oracle_power[0], true_endpoint_h4_pct_change=oracle_power[1],
                true_change_pct_return=spatial_power(q_ref[[0,0]], q_ref)[0],
                true_change48_pct_return=spatial_power(ref48[[0,0]], ref48)[0],
                group=row["group"], layout=fc.layout, max_replay_difference=max_delta, starts=pairs)


def summary(rows):
    out = {}
    for metric in PAIR_METRICS:
        values = [row[metric] for row in rows if row[metric] is not None]
        out[metric] = float(np.median(values)) if values else None
    for label in ("matches", "missed", "false_cycles", "false_in_negative"):
        out[label] = sum(row[label] for row in rows)
    out["power_mean_pct_return"] = float(np.mean([row["power_pct_return"] for row in rows]))
    return out


def paired(rows_a, rows_b, rng, groups=None):
    """Positive means that A has lower error. Both participants must match a cycle to score timing."""
    if groups is None:
        groups = range(len(rows_a))
    records = {}
    for metric in PAIR_METRICS:
        paired_groups = {}
        for a,b,group in zip(rows_a, rows_b, groups, strict=True):
            if a[metric] is not None and b[metric] is not None:
                paired_groups.setdefault(group, []).append(b[metric]-a[metric])
        diff = np.array([np.mean(g) for g in paired_groups.values()])
        if not len(diff):
            continue
        resample = rng.integers(len(diff), size=(10000, len(diff)))
        records[metric] = dict(n=len(diff), wins=int(sum(diff > EPS)), losses=int(sum(diff < -EPS)),
                               median_gain=float(np.median(diff)),
                               interval95=np.quantile(np.median(diff[resample], axis=1), (.025,.975)).tolist())
    choose = ("late_extremum_abs_h","decay_ratio_abs","power_pct_return")
    joint = {}
    for a,b,group in zip(rows_a, rows_b, groups, strict=True):
        if a["late_extremum_abs_h"] is not None and b["late_extremum_abs_h"] is not None:
            joint.setdefault(group, []).append([b[k]-a[k] for k in choose])
    joint_means = [np.mean(v, axis=0) for v in joint.values()]
    records["all_three"] = dict(n=len(joint), wins=sum(bool(np.all(v>EPS)) for v in joint_means),
                                no_worse=sum(bool(np.all(v>=-EPS)) for v in joint_means))
    return records


def run_summary(cases):
    rng = np.random.default_rng(20001)
    tags = next(iter(cases.values()))["starts"]
    groups = [row["group"] for row in cases.values()]
    by_tag = {tag: {mode: [row["starts"][tag]["rates"][mode] for row in cases.values()]
                    for mode in METHODS} for tag in tags}
    absolute = {tag: {key: summary(rows) for key,rows in rates.items()} for tag,rates in by_tag.items()}
    contrasts = {}
    for tag,rates in by_tag.items():
        for a,b in ((FIXED,AFFINE),(MLP,AFFINE),(ACTUAL,AFFINE),(FIXED,MLP),(FIXED,ACTUAL),(FIXED,STATIC)):
            contrasts[f"{tag}:{a} vs {b}"] = paired(rates[a], rates[b], rng, groups)
        if tag.startswith(NEURAL + "/"):
            for classic in (HUBER, STUDENT):
                other = classic+"/"+tag.split("/")[1]
                for mode in METHODS:
                    contrasts[f"{tag}:{mode} vs {other}:{mode}"] = paired(rates[mode],by_tag[other][mode],rng,groups)
                contrasts[f"{tag}:{FIXED} vs {other}:{AFFINE}"] = paired(rates[FIXED],by_tag[other][AFFINE],rng,groups)
    return absolute, contrasts


def archived_spacetime(cases):
    """Same registered noisy scan as the original 171 Ridge arm."""
    archive = read(EIM)["cases"]
    rows = []
    for name, case in cases.items():
        control = archive[name]
        if control["group"] != case["group"] or control["reference_cycle_count"] != case["reference_cycle_count"]:
            raise ValueError("Space-time archive differs from the registered 171 histories.")
        scores = control["rated_cycles"]
        peaks = control["peak_trough_peak_errors"]
        power_pct_change = control["power"]["24"]["redistribution_error_pct_of_native_change"]
        power_pct_return = power_pct_change*case["true_change_pct_return"]/100.
        rows.append(dict(late_axial_rmse_pp=control["xe_late_axial_rmse_pp"],
                         late_peak_abs_h=float(np.median([abs(p["late_peak_error_h"]) for p in peaks])) if peaks else None,
                         late_extremum_abs_h=float(np.median([abs(p["late_peak_error_h"]) for p in peaks])) if peaks else None,
                         decay_ratio_abs=float(np.median([abs(p["amplitude_ratio_error"]) for p in peaks])) if peaks else None,
                         power_pct_return=power_pct_return, power_pct_change=power_pct_change,
                         power_native_pct_return=power_pct_return,
                         power48_pct_return=control["power"]["48"]["redistribution_error_pct_of_native_change"]
                         *case["true_change48_pct_return"]/100.,
                         matches=len(scores["matched_cycles"]), missed=scores["missed_cycles"],
                         false_cycles=scores["unmatched_cycles"], false_in_negative=scores["false_cycle_in_negative_case"]))
    rng = np.random.default_rng(20002)
    return dict(summary=summary(rows), cases=dict(zip(cases, rows, strict=True)),
                ridge_fixed_vs_spacetime=paired([row["starts"][RIDGE]["rates"][FIXED]
                                                 for row in cases.values()], rows, rng))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--case")
    parser.add_argument("--cohort", choices=("171", "184"), default="171")
    parser.add_argument("--out", type=Path, default=HERE)
    args = parser.parse_args()
    mark = perf_counter()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    args.out.mkdir(parents=True, exist_ok=True)
    cohort = args.cohort
    is_original = cohort == "171"
    score_archive = (ARCHIVE / "results171.json" if is_original else
                     RESEARCH / "diagnostics184/result184.json")
    observer_archive = ROBUST if is_original else ROBUST.with_name("robust_replay199_184.json")
    frozen = read(score_archive)["cases"]
    observed = read(observer_archive)["cases"]
    osc = read(PREVIOUS)["cases"] if is_original else {}
    assert set(frozen) == set(observed) and len(frozen) == 16
    if is_original:
        assert set(frozen) == set(osc)
        original.verify_lock(ARCHIVE / "protocol171.json")
    original_rows = original.rows() if is_original else None
    physics = _preload_physics()
    heads = original.assemble_heads(*original.WEIGHTS)
    h4 = _frozen_h4()

    def one(name):
        result = case_replay(name,frozen[name],observed[name],osc.get(name, {}),physics,heads,h4,args.out,
                             cohort,original_rows)
        print(name, "replayed", flush=True)
        return name, result

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        cases = dict(executor.map(one, [args.case] if args.case else frozen))
    absolute, contrasts = run_summary(cases)
    output = dict(scope=f"Retrospective frozen cross-module replay on stage-{cohort} histories; no new simulations.",
                  inputs=[p.relative_to(RESEARCH).as_posix() for p in (observer_archive, score_archive)],
                  readout="Shared H4, with the unadjusted equilibrium-response power readout compared on each same propagated inventory.",
                  power="Return to rated and 24 h afterwards; both return-field and change denominators.",
                  cycle="Stage-171 event definition. Late peak and decay ratio scored on common matched cycles for pairwise comparisons.",
                  positive_cases=sum(row["reference_cycle_count"] for row in cases.values()),
                  parity_max=max(row["max_replay_difference"] for row in cases.values()),
                  cases=cases, summary=absolute, contrasts=contrasts,
                  seconds=perf_counter()-mark)
    if is_original:
        output["archived_spacetime"] = archived_spacetime(cases)
    default_filename = "replay200.json" if is_original else "replay200_184.json"
    atomic_json(args.out / (f"replay200_{args.case}.json" if args.case else default_filename), output)
    print(f"{len(cases)} histories · {output['seconds']:.1f} s · largest replay difference {output['parity_max']:.3g}.")


if __name__ == "__main__":
    main()
