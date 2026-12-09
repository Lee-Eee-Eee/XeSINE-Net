"""Score the sealed predictions on the registered hourly clock, by mother history."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile
import sys

sys.dont_write_bytecode = True
from plan205 import HERE, R, METHODS, AGGREGATION_SEED, freeze_file, read
from archive205 import LOCK, OBS, PRED, REFS, RECEIPT, SPLIT, bind, digest, prediction_binding, transport
from forecast205 import HOURS, Frozen, RATE_NAMES, archival, configure, np, original

SUFFIX = {6: "main_6h", 12: "sensitivity_12h"}
METRICS = ("late_peak_h", "late_trough_h", "amplitude1_pp", "amplitude2_pp", "decay_ratio")
EXTRA = ("late_axial_rmse_pp", "field_within_layer_pp", "power24_return_pct", "power48_return_pct")
PAIRS = ((METHODS[0], METHODS[1]), (METHODS[0], METHODS[2]))
DIAGNOSTICS = {method: "true_issue_" + method for method in RATE_NAMES}
SCORE_LOCK = HERE / "score_rules205.json"
OUT = HERE / "results205.json"
EVENT = archival.recovery_score158


def rules():
    return dict(model_protocol_sha256=digest(LOCK), split_sha256=digest(SPLIT),
                score_sha256=digest(Path(__file__)), event_code_sha256=digest(Path(EVENT.__file__)),
                prominence_pp=.02, each_leg_pp=.02, minimum_leg_h=1.,
                pairing_hours=[6, 12], min_groups_continuous=12, draws=10_000, seed=AGGREGATION_SEED)


def score_events(ref, est, tolerance):
    if est is None:
        return dict(reference_cycles=len(ref["cycles"]), predicted_cycles=None, matched=0,
                    missed=len(ref["cycles"]), false_cycles=None,
                    false_on_negative=None, forecasts_delivered=False, cycles={})
    align = EVENT.alignment(ref["events"], est["events"], tolerance)
    matched = EVENT.match_cycles(ref["cycles"], est["cycles"], align["matched"])
    output = {}
    for match in matched:
        truth = match["reference"]
        pred = match["predicted"]
        a, b = truth["peak_to_trough_pp"]
        c, d = pred["peak_to_trough_pp"]
        late = truth["events"][-1]["kind"]
        times = [e["lead_h"] for e in truth["events"]]
        times_pred = [e["lead_h"] for e in pred["events"]]
        key = "|".join(f"{e['kind']}:{e['lead_h']:g}" for e in truth["events"])
        vals = {f"late_{late}_h": (times[-1], times_pred[-1]), "amplitude1_pp": (a, c),
                "amplitude2_pp": (b, d), "decay_ratio": (b / a, d / c)}
        metrics = {k: dict(reference=x, forecast=y, signed_error=y-x, abs_error=abs(y-x))
                   for k,(x,y) in vals.items()}
        output[key] = dict(reference=truth, forecast=pred, metrics=metrics)
    return dict(reference_cycles=len(ref["cycles"]), predicted_cycles=len(est["cycles"]),
                matched=len(output), missed=len(ref["cycles"])-len(output),
                false_cycles=len(est["cycles"])-len(output), forecasts_delivered=True,
                false_on_negative=(not ref["cycles"] and bool(est["cycles"])), cycles=output)


def payload(archive, member):
    with np.load(BytesIO(archive.read(member)), allow_pickle=False) as a:
        return dict(a)


def clock_and_layout(row, native):
    predicted_profile = [(sum(seg["hours"] for seg in row["profile"]["segments"][:j+1])
                          - row["issue_h"], seg["fraction"])
                         for j, seg in enumerate(row["profile"]["segments"])]
    assert native[-1] == predicted_profile[-1][0] == 72.
    assert int(row["layout"][-1]) in (0, 1)
    use = np.searchsorted(native, HOURS)
    np.testing.assert_array_equal(native[use], HOURS)
    return use


def case_result(row, truth, predicted, frozen, obs_raw, native, octants):
    layout = int(row["layout"][-1])
    request = original.make_request(row, obs_raw)
    returned = int(row["last_load_change_h_after_issue"])
    ends = returned + np.array([0, 24, 48])
    relative = truth["power"] / truth["power"].mean(axis=-1, keepdims=True)
    indices = clock_and_layout(row, native)
    initial = truth["ix"][indices[0]]
    state, _ = frozen.ops.frozen_operators(layout, archival.torch.device("cpu"))
    eq = state.eq_ix[layout, 1].numpy()
    weights = frozen.volume.reshape(29, 157).sum(axis=-1) / frozen.volume.sum()
    edges, transverse = frozen.coords[1:]
    ax = lambda v: original.signal_axes(v, edges, transverse) - original.signal_axes(eq[None], edges, transverse)[0]
    true_path = truth["ix"][indices, 1]
    axis = ax(true_path)
    clock = HOURS[returned:]
    events_ref = EVENT.event_stats(clock, axis[returned:])
    extras, records, traces = {}, {}, {}

    for method, rate in RATE_NAMES.items():
        predicted[DIAGNOSTICS[method]] = frozen.propagate(initial, request, native, returned, rate)

    for method, value in predicted.items():
        if value is None:
            extras[method] = None
            records[method] = {t: score_events(events_ref, None, t) for t in SUFFIX}
            continue
        path = value["xe"]
        curve = ax(path)
        events = EVENT.event_stats(clock, curve[returned:])
        records[method] = {tol: score_events(events_ref, events, tol) for tol in SUFFIX}
        error = curve[28:] - axis[28:]
        rms, _ = archival.statistics(HOURS, path[None], true_path, returned, eq, weights, octants)
        q = value["q"]
        power = {}
        for i,h in enumerate((24, 48), 1):
            pair = np.asarray([ends[0], ends[i]])
            y = relative[indices[pair]]
            residual = (q[i] - q[0]) - (y[1] - y[0])
            power[f"power{h}_return_pct"] = float(100 * np.linalg.norm(residual) / np.linalg.norm(y[0]))
        extras[method] = dict(late_axial_rmse_pp=float(np.sqrt(np.trapezoid(error**2)/44.)),
                              field_within_layer_pp=float(rms[0, archival.MODES.index("within_layer")]),
                              **power)
        traces[method] = curve.tolist()
    return dict(group=row["group"], layout=row["layout"], last_load_change_h=returned,
                reference=events_ref, reference_axis_pp=axis.tolist(), score=records, auxiliary=extras,
                forecast_axis_pp=traces)


def bootstrap(groups):
    names = sorted(groups)
    if not names:
        return dict(n_groups=0, qualified=False, median=None, interval95=None, wins=0, losses=0, ties=0,
                    paired_gains_by_group={})
    gain = np.asarray([np.mean(groups[k]) for k in names], dtype=float)
    indices = np.random.default_rng(AGGREGATION_SEED).integers(len(gain), size=(10_000, len(gain)))
    band = np.quantile(np.median(gain[indices], axis=1), [.025, .975])
    eps = 1e-8
    return dict(n_groups=len(gain), qualified=len(gain) >= 12, median=float(np.median(gain)),
                interval95=band.tolist(), wins=int(np.count_nonzero(gain > eps)),
                losses=int(np.count_nonzero(gain < -eps)), ties=int(np.count_nonzero(abs(gain) <= eps)),
                paired_gains_by_group=dict(zip(names, gain.tolist(), strict=True)))


def detection(cases, method, tol):
    count = Counter()
    by_group = defaultdict(Counter)
    for item in cases:
        row = item["score"][method][tol]
        current = Counter(trajectories=1, forecasts_delivered=int(row["forecasts_delivered"]),
                          reference_cycles=row["reference_cycles"], matched=row["matched"],
                          missed=row["missed"], false_cycles=row["false_cycles"] or 0,
                          negative_trajectories=int(not row["reference_cycles"]),
                          negative_with_forecast=int(not row["reference_cycles"] and row["forecasts_delivered"]),
                          false_on_negative=int(bool(row["false_on_negative"])))
        count.update(current)
        by_group[item["group"]].update(current)
    return dict(totals=dict(count), by_group={g: dict(c) for g,c in sorted(by_group.items())})


def paired(cases, treatment, base, tol, metric, all_three=False):
    by_group = defaultdict(list)
    evidence = defaultdict(list)
    for cid, item in cases.items():
        if metric in EXTRA:
            x = item["auxiliary"][treatment]
            y = item["auxiliary"][base]
            if x and y:
                by_group[item["group"]].append(y[metric] - x[metric])
                evidence[item["group"]].append(dict(case=cid, layout=item["layout"], comparisons=1))
            continue
        now = item["score"][treatment][tol]["cycles"]
        other = item["score"][base][tol]["cycles"]
        allowed = now.keys() & other.keys()
        if all_three:
            for method in METHODS:
                allowed &= item["score"][method][tol]["cycles"].keys()
        gains = []
        for true_id in sorted(allowed):
            if metric in now[true_id]["metrics"]:
                gains.append(other[true_id]["metrics"][metric]["abs_error"] -
                             now[true_id]["metrics"][metric]["abs_error"])
        if gains:
            by_group[item["group"]].append(float(np.mean(gains)))
            evidence[item["group"]].append(dict(case=cid, layout=item["layout"], comparisons=len(gains)))
    return dict(bootstrap(by_group), evidence=dict(evidence))


def overview(cases):
    subsets = {"all": cases, **{k: {c:v for c,v in cases.items() if v["layout"] == k} for k in ("L0","L1")},
               "rated": {c:v for c,v in cases.items() if v["last_load_change_h"] == 0},
               "varying": {c:v for c,v in cases.items() if v["last_load_change_h"] != 0}}
    results = {}
    for label,family in subsets.items():
        scores = {}
        for tol, context in SUFFIX.items():
            methods = (*METHODS, *DIAGNOSTICS.values())
            absolute = {method: detection(family.values(), method, tol) for method in methods}
            paired_result = {f"{a}_vs_{b}": {m: paired(family, a, b, tol, m) for m in (*METRICS, *EXTRA)}
                             for a,b in PAIRS}
            all_three = {f"{a}_vs_{b}": {m: paired(family, a, b, tol, m, True) for m in METRICS}
                         for a,b in PAIRS}
            aux = {f"{a}_vs_{b}": {m: paired(family, a, b, tol, m) for m in (*METRICS, *EXTRA)}
                   for a,b in ((*DIAGNOSTICS.values(),), *((true, model) for model,true in DIAGNOSTICS.items()))}
            scores[context] = dict(detection=absolute, paired=paired_result,
                                   common_to_all_three=all_three, diagnostic_pairs=aux)
        results[label] = scores
    return results


def score():
    if read(SCORE_LOCK) != rules():
        raise ValueError("Event scoring changed after preregistration.")
    if OUT.exists():
        print("The result archive was already finalized.", flush=True)
        return
    configure()
    members, lock_sha = bind()
    hashes = prediction_binding()
    _, verifier = transport(digest(SPLIT))
    previous = verifier["verify_bundle"](OBS, "observations", lock_sha, members)
    refs = verifier["verify_bundle"](REFS, "references", lock_sha, members, previous, hashes)
    predictions = read(RECEIPT)["cases"]
    frozen = Frozen(read(LOCK)["model_config"])
    octants = archival.geometry()
    cases = {}
    with ZipFile(REFS) as ref, ZipFile(PRED) as pred, ZipFile(OBS) as obs:
        for name, (_, row) in sorted(members.items()):
            raw = obs.read(name+"/observation.npz")
            truth = payload(ref, name+"/trajectory.npz")
            available = truth["time_h"] >= 0.
            for k in ("time_h", "ix", "power"):
                truth[k] = truth[k][available]
            np.testing.assert_array_equal(truth["time_h"], refs["cases"][name]["future_time_h"])
            estimate = {m: payload(pred, f"{name}/{m}.npz") if predictions[name]["status"][m] == "ok" else None
                        for m in METHODS}
            cases[name] = case_result(row, truth, estimate, frozen, raw, truth["time_h"], octants)
            print(f"Scored {name}.", flush=True)
    freeze_file(OUT, dict(stage=205, score_protocol_sha256=digest(SCORE_LOCK),
                          reference_sha256=digest(REFS), **hashes, cases=cases, summary=overview(cases)))
    print(f"Independent validation scored: {OUT.name}", flush=True)


def smoke():
    x = .2 * np.cos(np.pi*(HOURS-8.) / 16.) * np.exp(-HOURS/100.)
    true = EVENT.event_stats(HOURS, x)
    assert true["cycles"]
    perfect = score_events(true, true, 6)
    missing = score_events(true, None, 6)
    assert perfect["matched"] == missing["missed"] == len(true["cycles"])
    stats = bootstrap({f"case{i}": [i] for i in range(12)})
    assert stats["median"] == 5.5 and stats["qualified"]
    pathways = {*METHODS, *DIAGNOSTICS.values()}
    one = dict(layout="L0", group="G", last_load_change_h=0,
               score={m: {t: perfect for t in SUFFIX} for m in pathways},
               auxiliary={m: {key: 1. for key in EXTRA} for m in pathways})
    collection = overview(dict(one=one))
    assert collection["all"]["main_6h"]["detection"][METHODS[0]]["totals"]["matched"] == perfect["matched"]
    assert collection["all"]["main_6h"]["paired"][f"{METHODS[0]}_vs_{METHODS[1]}"]["amplitude1_pp"]["ties"] == 1
    print("Detected, missing, paired, and subgroup scoring smoke checks passed.")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("freeze", "smoke", "score"))
    phase = parser.parse_args().phase
    if phase == "freeze":
        freeze_file(SCORE_LOCK, rules())
    elif phase == "smoke":
        smoke()
    else:
        score()
