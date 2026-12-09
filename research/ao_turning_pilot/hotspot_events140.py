"""Score layer changes of the global Xe maximum on each forecaster's own 0--12 h trajectory."""
import argparse
from collections import Counter
from functools import lru_cache
import io
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from spatial_signal139 import ANCHORS, HERE, R, digest


TEMP = Path(tempfile.gettempdir())
SCENARIOS = (
    "zero", "s4_clean", "s4_n025", "s16_clean", "s16_n025", "r16_n025",
    "s16_jplus", "s16_jminus", "r16_n025_jplus", "r16_n025_jminus",
    "s48_clean", "s48_n025", "r48_n025", "s48_jplus", "s48_jminus",
)
THRESHOLDS_PCT = (0., .01, .05, .1, .25)
TOLERANCES_H = (0, 1, 2, 12)


def maxima(x):
    assert x.shape[-1] == 29 * 157 and np.all(np.isfinite(x)) and np.all(x > 0)
    return x.reshape(*x.shape[:-1], 29, 157).max(-1).astype(float)


def local_reference():
    source = R / "fixed_observation/input/outer_truth.npz"
    with np.load(source, allow_pickle=False) as archive:
        rows = dict(zip(archive["ids"], maxima(archive["ix"][:, :, 1]), strict=True))
        groups = dict(zip(archive["ids"], archive["group"].tolist(), strict=True))
    fine, sources = {}, [source]
    for cid, anchor in ANCHORS.items():
        source = R/"variable_window/input"/cid/"trajectory.npz"
        sources.append(source)
        with np.load(source, allow_pickle=False) as d:
            times = d["time_h"]
            grid = np.unique(times[(times >= anchor-1e-8) & (times <= anchor+12+1e-8)])
            idx = [np.flatnonzero(times == t)[-1] for t in grid]
            fine[cid] = (grid-anchor, maxima(d["ix"][idx, 1]))
        time, peaks = fine[cid]
        rows[cid] = peaks[[np.flatnonzero(np.isclose(time,t,rtol=0,atol=1e-8))[-1] for t in range(13)]]
        groups[cid] = cid.split("_")[0]
    return rows, groups, fine, sources


def archive_native(rows, host, cache):
    """Keep all available distinct native timestamps. Do not interpolate hourly truth."""
    ids = sorted(set(rows) - set(ANCHORS))
    if not cache.exists():
        reducer = """import io, json, sys
from pathlib import Path
import hashlib
import numpy as np
base = Path('/home/researcher/rep900_database95_physical_r3')
manifest = (base/'manifest.json').read_bytes()
spec = {row['id']: row for row in json.loads(manifest)['cases']}
ids = ARCHIVE_IDS
packed, hashes = {}, []
for cid in ids:
    raw = (base/'exports'/cid/'trajectory.npz').read_bytes()
    hashes.append(hashlib.sha256(raw).hexdigest())
    with np.load(io.BytesIO(raw), allow_pickle=False) as data:
        times = data['time_h']
        anchor = spec[cid]['anchor_h']
        grid = np.unique(times[(times >= anchor-1e-8) & (times <= anchor+12+1e-8)])
        idx = [np.flatnonzero(times == t)[-1] for t in grid]
        packed[cid+'_times'] = grid-anchor
        packed[cid+'_maxima'] = data['ix'][idx,1].reshape(len(idx),29,157).max(-1)
out = io.BytesIO()
np.savez_compressed(out,ids=ids,raw_sha256=hashes,**packed)
sys.stdout.buffer.write(out.getvalue())
"""
        call = subprocess.run(["ssh", "-T", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", host,
                               "python3 -"], input=reducer.replace("ARCHIVE_IDS", repr(ids)).encode(),
                              capture_output=True)
        if call.returncode:
            raise RuntimeError(call.stderr.decode(errors="replace"))
        cache.write_bytes(call.stdout)
    with np.load(cache, allow_pickle=False) as d:
        np.testing.assert_array_equal(d["ids"], ids)
        fine = {cid:(d[cid+"_times"].astype(float),d[cid+"_maxima"].astype(float)) for cid in ids}
        signatures = dict(zip(ids, d["raw_sha256"].tolist(), strict=True))
    for k in ids:
        times, peaks = fine[k]
        idx = [np.flatnonzero(np.isclose(times,t,atol=1e-8,rtol=0))[-1] for t in range(13)]
        np.testing.assert_allclose(peaks[idx], rows[k], atol=0, rtol=1e-7)
    return fine, signatures


def states(layers, threshold):
    """Promote a new peak once its advantage over the last accepted layer exceeds threshold."""
    best = layers.argmax(axis=1)
    kept = int(best[0])
    out = []
    for hour, top in enumerate(best):
        if 100 * (layers[hour, top] - layers[hour, kept]) / layers[hour, top] > threshold:
            kept = int(top)
        out.append(kept + 1)
    return out


def transitions(levels):
    return [(h, old, new) for h, (old, new) in enumerate(zip(levels, levels[1:]), 1) if old != new]


def match(truth, pred, tolerance):
    """Match in chronological order. Maximize count, then minimize total |hour difference|."""
    @lru_cache(None)
    def solve(i, j):
        if i == len(truth) or j == len(pred):
            return ()
        choices = [solve(i + 1, j), solve(i, j + 1)]
        h, *edge = truth[i]
        t, *other = pred[j]
        if other == edge and abs(t - h) <= tolerance:
            choices.append(((i, j),) + solve(i + 1, j + 1))
        return min(choices, key=lambda pairs: (-len(pairs),
                   sum(abs(truth[a][0] - pred[b][0]) for a, b in pairs), pairs))
    return solve(0, 0)


def qstats(values):
    if not values:
        return None
    return dict(zip(("min", "median", "max"), np.quantile(values, [0, .5, 1]).tolist(), strict=True))


def truth_report(rows, fine):
    per_case = {}
    first_gaps, end_gaps, accepted = [], [], Counter()
    exact_hourly = []
    near_fine, sampling_width = [], []
    missed_fine = 0
    for cid, profile in rows.items():
        best = states(profile, 0.)
        moves = transitions(best)
        sorted_peaks = np.sort(profile, axis=1)
        gap = 100 * (1 - sorted_peaks[:, -2] / sorted_peaks[:, -1])
        exact_hourly.extend(gap[1:].tolist())
        info = []
        for k, (h, old, new) in enumerate(moves):
            end = moves[k + 1][0] if k + 1 < len(moves) else len(profile)
            v = profile[h:end]
            separation = 100 * (1 - v[:, old - 1] / v[:, new - 1])
            first_gaps.append(float(separation[0]))
            end_gaps.append(float(separation.max()))
            info.append(dict(h=h, old=old, new=new, lead_over_old_pct=float(separation[0]),
                             max_lead_before_next_switch_or_horizon_pct=float(separation.max())))
        accepted.update({str(th):len(transitions(states(profile, th))) for th in THRESHOLDS_PCT})
        entry = dict(levels_1based=best, events=info, top_two_gap_pct=gap.tolist())
        if cid in fine:
            nt, val = fine[cid]
            fine_states = states(val, 0.)
            hourly_ix = [np.flatnonzero(np.isclose(nt,h,rtol=0,atol=1e-8))[-1] for h in range(13)]
            assert [fine_states[i] for i in hourly_ix] == best
            fine_events = [(float(nt[n-1]),float(nt[n]),a,b) for n,a,b in transitions(fine_states)]
            sampling_width.extend([b-a for a,b,_,_ in fine_events])
            # Distinct native output times can be fractional or hourly. Count hidden changes.
            recovered = 0
            for h, old, new in moves:
                candidates = [t for _,t,a,b in fine_events if h-1 < t <= h and (a,b) == (old,new)]
                if candidates:
                    near_fine.append(h - candidates[0])
                    recovered += 1
            missed_fine += len(fine_events) - recovered
            entry["native_event_brackets_h"] = fine_events
            entry["native_sample_hours"] = nt.tolist()
        per_case[cid] = entry
    directions = Counter((m["old"],m["new"]) for r in per_case.values() for m in r["events"])
    return dict(cases=per_case, windows_with_switch=sum(bool(r["events"]) for r in per_case.values()),
                directed_counts={f"{a}to{b}":n for (a,b),n in sorted(directions.items())},
                switch_count=sum(directions.values()), first_lead_over_old_pct=qstats(first_gaps),
                max_subsequent_lead_pct=qstats(end_gaps), exact_tie_future_hours=exact_hourly.count(0.),
                future_hours_with_top_two_gap_below_pct={str(t):sum(g<t for g in exact_hourly)
                                                          for t in THRESHOLDS_PCT[1:]},
                accepted_transitions_by_threshold_pct=dict(accepted), native_covered=sum(k in fine for k in rows),
                n_native_events_not_visible_hourly=missed_fine, native_crossing_bracket_width_h=dict(Counter(str(x) for x in sampling_width)),
                integer_minus_native_first_change_h=dict(Counter(str(x) for x in near_fine)))


def compare(reference, pred, groups, threshold):
    windows = Counter({"hit":0, "miss":0, "false_alarm":0, "quiet":0})
    cases = {}
    pool = {str(t):[0, 0, 0, []] for t in TOLERANCES_H}
    for cid, true_layers in reference.items():
        ref_state, pred_state = states(true_layers, threshold), states(pred[cid], threshold)
        targets, proposals = transitions(ref_state), transitions(pred_state)
        windows[{(True,True):"hit",(True,False):"miss",(False,True):"false_alarm",
                 (False,False):"quiet"}[bool(targets),bool(proposals)]] += 1
        record = dict(group=groups[cid], predicted_origin=pred_state[0], true_origin=ref_state[0],
                      hourly_match=sum(a == b for a,b in zip(ref_state[1:],pred_state[1:])),
                      true_events=targets, predicted_events=proposals)
        for tol in TOLERANCES_H:
            pairs = match(targets, proposals, tol)
            scores = pool[str(tol)]
            scores[0] += len(pairs)
            scores[1] += len(targets)-len(pairs)
            scores[2] += len(proposals)-len(pairs)
            lag = [proposals[j][0]-targets[i][0] for i,j in pairs]
            scores[3].extend(lag)
            if tol == 1:
                record["paired_indices_at_1h"] = pairs
        cases[cid] = record
    by_group = {}
    for row in cases.values():
        group_counts = by_group.setdefault(row["group"],{"hit":0,"miss":0,"false_alarm":0})
        hits = len(row["paired_indices_at_1h"])
        group_counts["hit"] += hits
        group_counts["miss"] += len(row["true_events"]) - hits
        group_counts["false_alarm"] += len(row["predicted_events"]) - hits
    events = {}
    for tol, (tp, fn, fp, dt) in pool.items():
        events[tol] = dict(hit=tp, miss=fn, false_alarm=fp, signed_hour_errors=dt,
                           mean_abs_time_error_h=float(np.mean(np.abs(dt))) if dt else None,
                           mean_signed_time_error_h=float(np.mean(dt)) if dt else None)
    return dict(windows=dict(windows), per_event_by_tolerance_h=events, group_event_counts_at_1h=by_group,
                initial_correct_n=sum(v["predicted_origin"]==v["true_origin"] for v in cases.values()),
                matched_hour_fraction=sum(v["hourly_match"] for v in cases.values())/(12*len(cases)),
                cases=cases)


def method_layers(source, rows):
    with np.load(source, allow_pickle=False) as d:
        ids = d["ids"].tolist()
        assert len(ids) == len(rows) and set(ids) == set(rows)
        out = np.concatenate([maxima(d["issue_xe"])[:,None], maxima(d["future_xe"])],axis=1)
        assert out.shape == (len(ids),13,29)
        return dict(zip(ids,out,strict=True))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--observed",type=Path,default=TEMP/"xesine_observed_states140")
    ap.add_argument("--baselines",type=Path,default=TEMP/"xesine_reference_fields140")
    ap.add_argument("--native-cache",type=Path,default=TEMP/"xesine_archive_native_events140_v1.npz")
    ap.add_argument("--archive-host",default="grid")
    ap.add_argument("--out",type=Path,default=HERE/"hotspot_events140.json")
    ap.add_argument("--truth-only",action="store_true")
    args = ap.parse_args()
    rows, groups, fine, sources = local_reference()
    archived, hashes = archive_native(rows,args.archive_host,args.native_cache)
    fine.update(archived)
    cohorts = {name:{cid:v for cid,v in rows.items() if (cid in ANCHORS)==var}
               for name,var in (("archive",False),("variable",True))}
    result = dict(protocol={"target":"Xe peak layer (1-based), max over 157 assemblies per layer, then max over 29 layers. Compare each model's own origin with its own 12 forecast hours.",
                "threshold_pct":"Initialize to earliest maximal layer at t=0. Hold previous accepted layer until the raw winner exceeds it by more than threshold as percentage of current maximum. At zero, a tie retains incumbent. Higher thresholds suppress switches or delay detection.",
                "matching":"Within each trajectory, exact directed departure and arrival layers, chronological one-to-one matching. Maximize event count then minimize summed absolute time error. Positive error = forecast late. Main tolerance +/-1h; 12h matches relax timing entirely. Window hits only require both to have at least one event.",
                "unit":"Counts over all windows, not independent histories or confidence bounds. Future hourly accuracy excludes t=0. No event outside [0,12] can be matched.",
                "fine":"Absolute timing can only be bracketed by native samples. All distinct native times in the original 0-12h exports checked; use last duplicate time, no interpolation.",
                "thresholds_pct":THRESHOLDS_PCT,"time_tolerances_h":TOLERANCES_H},
                truth={k:truth_report(v,fine) for k,v in cohorts.items()}, methods={},
                archive_trajectory_sha256=hashes, source_sha256={})
    if not args.truth_only:
        manifest_path = args.observed/"manifest.json"
        observed = json.loads(manifest_path.read_bytes())
        observed_hashes = {row["name"]:row["sha256"] for row in observed["methods"]}
        assert set(observed_hashes)==set(SCENARIOS)
        result["source_sha256"]["observed_manifest.json"]=digest(manifest_path)
        result["protocol"]["observation_conditions"]=observed["measurement"]
        methods = [(name,args.baselines/f"{name}.npz") for name in ("reference","persistence","equilibrium","true_initial")]
        methods.extend((name,args.observed/f"{name}.npz") for name in SCENARIOS)
        for name, source in methods:
            source_sha=digest(source)
            if name in observed_hashes:
                assert observed_hashes[name]==source_sha
            pred = method_layers(source,rows)
            if name == "reference":
                for cid in rows:
                    np.testing.assert_allclose(pred[cid],rows[cid],rtol=1e-7,atol=0)
                    assert states(pred[cid],0.)==states(rows[cid],0.)
            result["methods"][name] = {}
            for cohort, ref in cohorts.items():
                by_threshold = {}
                for th in THRESHOLDS_PCT:
                    comparison = compare(ref,pred,groups,th)
                    if th:
                        comparison.pop("cases")
                    by_threshold[str(th)]=comparison
                result["methods"][name][cohort]=by_threshold
            result["source_sha256"][name+".npz"]=source_sha
    for path in sources+[Path(__file__),HERE/"spatial_signal139.py",HERE/"observed_states140.py",HERE/"state_effect140.py"]:
        result["source_sha256"][path.relative_to(R.parent).as_posix()]=digest(path)
    assert sum(len(v) for v in cohorts.values())==36
    args.out.write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")


if __name__ == "__main__":
    main()
