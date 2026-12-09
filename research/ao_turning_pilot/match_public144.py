"""Lock comparable forecast issues from public histories and declared plans, before field scoring."""
import hashlib
import itertools
import json
from pathlib import Path
import sys

import networkx as nx
import numpy as np

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parent
sys.path.insert(0, str(RESEARCH / "rep900_training99"))
from build_data99 import interval_mean, schedule_at

SOURCE = HERE / "archive_window141.json"
OBS = RESEARCH / "fixed_observation/input/observations.npz"
OUTPUT = HERE / "match_public144.json"
FUTURE_TOL = 2e-6
ISSUE_LOAD_TOL = .005
BORON_LIMITS = (1., 5., 10.)
HISTORY_LOAD_TOL = .01
HISTORY_BORON_TOL = 5.
COHORTS = {"archive", "transfer_flat", "transfer_variable", "variable"}
HISTORY_CLOCK = np.linspace(-8., 0., 17)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def native_schedule(profile, anchor, start, end):
    """Constant fractions between native plan changes, expressed on the issue-relative clock."""
    t = float(profile.get("time_origin_h", 0.)) - anchor
    intervals = []
    for section in profile["segments"]:
        right = t + float(section["hours"])
        left_clipped, right_clipped = max(t, start), min(right, end)
        value = float(section["fraction"])
        if right_clipped-left_clipped > 1e-9:
            if intervals and abs(intervals[-1][2]-value) < 1e-12:
                intervals[-1][1] = round(right_clipped, 9)
            else:
                intervals.append([round(left_clipped, 9), round(right_clipped, 9), value])
        t = right
    assert intervals and np.isclose(intervals[0][0], start) and np.isclose(intervals[-1][1], end)
    return intervals


def load_public():
    archive = json.loads(SOURCE.read_bytes())
    cases = {row["case"]: row for row in archive["cases"] if row["cohort"] in COHORTS}
    assert len(cases) == 52
    windows = {}
    with np.load(OBS, allow_pickle=False) as saved:
        # Deliberately whitelist only public arrays. Spatial signals in this container stay unopened.
        lookup = {cid:i for i,cid in enumerate(saved["ids"].tolist())}
        arrays = {k:saved[k] for k in ("history_time","power","boron","group","layout")}
    for cid, row in sorted(cases.items()):
        family = cid.rsplit("_L", 1)[0]
        anchor = row["issue_native_clock_h"]
        if cid in lookup:
            i = lookup[cid]
            np.testing.assert_allclose(arrays["history_time"][i]-arrays["history_time"][i,-1], HISTORY_CLOCK)
            assert arrays["group"][i] == row["group"] and arrays["layout"][i] == row["layout"]
            power = arrays["power"][i].astype(float)
            boron = arrays["boron"][i].astype(float)
            profile_file = RESEARCH / "rep900_database82/profiles" / (family+".json")
        else:
            local = RESEARCH / "variable_window/input" / cid
            profile_file = local / (family+".json")
            with np.load(local/"trajectory.npz", allow_pickle=False) as raw:
                time = raw["time_h"]
                index = [np.flatnonzero(np.isclose(time, anchor+t, rtol=0, atol=1e-7))[-1] for t in HISTORY_CLOCK]
                power = raw["power_mw"][index].astype(float) / 2750.
                boron = raw["cb_ppm"][index].astype(float)
        assert sha256(profile_file) == row["provenance"]["profile_sha256"]
        profile = json.loads(profile_file.read_bytes())
        future = native_schedule(profile, anchor, 0., 12.)
        past = native_schedule(profile, anchor, float(profile.get("time_origin_h",0.))-anchor, 0.)
        prior_key = hashlib.sha256(json.dumps(past,separators=(",",":")).encode()).hexdigest()
        end_load = np.asarray(row["future_hourly_end_load"][:12])
        mean_load = np.asarray(row["future_hourly_interval_mean_load"][:12])
        future_clock = anchor + np.arange(1,13)
        np.testing.assert_allclose(end_load,[schedule_at(profile,t) for t in future_clock],rtol=0,atol=FUTURE_TOL)
        np.testing.assert_allclose(mean_load,[interval_mean(profile,t-1,t) for t in future_clock],rtol=0,atol=FUTURE_TOL)
        np.testing.assert_allclose(power,[schedule_at(profile, anchor+t) for t in HISTORY_CLOCK],rtol=0,atol=FUTURE_TOL)
        np.testing.assert_allclose(row["history_load"], power[::2], rtol=0, atol=FUTURE_TOL)
        assert np.isfinite(boron).all()
        windows[cid] = dict(layout=row["layout"], group=row["group"], family=family, cohort=row["cohort"],
                            anchor_h=anchor, prehistory_sha256=prior_key, profile_sha256=sha256(profile_file),
                            power=power.tolist(), boron_ppm=boron.tolist(), future_steps=future,
                            future_ends=end_load.tolist(), future_means=mean_load.tolist())
    return windows


def max_plan_gap(a, b):
    step_a, step_b = np.asarray(a["future_steps"]), np.asarray(b["future_steps"])
    knots = np.unique(np.r_[step_a[:,0],step_b[:,0],12.])
    middle = (knots[1:]+knots[:-1])/2
    values_a = step_a[np.searchsorted(step_a[:,1],middle,side="right"),2]
    values_b = step_b[np.searchsorted(step_b[:,1],middle,side="right"),2]
    return max(np.max(np.abs(values_a-values_b)),
               np.max(np.abs(np.subtract(a["future_ends"],b["future_ends"]))),
               np.max(np.abs(np.subtract(a["future_means"],b["future_means"]))))


def candidates(windows):
    rows = []
    counts = dict(total=0, same_layout=0, distinct_history=0, same_plan=0, issue_load_matched=0)
    for (cid, a), (did, b) in itertools.combinations(windows.items(),2):
        counts["total"] += 1
        if a["layout"] != b["layout"]:
            continue
        counts["same_layout"] += 1
        if a["family"] == b["family"] or a["prehistory_sha256"] == b["prehistory_sha256"]:
            continue
        counts["distinct_history"] += 1
        plan_gap = max_plan_gap(a,b)
        if plan_gap > FUTURE_TOL:
            continue
        counts["same_plan"] += 1
        p = np.subtract(a["power"],b["power"])
        bor = np.subtract(a["boron_ppm"],b["boron_ppm"])
        p0, b0 = abs(p[-1]), abs(bor[-1])
        if p0 > ISSUE_LOAD_TOL:
            continue
        counts["issue_load_matched"] += 1
        if b0 > max(BORON_LIMITS):
            continue
        pr, br = np.sqrt(np.mean(p*p)), np.sqrt(np.mean(bor*bor))
        # This distance only orders equally large matchings. All four units are explicit.
        dist = np.sqrt((p0/ISSUE_LOAD_TOL)**2+(b0/5.)**2+(pr/HISTORY_LOAD_TOL)**2+(br/HISTORY_BORON_TOL)**2)
        rows.append(dict(a=cid,b=did,layout=a["layout"],group_a=a["group"],group_b=b["group"],
                         group_pair="|".join(sorted((a["group"],b["group"]))),
                         physical_history_pair="|".join(sorted((a["family"],b["family"]))),
                         issue_load_gap=float(p0),issue_boron_gap_ppm=float(b0),
                         history_load_rms=float(pr),history_boron_rms_ppm=float(br),
                         future_max_abs_gap=float(plan_gap),distance=float(dist),
                         strict_history=bool(pr<=HISTORY_LOAD_TOL and br<=HISTORY_BORON_TOL),
                         strict=bool(b0<=5. and pr<=HISTORY_LOAD_TOL and br<=HISTORY_BORON_TOL)))
    return rows, counts


def match(rows, group_disjoint=False):
    """Max cardinality, most strict-history pairs, minimum cost, deterministic final tie-break."""
    if not rows:
        return []
    limit = len(rows)
    largest_cost = 1 + max(round(r["distance"]*1e8) for r in rows)
    graph = nx.Graph()
    for idx, r in enumerate(rows):
        u,v = (r["group_a"],r["group_b"]) if group_disjoint else (r["a"],r["b"])
        if u == v:
            v = "within_"+u
        # Integer powers reserve exact lexicographic priority for ties in the rounded total cost.
        w = (int(r["strict_history"])*(limit+1)*largest_cost-round(r["distance"]*1e8))*(1<<limit)
        w += 1 << (limit-1-idx)
        if not graph.has_edge(u,v) or w > graph[u][v]["weight"]:
            graph.add_edge(u,v,weight=w,index=idx)
    selected = nx.max_weight_matching(graph,maxcardinality=True)
    result = [rows[i] for i in sorted(graph[u][v]["index"] for u,v in selected)]
    endpoints = [c for row in result for c in (row["a"],row["b"])]
    assert len(set(endpoints)) == len(endpoints)
    if group_disjoint:
        use = [g for row in result for g in {row["group_a"],row["group_b"]}]
        assert len(use) == len(set(use))
    return result


def count(rows):
    return dict(pairs=len(rows), windows=len({c for r in rows for c in (r["a"],r["b"])}),
                physical_history_pairs=len({r["physical_history_pair"] for r in rows}),
                group_pairs=len({r["group_pair"] for r in rows}),
                history_groups=len({g for r in rows for g in (r["group_a"],r["group_b"])}))


def main():
    windows = load_public()
    rows, stages = candidates(windows)
    primary_candidates = [r for r in rows if r["issue_boron_gap_ppm"]<=5.]
    strict_candidates = [r for r in primary_candidates if r["strict_history"]]
    primary, strict = match(primary_candidates), match(strict_candidates)
    groups, strict_groups = match(primary_candidates,True), match(strict_candidates,True)
    sensitivity = {}
    for boron in BORON_LIMITS:
        use = [r for r in rows if r["issue_boron_gap_ppm"] <= boron]
        strict_use = [r for r in use if r["strict_history"]]
        paired = match(use)
        sensitivity[str(int(boron))] = dict(candidates=count(use), disjoint=count(paired),
            disjoint_ids=[[r["a"],r["b"]] for r in paired], strict_history_candidates=count(strict_use),
            strict_history_disjoint=count(match(strict_use)))
    result = dict(protocol="Outcome-blind public pairing. Stage-142 cohorts (all 52). Match only distinct native "
        "pre-issue fraction schedules and different case families, within loading. Compare relative future schedules "
        "on every interval of their combined breakpoints, plus all 12 hour ends and interval means. "
        "Pool archive and supplemental cohorts when the declared plan is identical. Match at issue first, then "
        "label the histories close if BOTH eight-hour, 17 half-hour RMS thresholds hold. Primary disjoint matching "
        "maximizes pair count, then number of close histories, then minimizes the summed four-variable scaled "
        "Euclidean distance (rounded to 1e-8); the final tie-break prefers the earliest sorted case pairs. "
        "Group-disjoint sensitivity additionally forbids reuse of either history group, including across layouts. "
        "Shared groups across other group-pair labels can induce dependence. Boron and load calipers are analysis "
        "settings, not measured instrument tolerances. No local or future measured field values, predictions or "
        "boron after issue are accessed in this script. Fitted model identifiers played no role in pairing.",
        thresholds=dict(issue_load_rated_fraction=ISSUE_LOAD_TOL,issue_boron_ppm=5.,sensitivity_boron_ppm=BORON_LIMITS,
            rms_history_load_rated_fraction=HISTORY_LOAD_TOL,rms_history_boron_ppm=HISTORY_BORON_TOL,
            future_max_rated_fraction_difference=FUTURE_TOL),stages=stages,windows=windows,
        eligible_pairs=primary_candidates, candidates_within_10ppm=rows, primary_pairs=primary,strict_pairs=strict,
        group_disjoint_primary_pairs=groups,group_disjoint_strict_pairs=strict_groups,
        counts={k:count(v) for k,v in (("eligible",primary_candidates),("strict_candidates",strict_candidates),
            ("primary",primary),("strict",strict),("group_disjoint_primary",groups),
            ("group_disjoint_strict",strict_groups))}, sensitivity=sensitivity,
        source_sha256={p.name:sha256(p) for p in (Path(__file__),SOURCE,OBS)})
    t=OUTPUT.with_suffix(".tmp")
    t.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    t.replace(OUTPUT)
    print(json.dumps(result["counts"]))


if __name__ == "__main__":
    main()
