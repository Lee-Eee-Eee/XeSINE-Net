"""Score signed differences between forecasts at public-information matched issue times."""
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np

HERE = Path(__file__).resolve().parent
PACKS = Path(tempfile.gettempdir()) / "xesine_paired_fields144"
METHODS = ("gru_public", "gru_local", "ridge_public", "ridge_local", "prior_plus_local", "oracle")
VIEWS = ("field", "shape", "evolution_shape", "within_layer_evolution")
REGIONS = sorted(json.loads((HERE.parent / "sensor_geometry136/geometry_mapping.json").read_bytes())["assemblies"],
                 key=lambda c: c["radial_channel_index_0"])


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(name):
    return json.loads((HERE / name).read_bytes())


@lru_cache(maxsize=1)
def pack_hashes():
    return {row["case"]:row["sha256"] for row in read("pair_fields144.json")["cases"]}


@lru_cache(maxsize=None)
def checked_path(case):
    path = PACKS / f"{case}.npz"
    assert digest(path) == pack_hashes()[case]
    return path


@lru_cache(maxsize=10)
def fields(case):
    with np.load(checked_path(case), allow_pickle=False) as src:
        return {m:src[m] for m in ("reference", *METHODS)}


def l2(x):
    return np.linalg.norm(x, axis=-1)


def centered(x):
    return x-x.mean(axis=-1, keepdims=True)


def decompose(x):
    move = x-x[:1]
    return dict(field=x, shape=centered(x), evolution_shape=centered(move),
                within_layer_evolution=centered(move.reshape(13, 29, 157)).reshape(13, 4553))


def location(x):
    """Largest signed axial or within-layer increment. Ties follow native order."""
    layer = x.reshape(13, 29, 157)
    axial = layer.mean(axis=-1)
    h = np.arange(len(x))
    idx = np.abs(axial).argmax(axis=1)
    nonaxial = centered(layer).reshape(13, -1)
    cell = np.abs(nonaxial).argmax(axis=1)
    return dict(axial_layer=(idx+1).tolist(), axial_sign=np.sign(axial[h,idx]).astype(int).tolist(),
                within_layer=(cell//157+1).tolist(), assembly=[REGIONS[j%157]["coordinate"] for j in cell],
                within_sign=np.sign(nonaxial[h,cell]).astype(int).tolist())


def values(x):
    return np.round(x, 10).tolist()


def region_scores(truth, pred, cutoff):
    # Signed regions strong enough to exceed a coarse/half-step discrepancy at the same metric.
    resolved = np.abs(truth)>cutoff
    claimed = np.abs(pred)>cutoff
    hits = (resolved & claimed & (np.sign(truth)==np.sign(pred))).sum(axis=1)
    return dict(true_count=resolved.sum(axis=1).tolist(), predicted_count=claimed.sum(axis=1).tolist(),
                correct_signed=hits.tolist())


def score_pair(pair):
    A, B = fields(pair["a"]), fields(pair["b"])
    a, b = A["reference"], B["reference"]
    norm = l2((a+b)/2.)
    assert np.all(norm > 0)
    target = decompose(a[:,1]-b[:,1])
    result = {key:pair[key] for key in ("a","b","layout","group_pair","physical_history_pair",
                                         "issue_load_gap","issue_boron_gap_ppm","history_load_rms","history_boron_rms_ppm")}
    result["initial_reference_gap_pct_ixq"] = values(100*l2((a-b)[0])/norm[0])
    result["absolute_reference_gap_pct_ixq"] = values(100*l2(a-b)/norm)
    result["signal"] = {name:values(100*l2(x)/norm[:,1]) for name,x in target.items()}
    result["reference_location"] = location(target["evolution_shape"])
    core_xe = (a[:,1]+b[:,1]).mean(axis=-1,keepdims=True)/2.
    target_nodes = 100*target["evolution_shape"]/core_xe
    target_layers = target_nodes.reshape(13,29,157).mean(axis=-1)
    result["reference_axial_range_pct"] = values(np.stack((target_layers.min(axis=1),target_layers.max(axis=1)),axis=-1))
    limits = resolution()["xe_increment_by_lead"]["envelope_1_12"]
    result["methods"] = {}
    for method in METHODS:
        difference = A[method] - B[method]
        predicted = decompose(difference[:,1])
        summary = dict(initial_contrast_error_pct_ixq=values(100*l2(difference[0]-(a-b)[0])/norm[0]),
                       absolute_contrast_error_pct_ixq=values(100*l2(difference-(a-b))/norm),
                       location=location(predicted["evolution_shape"]))
        for name, x in predicted.items():
            y = target[name]
            length = l2(x)*l2(y)
            cosine = np.divide(np.einsum("ij,ij->i",x,y), length,
                               out=np.zeros_like(length), where=length>0)
            summary[name] = dict(error=values(100*l2(x-y)/norm[:,1]),
                                 cosine=[float(np.clip(c,-1,1)) if den else None for c,den in zip(cosine,length)])
        nodes = 100*predicted["evolution_shape"]/core_xe
        summary["resolved_nodes"] = region_scores(target_nodes, nodes, limits["native_centered_max_node_pct"]["primary_twice_max"])
        summary["resolved_layers"] = region_scores(target_layers, nodes.reshape(13,29,157).mean(axis=-1),
                                                   limits["native_centered_max_layer_pct"]["primary_twice_max"])
        result["methods"][method] = summary
    return result


def summarize(rows, view, cutoff):
    result = []
    for h in range(1,13):
        limit = cutoff if np.isscalar(cutoff) else cutoff[h]
        keep = [r for r in rows if r["signal"][view][h] > limit]
        stats = dict(hour=h, n=len(keep), total=len(rows))
        for local, public in (("gru_local","gru_public"), ("ridge_local","ridge_public"),
                              ("prior_plus_local","ridge_public")):
            errs = np.array([r["methods"][local][view]["error"][h] for r in keep])
            base = np.array([r["methods"][public][view]["error"][h] for r in keep])
            signal = np.array([r["signal"][view][h] for r in keep])
            stats[local] = dict(improved=int((errs+1e-10 < base).sum()),
                                beat_equal_forecast=int((errs+1e-10 < signal).sum()),
                                improved_and_beat_equal=int(((errs+1e-10 < base)&(errs+1e-10 < signal)).sum()),
                                mean_error_pct=float(errs.mean()) if len(keep) else None,
                                mean_public_error_pct=float(base.mean()) if len(keep) else None)
        result.append(stats)
    return result


def by_pair_group(rows, view):
    """Average 1..12 h within a pair, then pairs within unordered G-history combinations."""
    per_group = {}
    for group in sorted({r["group_pair"] for r in rows}):
        members = [r for r in rows if r["group_pair"] == group]
        per_group[group] = {m:float(np.mean([r["methods"][m][view]["error"][1:] for r in members]))
                            for m in METHODS}
    means = {m:float(np.mean([v[m] for v in per_group.values()])) for m in METHODS} if rows else {}
    return dict(n=len(rows), n_group_pairs=len(per_group), group_equal=means, by_group_pair=per_group)


def evaluate_sets(matching, thresholds):
    records = {}
    out = {}
    for key in ("primary_pairs","strict_pairs","group_disjoint_primary_pairs","group_disjoint_strict_pairs"):
        for pair in matching[key]:
            identity = (pair["a"],pair["b"])
            if identity not in records:
                records[identity] = score_pair(pair)
        rows = [records[(pair["a"],pair["b"])] for pair in matching[key]]
        out[key] = {view:dict(all_pairs=by_pair_group(rows,view),
                              hour_by_lead_specific_scale=summarize(rows,view,resolution()["analysis_thresholds_by_hour_pct"][view]),
                              hour_by_empirical_scale={str(f):summarize(rows,view,thresholds[view]*f)
                                                       for f in (.5,1.,1.5)}) for view in VIEWS}
    return list(records.values()), out


@lru_cache(maxsize=1)
def resolution():
    return read("resolution144.json")


def main():
    match = read("match_public144.json")
    thresholds = read("resolution144.json")["analysis_thresholds_pct"]
    result, summaries = evaluate_sets(match, thresholds)
    paths = [Path(__file__), *(HERE/name for name in ("match_public144.json","pair_fields144.json","resolution144.json"))]
    receipt = dict(protocol="A minus B in the order determined from public observables only. Every error is 100 "
                   "times L2 norm of the predicted minus true pair difference divided by the L2 norm of "
                   "the midpoint reference field at that lead. The equal-forecast comparator predicts zero "
                   "difference. A local win requires strictly smaller error than the matched public estimator. "
                   "Field uses the absolute xenon map; shape removes its spatial mean; evolution_shape first "
                   "subtracts the issue-time difference, then removes its mean; within_layer_evolution instead "
                   "removes each layer mean of that increment. Evolution is relative to each model's own issue "
                   "estimate. Hourly wins are paired descriptions, not independent trials. No thresholds select pairs.",
                   thresholds_pct=thresholds, case_order="native layer first, then assembly",
                   methods=METHODS, pairs=result, summaries=summaries,
                   source_sha256={p.name:digest(p) for p in paths})
    path = HERE/"contrast144.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(receipt,ensure_ascii=False,allow_nan=False,indent=2)+"\n",encoding="utf-8")
    tmp.replace(path)


if __name__ == "__main__":
    main()
