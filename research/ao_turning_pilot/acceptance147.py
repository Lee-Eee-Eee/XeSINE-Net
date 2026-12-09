"""Replay the frozen public forecast from observations and the declared plan, then score it."""
import json
import os
from pathlib import Path
import platform
from time import perf_counter_ns

os.environ.update(OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1")

import numpy as np
import torch

from archive_window141 import schedule_at
from contrast144 import HERE, checked_path, digest
from forecast147 import CFCS, forecast
from location_transfer143 import match_sites, matched_noise
from match_public144 import native_schedule
from scan_transfer141 import CACHE as READOUTS, IDS as RELOCATED_IDS, native_histories
from subhour_reference146 import NATIVE, profile_path

ENTRY_SHA = digest(HERE / "forecast147.py")


def read(filename):
    return json.loads((HERE / filename).read_bytes())


def request_for(row, pack, query):
    cid = row["case"]
    cfg_path = profile_path(cid)
    assert digest(cfg_path) == row["provenance"]["profile_sha256"]
    cfg = json.loads(cfg_path.read_bytes())
    issue = row["issue_native_clock_h"]
    segments = native_schedule(cfg, issue, 0, 12)
    terminal = schedule_at(cfg, issue + 12)
    np.testing.assert_allclose(pack["end_load"][-1], terminal, rtol=0, atol=1e-12)
    history = dict(time_h=pack["history_time_h"], boron_ppm=pack["history_boron"],
                   load_fraction=pack["history_load"], regional_power=pack["history_regional_power"],
                   assemblies=pack["assemblies"].tolist())
    return dict(layout=row["layout"], case_id=cid, estimator="spatial_gru", history=history,
                plan=dict(segments=segments, terminal_load_fraction=terminal), query_h=query.tolist())


def public_fields(request, physics_only, **mode):
    product = forecast(request, physics_only=physics_only, **mode)
    query = np.array(request["query_h"])
    np.testing.assert_array_equal(product["lead_h"], query)
    names = ("iodine135_atoms_cm3", "xenon135_atoms_cm3", "power_relative_to_core_mean")
    a = np.stack([np.asarray(product[k]).reshape(len(query), 4553) for k in names], axis=1)
    assert np.isfinite(a).all() and np.min(a) > 0
    a[:, :2] /= 1e24
    np.testing.assert_allclose(a[:, 2].mean(axis=1), 1., rtol=0, atol=2e-6)
    return a


def errors(pred, truth):
    return 100*np.linalg.norm(pred-truth, axis=-1)/np.linalg.norm(truth, axis=-1)


def metrics(pred, truth):
    """Mean over queried frames. For an exact tie, argmax selects the first native index."""
    names = ("I_pct", "Xe_pct", "q_pct")
    result = dict(zip(names, errors(pred, truth).mean(axis=0).tolist(), strict=False))
    for k,name in [(1,"Xe"), (2,"q")]:
        if k < pred.shape[1]:
            layer = lambda a: np.argmax(a[:, k], axis=-1)//157
            result[name+"_hot_layer_accuracy"] = float((layer(pred)==layer(truth)).mean())
    return result


def summarize(records, horizon):
    rows = [x for x in records if x.get(horizon)]
    if not rows:
        return {}
    groups = sorted({x["group"] for x in rows})
    by_method = {}
    for method in rows[0][horizon]:
        keys = rows[0][horizon][method]
        by_group = {g:{k:float(np.mean([r[horizon][method][k] for r in rows if r["group"]==g]))
                       for k in keys} for g in groups}
        by_method[method] = dict(
            case_equal={k:float(np.mean([r[horizon][method][k] for r in rows])) for k in keys},
            group_equal={k:float(np.mean([v[k] for v in by_group.values()])) for k in keys},
            by_history_group=by_group)
    record = dict(windows=len(rows), groups=len(groups), methods=by_method)
    if "physical" in by_method and "cfc" in by_method:
        keys = [k for k in rows[0][horizon]["physical"] if k.endswith("_pct")]
        record["cases_cfc_error_below_physical"] = {k:sum(r[horizon]["cfc"][k]<r[horizon]["physical"][k]
                                                          for r in rows) for k in keys}
        record["groups_cfc_error_below_physical"] = {k:sum(by_method["cfc"]["by_history_group"][g][k] <
            by_method["physical"]["by_history_group"][g][k] for g in groups) for k in keys}
    if "ridge_cfc" in by_method:
        keys = [k for k in rows[0][horizon]["ridge_physical"] if k.endswith("_pct")]
        record["cases_fixed_cfc_error_below_fixed_physical"]={k:sum(
            r[horizon]["ridge_cfc"][k]<r[horizon]["ridge_physical"][k] for r in rows) for k in keys}
        record["groups_fixed_cfc_error_below_fixed_physical"]={k:sum(
            by_method["ridge_cfc"]["by_history_group"][g][k]<by_method["ridge_physical"]["by_history_group"][g][k]
            for g in groups) for k in keys}
    return record


def evaluate(request, pack, native, truths, old=True):
    query = np.asarray(request["query_h"])
    hourly = np.isclose(query, np.round(query), atol=1e-10, rtol=0)
    np.testing.assert_array_equal(query[hourly], np.arange(13))
    raw = {"physical":public_fields(request, True), "cfc":public_fields(request, False)}
    np.testing.assert_allclose(raw["cfc"][0], raw["physical"][0], rtol=1e-13)
    if old:
        raw["ridge_physical"] = public_fields(request, True, fixed_scan_ridge=True)
        raw["ridge_cfc"] = public_fields(request, False, fixed_scan_cfc=True)
        np.testing.assert_allclose(raw["ridge_physical"][0,:2],pack["ridge_local"][0,:2],rtol=1e-12,atol=0)
        np.testing.assert_array_equal(raw["ridge_physical"][0], raw["ridge_cfc"][0])
    at_hour = {k:v[hourly][1:] for k,v in raw.items()}
    if old:
        np.testing.assert_allclose(raw["physical"][0,:2], pack["gru_local"][0,:2], rtol=1e-12, atol=0)
        at_hour.update(archived_gru_hour_physics=pack["gru_local"][1:],
                       archived_ridge_hour_physics=pack["ridge_local"][1:])
    record = dict(hourly={k:metrics(v, truths[1:]) for k,v in at_hour.items()})
    if (~hourly).any():
        np.testing.assert_allclose(native[hourly], truths[:,:2], atol=0, rtol=1e-7)
        record["noninteger"] = {k:metrics(v[~hourly,:2], native[~hourly]) for k,v in raw.items()}
        request_hourly = dict(request, query_h=list(range(13)))
        for k, physical in [("cfc",False), ("physical",True)]:
            other = public_fields(request_hourly, physical)
            np.testing.assert_allclose(other, raw[k][hourly], rtol=5e-13, atol=0)
        if old:
            other = public_fields(request_hourly, False, fixed_scan_cfc=True)
            np.testing.assert_allclose(other,raw["ridge_cfc"][hourly],rtol=5e-13,atol=0)
    return record


def cpu_name():
    if platform.system()=="Windows":
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            return winreg.QueryValueEx(key,"ProcessorNameString")[0].strip()
    return platform.processor() or platform.machine()


def latency(request):
    # Use the full public entry for both, including observation processing and unit conversion.
    modes={"physical":{"physics_only":True}, "cfc":{}, "ridge_physical":{"fixed_scan_ridge":True,"physics_only":True},
           "ridge_cfc":{"fixed_scan_cfc":True}}
    labels=list(modes)
    for _ in range(5):
        for kwargs in modes.values():
            forecast(request, **kwargs)
    samples = {k:[] for k in modes}
    # Each mode occupies each order position equally often; every directed pair occurs in the cycle.
    orders=((0,1,3,2), (1,2,0,3), (2,3,1,0), (3,0,2,1))
    for i in range(32):
        for idx in orders[i%4]:
            name=labels[idx]
            start = perf_counter_ns()
            output = forecast(request, **modes[name])
            elapsed_ms = (perf_counter_ns()-start)/1e6
            assert np.asarray(output["power_relative_to_core_mean"]).shape == (13,29,157)
            samples[name].append(elapsed_ms)
    return dict(cpu=cpu_name(), python=platform.python_version(), torch=torch.__version__,
                threads=torch.get_num_threads(), interop_threads=torch.get_num_interop_threads(),
                clock="perf_counter_ns", ms={k:dict(zip(("p25","median","p75"),np.percentile(v,[25,50,75]).tolist()))
                                             for k,v in samples.items()},
                raw_ms=samples, case=request["case_id"], query_h=request["query_h"],
                scope="32 calls per mode in balanced interleaved orders, after 5 warm calls per mode. In-memory request with 17 public history frames through the indicated observer, declared 12h plan and returned full I/X/q arrays. Excludes model loading, disk IO, scoring and serialization.")


def run():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    archive = {r["case"]:r for r in read("archive_window141.json")["cases"]}
    panel = read("pair_fields144.json")["cases"]
    frozen = read("rollout_cell146.json")
    fixed_fits = read("fixed_cell147.json")["fits"]
    selected = []
    fixed_selected = []
    for held in (0,1):
        candidates = [r for r in frozen["fits"] if r["held"]==held and r["kind"]=="cfc"]
        best = min(candidates, key=lambda r:r["selection_xe_nonzero"])
        assert best["seed"]==14601 and not best["select_zero"] and best["sha256"]==CFCS[held]
        selected.append({k:best[k] for k in ("held","seed","selected_nonzero_epoch","selection_xe_nonzero",
                                              "selection_xe_zero","weights","sha256")})
        best = min(fixed_fits[str(held)].values(), key=lambda r:r["selection_xe_nonzero"])
        assert best["seed"]==(14601,14602)[held] and not best["select_zero"]
        assert best["sha256"]==digest(HERE/best["weights"])
        fixed_selected.append({k:best[k] for k in selected[-1]})
    assert READOUTS.is_file()
    old_loc = read("location_transfer143.json")
    assert digest(READOUTS) == old_loc["source_sha256"][READOUTS.name]
    history = native_histories("grid",{c:archive[c] for c in RELOCATED_IDS})
    orig_sites,new_sites,cells = match_sites()
    original, relocated = [], []
    timed_request = None
    for item in panel:
        cid = item["case"]
        row = archive[cid]
        case_tags = dict(case=cid, group=row["group"], layout=row["layout"])
        with np.load(checked_path(cid),allow_pickle=False) as pack, np.load(NATIVE/f"{cid}.npz") as ref:
            assert str(ref["source_sha256"]) == row["provenance"]["trajectory_sha256"]
            truth, native, times = pack["reference"], ref["ix"].astype(float), ref["time_h"]
            req = request_for(row,pack,times)
            record = evaluate(req,pack,native,truth)
            original.append(dict(**case_tags, query_h=times.tolist(), **record))
            if cid in RELOCATED_IDS:
                j=RELOCATED_IDS.index(cid)
                original_measured=matched_noise(cid,history["region_power"][j],orig_sites,orig_sites)
                np.testing.assert_allclose(req["history"]["regional_power"],original_measured,equal_nan=True,rtol=2e-12)
                measured=matched_noise(cid,history["region_power"][j],new_sites,orig_sites)
                names=[cells[i]["coordinate"] for i in new_sites]
                req_new=dict(req,history=dict(req["history"],regional_power=measured,assemblies=names))
                if cid=="F008_L0":
                    incomplete=np.isfinite(req["history"]["regional_power"])
                    incomplete[0]=False
                    req_masked=dict(req,history=dict(req["history"],valid_mask=incomplete))
                    for unsupported in (req_new,req_masked):
                        try:
                            forecast(unsupported, fixed_scan_cfc=True)
                        except ValueError:
                            pass
                        else:
                            raise AssertionError("Fixed-scan CfC accepted a relocated or interrupted scan")
                relocated.append(dict(**case_tags,**evaluate(req_new,pack,native,truth,old=False)))
            if cid=="F008_L0":
                timed_request = dict(req, query_h=list(range(13)))
    assert len(original)==52 and len(relocated)==16
    paired_old = [r for r in original if r["case"] in RELOCATED_IDS]
    paired_equal=[]
    for prev,after in zip(sorted(paired_old,key=lambda v:v["case"]),sorted(relocated,key=lambda v:v["case"]),strict=True):
        assert prev["case"]==after["case"]
        paired=dict(case=prev["case"],group=prev["group"])
        for horizon in ("hourly","noninteger"):
            if horizon not in after: continue
            paired[horizon]={m:{k:float((v+prev[horizon][m][k])/2) for k,v in values.items()}
                             for m,values in after[horizon].items()}
        paired_equal.append(paired)
    def summaries(rows):
        return {h:summarize(rows,h) for h in ("hourly","noninteger")}
    weights = [HERE/r["weights"] for r in selected+fixed_selected]
    receipt = dict(
        design="Frozen 14601 CfC chosen in both folds using 16 existing selection windows per fold. Frozen GRU estimates the initial inventory from the same 276 causal readouts on each window. Each dynamic mode uses the same native physical closure and the declared future plan. Hourly q is normalized spatial power. Relative errors are 100*L2(pred-truth)/L2(truth) over 4553 nodes. Hot layer is the axial layer containing the native global maximum; scores use the same 29-layer convention for predicted and reference fields.",
        score_weighting="First average native frames within each window. Case-equal weights windows equally; group-equal first averages within each labeled history, then weights those groups equally. Paired combined gives old and relocated sites equal weight within each of the same 16 windows.",
        relocation="Use stage 143's 16 geometrically matched sites outside all 48 observer training-input sites. Retrieve actual simulated power on those 16 sites from archived trajectories and apply the same slot-paired 0.25% independent multiplicative Gaussian draw as at the old positions. Equilibrium and coordinates are site-specific; preprocessing uses each new site's mean and deviation from full-field histories of the 64 fitting cases. These are simulator calibrations. No external detector measurements or recalibration to the 16 test windows.",
        development_selection=dict(spatial_observer=selected,fixed_scan=fixed_selected), weights_sha256={p.name:digest(p) for p in weights},
        fixed_branch="Fixed Ridge observation geometry; separate CfC residuals selected on each fold's 16 selection cases. Scored only at the original scan on 52 hourly and 12 native off-hour windows. Public fixed CfC rejected relocated positions and a missing scheduled readout in F008_L0.",
        physics_sha256={f"L{fold}/{name}":digest(HERE.parent/"sequence_encoder_pilot"/"input"/f"L{fold}"/name)
                        for fold in (0,1) for name in ("artifacts.npz","response.npz")},
        source_sha256={k:digest(HERE/k) for k in ("acceptance147.py","forecast147.py","runtime147.py","rollout_cell146.json","fixed_cell147.json",
             "subhour_reference146.json","location_transfer143.json","pair_fields144.json","archive_window141.json",
             "observer142_L0.pt","observer142_L1.pt","observer142_scalers.npz","network_scalers141.npz","scan_weights141.npz")},
        all_original=summaries(original),matched_original=summaries(paired_old),matched_relocated=summaries(relocated),
        matched_equal_sites=summaries(paired_equal),cases=original,relocated_cases=relocated,
        clock_check="On all eligible original and relocated windows, adding native off-hour requests preserved common hourly fields to a relative tolerance of 5e-13.",
        latency=latency(timed_request))
    assert ENTRY_SHA==receipt["source_sha256"]["forecast147.py"]==digest(HERE/"forecast147.py")
    path=HERE/"acceptance147.json"
    tmp=path.with_suffix(".partial")
    tmp.write_text(json.dumps(receipt,indent=2,ensure_ascii=False,allow_nan=False)+"\n",encoding="utf8")
    tmp.replace(path)
    print(json.dumps({h:{m:v["group_equal"] for m,v in d["methods"].items()} for h,d in receipt["all_original"].items()}))
    print(json.dumps(receipt["latency"]["ms"]))


if __name__=="__main__":
    run()
