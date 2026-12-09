"""Compare geometrically nested virtual instrument coverage on archived REP900 trajectories."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import tempfile

os.environ.update(OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1")
from channel_choice137 import (
    CASES, FIXED, HERE, R, SEQUENCE, NativePhysics138, cohort_inputs, digest, features,
    fit_ridge, forecast, get_history, packed, rel, take, write_json,
)
from spatial_error136 import mean_squares, COMPONENTS
import numpy as np
import torch

CACHE = Path(tempfile.gettempdir())/"xesine_coverage139_v1.npz"
GEOM = R/"sensor_geometry136"
DEPTHS = ((4, 6), (14, 16), (24, 26))  # one-based, both ends included
LAYER_IDS = np.arange(9).reshape(3, 3) % 3 + np.array([3, 13, 23])[:, None]
EMPIRICAL = np.array([1.2229549005521778, .7563154436918268, .9446329898437039])/100
WHITE = {"white_025": .0025, "white_1": .01}
DRAW_COUNT = 4
CONFIGS = {f"{n}x3": (n, (0, 1, 2)) for n in (4, 8, 16, 32, 48)}
CONFIGS.update({"16x1": (16, (1,)), "zero": (0, ())})


def layer_weights():
    meta = json.loads((GEOM/"provenance136.json").read_bytes())["channels"]
    return np.asarray([next(c["weights"] for c in meta if c["layers"] == list(layers))
                       for layers in DEPTHS])


def project(q, weights):
    shape = q.reshape(*q.shape[:-1], 29, 157)
    return np.einsum("...dka,dk->...ad", shape[..., LAYER_IDS, :], weights)


def layout_order():
    doc = json.loads((GEOM/"geometry_mapping.json").read_bytes())
    cells = sorted(doc["assemblies"], key=lambda c: c["radial_channel_index_0"])
    np.testing.assert_array_equal([c["radial_channel_index_0"] for c in cells], np.arange(157))
    xy = np.array([c["cartesian_indices_0"] for c in cells])
    centered = xy - (xy.max(0)+xy.min(0))/2
    chosen = [int(np.argmin(np.linalg.norm(centered-target, axis=1)))
              for target in ((-3,-3),(3,-3),(-3,3),(3,3))]
    assert len(set(chosen)) == 4
    while len(chosen) < 48:
        nearest = np.sum((xy[:,None,:]-xy[chosen][None,:,:])**2, axis=2).min(1)
        chosen.append(int(np.argmax(nearest)))  # tied distances use native ascending assembly ID
    return np.asarray(chosen), cells


def fetch_coverage(ids, cache, host, weights):
    """Reduce read-only archived power to all 157 strings at three readout heights."""
    if not cache.is_file():
        code = """import hashlib, io, json, sys
from pathlib import Path
import numpy as np
ids, layer_ids, weights = SPEC
weights = np.array(weights); layer_ids = np.array(layer_ids)
root = Path('/home/researcher/rep900_database95_physical_r3')
manifest = (root/'manifest.json').read_bytes()
spec={r['id']:r for r in json.loads(manifest)['cases']}
levels, hashes, hours = [], [], []
for case in ids:
    raw=(root/'exports'/case/'trajectory.npz').read_bytes()
    hashes.append(hashlib.sha256(raw).hexdigest())
    with np.load(io.BytesIO(raw),allow_pickle=False) as t:
        times=t['time_h']; anchor=float(spec[case]['anchor_h']); hours.append(anchor)
        idx=[np.flatnonzero(np.isclose(times, x, rtol=0, atol=1e-8))[-1] for x in anchor+np.linspace(-8.,0.,17)]
        q=t['power'][idx].astype(float)
    q *= 4553 / q.sum(axis=-1,keepdims=True)
    s=q.reshape(17,29,157)
    levels.append(np.einsum('tdka,dk->tad',s[:,layer_ids,:],weights))
out=io.BytesIO()
np.savez_compressed(out, ids=ids, region_power=levels, raw_sha256=hashes, anchor_h=hours,
                    manifest_sha256=hashlib.sha256(manifest).hexdigest(), weights=weights)
sys.stdout.buffer.write(out.getvalue())
"""
        spec = (ids, LAYER_IDS.tolist(), weights.tolist())
        result = subprocess.run(["ssh","-T","-o","BatchMode=yes","-o","ConnectTimeout=12",host,"python3 -"],
                                input=code.replace("SPEC",repr(spec)).encode(), capture_output=True, check=True)
        with tempfile.NamedTemporaryFile(dir=cache.parent, delete=False, suffix=".npz") as f:
            f.write(result.stdout)
            temp=Path(f.name)
        try:
            temp.replace(cache)
        finally:
            temp.unlink(missing_ok=True)
    records = packed(cache)
    np.testing.assert_array_equal(records["ids"], ids)
    np.testing.assert_array_equal(records["weights"], weights)
    assert records["region_power"].shape == (len(ids),17,157,3)
    assert np.isfinite(records["region_power"]).all() and (records["region_power"] > 0).all()
    return records


def prepare_sources(cache=CACHE, host="grid"):
    names=set()
    for h in (0,1):
        dev = packed(SEQUENCE/f"L{h}"/"training_data.npz")
        names.update(dev["ids"][np.r_[dev["fit"],dev["selection"]]].tolist())
        names.update(packed(R/"load_holdout_response/input"/f"L{h}"/"outer_inputs.npz")["ids"].tolist())
    signals=packed(FIXED/"input/observations.npz")
    geometry=packed(GEOM/"geometry136.npz")["response_matrix"]
    order,cells=layout_order()
    records=fetch_coverage(sorted(names),cache,host,layer_weights())
    region=records["region_power"]
    old=take(signals,records["ids"],("history_abs_region_power",))["history_abs_region_power"]
    channels=json.loads((GEOM/"provenance136.json").read_bytes())["channels"]
    index={c["coordinate"]:j for j,c in enumerate(cells)}
    for c in channels:
        d=DEPTHS.index(tuple(c["layers"]))
        np.testing.assert_allclose(region[:,:,index[c["assembly"]],d], old[:,:,c["id"]], atol=3e-6,rtol=1e-6)
    return signals,geometry,order,records


def fold_data(held, signals, geometry, cachepack):
    folder = SEQUENCE/f"L{held}"
    dev = packed(folder/"training_data.npz")
    art = packed(folder/"artifacts.npz")
    model = NativePhysics138(art, packed(folder/"response.npz")).eval()
    fit, val = dev["fit"], dev["selection"]
    idx = np.r_[fit, val]
    np.testing.assert_array_equal(idx, np.arange(80))
    train = get_history(signals, art, geometry, dev["ids"][idx])
    train.update(fit=fit, selection=val)
    eq = project(art["eq_q"], layer_weights())
    def attach(data):
        q=take(cachepack,data["ids"],("region_power",))["region_power"]
        data["levels"]=q/eq[data["layout"],None]
    attach(train)
    cohorts, truths = {}, {}
    for cohort in ("archive", "variable"):
        data, truth=cohort_inputs(held,signals,art,geometry,cohort)
        assert set(train["group"]).isdisjoint(data["group"])
        if cohort == "archive":
            attach(data)
            with np.load(FIXED/"input/outer_truth.npz") as label:
                ix=take(label,data["ids"],("ix",))["ix"]
            truth=(ix[:,0],ix[:,1:])
        else:
            records=[]
            for cid in data["ids"]:
                with np.load(R/"variable_window/input"/cid/"trajectory.npz",allow_pickle=False) as raw:
                    idx=[np.flatnonzero(np.isclose(raw["time_h"], t, rtol=0,atol=1e-8))[-1]
                         for t in CASES[str(cid)]+np.linspace(-8.,0.,17)]
                    q=raw["power"][idx].astype(float)
                q *= 4553/q.sum(axis=-1,keepdims=True)
                records.append(project(q,layer_weights())/eq[held])
            data["levels"]=np.stack(records)
        cohorts[cohort],truths[cohort]=data,truth
    # Verify all 24 legacy channels in every fold including the four non-flat cases.
    _, cells=layout_order()
    loc={c["coordinate"]:j for j,c in enumerate(cells)}
    existing=json.loads((GEOM/"provenance136.json").read_bytes())["channels"]
    for data in (train,*cohorts.values()):
        for c in existing:
            d=DEPTHS.index(tuple(c["layers"]))
            np.testing.assert_allclose(data["levels"][:,:,loc[c["assembly"]],d]-1,
                                       data["all_obs"][:,:,c["id"]],rtol=2e-5,atol=3e-6)
    return art,model,train,cohorts,truths,dev


def local_scale(train,order_indices,depth):
    local=train["levels"][train["fit"]][:,:,order_indices,:][...,list(depth)]
    return local.mean(axis=(0,1)), np.maximum(local.std(axis=(0,1)),1e-7)


def normal_field(ids,draw):
    # Generate noise over the complete physical geometry to make nested budgets paired.
    result=[]
    for cid in ids:
        seed=int.from_bytes(hashlib.sha256(f"coverage139/{cid}/{draw}".encode()).digest()[:8],"little")
        result.append(np.random.default_rng(seed).standard_normal((17,157,3)))
    return np.stack(result)


def prepare_design(train,data,art,order_indices,depth,scenario="clean",draw=0):
    common=features(train,data,art,())
    if not len(order_indices):
        return common
    readings=data["levels"][:,:,order_indices,:][...,list(depth)].copy()
    if scenario in WHITE:
        noise=normal_field(data["ids"],draw)[:,:,order_indices,:][...,list(depth)]
        readings *= 1+WHITE[scenario]*noise
    elif scenario.startswith("empirical_"):
        sign={"empirical_plus":1,"empirical_minus":-1}[scenario]
        readings *= 1+sign*EMPIRICAL[list(depth)]
    elif scenario=="outage":
        # First physical assembly in the prespecified order stops updating for 2 h.
        readings[:,-4:,0,:]=readings[:,-5:-4,0,:]
    elif scenario!="clean":
        raise ValueError(scenario)
    mean,sd=local_scale(train,order_indices,depth)
    z=((readings-mean)/sd).reshape(len(readings),-1)
    return np.column_stack([z,common])


def evaluate(model,data,truth,coeff):
    initial,future=forecast(model,data,coeff=coeff)
    xe=future[:,:,1]; real=truth[1][:,:,1].astype(float)
    assert np.isfinite(xe).all() and (xe>0).all()
    parts=mean_squares(xe.reshape(-1,12,29,157),real.reshape(-1,12,29,157))
    errors=rel(xe,real)
    scale=np.max(real,axis=-1)
    peak=np.mean(100*np.abs(np.max(xe,axis=-1)-scale)/scale,axis=1)
    return np.column_stack((rel(initial[:,1],truth[0][:,1]),errors.mean(axis=1),parts,peak))


SCENARIOS={"clean":1,"white_025":DRAW_COUNT,"white_1":DRAW_COUNT,
           "outage":1,"empirical_minus":1,"empirical_plus":1}
NAMES=("initial_xe_pct","future_xe_pct","log_mse_total","log_mse_layer","log_mse_within","future_peak_error_pct")


def score_fold(held,sources):
    sensors,geom,order,cache=sources
    art,phy,train,cohorts,truths,dev=fold_data(held,sensors,geom,cache)
    idx=np.r_[train["fit"],train["selection"]]
    old=json.loads((HERE/"channel_choice137.json").read_bytes())
    baseline={r["case"]: r["scores"]["zero"] for r in old["cases"]}
    records,alphas=[],{}
    for key,(n,depth) in CONFIGS.items():
        train_x=prepare_design(train,train,art,order[:n],depth)
        predictor,fit=fit_ridge(train_x,dev["curr_standardized"][idx],train["fit"],train["selection"])
        alphas[key]=fit["alpha"]
        for cohort,data in cohorts.items():
            truth=truths[cohort]
            for scenario,draws in SCENARIOS.items():
                all_draw=[]
                for draw in range(draws):
                    if n==0 and scenario!="clean":
                        outcome=clean_zero
                    else:
                        design=prepare_design(train,data,art,order[:n],depth,scenario,draw)
                        outcome=evaluate(phy,data,truth,predictor(design))
                        if n==0:
                            clean_zero=outcome
                            for i,cid in enumerate(data["ids"]):
                                np.testing.assert_allclose(outcome[i,1],baseline[cid]["future_xe_pct"],rtol=2e-5,atol=2e-6)
                    for i,cid in enumerate(data["ids"]):
                        records.append(dict(case=str(cid),group=str(data["group"][i]),held=held,cohort=cohort,
                                            design=key,scenario=scenario,draw=draw,scores=outcome[i].tolist()))
        print("completed",held,key,flush=True)
    return records,{"alpha":alphas,"fit_ids":train["ids"][train["fit"]].tolist(),
                    "selection_ids":train["ids"][train["selection"]].tolist()}


def summaries(rows):
    summary={}
    for cohort in ("archive","variable"):
        methods={}
        for config in CONFIGS:
            conditions={}
            for scenario in SCENARIOS:
                selected=[r for r in rows if r["cohort"]==cohort and r["design"]==config and r["scenario"]==scenario]
                groups=sorted({r["group"] for r in selected})
                grouped={g:np.mean([r["scores"] for r in selected if r["group"]==g],axis=0) for g in groups}
                pooled=np.mean(list(grouped.values()),axis=0)
                conditions[scenario]={"future_xe_pct":float(pooled[1]),"initial_xe_pct":float(pooled[0]),
                    "rms_log_within_pct":float(np.sqrt(pooled[4])),"rms_log_layer_pct":float(np.sqrt(pooled[3])),
                    "peak_abs_rel_pct":float(pooled[5]),"group_future_xe_pct":{g:float(v[1]) for g,v in grouped.items()},
                    "per_draw_mean_future_xe_pct":[float(np.mean([r["scores"][1] for r in selected if r["draw"]==k]))
                                                     for k in range(SCENARIOS[scenario])]}
            methods[config]=conditions
        summary[cohort]=methods
    return summary


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--cache",type=Path,default=CACHE)
    cli.add_argument("--host",default="grid")
    args=cli.parse_args()
    torch.set_num_threads(1)
    sources=prepare_sources(args.cache,args.host)
    rows, folds=[],{}
    for held in (0,1):
        records,fold=score_fold(held,sources)
        rows.extend(records); folds[str(held)]=fold
    order,cells=layout_order()
    raw=sources[-1]
    xy=np.array([c["cartesian_indices_0"] for c in cells])
    center=(xy.min(0)+xy.max(0))/2
    orbits={str(n):len({tuple(sorted(np.abs(xy[i]-center))) for i in order[:n]}) for n in (4,8,16,32,48)}
    files=[Path(__file__), HERE/"channel_choice137.py", HERE/"channel_choice137.json", HERE/"spatial_error136.py",
           GEOM/"geometry_mapping.json",GEOM/"geometry136.npz",GEOM/"provenance136.json",
           FIXED/"input/observations.npz", FIXED/"input/outer_truth.npz", FIXED/"datasets.py",
           FIXED/"baseline_experiment.py",R/"variable_window/run.py",R/"sequence_encoder_pilot/run_pilot.py",
           R/"sensor_physics137/model137.py",R/"sensor_physics137/model138.py"]
    for h in (0,1):
        files.extend(SEQUENCE/f"L{h}"/n for n in ("artifacts.npz","response.npz","training_data.npz"))
        files.append(R/"load_holdout_response/input"/f"L{h}"/"outer_inputs.npz")
    for cid in CASES:
        files.extend(R/"variable_window/input"/cid/n for n in ("trajectory.npz","audit.json",cid.split("_")[0]+".json"))
    report={"layout_rule":"Start with the four positions at (+/-3,+/-3) assembly pitches from center in recorded order; add the unused fuel assembly farthest from its nearest selected position. Ties use smallest native assembly index. Layout and layer ranges fixed before forecasts; no test labels used.",
            "ordered_assemblies":[cells[i]["coordinate"] for i in order],"native_indices":order.tolist(),
            "square_symmetry_orbit_count":orbits,"depth_bands_one_based_inclusive":DEPTHS,"layer_weights":layer_weights().tolist(),
            "budget_note":"Each simultaneous readout is one fixed three-layer regional power average, not a physical detector. 16x1 uses middle band only; 16x3 uses all three at the same sites. Local readings are normalized by the instantaneous simulated core mean and the layout-specific equilibrium local shape, then fit-scaled.",
            "perturbations":"All perturbations restricted to 17 pre-issue reports. Independent zero-mean Gaussian fractional gains of sigma .0025 or .01 on strictly positive local levels (1+r), applied before fit-feature normalization; four case-hashed paired realizations. Single-string outage: the first listed assembly's last four half-hour reports replaced by its last actual reading, no warning channel. The ± empirical patterns use the same three deterministic depth-dependent gains at every site and time. Boron, historical global load and future prescribed load stay exact. Clean-trained Ridge: test-only corruption.",
            "BEAVRS_relative_gain_vector":EMPIRICAL.tolist(),"BEAVRS_note":"Transferred half-difference divided by mean of two real BEAVRS HZP J10 detector-4 scans (background and scan power corrected, before axial realignment); both signs. One scan-pair difference, not a statistical noise model for REP900.",
            "score_columns":NAMES,"score_definition":"Rows store clean-physics initial error, future 1..12 mean Xe relative field L2 %, mean squared 100 log(pred/ref) and layer decomposition, and peak concentration absolute relative error %. Summary: means over paired draws/cases within each operation family, then equal-weight families; square root after pooling log MSE.",
            "train":"Each layout-held fold uses the original 64 fit / 16 selection split and Ridge penalty search, predicting the original 12 standardized inventory coordinates. Both the physics closure and forecast entry point are identical to 137.",
            "folds":folds,"configs":CONFIGS,"scenario_draws":SCENARIOS,"summary":summaries(rows),"rows":rows,
            "archive_cache_sha256":digest(args.cache),"archive_manifest_sha256":str(raw["manifest_sha256"]),
            "archive_trajectory_sha256":dict(zip(raw["ids"].tolist(),raw["raw_sha256"].tolist())),
            "source_sha256":{p.relative_to(R.parent).as_posix():digest(p) for p in files}}
    write_json(HERE/"coverage139.json",report)
    for cohort,items in report["summary"].items():
        print(cohort,{key:[round(v["future_xe_pct"],4) for v in results.values()] for key,results in items.items()})


if __name__=="__main__":
    main()
