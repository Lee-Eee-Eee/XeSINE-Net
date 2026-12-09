"""Score continuous free forecasts from frozen GRU starts against archived DONJON fields."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
import torch

from spatial_signal139 import HERE, R, digest, geometry
from radial_forecast139 import contrast

sys.path.insert(0, str(R/"sensor_physics137"))
from model138 import NativePhysics138


TEMP = Path(tempfile.gettempdir())
SOURCE = TEMP/"xesine_native_truth141"
INITIAL = TEMP/"xesine_initial141"/"by_case"
OUTPUT = TEMP/"xesine_field_forecasts141"
METRICS = ("i_field_pct","xe_field_pct","q_field_pct","xe_peak_abs_pct",
           "xe_hot_layer_correct_fraction","xe_hot_layer_abs_error_layers",
           "q_inner_outer_abs_pp","xe_inner_outer_abs_pp","power_axial_offset_abs_pp",
           "xe_within_layer_log_rms_pct","q_within_layer_log_rms_pct")
METHODS = ("gru","true_initial","persistence")


def load_frozen_model(held):
    if held not in (0,1):
        raise ValueError("Expected frozen fold 0 or 1.")
    folder = R/"sequence_encoder_pilot/input"/f"L{held}"
    hashes = json.loads((folder/"manifest.json").read_bytes())["sources"]
    for name in ("artifacts","response"):
        if digest(folder/f"{name}.npz") != hashes[name]["sha256"]:
            raise ValueError(f"Frozen model digest mismatch: fold {held}, {name}")
    with np.load(folder/"artifacts.npz") as art, np.load(folder/"response.npz") as response:
        return NativePhysics138(art,response).eval()


@torch.no_grad()
def compute_forecast(model, initial_ix, end_load, interval_load, layout, issue_load):
    """Use only the initial I/X and known thermal-load plan. Output [0..H,I/X/q,4553].

    Power q is the spatial shape normalized to unit core mean each hour. The load
    inputs use a fraction of rated thermal power. The same native-response closure
    and two half-hour updates per hour are used by the original 12h entry point.
    """
    ix = torch.as_tensor(initial_ix, dtype=torch.float64)
    ends = torch.as_tensor(end_load, dtype=torch.float64)
    means = torch.as_tensor(interval_load, dtype=torch.float64)
    if ix.shape!=(2,4553) or ends.ndim!=1 or means.shape!=ends.shape or not len(ends):
        raise ValueError("Need one (2,4553) starting state and equal positive-length hourly load sequences.")
    layout_number = int(layout)
    if layout_number != layout or not 0 <= layout_number < len(model.eq_ix):
        raise ValueError("Invalid core layout.")
    loc = torch.tensor(layout_number,dtype=torch.long)
    at_origin = torch.as_tensor(issue_load,dtype=torch.float64)
    if at_origin.ndim != 0:
        raise ValueError("Issue load must be scalar.")
    for x in (ix, ends, means, at_origin):
        if not torch.isfinite(x).all() or not (x > 0).all():
            raise ValueError("Inventory and relative power must be finite and positive.")
    q,_,_,_ = model.closure(ix,at_origin,loc)
    result = [torch.cat([ix,q[None]])]
    for p,avg in zip(ends,means,strict=True):
        ix=model.advance(ix,avg,avg,loc,.5)
        ix=model.advance(ix,avg,avg,loc,.5)
        q,_,_,_=model.closure(ix,p,loc)
        result.append(torch.cat([ix,q[None]]))
    out=torch.stack(result).cpu().numpy()
    if not np.isfinite(out).all() or np.any(out<=0):
        raise ArithmeticError("Nonfinite or nonpositive forecast field.")
    return out


def diagnostics(field, weights, ao):
    xe=field[:,1]
    return np.column_stack((xe.max(axis=-1), xe.argmax(axis=-1)//157+1,
                            contrast(field[:,2],weights), contrast(xe,weights),
                            100*(field[:,2]@ao)/field[:,2].sum(axis=-1)))


def evaluate(field, truth, truth_diag, weights, ao):
    d=diagnostics(field,weights,ao)
    relative=100*np.linalg.norm(field-truth,axis=-1)/np.linalg.norm(truth,axis=-1)
    spatial=100*np.log(field[:,1:]/truth[:,1:]).reshape(len(field),2,29,157)
    within=np.sqrt(np.mean((spatial-spatial.mean(axis=-1,keepdims=True))**2,axis=(-2,-1)))
    return np.column_stack((relative,100*np.abs(d[:,0]/truth_diag[:,0]-1),
                            d[:,1]==truth_diag[:,1],np.abs(d[:,1]-truth_diag[:,1]),
                            np.abs(d[:,2:]-truth_diag[:,2:]),within))


def verify_old_12h(model, initial, plan, average, layout, prediction):
    with torch.no_grad():
        old=model.forecast(torch.as_tensor(initial,dtype=torch.float64),
                           torch.as_tensor(plan[:12],dtype=torch.float64),
                           torch.as_tensor(average[:12],dtype=torch.float64),torch.tensor(layout)).numpy()
    np.testing.assert_array_equal(old,prediction[1:13])


def save_pack(path, fields):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(".partial")
    with temp.open("wb") as stream:
        np.savez(stream,**fields)
    temp.replace(path)


def run_case(cid, source, initial, output, models, group, weights, ao):
    source_file=source/f"{cid}.npz"
    start_file=initial/f"{cid}.npz"
    # Forecasts from the GRU only receive its original estimated state and the
    # prescribed loads. Open full reference fields for scoring afterwards.
    with np.load(source_file,allow_pickle=False) as data, np.load(start_file,allow_pickle=False) as initial_pack:
        assert str(data["case_id"].item())==cid
        cohort=str(data["cohort"].item())
        if cid.startswith("F"):
            assert str(data["group"].item())==group
        origin=float(data["history_load"][-1])
        time=data["time_h"].astype(float)
        anchor=float(data["anchor_h"])
        layout,held=int(data["layout"]),int(data["held"])
        ends,averages=(data[k].astype(float) for k in ("future_power","future_interval_power"))
        seeds=initial_pack["seeds"].tolist()
        estimates=initial_pack["issue_ix"].astype(float)
        assert int(initial_pack["layout"])==layout and int(initial_pack["held"])==held
        assert float(initial_pack["anchor_h"])==anchor and len(seeds)==len(set(seeds))==len(estimates)
    np.testing.assert_array_equal(time,np.arange(len(ends)+1))
    assert len(time)>=13 and len(averages)==len(ends)
    model=models[held]
    predicted={f"gru_seed{seed}":compute_forecast(model,start,ends,averages,layout,origin)
               for seed,start in zip(seeds,estimates,strict=True)}
    for seed,start in zip(seeds,estimates,strict=True):
        verify_old_12h(model,start,ends,averages,layout,predicted[f"gru_seed{seed}"])
    with np.load(source_file,allow_pickle=False) as data:
        truth=np.concatenate([data["ix"].astype(float),data["q"].astype(float)[:,None]],axis=1)
    assert truth.shape==(len(time),3,4553) and np.all(np.isfinite(truth)) and np.all(truth>0)
    np.testing.assert_allclose(truth[:,2].mean(-1),1,rtol=0,atol=2e-6)
    true_start=compute_forecast(model,truth[0,:2],ends,averages,layout,origin)
    verify_old_12h(model,truth[0,:2],ends,averages,layout,true_start)
    persistence=np.broadcast_to(truth[0],truth.shape)
    if cid=="N02_L2" and len(time)==73:
        with np.load(HERE/"long_fields135.npz",allow_pickle=False) as old:
            for k,name in enumerate(("i","xe","q")):
                np.testing.assert_allclose(old[name+"_ref"].reshape(len(time),4553),truth[:,k],rtol=1e-7,atol=0)
                np.testing.assert_allclose(old[name+"_pred"].reshape(len(time),4553),true_start[:,k],rtol=1e-7,atol=0)
    ref_diag=diagnostics(truth,weights,ao)
    reference_xe=truth[:,1]
    eq_xe=model.eq_ix[layout,1].cpu().numpy()
    distance_eq=100*np.linalg.norm(reference_xe-eq_xe,axis=-1)/np.linalg.norm(eq_xe)
    change=100*np.linalg.norm(np.diff(reference_xe,axis=0),axis=-1)/np.linalg.norm(reference_xe[1:],axis=-1)
    per_method={k:evaluate(v,truth,ref_diag,weights,ao) for k,v in predicted.items()}
    seed_scores=[per_method[k] for k in predicted]
    per_method.update(gru=np.mean(seed_scores,axis=0),true_initial=evaluate(true_start,truth,ref_diag,weights,ao),
                      persistence=evaluate(persistence,truth,ref_diag,weights,ao))
    output_path=output/f"{cid}.npz"
    save_pack(output_path,dict(time_h=time,reference=truth,true_initial=true_start,persistence_origin=truth[0],
                               seeds=seeds,layout=layout,held=held,anchor_h=anchor,end_load=ends,issue_load=origin,
                               interval_load=averages,**predicted))
    return dict(case=cid,group=group,source_cohort=cohort,layout=layout,held=held,anchor_h=anchor,max_lead_h=int(time[-1]),seeds=seeds,
                relative_h=time.tolist(),reference_diagnostics=ref_diag.tolist(),
                reference_xe_distance_to_full_power_equilibrium_pct=distance_eq.tolist(),
                reference_xe_change_from_previous_hour_pct=change.tolist(),
                metrics_by_lead={k:v.tolist() for k,v in per_method.items()},
                source_sha256=digest(source_file),initial_sha256=digest(start_file),fields_sha256=digest(output_path))


def stage_average(rows, hours):
    """Average per lead, per case and trained seed, then equally across history groups."""
    use=[r for r in rows if r["max_lead_h"]>=max(hours)]
    if not use:
        return None
    grouped=defaultdict(list)
    for r in use:
        grouped[r["group"]].append(r)
    scores={}
    for method in METHODS:
        averages=[np.mean([np.asarray(v["metrics_by_lead"][method])[hours].mean(axis=0) for v in group],axis=0)
                  for group in grouped.values()]
        scores[method]=dict(zip(METRICS,np.mean(averages,axis=0).tolist(),strict=True))
    def average_reference(key, index):
        return float(np.mean([np.mean([np.asarray(v[key])[index].mean() for v in group]) for group in grouped.values()]))
    distance=average_reference("reference_xe_distance_to_full_power_equilibrium_pct",hours)
    change=None if min(hours)==0 else average_reference("reference_xe_change_from_previous_hour_pct",np.asarray(hours)-1)
    return dict(n_cases=len(use),n_groups=len(grouped),methods=scores,reference_xe_distance_to_equilibrium_pct=distance,
                reference_xe_hourly_change_pct=change)


def summarize(rows):
    horizon=max(r["max_lead_h"] for r in rows)
    stages=((0,0),(1,3),(4,6),(7,12),(1,12),(13,24),(25,28),(25,48),(49,72),(1,24),(1,28),(1,72))
    return dict(ids=[r["case"] for r in rows],
                by_hour={str(h):stage_average(rows,[h]) for h in range(horizon+1)},
                by_stage={f"{lo}-{hi}":stage_average(rows,list(range(lo,hi+1))) for lo,hi in stages if hi<=horizon})


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source",type=Path,default=SOURCE)
    cli.add_argument("--initial",type=Path,default=INITIAL)
    cli.add_argument("--fields",type=Path,default=OUTPUT)
    cli.add_argument("--out",type=Path,default=HERE/"field_forecast141.json")
    cli.add_argument("--ids",nargs="+",help="Explicit test subset; default requires complete registered windows.")
    args=cli.parse_args()
    torch.set_num_threads(1)
    old_reference=R/"fixed_observation/input/outer_truth.npz"
    with np.load(old_reference,allow_pickle=False) as old:
        groups=dict(zip(old["ids"].tolist(),old["group"].tolist(),strict=True))
    old_ids=set(groups)
    transfer_ids=[f"F{idx:03d}_L{layout}" for idx in (8,9,32,33,52,53,54,55) for layout in (0,1)]
    for cid in transfer_ids:
        if args.ids and cid not in args.ids:
            continue
        with np.load(args.source/f"{cid}.npz",allow_pickle=False) as source:
            groups[cid]=str(source["group"].item())
    for cid in ("N00_L0","N01_L1","N04_L0","N05_L1","N02_L2","N02_L2_original","S01_L0"):
        groups[cid]=cid.split("_")[0]
    ids=args.ids or list(groups)
    assert len(set(ids))==len(ids) and set(ids)<=set(groups)
    models={fold:load_frozen_model(fold) for fold in (0,1)}
    weights,radial_def=geometry()
    geometry_file=R/"sensor_geometry136/geometry136.npz"
    with np.load(geometry_file) as geo:
        ao=geo["ao_weights"]
    rows=[run_case(cid,args.source,args.initial,args.fields,models,groups[cid],weights,ao) for cid in ids]
    cohorts={"archive_full_power_32":[r for r in rows if r["case"] in old_ids],
             "transfer_variable_8":[r for r in rows if r["source_cohort"]=="transfer_variable"],
             "transfer_flat_8":[r for r in rows if r["source_cohort"]=="transfer_flat"],
             "variable_load_4":[r for r in rows if r["case"] in ("N00_L0","N01_L1","N04_L0","N05_L1")],
             "same_history_n02_earlier_issue":[r for r in rows if r["case"]=="N02_L2_original"],
             "long_s01":[r for r in rows if r["case"]=="S01_L0"],
             "long_n02":[r for r in rows if r["case"]=="N02_L2"]}
    files=[Path(__file__),R/"sensor_physics137/model137.py",R/"sensor_physics137/model138.py",
           HERE/"radial_forecast139.py",HERE/"spatial_signal139.py",HERE/"network_start141.py",HERE/"archive_window141.py",geometry_file,
           R/"sensor_geometry136/geometry_mapping.json",old_reference]
    for held in models:
        files.extend(R/"sequence_encoder_pilot/input"/f"L{held}"/n for n in ("manifest.json","artifacts.npz","response.npz"))
    receipt=dict(protocol={"forecast":"Frozen per-fold GRU-estimated initial inventory, original NativePhysics138. No future measurements, no intermediate field resets, no direct model of measured detector current. End load and interval mean load are public schedules in units of rated power.",
        "controls":"True initial state advances with the same closure. Persistence repeats the observed true issue I, Xe and normalized power field at all leads. Power at issue for a model is calculated from its closure.",
        "fields":"Native (29 layers bottom-to-top,157 radial components). I,Xe in native DONJON inventory units. q is the local power shape (core arithmetic mean one). The relative three-dimensional field error is 100*norm(pred-ref)/norm(ref) at each hour.",
        "additional_metrics":"Absolute relative Xe maximum error; exact 1-based axial layer and layer-distance error of the largest node; signed inner-minus-outer mean contrast normalized by core mean, reported via absolute error in percentage points; axial power offset absolute error in percentage points. Within-layer RMS is computed on 100 log(pred/ref) after removing each layer's mean error, to retain the differences between components in the same layer.",
        "aggregation":"Each seed is scored separately, then averaged within case; case averages within each history group receive equal weight. Stage endpoints inclusive, hour zero kept separate. Long windows remain separate. Hotspot hit is a fraction of sampled hours and seeds.",
        "reference_activity":"Xe distance to the fixed full-power layout equilibrium uses that equilibrium norm as denominator. Per-hour change is 100*norm(Xe(t)-Xe(t-1))/norm(Xe(t)), undefined at issue.",
        "layout":"L0 and L1 use their layout-held fold, N02_L2 uses the L0-held fold registered in 135 (layout L2 was present in training).",
        "verification":"First 12 hours of all running integrations are bitwise identical to the original model.forecast applied to the same start and hourly load plan. Long N02 true-state analysis cross-checked with all 73 prior archived fields."},
        metric_columns=METRICS,reference_diagnostic_columns=("xe_peak_native","xe_peak_layer_1based","q_inner_outer_pp",
        "xe_inner_outer_pp","q_axial_offset_pp"),geometry=radial_def,
        cohorts={k:summarize(v) for k,v in cohorts.items() if v},cases=rows,
        code_and_model_sha256={p.relative_to(R.parent).as_posix():digest(p) for p in files})
    args.out.write_text(json.dumps(receipt,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
