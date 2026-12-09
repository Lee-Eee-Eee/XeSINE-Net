"""External 12-hour validation of the frozen 16-location scan and public-only inventory observers."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import tempfile

from archive_window141 import remote
from channel_choice137 import FIXED, HERE, R, SEQUENCE, digest, features, fit_ridge, get_history, packed, take, write_json
from coverage139 import LAYER_IDS, layer_weights, layout_order, project
from field_forecast141 import SOURCE, compute_forecast, diagnostics, evaluate, METRICS, verify_old_12h
from hotspot_events140 import maxima, compare
from scan_start141 import fit_targets, infer_scan, prepare_scan, public_example
from spatial_signal139 import geometry
import numpy as np
import torch

IDS=[f"F{family:03d}_L{layout}" for family in (8,9,32,33,52,53,54,55) for layout in (0,1)]
CACHE=Path(tempfile.gettempdir())/"xesine_scan_transfer141_native16_v1.npz"

EXTRACT="""
from pathlib import Path
import hashlib, io, json, sys
import numpy as np
spec=SPEC
ids, expected, anchors, layers, weights=spec
w=np.array(weights); l=np.array(layers)
base=Path('/home/researcher/rep900_database95_physical_r3/exports')
regions=[]; boron=[]; loads=[]; native=[]
for cid,sha,anchor in zip(ids,expected,anchors):
    raw=(base/cid/'trajectory.npz').read_bytes()
    assert hashlib.sha256(raw).hexdigest()==sha
    with np.load(io.BytesIO(raw),allow_pickle=False) as d:
        t=d['time_h']
        idx=[np.flatnonzero(np.isclose(t,h,rtol=0,atol=1e-8))[-1] for h in anchor+np.linspace(-8,0,17)]
        native.append(t[idx])
        q=d['power'][idx].astype(float);q*=4553/q.sum(axis=-1,keepdims=True)
        regions.append(np.einsum('tdka,dk->tad',q.reshape(17,29,157)[:,l,:],w))
        boron.append(d['cb_ppm'][idx]);loads.append(d['power_mw'][idx]/2750.)
buf=io.BytesIO()
np.savez_compressed(buf,ids=ids,raw_sha256=expected,native_time_h=native,boron=boron,power=loads,
                    region_power=regions,history_time=native)
sys.stdout.buffer.write(buf.getvalue())
"""


def native_histories(host,archive):
    sha=[archive[c]["provenance"]["trajectory_sha256"] for c in IDS]
    anchors=[archive[c]["issue_native_clock_h"] for c in IDS]
    if not CACHE.exists():
        args=IDS,sha,anchors,LAYER_IDS.tolist(),layer_weights().tolist()
        raw=remote(EXTRACT.replace("SPEC",repr(args)),host)
        tmp=CACHE.with_suffix(".partial")
        tmp.write_bytes(raw);tmp.replace(CACHE)
    history=packed(CACHE)
    np.testing.assert_array_equal(history["ids"],IDS)
    np.testing.assert_array_equal(history["raw_sha256"],sha)
    np.testing.assert_allclose(history["native_time_h"],np.array(anchors)[:,None]+np.linspace(-8,0,17),atol=1e-8,rtol=0)
    for i,cid in enumerate(IDS):
        with np.load(SOURCE/f"{cid}.npz",allow_pickle=False) as ref:
            np.testing.assert_array_equal(ref["history_time_h"],history["native_time_h"][i,::2])
            np.testing.assert_allclose(ref["history_boron"],history["boron"][i,::2],atol=1e-7)
            np.testing.assert_allclose(ref["history_load"],history["power"][i,::2],atol=2e-6,rtol=0)
            check=project(ref["history_q"],layer_weights())
            np.testing.assert_allclose(check,history["region_power"][i,::2],rtol=2e-7,atol=1e-7)
    return history


def zero_models(sensors,matrix):
    models={};details={}
    for held in (0,1):
        path=SEQUENCE/f"L{held}"
        art=packed(path/"artifacts.npz")
        with np.load(path/"training_data.npz") as d:
            fit,val=d["fit"],d["selection"];idx=np.r_[fit,val]
            np.testing.assert_array_equal(idx,np.arange(80))
            ids=d["ids"][idx]
        train=get_history(sensors,art,matrix,ids)
        train.update(fit=fit,selection=val)
        assert len(fit)==64 and len(val)==16 and set(train["group"]).isdisjoint({"G04","G16","G26","G27"})
        estimator,stats=fit_ridge(features(train,train,art,()),fit_targets(path/"training_data.npz"),fit,val)
        models[held]=train,art,estimator
        details[str(held)]=dict(alpha=stats["alpha"],fit_ids=train["ids"][fit].tolist(),validation_ids=train["ids"][val].tolist())
    return models,details


@torch.no_grad()
def zero_estimate(held,models,b,p):
    train,art,est=models[held];model=prepare_scan(held)["physics"]
    data=dict(layout=np.array([held]),all_obs=np.zeros((1,17,24)),boron=np.array(b)[None],power=np.array(p)[None])
    coeff=est(features(train,data,art,()))
    return model.inventory(torch.tensor(coeff,dtype=torch.float64)*model.coef_scale,torch.tensor(held)).numpy()[0]


def verify_zero(models,sensors):
    path=Path(tempfile.gettempdir())/"xesine_observed_states140"/"zero.npz"
    max_delta=0.;count=0
    with np.load(path,allow_pickle=False) as reference:
        ids=reference["ids"]; cohort=reference["cohort"]; held=reference["held"]
        qi=reference["issue_i"]; qx=reference["issue_xe"]
    for i,cid in enumerate(ids):
        if cohort[i]!="archive":
            continue
        v=take(sensors,[cid],("boron","power"))
        zero=zero_estimate(int(held[i]),models,v["boron"][0],v["power"][0])
        old=np.stack((qi[i],qx[i]))
        np.testing.assert_allclose(zero,old,rtol=2e-12,atol=1e-23)
        max_delta=max(max_delta,float(np.max(np.abs(zero-old))));count+=1
    assert count==32
    return dict(n=count,max_node_abs_delta=max_delta,prior_prediction_sha256=digest(path))


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--host",default="grid");args=cli.parse_args()
    torch.set_num_threads(1)
    manifest=HERE/"archive_window141.json"
    archive={r["case"]:r for r in json.loads(manifest.read_bytes())["cases"] if r["case"] in IDS}
    assert set(archive)==set(IDS)
    history=native_histories(args.host,archive)
    sensors=packed(FIXED/"input/observations.npz")
    matrix=packed(R/"sensor_geometry136/geometry136.npz")["response_matrix"]
    models,details=zero_models(sensors,matrix)
    checked=verify_zero(models,sensors)
    order,_=layout_order();weights,_=geometry()
    with np.load(R/"sensor_geometry136/geometry136.npz") as geo:
        ao=geo["ao_weights"]
    reference_layers={};case_groups={};layers={"scan":{},"zero":{}};rows=[]
    for i,cid in enumerate(IDS):
        held=archive[cid]["layout"];group=archive[cid]["group"]
        assert held==archive[cid]["held"]
        public=public_example(cid,history,history,order[:16])
        estimates=dict(scan=infer_scan(**public)["initial_ix"][0],
                       zero=zero_estimate(held,models,public["boron_ppm"],public["load_fraction"]))
        model=prepare_scan(held)["physics"]
        with np.load(SOURCE/f"{cid}.npz",allow_pickle=False) as f:
            end=f["future_power"][:12];mean=f["future_interval_power"][:12]
            origin=public["load_fraction"][-1]
            pred={k:compute_forecast(model,v,end,mean,held,origin) for k,v in estimates.items()}
            for k,v in pred.items():
                verify_old_12h(model,estimates[k],end,mean,held,v)
            ref=np.concatenate([f["ix"][:13],f["q"][:13,None,:]],axis=1)
        refd=diagnostics(ref,weights,ao)
        reference_layers[cid]=maxima(ref[:,1]);case_groups[cid]=group
        row=dict(case=cid,group=group,layout=held,anchor_h=archive[cid]["issue_native_clock_h"],scores={})
        for k,v in pred.items():
            layers[k][cid]=maxima(v[:,1])
            values=evaluate(v,ref,refd,weights,ao)[1:13].mean(0)
            row["scores"][k]=dict(zip(METRICS,values.tolist(),strict=True))
        rows.append(row)
    summary={};events={}
    for method in layers:
        groups={}
        for group in sorted(set(case_groups.values())):
            v=[r["scores"][method] for r in rows if r["group"]==group]
            groups[group]={k:float(np.mean([s[k] for s in v])) for k in METRICS}
        summary[method]=dict(by_group=groups,group_equal={k:float(np.mean([s[k] for s in groups.values()])) for k in METRICS})
        events[method]={}
        for threshold in (0.,.1):
            result=compare(reference_layers,layers[method],case_groups,threshold)
            events[method][str(threshold)]=dict(at_1h=result["per_event_by_tolerance_h"]["1"],
                hour_match_fraction=result["matched_hour_fraction"],by_group=result["group_event_counts_at_1h"],cases=result["cases"])
    out=dict(protocol="16 additional group-held cases; native 17 half-hours per case, last saved snapshot at repeated times, no interpolation. Three axial readout bands, 16 assemblies, rotating phase 0 plus independent 0.25% draw 0. Calibrated scan observer and original public-only (boron/load/history clock/layout) Ridge; same frozen physics, prescribed load and half-hour integration. Section readouts normalized to core mean before geographically paired noise. All starts computed before loading future truth. Main errors averaged over hours 1..12 then equally over families. Event matching uses own issue state plus 12 future hours, same directed transition and +/-1 hour, release thresholds of 0 and 0.1 percent.",
             methods=["scan","zero"],metrics=METRICS,summary=summary,events=events,cases=rows,
             zero_fit=details,check_zero_against_140=checked,
             temporal_check="Each native 17-clock series matches requested anchor +/- offsets exactly; the 9 original hourly boron/load/region shapes agree with the independent 141 archive.",
             raw_sha256=dict(zip(IDS,history["raw_sha256"].tolist(),strict=True)),
             sha256={p.name:digest(p) for p in (Path(__file__),HERE/"field_forecast141.py",HERE/"scan_start141.py",
                    HERE/"scan_weights141.npz",HERE/"hotspot_events140.py",manifest,CACHE)})
    write_json(HERE/"scan_transfer141.json",out)
    print("metrics", {m:{k:round(r["group_equal"][k],6) for k in METRICS[:7]} for m,r in summary.items()})
    print("events",{m:{t:r["at_1h"] for t,r in tab.items()} for m,tab in events.items()})
    print("check_zero",checked)


if __name__=="__main__":
    main()

