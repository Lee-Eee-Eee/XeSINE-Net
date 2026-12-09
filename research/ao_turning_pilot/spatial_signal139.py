"""Audit transverse power signals in archived history bands and complete future power maps."""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np


HERE = Path(__file__).resolve().parent
R = HERE.parent
LEVELS = ("layers4_6", "layers14_16", "layers24_26")
THRESHOLDS = (.01, .1, 1.)
ANCHORS = {"N00_L0":16., "N01_L1":17., "N04_L0":17., "N05_L1":16.}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def geometry():
    g = json.loads((R/"sensor_geometry136/geometry_mapping.json").read_bytes())
    cells = sorted(g["assemblies"],key=lambda a:a["radial_channel_index_0"])
    np.testing.assert_array_equal([c["radial_channel_index_0"] for c in cells],np.arange(157))
    xy = np.array([(c["x_cm"],c["y_cm"]) for c in cells])
    xy -= (xy.min(0)+xy.max(0))/2
    pitch = np.diff(np.unique(xy[:,0]))
    np.testing.assert_allclose(pitch,21.5)
    distances = np.sum((xy/pitch[0])**2,axis=1)
    # Keep a whole radial shell together when several assemblies have the median radius.
    boundary = np.median(distances)
    inner = distances <= boundary
    sx,sy = np.sign(xy).T
    quadrant = np.stack([(1+i*sx)*(1+j*sy)/4 for i,j in ((1,1),(-1,1),(-1,-1),(1,-1))])
    np.testing.assert_allclose(quadrant.sum(0),1)
    np.testing.assert_allclose(quadrant.sum(1),157/4)
    weights = np.stack([4*(quadrant[0]-quadrant[2]),4*(quadrant[1]-quadrant[3]),
                        157*inner.astype(float)/inner.sum()-157*(~inner).astype(float)/(~inner).sum()])
    np.testing.assert_allclose(weights.sum(1),0,atol=1e-12)
    return weights, {"inner_radius_cm": float(np.sqrt(boundary)*pitch[0]),
                     "inner_cells":int(inner.sum()),"outer_cells":int((~inner).sum()),
                     "pitch_cm":float(pitch[0])}


def traces(regions, weights):
    assert regions.shape[-1]==157 and np.all(regions>0)
    # Use regional power directly. Area is constant over the 157 active assemblies.
    return 100*(regions @ weights.T)/regions.sum(-1,keepdims=True)


def scores(time, power, weights):
    values=traces(power.astype(float),weights)
    result={}
    for column,name in enumerate(("NE_minus_SW","NW_minus_SE","inner_minus_outer")):
        v=values[:,column]
        result[name]={"min":float(v.min()),"max":float(v.max()),"range_pp":float(np.ptp(v)),
                      "min_h":float(time[np.argmin(v)]),"max_h":float(time[np.argmax(v)])}
    return result


def each_layer(case, q, time, weights):
    return {"case":str(case),"traces":{f"layer_{i+1:02d}":scores(time,q[:,i],weights) for i in range(29)}}


def summarize(rows, directions):
    # Keep each band's own time series intact. Never let a min in one band and a max
    # in another band create an artificial swing or a sign reversal.
    measures=[]
    for row in rows:
        metrics=[(name,key,r[key]) for name,r in row["traces"].items() for key in directions]
        name,key,pick=max(metrics,key=lambda a:a[2]["range_pp"])
        measures.append({"case":row["case"],"window":name,"direction":key,**pick})
    vals=np.array([r["range_pp"] for r in measures])
    count={}
    for t in THRESHOLDS:
        events=[row["case"] for row in rows if any(
            b[key]["min"] <= -t/2 and b[key]["max"] >= t/2 for b in row["traces"].values() for key in directions)]
        count[str(t)]={"range_at_least":int(np.sum(vals>=t)),
                       "both_sides_of_zero_at_half_threshold":len(events),"switch_ids":events}
    return {"case_count":len(vals),"range_pp_quantiles":dict(zip(
        ("min","median","p90","p95","max"),np.quantile(vals,(0,.5,.9,.95,1)).tolist())),
        "largest":max(measures,key=lambda r:r["range_pp"]), "screen":count}


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--cache",type=Path,default=Path(tempfile.gettempdir())/"xesine_coverage139_v1.npz")
    args=cli.parse_args()
    receipt=HERE/"coverage139.json"
    assert digest(args.cache)==json.loads(receipt.read_bytes())["archive_cache_sha256"]
    weights,design=geometry()
    rows={}
    with np.load(args.cache,allow_pickle=False) as f:
        assert f["region_power"].shape==(152,17,157,3)
        histories=[]
        for cid,anchor,regions in zip(f["ids"], f["anchor_h"], f["region_power"],strict=True):
            result={name:scores(np.arange(-8.,.1,.5), regions[:,:,d], weights) for d,name in enumerate(LEVELS)}
            histories.append({"case":str(cid),"anchor_clock_h":float(anchor),"traces":result})
        rows["historical_three_bands_8h"]=histories
    outer=R/"fixed_observation/input/outer_truth.npz"
    with np.load(outer,allow_pickle=False) as f:
        originals=f["q"].astype(float).reshape(32,13,29,157); labels=f["ids"]
        rows["archived_full_core_hold_12h"]=[
            {"case":str(cid),"traces":{"full_core":scores(np.arange(13),q.sum(1),weights)}}
            for cid,q in zip(labels,originals,strict=True)]
        rows["archived_any_layer_hold_12h"]=[
            each_layer(cid,q,np.arange(13),weights) for cid,q in zip(labels,originals,strict=True)]
    variable=[]; variable_layers=[]
    files=[Path(__file__),receipt,R/"sensor_geometry136/geometry_mapping.json",outer]
    for cid,anchor in ANCHORS.items():
        raw=R/"variable_window/input"/cid/"trajectory.npz"
        with np.load(raw,allow_pickle=False) as f:
            ix=[np.flatnonzero(np.isclose(f["time_h"],anchor+t,rtol=0,atol=1e-8))[-1] for t in range(13)]
            q=f["power"][ix].astype(float).reshape(13,29,157)
        variable.append({"case":cid,"traces":{"full_core":scores(np.arange(13),q.sum(1),weights)}})
        variable_layers.append(each_layer(cid,q,np.arange(13),weights))
        files.append(raw)
    rows["variable_full_core_12h"]=variable
    rows["variable_any_layer_12h"]=variable_layers
    film=HERE/"long_fields135.npz"
    with np.load(film,allow_pickle=False) as f:
        series=scores(f["time_h"],f["q_ref"].sum(1),weights)
        rows["N02_L2_any_layer_72h"]=[each_layer("N02_L2",f["q_ref"],f["time_h"],weights)]
    rows["N02_L2_full_core_72h"]=[{"case":"N02_L2","traces":{"full_core":series}}]
    ref_file=HERE/"quadrant_signal137.json"
    old=json.loads(ref_file.read_bytes())["series"]["ref"]
    for diag in ("NE_minus_SW","NW_minus_SE"):
        np.testing.assert_allclose(old[diag]["peak_to_peak_pp"],series[diag]["range_pp"],rtol=1e-8,atol=1e-12)
    files.extend([film,ref_file])
    summaries={k:{"opposite_quadrant":summarize(v,("NE_minus_SW","NW_minus_SE")),
                  "radial":summarize(v,("inner_minus_outer",))} for k,v in rows.items()}
    report={"geometry":design,"units":"Percentage points. A time-series range is maximum minus minimum.",
            "definition":"Quadrant tilt = quadrant power/(total power/4). Compute 100*(T_NE - T_SW) and 100*(T_NW - T_SE), splitting center lines at half and center assembly at quarters. Radial balance is 100 times the inner minus outer mean assembly power, divided by the mean power of all 157 assemblies; every shell at the median radius belongs to the inner set.",
            "coverage":"8 h histories: 3 actual, individually analyzed 3-layer weighted readout bands, all 157 assemblies; 17 original half-hours; directions and band with the largest within-band range reported. No axial reconstruction. Future/full-height cases: sum all 29 native regional powers at every hour. Also test each of the 29 layers and keep the largest within-layer time range in a separate summary to detect opposite changes that cancel vertically. Archive 32 (overlap with histories), four additional N cases, and the separate N02_L2 reference are listed separately.",
            "threshold_note":"0.01, 0.1 and 1 pp are screening levels, not hardware specifications. Record both range >= threshold and whether the same series attains both <= -threshold/2 and >= threshold/2. This sign criterion tests at least one reversal, not a cycle. Numerical imbalance below thresholds is reported quantitatively. The inner-minus-outer range tests redistribution; its sign is not equivalent to an azimuthal reversal.",
            "summaries":summaries,"rows":rows,"source_sha256":{p.relative_to(R.parent).as_posix():digest(p) for p in files}}
    target=HERE/"spatial_signal139.json"
    tmp=target.with_suffix(".tmp")
    tmp.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    tmp.replace(target)
    print(design)
    for category,metrics in summaries.items():
        for key,val in metrics.items():
            print(category,key,val["range_pp_quantiles"],"max case",val["largest"]["case"],
                  {t:x["range_at_least"] for t,x in val["screen"].items()})


if __name__=="__main__":
    main()
