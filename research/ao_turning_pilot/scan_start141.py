"""Phase-zero 16-assembly rotating inventory observer. Public inference reads frozen parameters only."""
import argparse
from functools import lru_cache
import hashlib
import inspect
import json
from pathlib import Path
import tempfile
import zipfile

from channel_choice137 import CASES, FIXED, HERE, R, SEQUENCE, NativePhysics138, digest, get_history, packed, take, write_json
from coverage139 import CACHE, DEPTHS, layer_weights, layout_order, project
from coverage_noise_aware139 import SIGMA2
from expected_ridge139 import dual_expected_ridge
from network_start141 import OUTPUT, SCALERS, atompack
from run_pilot import ALPHAS
from scan_timing139 import design, mask_for, normalizer
import numpy as np
import torch

WEIGHTS=HERE/"scan_weights141.npz"
SCHEMA="16x3, phase 0, six assemblies per 0.5h maximum; native nested order, lower/middle/upper band."
MASK=mask_for(16,0)


def fit_targets(path):
    """Read only 64 fit and 16 selection rows from the uncompressed .npy member stream."""
    with zipfile.ZipFile(path) as st, st.open("curr_standardized.npy") as f:
        version=np.lib.format.read_magic(f)
        assert version==(1,0)
        shape,fortran,dtype=np.lib.format.read_array_header_1_0(f)
        assert not fortran and shape[1]==12
        count=80*12
        raw=f.read(count*dtype.itemsize)
        return np.frombuffer(raw,dtype=dtype,count=count).reshape(80,12).copy()


def compile_weights():
    # Only archived pre-issue observables, training/selection coefficients and physics parameters are accessed.
    sensors=packed(FIXED/"input/observations.npz")
    geometry=packed(R/"sensor_geometry136/geometry136.npz")["response_matrix"]
    cache=packed(CACHE)
    order,cells=layout_order()
    selected=order[:16]
    out=dict(native_indices=selected,coordinates=[cells[i]["coordinate"] for i in selected],mask=MASK)
    for held in (0,1):
        dev=SEQUENCE/f"L{held}"/"training_data.npz"
        with np.load(dev,allow_pickle=False) as d:
            fit,val=d["fit"],d["selection"]
            idx=np.r_[fit,val]
            np.testing.assert_array_equal(idx,np.arange(80))
            ids=d["ids"][idx]
        target=fit_targets(dev)
        art=packed(SEQUENCE/f"L{held}"/"artifacts.npz")
        train=get_history(sensors,art,geometry,ids)
        train.update(fit=fit,selection=val)
        eq=project(art["eq_q"],layer_weights())
        q=take(cache,ids,("region_power",))["region_power"]
        train["levels"]=q/eq[train["layout"],None]
        mu,sd=normalizer(train,selected,MASK)
        x=design(train,train,art,selected,MASK,(mu,sd))
        amp=(train["levels"][:,:,selected,:]/sd)[:,MASK,:].reshape(80,-1)
        var=SIGMA2*amp**2
        fd=np.zeros(x.shape[1]); vd=np.zeros(x.shape[1])
        fd[:var.shape[1]]=var[fit].sum(0); vd[:var.shape[1]]=var[val].mean(0)
        predictor,info=dual_expected_ridge(x,target,fit,val,fd,vd,ALPHAS)
        # Export the very matrices returned by 139's calibrated numerical solve.
        par=inspect.getclosurevars(predictor).nonlocals
        weights,center,offset=(par[k] for k in ("weights","center_x","center_y"))
        np.testing.assert_array_equal((x-center)@weights+offset,predictor(x))
        with np.load(SCALERS,allow_pickle=False) as norm:
            nmean,nscale,gmean,gscale=[norm[f"L{held}_{k}"] for k in ("mean","scale","geom_mean","geom_scale")]
        local=dict(weights=weights,center=center,offset=offset,local_mean=mu,local_sd=sd,
                   eq_region=eq[held,selected],alpha=info["alpha"],validation_mse=info["validation_expected_mse"],
                   common_mean=nmean[6:],common_sd=nscale[6:],
                   context=np.float32((art["context"][held]-gmean)/gscale),eq_boron=art["eq_boron"][held])
        for key,value in local.items():
            out[f"L{held}_{key}"]=value
    atompack(WEIGHTS,**out)


@lru_cache(maxsize=2)
def prepare_scan(layout):
    if layout not in (0,1):
        raise ValueError("A matched 16-location rotating observer exists only for layouts 0 and 1.")
    with np.load(WEIGHTS,allow_pickle=False) as p:
        prefix=f"L{layout}_"
        result={k[len(prefix):]:p[k] for k in p.files if k.startswith(prefix)}
        result["mask"]=p["mask"]; result["coordinates"]=p["coordinates"]
    path=SEQUENCE/f"L{layout}"
    result["physics"]=NativePhysics138(packed(path/"artifacts.npz"),packed(path/"response.npz")).eval()
    return result


@torch.no_grad()
def infer_scan(*,layout,time_h,regional_power,boron_ppm,load_fraction):
    """Consume 17 x 16 x 3 local/instantaneous-core-mean readouts. Unobserved entries may be null."""
    prep=prepare_scan(layout)
    t,r,b,p=[np.asarray(v,dtype=float) for v in (time_h,regional_power,boron_ppm,load_fraction)]
    if t.shape!=(17,) or b.shape!=(17,) or p.shape!=(17,) or r.shape!=(17,16,3):
        raise ValueError("Expected time[17], 17x16x3 regional readings, boron[17] and load[17].")
    sample=r[prep["mask"]]
    if not all(np.isfinite(v).all() for v in (sample,t,b,p)) or np.min(sample)<=0 or np.any(p<=0) or np.any(b<0):
        raise ValueError("Every scheduled local readout and public input must be finite and physical.")
    if not np.allclose(np.diff(t),.5,atol=1e-7,rtol=0):
        raise ValueError("Use 17 consecutive half-hour frames.")
    local=((r/prep["eq_region"]-prep["local_mean"])/prep["local_sd"])[prep["mask"]].ravel()
    public=np.column_stack([b-prep["eq_boron"],p,np.linspace(-8.,0.,17),np.r_[0.,np.full(16,.5)]])
    common=np.zeros((17,10),dtype=np.float32)
    common[:,6:]=((public-prep["common_mean"])/prep["common_sd"]).astype(np.float32)
    x=np.r_[local,common.ravel(),prep["context"]][None,:]
    coeff=(x-prep["center"])@prep["weights"]+prep["offset"]
    m=prep["physics"]
    ix=m.inventory(torch.from_numpy(coeff)*m.coef_scale,torch.tensor(layout)).numpy()
    if not np.isfinite(ix).all() or ix.min()<=0:
        raise ValueError("Estimated I/X inventory contains an invalid concentration.")
    return dict(seeds=(None,),standardized_coeff=coeff,initial_ix=ix)


def public_example(cid,sensors,cache,order):
    """Replay only pre-issue public observations with the exact 140 phase-0, draw-0 readout errors."""
    held=int(cid.split("_L")[1])
    if cid in CASES:
        t=CASES[cid]+np.linspace(-8.,0.,17)
        with np.load(R/"variable_window/input"/cid/"trajectory.npz",allow_pickle=False) as f:
            idx=[np.flatnonzero(np.isclose(f["time_h"],h,atol=1e-8,rtol=0))[-1] for h in t]
            q=f["power"][idx].astype(float); q*=4553/q.sum(-1,keepdims=True)
            r=project(q,layer_weights())[:,order,:]
            b,p=f["cb_ppm"][idx],f["power_mw"][idx]/2750.
    else:
        data=take(sensors,[cid],("boron","power","history_time"))
        b,p,t=[data[key][0] for key in ("boron","power","history_time")]
        r=take(cache,[cid],("region_power",))["region_power"][0][:,order,:]
    seed=int.from_bytes(hashlib.sha256(f"scan139_{cid}_0".encode()).digest()[:8],"little")
    noise=np.random.default_rng(seed).normal(size=(17,157,3))
    noisy=r*(1+.0025*noise[:,order,:])
    shape=noisy.astype(object);shape[~MASK]=None
    return dict(layout=held,time_h=t.tolist(),regional_power=shape.tolist(),boron_ppm=b.tolist(),load_fraction=p.tolist())


def verify():
    prepare_scan.cache_clear()
    sensors=packed(FIXED/"input/observations.npz");cache=packed(CACHE)
    order,_=layout_order()
    output=Path(tempfile.gettempdir())/"xesine_observed_states140"/"r16_n025.npz"
    results=[]
    with np.load(output,allow_pickle=False) as reference:
        ids=reference["ids"]; refi=reference["issue_i"]; refx=reference["issue_xe"]; groups=reference["group"]
    for i,cid in enumerate(ids.tolist()):
        public=public_example(cid,sensors,cache,order[:16]); est=infer_scan(**public)["initial_ix"][0]
        old=np.stack((refi[i],refx[i]))
        rel=np.linalg.norm(est-old,axis=-1)/np.linalg.norm(old,axis=-1)
        np.testing.assert_allclose(est,old,rtol=1e-10,atol=1e-22)
        results.append(dict(case=cid,group=str(groups[i]),relative_l2_delta=rel.tolist(),
                            max_node_abs_delta=float(np.max(np.abs(est-old)))))
        if cid in ("N00_L0","N01_L1"):
            write_json(OUTPUT/f"{cid}_scan_public.json",public)
    write_json(HERE/"scan_start141.json",dict(schema=SCHEMA,coordinates=prepare_scan(0)["coordinates"].tolist(),
              axial_layer_ranges_one_based=[list(d) for d in DEPTHS],axial_layer_weights=layer_weights().tolist(),
              touched_assembly_positions_zero_based_at_each_frame=[np.flatnonzero(m).tolist() for m in MASK],
              method="Frozen 139 noise-aware Ridge, 16 locations x 3 heights, scan phase zero. Compile opens 64 fit and 16 selection targets, zero external target rows. Offline public inference reads only compact scan weights and frozen physics. Verification compares against all 36 predicted inventories previously generated in 140; reference I/X targets do not enter.",
              weights_sha256=digest(WEIGHTS),weights_bytes=WEIGHTS.stat().st_size,
              build_sha256={v.name:digest(v) for v in (Path(__file__),HERE/"expected_ridge139.py",HERE/"scan_timing139.py",
                    HERE/"coverage139.py",SCALERS,CACHE)},case_check=results))
    print("verified",len(results),"cases; max all-node abs difference",max(r["max_node_abs_delta"] for r in results))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compile",action="store_true",help="Refit the two public deployment maps on the archived 64/16 splits.")
    args=parser.parse_args()
    torch.set_num_threads(1)
    if args.compile:
        compile_weights()
    verify()

