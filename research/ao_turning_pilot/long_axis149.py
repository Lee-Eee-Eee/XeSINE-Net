"""Check actual hemisphere dominance and equilibrium-relative Xe reversals on the two long archives."""
import json
from pathlib import Path
from tempfile import gettempdir

from acceptance147 import HERE, digest, np, public_fields, read, torch
from long147 import prepare, exact_rows
from runtime147 import geometry, physical_model


def half_means(xe, edges):
    middle = (edges[0]+edges[-1])/2
    left, right = edges[:-1], edges[1:]
    weights = [np.maximum(0, np.minimum(right, middle)-left),
               np.maximum(0, right-np.maximum(left, middle))]
    np.testing.assert_allclose(weights[0].sum(),weights[1].sum(),atol=1e-9,rtol=0)
    layers = np.asarray(xe,dtype=float).reshape(-1,29,157).mean(axis=2)
    return [layers@(w/w.sum()) for w in weights]


def axial_offset(xe, edges):
    lower,upper=half_means(xe,edges)
    return 100*(upper-lower)/(upper+lower)


def crossings(t, y, anchor):
    """Report adjacent archived samples on opposite sides; never infer a substep crossing time."""
    assert len(t)==len(y) and np.all(np.diff(t)>0)
    if np.any(y==0):
        raise ValueError("Exact zero requires separate event attribution")
    return [dict(lead_h=t[i:i+2].tolist(),original_clock_h=(anchor+t[i:i+2]).tolist(),
                 endpoint_values=y[i:i+2].tolist(),direction="up" if y[i]<y[i+1] else "down")
            for i in np.flatnonzero(np.signbit(y[1:])!=np.signbit(y[:-1]))]


def describe(t,y,eq,anchor):
    perturb=y-eq
    # All extrema are archived samples, including endpoints in global range.
    turns=[]
    for i in range(1,len(t)-1):
        if (perturb[i]-perturb[i-1])*(perturb[i+1]-perturb[i])<0:
            turns.append(dict(lead_h=float(t[i]),original_clock_h=float(anchor+t[i]),
                              delta_from_equilibrium_pp=float(perturb[i]),
                              kind="peak" if perturb[i]>perturb[i+1] else "trough"))
    return dict(axial_offset_pct=y.tolist(),relative_to_equilibrium_pp=perturb.tolist(),
                absolute_minmax_pct=[float(y.min()),float(y.max())],
                absolute_zero_crossings=crossings(t,y,anchor),
                equilibrium_crossings=crossings(t,perturb,anchor),sampled_turns=turns)


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    temp=Path(gettempdir())
    root=temp/"rep900-S01-L0-audit-recovery-20261119"
    req, paths,_,_,_=prepare(root)
    anchor=float(req["history"]["time_h"][-1])
    edges=np.asarray(geometry()[2])
    eq0=axial_offset(physical_model(0).eq_ix[0,1].numpy(),edges).item()
    with np.load(paths["trajectory"],allow_pickle=False) as data:
        archived=data["time_h"]
        clock=np.unique(archived[archived>=anchor])
        ref=np.asarray(data["ix"][exact_rows(archived,clock),1])
    times=clock-anchor
    np.testing.assert_array_equal(times,np.arange(57)/2)
    req["query_h"]=times.tolist()
    truth=axial_offset(ref,edges)
    s01={"reference":describe(times,truth,eq0,anchor)}
    handoff=read("long_handoff147.json")["methods"]
    past12=times>12
    for name,physics,key in (("physics",True,"spatial_physics"),("cfc_then_physics",False,"spatial_handoff")):
        xe=public_fields(req,physics)[:,1]
        score=100*np.linalg.norm(xe-ref,axis=1)/np.linalg.norm(ref,axis=1)
        np.testing.assert_allclose(score[::2],np.asarray(handoff[key]["per_lead"])[:,1],atol=1e-10,rtol=1e-10)
        y=axial_offset(xe,edges)
        desc=describe(times,y,eq0,anchor)
        desc["axial_offset_mae_pp"]={label:float(np.mean(np.abs(y[select]-truth[select]))) for label,select in
                                   (("h0p5_to_12",(times>0)&~past12),("h12p5_to_28",past12))}
        s01[name]=desc
    n02archive=read("long_forecast135.json")
    source=temp/"xesine_native_ref135.npz"
    assert digest(source)==n02archive["archive"]["reference_cache_sha256"]
    fields=HERE/"long_fields135.npz"
    assert digest(fields)==n02archive["archive"]["fields_sha256"]
    with np.load(fields,allow_pickle=False) as pack,np.load(source,allow_pickle=False) as raw:
        np.testing.assert_allclose(edges,pack["z_edges_cm"],atol=1e-9,rtol=0)
        eq2=axial_offset(pack["xe_eq"],edges).item()
        time2=raw["time_h"]
        np.testing.assert_array_equal(time2,np.arange(73))
        xe=raw["ix"][:,1]
        np.testing.assert_array_equal(xe.reshape(73,29,157),pack["xe_ref"])
        ref2=axial_offset(xe,edges)
    a2=n02archive["protocol"]["anchor_clock_h"]
    result=dict(definition="A_Xe (%)=100*(upper minus lower volume-mean xenon concentration)/(upper plus lower). All 157 assemblies have equal area. Native layer thickness sets volume weights, splitting the layer that straddles the geometric midplane. Offset relative to equilibrium subtracts the A_Xe of the calibrated full-power xenon field; units are percentage points.",
                frame_semantics="Use the final state at a repeated event time; crossings list adjacent retained times with opposite signs. Archive brackets and all sampled turning points are provided without interpolation or a significance threshold.",
                records=dict(S01_L0=dict(layout=0,anchor_h=anchor,original_clock_h=clock.tolist(),lead_h=times.tolist(),
                                      equilibrium_A_pct=eq0,model_handoff_h=12,series=s01),
                             N02_L2=dict(layout=2,anchor_h=a2,original_clock_h=(a2+time2).tolist(),lead_h=time2.tolist(),
                                     equilibrium_A_pct=eq2,series={"reference":describe(time2,ref2,eq2,a2)})),
                provenance=dict(full_power_equilibrium="S01 uses frozen release L0 equilibrium. N02 uses the archived native-138 L2 equilibrium from long_forecast135.py; L2 is outside release 147's two calibrated deployments. The 72-h L2 reference is the zero-control continuation starting at original clock 27 h.",
                    s01_native=digest(paths["trajectory"]),n02_native=digest(source),n02_equilibrium_bundle=digest(fields),
                    program_and_inputs={f:digest(HERE/f) for f in ("long_axis149.py","forecast147.py","runtime147.py","long147.py","long_handoff147.json","long_forecast135.json")}))
    dst=HERE/"long_axis149.json"
    draft=dst.with_suffix(".tmp")
    draft.write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    draft.replace(dst)
    for cid,record in result["records"].items():
        for name,r in record["series"].items():
            print(cid,name,r["absolute_minmax_pct"],r["equilibrium_crossings"],r["sampled_turns"],r.get("axial_offset_mae_pp"))


if __name__=="__main__":
    main()
