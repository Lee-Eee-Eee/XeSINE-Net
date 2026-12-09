"""Public entry point for the archived three-channel, nine-timestamp inventory GRU."""
import argparse
import json
from pathlib import Path
import re
import tempfile

from channel_choice137 import HERE, R, SEQUENCE, digest, packed, write_json
from sparse_start135 import FIXED, GEOM, INPUTS, MODELS, GapEncoder, REGULAR, common_inputs, input_features, thin
from datasets import CHANNELS, PUBLIC_FIELDS
from model138 import NativePhysics138
import numpy as np
import torch

OUTPUT=Path(tempfile.gettempdir())/"xesine_initial141"
TRUTHS=Path(tempfile.gettempdir())/"xesine_native_truth141"
OLD_HISTORY=Path(tempfile.gettempdir())/"xesine_observation_history135.npz"
SCALERS=HERE/"network_scalers141.npz"


def training_scalers(held):
    """One-time compilation, independent of all evaluation inputs."""
    folder=SEQUENCE/f"L{held}"
    art=packed(folder/"artifacts.npz")
    matrix=packed(GEOM/"geometry136.npz")["response_matrix"]
    metadata=json.loads((MODELS/f"L{held}_fit.json").read_bytes())
    with np.load(folder/"training_data.npz") as dev, np.load(FIXED/"input/observations.npz") as obs:
        fit=dev["fit"]
        raw={k:dev[k][fit] for k in (*PUBLIC_FIELDS,"obs")}
        train=common_inputs(raw,raw["ids"],obs,art,matrix,held)
    train["fit"]=np.arange(len(fit))
    assert list(train["ids"])==metadata["fit_ids"] and held not in set(train["layout"])
    clock=np.broadcast_to(np.linspace(-8.,0.,17),(len(fit),17))
    dt=np.broadcast_to(np.r_[0.,np.full(16,.5)],clock.shape)
    raw=np.concatenate([train["obs"],np.stack([train["boron"]-art["eq_boron"][train["layout"],None],
                                              train["power"],clock,dt],axis=-1)],axis=-1)
    ctx=art["context"][train["layout"]]
    frozen=dict(mean=raw.mean((0,1)),scale=np.maximum(raw.std((0,1)),1e-7),
                geom_mean=ctx.mean(),geom_scale=max(ctx.std(),1e-7),layouts=np.unique(train["layout"]))
    x,c=input_features(train,train,art,3)
    z=((raw-frozen["mean"])/frozen["scale"]).astype(np.float32)
    z[:,:,3:6]=0.
    np.testing.assert_array_equal(z,x.numpy())
    np.testing.assert_array_equal(((ctx-frozen["geom_mean"])/frozen["geom_scale"]).astype(np.float32),
                                  c.numpy()[:,-1])
    return frozen


def freeze_scalers():
    atompack(SCALERS,**{f"L{k}_{n}":v for k in (0,1) for n,v in training_scalers(k).items()})


def prepare(held):
    """Load the frozen GRU, its saved normalization and the physics basis. No trajectory is read."""
    if held not in (0,1):
        raise ValueError("The archived model folds are 0 and 1.")
    folder=SEQUENCE/f"L{held}"
    art=packed(folder/"artifacts.npz")
    model=NativePhysics138(art,packed(folder/"response.npz")).eval()
    matrix=packed(GEOM/"geometry136.npz")["response_matrix"]
    metadata=json.loads((MODELS/f"L{held}_fit.json").read_bytes())
    weight_path=MODELS/f"L{held}_weights.pt"
    assert digest(weight_path)==metadata["weights_sha256"]
    with np.load(SCALERS,allow_pickle=False) as scalers:
        norm={k:scalers[f"L{held}_{k}"] for k in ("mean","scale","geom_mean","geom_scale","layouts")}
    nets={}
    weights=torch.load(weight_path,map_location="cpu",weights_only=True)["gru_dt"]
    for row,state in zip(metadata["fits"]["gru_dt"],weights,strict=True):
        net=GapEncoder("gru").eval()
        net.load_state_dict(state)
        nets[int(row["seed"])]=net
    return dict(held=held,norm=norm,nets=nets,physics=model,art=art,
                matrix=matrix[list(CHANNELS[:3])],fit=metadata)


def regional_readings(prepared,power):
    """Power at all native nodes -> three dimensionless local/instantaneous-core-mean readings."""
    value=np.asarray(power,dtype=float)
    if value.shape!=(9,4553) or not np.isfinite(value).all() or np.any(value<=0):
        raise ValueError("Expected nine strictly positive native 4553-node power shapes.")
    return (value/value.mean(axis=1,keepdims=True)) @ prepared["matrix"].T


@torch.no_grad()
def infer_public(prepared,*,layout,time_h,regional_power,boron_ppm,load_fraction,seed=None):
    """Estimate I/X at the last reading. Returns leading seed dimension, also for a single seed."""
    if layout not in (0,1,2) or prepared["held"]!=(layout if layout in (0,1) else 0):
        raise ValueError("Use matching held L0/L1. N02_L2 uses the original 135 L0 checkpoint convention.")
    t,r,b,p=[np.asarray(x,dtype=float) for x in (time_h,regional_power,boron_ppm,load_fraction)]
    if t.shape!=(9,) or b.shape!=(9,) or p.shape!=(9,) or r.shape!=(9,3):
        raise ValueError("Expected 9 hourly timestamps, 9x3 regional readings, boron[9] and load[9].")
    if not all(np.isfinite(v).all() for v in (t,r,b,p)) or not np.allclose(np.diff(t),1.,rtol=0,atol=1e-7):
        raise ValueError("All inputs must be finite; timing is nine consecutive physical hours.")
    if (r<=0).any() or (p<=0).any() or (b<0).any():
        raise ValueError("Positive regional means and load fraction, and nonnegative boron ppm are required.")
    art=prepared["art"]
    equilibrium_reading=art["eq_q"][layout] @ prepared["matrix"].T
    norm=prepared["norm"]
    clock=np.arange(-8.,1.)
    raw=np.column_stack([r/equilibrium_reading-1,b-art["eq_boron"][layout],p,clock,np.r_[0.,np.full(8,.5)]])
    scaled=((raw-norm["mean"][INPUTS])/norm["scale"][INPUTS]).astype(np.float32)
    dt=torch.tensor([[0.]+[1.]*8],dtype=torch.float32)
    scaled[:,-1]=dt.numpy()[0]/2.
    x=torch.from_numpy(scaled[None])
    ctx=torch.zeros((1,25),dtype=torch.float32)
    ctx[:,-1]=float((art["context"][layout]-norm["geom_mean"])/norm["geom_scale"])
    seeds=list(prepared["nets"]) if seed is None else [int(seed)]
    coeff=[]; states=[]
    for s in seeds:
        if s not in prepared["nets"]:
            raise ValueError(f"Unknown seed {s}. Available: {list(prepared['nets'])}.")
        z=prepared["nets"][s](x,ctx,dt).double()
        inventory=prepared["physics"].inventory(z*prepared["physics"].coef_scale,torch.tensor(layout)).numpy()[0]
        assert np.isfinite(inventory).all() and inventory.min()>0
        coeff.append(z.numpy()[0]); states.append(inventory)
    return dict(seeds=np.array(seeds),standardized_coeff=np.stack(coeff),initial_ix=np.stack(states))


def public_from_history(prepared,layout,anchor_h,archive):
    """Read only the nine pre-issue measurements. Supports native141 or the original N02 history."""
    with np.load(archive,allow_pickle=False) as f:
        new="history_time_h" in f
        t=f["history_time_h" if new else "time_h"]
        times=anchor_h+np.arange(-8.,1.)
        ii=[]
        for h in times:
            match=np.flatnonzero(np.isclose(t,h,atol=1e-7,rtol=0))
            if len(match)!=1:
                raise ValueError(f"Expected one archived measurement at {h} h in {archive}.")
            ii.append(int(match[0]))
        power=f["history_power_kw" if new else "power"][ii]
        boron=f["history_boron" if new else "boron"][ii].astype(float)
        load=power.astype(float).sum(-1)/2750000.
        if new:
            supplied=f["history_load"][ii].astype(float)
            np.testing.assert_allclose(load,supplied,rtol=0,atol=2e-6)
            load=supplied
        else:
            # The 135 entry used the public operating schedule after checking measured power.
            from build_data99 import schedule_at
            profile=json.loads((R/"rep900_expand104/profiles/N02.json").read_bytes())
            known=np.array([schedule_at(profile,h) for h in times])
            np.testing.assert_allclose(load,known,rtol=0,atol=2e-6)
            load=known
    return dict(layout=int(layout),time_h=times.tolist(),regional_power=regional_readings(prepared,power).tolist(),
                boron_ppm=boron.tolist(),load_fraction=load.tolist())


def atompack(path,**arrays):
    with tempfile.NamedTemporaryFile(dir=path.parent,suffix=".npz",delete=False) as stream:
        tmp=Path(stream.name)
        np.savez_compressed(stream,**arrays)
    tmp.replace(path)


def execute(files,out):
    out.mkdir(parents=True,exist_ok=True)
    case_dir=out/"by_case"
    case_dir.mkdir(exist_ok=True)
    prepared={k:prepare(k) for k in (0,1)}
    assembled={}
    provenance=[]
    for path in files:
        if path==OLD_HISTORY:
            case,layout,held,anchor="N02_L2",2,0,27.
        else:
            with np.load(path,allow_pickle=False) as f:
                case=str(f["case_id"].item()); layout=int(f["layout"]); held=int(f["held"]); anchor=float(f["anchor_h"])
        if case in assembled:
            continue
        prep=prepared[held]
        if case in (set(prep["fit"]["fit_ids"])|set(prep["fit"]["selection_ids"])):
            raise ValueError(f"{case} appears in the model fit or selection data.")
        pub=public_from_history(prep,layout,anchor,path)
        estimate=infer_public(prep,**pub)
        fields=estimate["initial_ix"]; seeds=estimate["seeds"]
        assembled[case]=dict(held=held,layout=layout,anchor_h=anchor,issue_ix=fields,standardized_coeff=estimate["standardized_coeff"])
        atompack(case_dir/f"{case}.npz",ids=np.array([case]),seeds=seeds,**assembled[case])
        if case=="N02_L2":
            write_json(out/"N02_L2_public.json",pub)
        if case in ("N00_L0","N01_L1","S01_L0"):
            write_json(out/f"{case}_public.json",pub)
        provenance.append(dict(case=case,layout=layout,held=held,anchor_h=anchor,history_source=str(path),
                               source_sha256=digest(path),issue_ix_sha256=digest(case_dir/f"{case}.npz")))
    ordered=list(assembled)
    for j,s in enumerate(seeds):
        atompack(out/f"gru_seed{s}.npz",ids=ordered,seed=int(s),
                 **{k:np.array([assembled[c][k][j] if k in ("issue_ix","standardized_coeff") else assembled[c][k]
                                for c in ordered]) for k in assembled[ordered[0]]})
    compare={}
    if "N02_L2" in assembled:
        with np.load(HERE/"long_fields135.npz",allow_pickle=False) as ref:
            true=np.stack([ref["i_ref"][0].ravel(),ref["xe_ref"][0].ravel()])
        old=json.loads((HERE/"sparse_start135.json").read_bytes())["seed_results"]
        for seed,ix in zip(seeds,assembled["N02_L2"]["issue_ix"],strict=True):
            score=100*np.linalg.norm(ix-true,axis=1)/np.linalg.norm(true,axis=1)
            record=old[str(seed)]["relative_l2_pct"]["0"]
            expected=np.array([record["i"],record["xe"]])
            np.testing.assert_allclose(score,expected,rtol=2e-5,atol=1e-5)
            compare[str(seed)]=dict(initial_relative_l2_pct=score.tolist(),max_abs_delta_vs135=float(max(abs(score-expected))))
    checks={f"L{k}":dict(weights_sha256=prep["fit"]["weights_sha256"],fit_layouts=prep["norm"]["layouts"].tolist(),
                          validation=prep["fit"]["fits"]["gru_dt"],fit_ids=prep["fit"]["fit_ids"],
                          selection_ids=prep["fit"]["selection_ids"]) for k,prep in prepared.items()}
    report=dict(schema="Native input is nine equally spaced hours ending at issue, fixed channels H08 upper (2), E05 lower (15), E11 lower (21), each weighted 3 layers. Regional power divided by contemporaneous 4553-node arithmetic mean; fold/layout-specific equilibrium conversion performed by this module. Other inputs: public boron ppm, core load fraction, clock, physical gap, one geometry-context scalar; no future target or control enters GRU.",
                convention="L0 uses L0-held weights and L1 uses L1-held. L2 uses 135's fixed L0-fold checkpoint; L2 is present in that fold's training layout set, N02 is absent from fit and selection cases. 139/140 Ridge observers instead read 17 half-hour frames and up to dozens of locations. This network remains the historical three-channel observer.",
                seeds=seeds.tolist(),cases=provenance,n02_check=compare,folds=checks,
                source_sha256={p.name:digest(p) for p in (Path(__file__),HERE/"sparse_start135.py",FIXED/"datasets.py",FIXED/"time_sampling.py",SCALERS)},
                temporary_output=str(out))
    write_json(HERE/"network_start141.json",report)
    print("seeds",seeds.tolist(),"cases",ordered,"N02",compare,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources",type=Path,default=TRUTHS)
    parser.add_argument("--output",type=Path,default=OUTPUT)
    parser.add_argument("--compile-scalers",action="store_true",help="Rebuild the packaged fit-only scaling constants.")
    args=parser.parse_args()
    torch.set_num_threads(1)
    if args.compile_scalers:
        freeze_scalers()
    files=[OLD_HISTORY]+[p for p in sorted(args.sources.glob("*.npz"))
                         if re.fullmatch(r"[A-Z][0-9]+_L[012](?:_original)?",p.stem)]
    execute([p for p in files if p.is_file()],args.output)

