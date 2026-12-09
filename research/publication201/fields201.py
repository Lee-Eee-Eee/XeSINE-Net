"""Measure where the recovered xenon field changes, using frozen XeSINE-Net."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import sys
from time import perf_counter
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parent
sys.path.insert(0, str(RESEARCH / "publication200"))
from replay200 import (AFFINE, FIXED, MLP, HUBER, STUDENT, NEURAL, ARCHIVE, CACHE, ROBUST, TRUE,
                       _frozen_h4, _preload_physics, atomic_json, data196, np, original, propagate, read, torch)

STARTS = [(NEURAL, "nominal_window"), (NEURAL, "synthetic_distortion"),
          (NEURAL, "upper_band_outage"), (HUBER, "synthetic_distortion"),
          (STUDENT, "synthetic_distortion")]
METHODS = (AFFINE, MLP, FIXED)
MODES = ("core_mean", "axial", "within_layer", "non_octant", "full")

def geometry():
    mapping = read(RESEARCH/"sensor_geometry136/geometry_mapping.json")
    cells = sorted(mapping["assemblies"], key=lambda c: c["radial_channel_index_0"])
    xy = np.array([[cell["x_cm"],cell["y_cm"]] for cell in cells])
    center = (xy.min(axis=0)+xy.max(axis=0))/2
    orbits, index = np.unique(np.sort(np.round(abs(xy-center),8),axis=1),axis=0,return_inverse=True)
    assert len(orbits) == 26
    assignment = np.eye(len(orbits))[index]
    projector = (assignment/assignment.sum(axis=0)) @ assignment.T
    np.testing.assert_allclose(projector@projector,projector,atol=1e-12)
    return projector


def components(change, layer_weight, octant):
    """Orthogonal in volume: whole-core mean, axial contrast and within-layer contrast."""
    layer = change.mean(axis=-1)
    global_mean = layer @ layer_weight
    axial = layer-global_mean[..., None]
    spatial = change-layer[..., None]
    asym = change-change@octant
    within_energy = (spatial**2).mean(axis=-1)@layer_weight
    asym_energy = (asym**2).mean(axis=-1)@layer_weight
    axial_energy = axial**2@layer_weight
    full_energy = (change**2).mean(axis=-1)@layer_weight
    np.testing.assert_allclose(global_mean**2+axial_energy+within_energy,full_energy,rtol=2e-12,atol=1e-12)
    assert (asym_energy-within_energy < 1e-10).all()
    return np.stack([global_mean**2,axial_energy,within_energy,asym_energy,full_energy],axis=-1)


def statistics(clock, paths, reference, origin_index, eq, weights, projector):
    late = clock >= 28.
    denom = np.ptp(clock[late])
    variation = lambda x: 100*(x[...,late,:]-x[...,origin_index,None,:])/eq
    y = variation(reference).reshape(-1,29,157)
    z = variation(paths).reshape(*paths.shape[:-2],-1,29,157)
    energies = components(z-y,weights,projector)
    signal = components(y,weights,projector)
    rms = lambda values: np.sqrt(np.trapezoid(values,clock[late],axis=-2)/denom)
    return rms(energies),rms(signal)


def case(cohort, name, archived, current, operators, heads, h4, projector):
    archive_dir = ARCHIVE if cohort=="171" else RESEARCH/"diagnostics184"
    with (ZipFile(archive_dir/f"references{cohort}.zip") as z,
          np.load(CACHE/f"{cohort}__{name}.npz",allow_pickle=False) as a):
        raw = z.read(f"{name}/trajectory.npz")
        expected = original.json_member(z,f"{name}/audit.json")["trajectory_sha256"]
        if sha256(raw).hexdigest() != expected:
            raise ValueError(name)
        with np.load(BytesIO(raw),allow_pickle=False) as f:
            use = f["time_h"] >= 0.
            clock = f["time_h"][use]
            reference = f["ix"][use,1]
            np.testing.assert_array_equal(a["clock"],clock)
        truth,fc,_,coords,volume = data196.score_context(a,h4=h4)
        vw = volume.reshape(29,157)
        layer_weights = vw.sum(axis=-1)/vw.sum()
        np.testing.assert_allclose(vw/vw.sum(),np.broadcast_to(layer_weights[:,None]/157,vw.shape),rtol=0.,atol=1e-12)
        index = np.searchsorted(clock,fc.hours[0])
        assert clock[index]==fc.hours[0]
        fields = [truth]
        ids = [TRUE]
        for observer,view in STARTS:
            j=a["conditions"].tolist().index(view)
            delta = archived["coefficient_updates"][observer][j]
            fields.append(a["prior_issue"][j]*np.exp(np.einsum("m,min->in",delta,a["B_a"])))
            ids.append(f"{observer}/{view}")
        fields=np.array(fields)
        physical,_ = operators.frozen_operators(fc.layout,torch.device("cpu"))
        eq=physical.eq_ix[fc.layout,1].numpy()
        out = {k:{} for k in ids}
        for mode in METHODS:
            label = "ridge" if mode==AFFINE else mode
            rate = heads[fc.layout][f"tail_{label}164"].correction
            pred,_,_ = propagate(fields,fc,clock,physical,rate)
            axis = original.signal_axes(pred.reshape(-1,4553),coords[1],coords[2]).reshape(pred.shape[:2])
            true_axis = original.signal_axes(reference,coords[1],coords[2])
            late = clock>=28.
            error = np.sqrt(np.trapezoid((axis[:,late]-true_axis[late])**2,clock[late],axis=-1)/np.ptp(clock[late]))
            np.testing.assert_allclose(error,[current["starts"][k]["rates"][mode]["late_axial_rmse_pp"] for k in ids],
                                       atol=5e-8,rtol=0)
            rmse,signal = statistics(clock,pred,reference,index,eq,layer_weights,projector)
            for k,e in zip(ids,rmse,strict=True):
                out[k][mode]=dict(zip(MODES,e.tolist(),strict=True))
    return dict(group=archived["group"], layout=fc.layout, return_h=float(fc.hours[0]), starts=out,
                reference_signal=dict(zip(MODES,signal.tolist(),strict=True)))

def grouped(cases, obtain):
    values={}
    for c in cases.values():
        values.setdefault(c["group"],[]).append(obtain(c))
    return np.array([np.mean(g,axis=0) for g in values.values()])

def summarize(cases):
    rng = np.random.default_rng(20103)
    tags=next(iter(cases.values()))["starts"]
    modes=MODES
    med=lambda v:np.median(v,axis=0)
    pack=lambda v:dict(zip(modes,v.tolist(),strict=True))
    results=dict(group_count=len({c["group"] for c in cases.values()}),
                 reference_median_rms=pack(med(grouped(cases,lambda c:list(c["reference_signal"].values())))))
    for tag in tags:
        vals={m:grouped(cases,lambda c:list(c["starts"][tag][m].values())) for m in METHODS}
        out=dict(medians={m:pack(med(v)) for m,v in vals.items()})
        for against in (AFFINE,MLP):
            gain=vals[against]-vals[FIXED]
            idx=rng.integers(len(gain),size=(10000,len(gain)))
            ci=np.quantile(np.median(gain[idx],axis=1),[.025,.975],axis=0)
            out[f"{FIXED}_versus_{against}"]=dict(wins=pack((gain>1e-8).sum(axis=0)),
                losses=pack((gain< -1e-8).sum(axis=0)),median_gain=pack(med(gain)),
                interval95=dict(zip(MODES,ci.T.tolist(),strict=True)))
        results[tag]=out
    return results

def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    start=perf_counter()
    operators=_preload_physics()
    heads=original.assemble_heads(*original.WEIGHTS)
    projector=geometry()
    h4=_frozen_h4()
    datasets={}
    for cohort in ("171","184"):
        robust=read(ROBUST.with_name(f"robust_replay199_{cohort}.json"))["cases"]
        current=read(RESEARCH/"publication200"/("replay200.json" if cohort=="171" else "replay200_184.json"))["cases"]
        assert set(robust)==set(current)
        def score(name):
            v=case(cohort,name,robust[name],current[name],operators,heads,h4,projector)
            print(cohort,name,flush=True)
            return name,v
        with ThreadPoolExecutor(max_workers=4) as pool:
            cases=dict(pool.map(score,robust))
        datasets[cohort]=dict(cases=cases,summary=summarize(cases))
    atomic_json(HERE/"fields201.json",dict(seconds=perf_counter()-start,
        metric="Volume and time RMS of 100*[Xe(t)-Xe(t_R)]/Xe_equilibrium, scored at issue +28 to +72 h.",
        grouping="171 independent histories; 184 averages two loadings per history before paired statistics.",
        decomposition="Volume orthogonal global/axial/within-layer. Non-octant is a component within the layer.",
        cohorts=datasets))
    print(f"Archived full-field replay: {perf_counter()-start:.1f} s",flush=True)

if __name__ == "__main__":
    main()
