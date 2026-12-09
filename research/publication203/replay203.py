"""Same-scan retrospective replay of frozen XeSINE-Net and space-time interpolation."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
from zipfile import ZipFile
import json
import os
import sys

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parent
sys.dont_write_bytecode = True
sys.path[:0] = [str(RESEARCH / sub) for sub in
                ("publication200", "publication201", "diagnostics184", "upgrade183")]
from replay200 import (AFFINE, ARCHIVE, CACHE, EPS, FIXED, HUBER, MLP, NEURAL, ROBUST, STUDENT,
                       TRUE, _frozen_h4, _preload_physics, atomic_json, data196, np,
                       original, propagate, read, spatial_power, torch)
from corr_assimilation197 import SEEDS, load_model, signature
from corr_models197 import prepare_case
from fields201 import MODES, geometry, statistics
import benchmark_eim184 as st
import eim183
import contrast144
import recovery_score158

PHASE = data196.phase195
ST = "Space-time LS"
EIM_START = "Space-time initial"
ID_FIELDS = ("jac", "valid", "diagonal_R", "residual", "observed_offset", "sigma", "mean", "R", "position")
OBSERVERS = (NEURAL, HUBER, STUDENT)
RATES = (AFFINE, MLP, FIXED)
DET_METRICS = ("late_axial_rmse_pp", "issue_axial_xe_pp", "field_axial_pp", "field_within_layer_pp",
               "field_full_pp", "power24_return_pct", "power48_return_pct")
TIME_METRICS = ("late_extremum_h", "decay_ratio")
PLAN = read(HERE / "protocol203.json")
VIEWS = tuple(PLAN["views"])
LEADS = tuple(PLAN["power_leads_after_return_h"])


def recover_training_paths():
    """Recover already archived inputs from their Windows TEMP paths when needed."""
    tmp = os.environ.get("TEMP")
    if not tmp:
        return
    root = Path(tmp)
    paths = ((eim183, "SOURCE_S01", root / eim183.SOURCE_S01.name),
             (contrast144, "PACKS", root / contrast144.PACKS.name),
             (recovery_score158, "NATIVE", root / "xesine_subhour146/native"))
    for module, key, candidate in paths:
        if not getattr(module, key).is_dir() and candidate.is_dir():
            setattr(module, key, candidate)


def same_scan_blocks(a, request):
    """Apply the exact archived log offsets to the same registered raw observations."""
    history = request["history"]
    flux = np.asarray(history[st.FLUX_KEY])
    layout = int(a["layout"])
    scan = st.holdout.fixed_parameters(layout)
    scheduled = np.broadcast_to(scan["mask"][..., None], (17, 16, 3))
    np.testing.assert_array_equal(np.isfinite(flux), scheduled)
    if "assemblies" in history:
        np.testing.assert_array_equal(history["assemblies"], scan["coordinates"])
    indices = np.column_stack(np.nonzero(scheduled))
    np.testing.assert_array_equal(indices, np.column_stack([a[k] for k in ("frame", "site", "band")]))
    np.testing.assert_allclose(np.asarray(history["time_h"])-history["time_h"][-1],
                               np.arange(-16, 1)/2., atol=0., rtol=0.)
    np.testing.assert_array_equal(np.asarray(history["load_fraction"])[a["frame"]], a["load"])
    if request["layout"] != layout or request["plan"] != json.loads(str(a["plan"])):
        raise ValueError("Plan or layout mismatch between replay cache and source request")
    local, mask, _, _ = data196.legacy.base.raw_prefix(request)
    np.testing.assert_array_equal(mask.reshape(scheduled.shape), scheduled)
    expected = local[mask][None] + a["observed_offset"]
    np.testing.assert_allclose(a["log_flux"], np.where(a["valid"], expected, 0.), atol=2e-12, rtol=0.)
    base_flux = np.log(flux[scheduled])
    _, load, boron, plan = st.informative_blocks(request)
    public = (np.asarray(load), np.asarray(boron), plan)
    return base_flux, public


def masked_st(model, base_flux, public, offset, visible, clock):
    """Use the original stage-183 penalty on the frozen full-scan design."""
    basis = model.modes[:, :st.RANK]
    design = model.measurements.T @ basis
    full_gram = design.T @ design
    penalty = st.RELATIVE_PENALTY * np.trace(full_gram) / basis.shape[1]
    m = len(base_flux)
    local = (base_flux[visible] + offset[visible] - model.centers[0][visible]) / model.scales[0]
    x = np.concatenate((local, *((b-c)/s for b, c, s in
                                 zip(public, model.centers[1:], model.scales[1:], strict=True))))
    masked = np.concatenate((design[:m][visible], design[m:]), axis=0)
    coefficients = basis @ np.linalg.solve(masked.T @ masked + penalty*np.eye(basis.shape[1]), masked.T @ x)
    full_field = st.interpolate(model.predict(coefficients), st.GRID, clock)
    if not np.isfinite(full_field).all() or np.any(full_field <= 0.):
        raise ArithmeticError("ST reconstruction outside positive domain")
    np.testing.assert_allclose(full_field[:,2].mean(axis=-1), 1., atol=3e-7, rtol=0.)
    return full_field


def event_record(clock, curve, ref_curve, rated, native):
    match = original.rated_comparison(native, original.event_stats(clock[rated],curve[rated]))
    late = clock >= 28.
    axial_rmse = np.sqrt(np.trapezoid((curve[late]-ref_curve[late])**2,clock[late])/np.ptp(clock[late]))
    events = []
    for row in match["matched_cycles"]:
        a,b=row["reference"]["peak_to_trough_pp"]
        c,d=row["predicted"]["peak_to_trough_pp"]
        ref=row["reference"]["events"]
        est=row["predicted"]["events"]
        lead=est[-1]["lead_h"]-ref[-1]["lead_h"]
        decay=d/c-b/a
        events.append(dict(reference=[[e["kind"],float(e["lead_h"])] for e in ref],
                           late_extremum_h=abs(lead),signed_late_extremum_h=lead,
                           decay_ratio=abs(decay),signed_decay_ratio=decay))
    return dict(late_axial_rmse_pp=float(axial_rmse),matches=len(events),missed=match["missed_cycles"],
                false_cycles=match["unmatched_cycles"],
                false_in_negative=bool(match["false_cycle_in_negative_case"]),events=events)


def power_metrics(powers, q_ref):
    out = {}
    for i, h in enumerate(LEADS, 1):
        ret, change = spatial_power(powers[[0,i]], q_ref[[0,i]])
        out[f"power{h}_return_pct"] = ret
        out[f"power{h}_change_pct"] = change
    return out


def components(q, q_true_start, q_true_end, ref):
    """Return the exact three-step decomposition of power change error."""
    terms = {}
    scale = 100/np.linalg.norm(ref[0])
    for i, h in enumerate(LEADS, 1):
        diff = lambda v: (v[i]-v[0])*scale
        release = diff(q_true_end)
        readout = release-diff(ref)
        advance = diff(q_true_start)-release
        initial = diff(q)-diff(q_true_start)
        terms[h] = dict(
            readout_pct=float(np.linalg.norm(readout)),
            propagation_pct=float(np.linalg.norm(advance)),
            initial_pct=float(np.linalg.norm(initial)),
            ir_pp2=float(2*initial@readout), ip_pp2=float(2*initial@advance),
            rp_pp2=float(2*readout@advance),
            net_pct=float(np.linalg.norm(readout+advance+initial)),
        )
        np.testing.assert_allclose(terms[h]["net_pct"], spatial_power(q[[0,i]],ref[[0,i]])[0],
                                   rtol=0., atol=1e-10)
    return terms


def source_roster(cid):
    if cid == "171":
        return PHASE.holdout171_roster(), ARCHIVE, PHASE.read_holdout171_case
    return data196.legacy.roster()[0], RESEARCH/"diagnostics184", PHASE.read_184_case


@torch.inference_mode()
def cached_initial(a, archived, checkpoints, indices):
    prepared = prepare_case({key:a[key] for key in ID_FIELDS})
    net = torch.stack([model(prepared)[0] for model in checkpoints]).mean(0).numpy()
    saved = archived["coefficient_updates"]
    max_delta = float(np.max(np.abs(net[indices]-np.asarray(saved[NEURAL])[indices])))
    np.testing.assert_allclose(net[indices], np.asarray(saved[NEURAL])[indices], rtol=0., atol=2e-6)
    starts = {}
    for model in OBSERVERS:
        values = net if model==NEURAL else np.asarray(saved[model])
        for k, i in zip(VIEWS, indices, strict=True):
            starts[(model,k)] = a["prior_issue"][i]*np.exp(np.einsum("m,min->in", values[i], a["B_a"]))
    return starts, max_delta


def replay_case(cid, name, row, directory, request, archived, old, st_model, checkpoints,
                operators, heads, h4, symmetric, original_st):
    with (np.load(CACHE/f"{cid}__{name}.npz", allow_pickle=False) as source,
          ZipFile(directory/f"references{cid}.zip") as z):
        base_flux, public = same_scan_blocks(source, request)
        raw = z.read(f"{name}/trajectory.npz")
        expected = original.json_member(z,f"{name}/audit.json")["trajectory_sha256"]
        if sha256(raw).hexdigest()!=expected:
            raise ValueError(f"Wrong reference for {name}")
        with np.load(BytesIO(raw),allow_pickle=False) as f:
            use = f["time_h"] >= 0.
            clock, reference, raw_q = f["time_h"][use], f["ix"][use], f["power"][use]
        np.testing.assert_array_equal(source["clock"],clock)
        truth, fc, q24, coords, volume = data196.score_context(source, h4=h4)
        np.testing.assert_array_equal(truth,reference[0])
        np.testing.assert_allclose(clock,old["reference_time_h"],atol=0.,rtol=0.)
        hours = np.array([fc.hours[0], *(fc.hours[0]+h for h in LEADS)])
        slots = np.searchsorted(clock,hours)
        np.testing.assert_array_equal(clock[slots],hours)
        q_ref = raw_q[slots]/raw_q[slots].mean(axis=-1,keepdims=True)
        np.testing.assert_allclose(q_ref[:2], q24, atol=1e-12, rtol=0.)
        phys, _ = operators.frozen_operators(fc.layout,torch.device("cpu"))
        eq = phys.eq_ix[fc.layout,1].numpy()
        axial = lambda v: original.signal_axes(v, coords[1], coords[2])
        offset = axial(eq[None])[0]
        ref_curve = axial(reference[:,1])-offset
        np.testing.assert_allclose(ref_curve,old["reference_curve_pp"],rtol=0.,atol=1e-10)
        rated = clock >= hours[0]
        native = original.event_stats(clock[rated], ref_curve[rated])
        assert len(native["cycles"])==old["reference_cycle_count"]
        volumes = volume.reshape(29,157).sum(axis=-1)/volume.sum()
        local_indices=[source["conditions"].tolist().index(v) for v in VIEWS]
        starts, max_delta = cached_initial(source,archived,checkpoints,local_indices)
        starts[(TRUE,TRUE)] = truth
        q_reference_stock = fc.readout(reference[slots])
        effect = {}
        public_mask = {}
        for v,i in zip(VIEWS,local_indices,strict=True):
            keep = source["valid"][i]
            error = source["observed_offset"][i]
            public_mask[v] = dict(valid=int(keep.sum()), total=len(keep),
                                  scan_digest=sha256(np.ascontiguousarray(
                                      np.r_[keep,base_flux[keep]+error[keep]]).tobytes()).hexdigest())
            try:
                fields=masked_st(st_model,base_flux,public,error,keep,clock)
                if not np.all(keep):
                    hidden_offset = error.copy()
                    hidden_offset[~keep] = 100.
                    unchanged = masked_st(st_model,base_flux,public,hidden_offset,keep,clock)
                    np.testing.assert_array_equal(fields,unchanged)
            except ArithmeticError as exc:
                effect[v] = dict(status=str(exc))
                continue
            stats=event_record(clock,axial(fields[:,1])-offset,ref_curve,rated,native)
            if v=="nominal_window":
                if not np.all(keep) or np.any(error != 0):
                    raise ValueError("Nominal failed archival all-rows check")
                np.testing.assert_allclose(fields,original_st,rtol=2e-10,atol=2e-8)
            fields_rmse, _ = statistics(clock,fields[None,:,1],reference[:,1],slots[0],eq,volumes,symmetric)
            base = dict(stats, issue_axial_xe_pp=float(abs(axial(fields[0,1:2])[0]-axial(truth[1:2])[0])),
                        **{"field_"+m+"_pp":float(val) for m,val in zip(MODES,fields_rmse[0],strict=True)})
            q_native = fields[slots,2]
            q_h4 = fc.readout(fields[slots,:2])
            effect[v] = dict(status="ok",
                             native=dict(base,**power_metrics(q_native,q_ref)),
                             h4=dict(base,**power_metrics(q_h4,q_ref)))
            starts[(EIM_START,v)] = fields[0,:2]
        if effect["nominal_window"]["status"]!="ok":
            raise ArithmeticError(f"{name}: archival nominal ST reconstruction failed")
        ordered=list(starts)
        arr=np.stack(list(starts.values()))
        q_clock=SimpleNamespace(layout=fc.layout,plan=fc.plan,hours=hours)
        traces={TRUE:{TRUE:{}},**{k:{v:{} for v in VIEWS} for k in (*OBSERVERS,EIM_START)}}
        for rate in RATES:
            correction=heads[fc.layout][f"tail_{'ridge' if rate==AFFINE else rate}164"].correction
            paths,endpoints,raw_power=propagate(arr,q_clock,clock,phys,correction)
            predictions=fc.readout(endpoints)
            q_true_start=predictions[ordered.index((TRUE,TRUE))]
            rms,ref_rms=statistics(clock,paths,reference[:,1],slots[0],eq,volumes,symmetric)
            curves=axial(paths.reshape(-1, 4553)).reshape(paths.shape[:2])-offset
            for i,(model,v) in enumerate(ordered):
                current = event_record(clock,curves[i],ref_curve,rated,native)
                current.update(power_metrics(predictions[i],q_ref))
                current.update({"field_"+m+"_pp":float(val) for m,val in zip(MODES,rms[i],strict=True)})
                current["issue_axial_xe_pp"]=float(abs(axial(arr[i,1:2])[0]-axial(truth[1:2])[0]))
                current["power_terms"]=components(predictions[i],q_true_start,q_reference_stock,q_ref)
                current["native_power"]=power_metrics(raw_power[i],q_ref)
                if model!=EIM_START:
                    old_key=TRUE if model==TRUE else f"{model}/{v}"
                    back=old["starts"][old_key]["rates"][rate]
                    for new,prev in (("late_axial_rmse_pp","late_axial_rmse_pp"),
                                     ("power24_return_pct","power_pct_return"),
                                     ("power48_return_pct","power48_pct_return")):
                        np.testing.assert_allclose(current[new],back[prev],atol=5e-7,rtol=0.)
                    for which in ("matches","missed","false_cycles","false_in_negative"):
                        assert current[which]==back[which], (cid,name,old_key,rate,which)
                traces[model][v][rate]=current
        print(cid,name,"visible:",[q["valid"] for q in public_mask.values()],flush=True)
        return dict(group=row["group"],layout=fc.layout,return_h=float(hours[0]),
                    true_cycles=len(native["cycles"]),reference_rms_pp=dict(zip(MODES,ref_rms.tolist(),strict=True)),
                    maximum_modal_replay_difference=max_delta,nominal_space_time_parity=True,
                    public_scan=public_mask, space_time=effect, runs=traces,
                    truth_endpoint_h4=power_metrics(q_reference_stock,q_ref))


def shared_event(left,right,field):
    index=lambda row:{tuple(map(tuple,event["reference"])):event[field] for event in row["events"]}
    a,b=index(left),index(right)
    keys=sorted(a.keys() & b.keys())
    if keys:
        return float(np.median([a[k] for k in keys])),float(np.median([b[k] for k in keys]))
    return None,None


def grouped(gains):
    out={}
    for condition, seq in gains:
        out.setdefault(condition,[]).append(seq)
    return {g:float(np.mean(values)) for g,values in out.items()}


def compare(cases, left, right, rng):
    rows = [(n,c["group"],left(c),right(c)) for n,c in cases.items()]
    usable=[(n,g,a,b) for n,g,a,b in rows if a is not None and b is not None]
    positive = ("matches","missed","false_cycles","false_in_negative")
    out=dict(total_histories=len({g for _,g,_,_ in rows}),total_trajectories=len(rows),
             qualified_trajectories=len(usable),missing=[n for n,g,a,b in rows if a is None or b is None],
             totals={side:{m:sum(c[m] for (_,_,a,b) in usable for c in (a if side=="left" else b,))
                           for m in positive} for side in ("left","right")}, metrics={})
    for m in (*DET_METRICS,*TIME_METRICS,"power24_change_pct","power48_change_pct"):
        pairs = [(n,g,*shared_event(a,b,m)) if m in TIME_METRICS else (n,g,a[m],b[m])
                 for n,g,a,b in usable]
        values = [(n,g,x,y) for n,g,x,y in pairs if x is not None and y is not None]
        conditional_medians = {
            s:float(np.median(list(grouped((g,v[i]) for _,g,*v in values).values())))
            if values else None for i,s in enumerate(("left","right"))
        }
        gains = grouped((g,y-x) for _,g,x,y in values)
        a = np.array(list(gains.values()))
        if len(a):
            draw = rng.integers(len(a),size=(10000,len(a)))
            lo,hi=np.quantile(np.median(a[draw],axis=1),[.025,.975])
            win,loss=int(sum(a>EPS)),int(sum(a< -EPS))
            out["metrics"][m]=dict(
                group_n=len(a),trace_n=len(values),wins=win,losses=loss,ties=len(a)-win-loss,
                median_gain=float(np.median(a)),interval95=[float(lo),float(hi)],
                matched_medians=conditional_medians,group_gain=gains,
                trace_gain={n:float(y-x) for n,_,x,y in values})
    return out


def overview(cases):
    rng=np.random.default_rng(203001)
    out={}
    for v in VIEWS:
        def fc(c, model, rate=FIXED):
            return c["runs"][model][TRUE if model==TRUE else v].get(rate)
        def st_score(c, method="native"):
            return c["space_time"][v].get(method)
        net=lambda c:fc(c,NEURAL)
        truth=lambda c:fc(c,TRUE)
        contrasts = dict(
            net_vs_space_time=compare(cases,net,st_score,rng),
            net_vs_space_time_same_h4=compare(cases,net,lambda c:st_score(c,"h4"),rng),
            st_h4_vs_st_native=compare(cases,lambda c:st_score(c,"h4"),st_score,rng),
            physics_from_st_start_vs_direct_st_shared_h4=compare(
                cases,lambda c:fc(c,EIM_START),lambda c:st_score(c,"h4"),rng),
            net_vs_st_start_same_fixed_h4=compare(cases,net,lambda c:fc(c,EIM_START),rng),
            net_vs_huber=compare(cases,net,lambda c:fc(c,HUBER),rng),
            net_vs_student=compare(cases,net,lambda c:fc(c,STUDENT),rng),
            fixed_vs_affine=compare(cases,net,lambda c:fc(c,NEURAL,AFFINE),rng),
            fixed_vs_mlp=compare(cases,net,lambda c:fc(c,NEURAL,MLP),rng),
            true_fixed_vs_affine=compare(cases,truth,lambda c:fc(c,TRUE,AFFINE),rng),
            true_fixed_vs_mlp=compare(cases,truth,lambda c:fc(c,TRUE,MLP),rng),
            true_initial_vs_net_initial=compare(cases,truth,net,rng),
        )
        out[v]=contrasts
    return out


def verify_nominal_archive(cid, name, request, clock, directory, loaded, legacy):
    fields = st.predict(loaded,request,clock)
    if cid=="171":
        reference=legacy[name]
        return fields, reference
    with ZipFile(directory/"predictions184.zip") as z:
        with np.load(BytesIO(z.read(f"{name}.npz")),allow_pickle=False) as f:
            m = f["methods"].tolist().index("space_time_ls")
            edge,xy=original.geometry()[2],original.transverse_geometry()[0]
            eq=original.physical_model(request["layout"]).eq_ix[request["layout"],1:2].numpy()
            curve=original.signal_axes(fields[:,1],edge,xy)-original.signal_axes(eq,edge,xy)[0]
            np.testing.assert_allclose(curve,f["xe_axial_pp"][m],atol=5e-8,rtol=0.)
            np.testing.assert_allclose(fields[np.searchsorted(clock,f["power_sample_h"]),2],
                                       f["qe"][m],atol=5e-8,rtol=0.)
    return fields,None


def main():
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("--workers",type=int,default=3)
    cli.add_argument("--smoke",action="store_true",help="Qualification only, one case per cohort")
    args=cli.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    start=perf_counter()
    recover_training_paths()
    st_frozen=st.fit_frozen()
    legacy=read(RESEARCH/"upgrade183/eim183.json")["cases"]
    training={row["group"] for row in st.frozen_rows("train_development").values()}
    validation={row["group"] for row in st.frozen_rows("validation").values()}
    lock=read(RESEARCH/"publication197/screen_dev197.lock.json")
    ident=signature()
    checkpoints=[load_model(NEURAL,lock["winner"],seed,ident) for seed in SEEDS]
    ops=_preload_physics()
    heads=original.assemble_heads(*original.WEIGHTS)
    h4=_frozen_h4()
    sym=geometry()
    cohorts={}
    for cid in PLAN["cohorts"]:
        roster,directory,reader=source_roster(cid)
        if {r["group"] for r in roster.values()} & (training|validation):
            raise ValueError("Shared parent between evaluation and space-time build/selection")
        with ZipFile(directory/f"observations{cid}.zip") as obs, ZipFile(directory/f"references{cid}.zip") as ref:
            receipts=PHASE.collections_171(obs,ref,roster) if cid=="171" else None
            chosen=list(roster)[:1] if args.smoke else list(roster)
            inputs={n:reader(n,roster[n],obs,ref,receipts)[:2] for n in chosen}
        archived=read(ROBUST.with_name(f"robust_replay199_{cid}.json"))["cases"]
        old=read(RESEARCH/"publication200"/("replay200.json" if cid=="171" else "replay200_184.json"))["cases"]
        assert set(roster)==set(archived)==set(old)
        def one(n):
            req,clock=inputs[n]
            frozen,prior=verify_nominal_archive(cid,n,req,clock,directory,st_frozen,legacy)
            record=replay_case(cid,n,roster[n],directory,req,archived[n],old[n],
                               st_frozen.models[req["layout"]],checkpoints,ops,heads,h4,sym,frozen)
            if prior:
                baseline=record["space_time"]["nominal_window"]["native"]
                np.testing.assert_allclose(baseline["late_axial_rmse_pp"],prior["xe_late_axial_rmse_pp"],
                                           rtol=0.,atol=5e-8)
                np.testing.assert_allclose(baseline["power24_change_pct"],
                                           prior["power"]["24"]["redistribution_error_pct_of_native_change"],
                                           rtol=0.,atol=2e-6)
            return n,record
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            cases=dict(pool.map(one,chosen))
        cohorts[cid]=dict(cases=cases,comparisons=overview(cases))
        if not args.smoke:
            atomic_json(HERE/f"replay203_{cid}.json",cohorts[cid])
    result=dict(protocol=PLAN,seconds=perf_counter()-start,cohorts=cohorts,
                archive_nominal_ST="Stage183 case scores for 171; prereveal predictions ZIP for 184")
    atomic_json(HERE/("smoke203.json" if args.smoke else "replay203.json"),result)
    print(f"Complete ({result['seconds']:.1f} s)",flush=True)


if __name__=="__main__":
    main()
