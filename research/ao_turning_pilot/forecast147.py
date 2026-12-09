"""Deploy the frozen XeSINE-Net spatial observer and CfC forecast on a query-independent clock."""
from bisect import bisect_right
import numpy as np
import torch

from observer142 import HEIGHTS
from runtime147 import (CFCS, FIXED_CFCS, FIXED_SEEDS, HIDDEN, OBSERVERS, RIDGE, geometry,
                        physical_model, public_history, relative_power, scan_calibration,
                        scan_inventory, selected_cfc, spatial_inventory)

TRAINING_HORIZON_H = 12.


def positive_array(value,label):
    a = np.asarray(value,dtype=float)
    if a.ndim != 1 or not len(a) or not np.isfinite(a).all() or (a<=0).any():
        raise ValueError(f"{label} must be a nonempty vector of finite positive loads")
    return a


class LoadPlan:
    """Right-continuous constant segments, or the existing hourly end/mean convention."""
    def __init__(self, plan, issue_load):
        self.issue = float(issue_load)
        if "segments" in plan:
            if "end_load_fraction" in plan or "mean_load_fraction" in plan:
                raise ValueError("Supply explicit segments or hourly end/mean loads")
            rows = np.asarray(plan["segments"],dtype=float)
            if rows.ndim!=2 or rows.shape[1]!=3 or not len(rows) or not np.isfinite(rows).all():
                raise ValueError("segments must be finite [start_h, end_h, load_fraction] triples")
            last = 0.
            starts,values = [],[]
            for start,end,load in rows:
                if abs(start-last)>1e-12 or end<=last or load<=0:
                    raise ValueError("segments must start at zero, cover the plan consecutively, and have positive load")
                if not values or load != values[-1]:
                    starts.append(last)
                    values.append(float(load))
                last=float(end)
            self.kind = "explicit_segments"
            self.starts = np.asarray(starts)
            self.values = np.asarray(values)
            self.horizon = last
            self.terminal = float(plan.get("terminal_load_fraction",values[-1]))
            if not np.isfinite(self.terminal) or self.terminal<=0:
                raise ValueError("terminal_load_fraction must be finite and positive")
        else:
            if "terminal_load_fraction" in plan:
                raise ValueError("terminal_load_fraction belongs to an explicit segment plan")
            self.ends = positive_array(plan["end_load_fraction"],"end_load_fraction")
            self.values = positive_array(plan["mean_load_fraction"],"mean_load_fraction")
            if self.ends.shape!=self.values.shape:
                raise ValueError("Hourly end and mean vectors must have the same length")
            self.kind = "hourly_means_with_observed_endpoints"
            self.horizon = float(len(self.ends))
            self.starts = np.arange(len(self.ends),dtype=float)

    def endpoint(self,t):
        if t==0:
            return self.issue
        if self.kind=="explicit_segments":
            if t==self.horizon:
                return self.terminal
            return self.values[bisect_right(self.starts,t)-1]
        if t==int(t):
            return self.ends[int(t)-1]
        return self.values[int(t)]

    def interval(self,a,b):
        # All permanent plan boundaries are internal anchors. A requested point may
        # split only the last constant part and therefore uses the same interval load.
        middle = (a+b)/2.
        return self.values[bisect_right(self.starts,middle)-1]

    def clock(self,until):
        half_hours=np.arange(int(np.floor(2*until))+1, dtype=float)/2.
        events=self.starts[(self.starts>0)&(self.starts<=until)]
        return np.unique(np.r_[half_hours,events,self.horizon if self.horizon<=until else []])


def observation(request, fixed, *, scan_parameters=scan_calibration, spatial_state=spatial_inventory,
                reading_key="regional_power"):
    layout = request["layout"]
    if type(layout) is not int or layout not in (0,1):
        raise ValueError("This release includes the calibrated layouts 0 and 1")
    source=request["history"]
    if request.get("objective","initial")!="initial" or "seed" in request:
        raise ValueError("This release uses the registered initial-state observer with fixed weights")
    public = public_history(source)
    physics = physical_model(layout)
    geometry()
    if fixed:
        scan=scan_parameters(layout)
        if source.get("scan_phase",request.get("scan_phase",0))!=0:
            raise ValueError("Fixed-scan Ridge requires phase 0")
        if "assemblies" not in source and request.get("estimator")!="scan16":
            raise ValueError("The fixed Ridge requires named calibrated positions or the legacy scan16 schema")
        names=source.get("assemblies",scan["coordinates"].tolist())
        bands=source.get("height_bands",list(HEIGHTS))
        if len(names)!=16 or set(names)!=set(scan["coordinates"].tolist()) or len(bands)!=3 or set(bands)!=set(HEIGHTS):
            raise ValueError("Fixed Ridge requires the registered 16 components and three height bands")
        values=np.asarray(source[reading_key],dtype=float)
        if values.shape!=(17,16,3):
            raise ValueError("Fixed Ridge requires 17 frames, 16 positions and three bands")
        if "valid_mask" in source:
            mask=np.asarray(source["valid_mask"])
            if mask.dtype.kind!="b" or mask.shape!=values.shape:
                raise ValueError("valid_mask must be a matching boolean array")
            values=np.where(mask,values,np.nan)
        values=values[:,[names.index(n) for n in scan["coordinates"].tolist()]][:,:,[bands.index(n) for n in HEIGHTS]]
        if not np.array_equal(np.isfinite(values),np.broadcast_to(scan["mask"][...,None],values.shape)):
            raise ValueError("Fixed Ridge requires exactly the registered phase-zero readouts (no missing scheduled value)")
        if np.min(values[scan["mask"]]) <= 0:
            raise ValueError("Fixed Ridge requires positive readings at all scheduled positions")
        start = scan_inventory(layout, physics, scan, values, public)
        return start, physics, np.isfinite(values).sum(axis=(1,2))
    if request.get("estimator","spatial_gru")!="spatial_gru":
        raise ValueError("Use a spatial_gru observation history, or select the calibrated scan16 alternative")
    if "scan_phase" in source or "scan_phase" in request:
        raise ValueError("Spatial GRU uses the observed mask rather than a scan_phase")
    start, counts = spatial_state(layout, physics, source, public)
    return start, physics, counts


@torch.inference_mode()
def forecast(request, *, physics_only=False, fixed_scan_ridge=False, fixed_scan_cfc=False,
             extrapolate_cfc=False):
    """Return physical I/X and normalized relative power in native 29 x 157 order."""
    return forecast_with_observer(request, observe=observation, spatial_hashes=OBSERVERS,
                                  ridge_hash=RIDGE, physics_only=physics_only,
                                  fixed_scan_ridge=fixed_scan_ridge, fixed_scan_cfc=fixed_scan_cfc,
                                  extrapolate_cfc=extrapolate_cfc)


@torch.inference_mode()
def forecast_with_observer(request, *, observe, spatial_hashes, ridge_hash, physics_only=False,
                           fixed_scan_ridge=False, fixed_scan_cfc=False, extrapolate_cfc=False):
    if fixed_scan_cfc and (physics_only or fixed_scan_ridge):
        raise ValueError("Choose either the fixed-scan CfC or the physical-only forecast")
    fixed=fixed_scan_cfc or fixed_scan_ridge or request.get("estimator")=="scan16"
    if fixed and request.get("estimator","spatial_gru") not in ("scan16","spatial_gru"):
        raise ValueError("Fixed Ridge requires a supported named-scan or scan16 input")
    start,physics,counts=observe(request,fixed)
    layout=request["layout"]
    source=request["history"]
    issue=float(source["load_fraction"][-1])
    plan=LoadPlan(request["plan"],issue)
    query=np.asarray(request.get("query_h", np.unique(np.r_[np.arange(np.floor(plan.horizon)+1),plan.horizon])),
                     dtype=float)
    if query.ndim!=1 or not len(query) or not np.isfinite(query).all() or (query<0).any() or (query>plan.horizon).any():
        raise ValueError("query_h must be a nonempty list of finite times in the supplied plan")
    use_cfc = fixed_scan_cfc or (not fixed and not physics_only)
    if extrapolate_cfc and not use_cfc:
        raise ValueError("Research-only CfC extrapolation requires a CfC mode")
    model = selected_cfc(layout, fixed_scan=fixed) if use_cfc else None
    loc=torch.tensor(layout,dtype=torch.long)
    ctx=physics.context[layout].item()
    initial=torch.as_tensor(start,dtype=torch.float64)
    seed_state=(initial,physics.encode(initial,loc),torch.zeros(1,HIDDEN),torch.zeros(1,12)) if use_cfc else (
        initial, None, None, None)

    def forward(old,a,b):
        base,coeff,hidden,residual=old
        mean=float(plan.interval(a,b))
        span=float(b-a)
        p=torch.tensor(mean,dtype=torch.float64)
        advanced=physics.advance(base,p,p,loc,span)
        if residual is None:
            return advanced,None,None,None
        z=physics.encode(advanced,loc)
        f=torch.cat((coeff,(z-coeff)/span,coeff.new_tensor([mean,float(plan.endpoint(b)),ctx]))).float()
        hidden,residual=model.step(f[None],hidden,residual,f.new_tensor([[span]]))
        return advanced,z,hidden,residual

    def inventory(state):
        ix,_,_,residual=state
        if residual is not None:
            dz=(residual[0]*model.residual_unit).double().reshape(2,6)
            ix=ix*torch.exp(torch.einsum("knc,kc->kn",physics.basis_ix,dz))
        return ix

    def fields(state,t):
        ix=inventory(state)
        power=torch.tensor(float(plan.endpoint(t)),dtype=torch.float64)
        q=relative_power(physics,ix,layout,power)
        field=torch.cat((ix,q[None])).numpy().reshape(3,29,157)
        if not np.isfinite(field).all() or np.min(field)<=0 or abs(q.mean().item()-1)>1e-10:
            raise ArithmeticError("Invalid forecast concentration or relative power field")
        return field

    requested=np.unique(query)
    handover=use_cfc and not extrapolate_cfc and requested[-1]>TRAINING_HORIZON_H
    grid=plan.clock(requested[-1])
    results={}
    state=seed_state
    # Each requested time is served once from its own permanent left endpoint.
    # A reporting query never changes state or inserts a permanent step.
    for i,anchor in enumerate(grid):
        if i:
            state=forward(state,grid[i-1],anchor)
        if handover and anchor==TRAINING_HORIZON_H:
            # Begin a new physical trajectory at the fully corrected inventory; discard CfC memory.
            state=inventory(state),None,None,None
        j0=requested.searchsorted(anchor,side="left")
        j1=requested.searchsorted(grid[i+1],side="left") if i+1<len(grid) else len(requested)
        for time in requested[j0:j1]:
            snapshot=state if time==anchor else forward(state,anchor,time)
            results[float(time)]=fields(snapshot,time)
    bundle=np.stack([results[t] for t in query])
    names, xy, z_edges = geometry()
    mode="physical_with_cfc_residual" if use_cfc else "physical"
    per_lead=np.full(len(query),mode,dtype="<U40")
    if use_cfc:
        per_lead[query>TRAINING_HORIZON_H]=("research_cfc_extrapolation" if extrapolate_cfc
                                             else "physical_from_12h_cfc_inventory")
    per_lead[query==0]="observer_initialization"
    return dict(case_id=str(request.get("case_id","")),layout=layout,
                estimator="scan16" if fixed else "spatial_gru",
                propagation="cfc_then_physical" if handover else mode,propagation_by_lead=per_lead,
                extrapolate_cfc=extrapolate_cfc,
                lead_h=query,time_h=float(source["time_h"][-1])+query,
                load_fraction=np.asarray([plan.endpoint(t) for t in query]),
                iodine135_atoms_cm3=bundle[:,0]*1e24,xenon135_atoms_cm3=bundle[:,1]*1e24,
                power_relative_to_core_mean=bundle[:,2],local_readings_per_frame=np.asarray(counts),
                assembly=names.copy(), assembly_xy_cm=xy.copy(), layer_z_edges_cm=z_edges.copy(),
                internal_clock_h=grid, plan_kind=plan.kind,
                observer_sha256=ridge_hash if fixed else spatial_hashes[layout],
                correction_sha256=(FIXED_CFCS if fixed else CFCS)[layout] if use_cfc else "",
                correction_seed=(FIXED_SEEDS[layout] if fixed else 14601) if use_cfc else -1,
                training_horizon_h=TRAINING_HORIZON_H)
