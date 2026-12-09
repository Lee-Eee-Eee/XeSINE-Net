"""Read the same thermal scan with a 12-state physical history replay and MAP update."""
import argparse
import json
import os
from pathlib import Path

os.environ.update(OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1")

import numpy as np
import torch

from acceptance147 import errors, read, request_for
from assimilation_archive157 import OUTPUT as ARCHIVE, RECEIPT
from contrast144 import checked_path, decompose, digest
from fit_flux150 import DATA, HERE, SEQUENCE, training_inputs
from flux_scores150 import fields, flux_request, matched_noise
from flux_skill152 import xe_components
from persistence148 import physical_from_start
from runtime147 import physical_model
from scan_start141 import MASK
from balanced_ridge155 import estimate as estimate_ridge155


RULE = HERE/"assimilation_rule157.json"
CALIBRATION = HERE/"assimilation_fit157.npz"
SELECTION = HERE/"assimilation_validation157.json"
RESULT = HERE/"assimilation157.json"
SCAN = HERE/"flux_ridge150.npz"
SIGMA = .0025
TANGENT_STEP = .01
BETA = .01
SHRINK = .2
GRID = np.arange(13)
NORM = torch.as_tensor(MASK)


def write(path, payload):
    pending = path.with_suffix(".partial")
    pending.write_text(json.dumps(payload, indent=2, allow_nan=False)+"\n", encoding="utf8")
    pending.replace(path)


def registered():
    with np.load(SCAN, allow_pickle=False) as data:
        np.testing.assert_array_equal(data["mask"], MASK)
        return data["native_indices"], data["coordinates"]


def log_readings(thermal, powers, steady):
    ratios = np.asarray(thermal, dtype=float) / steady[..., None, :, :] / powers[..., :, None, None]
    observed = ratios[..., MASK, :].reshape(*ratios.shape[:-3], 276)
    assert np.isfinite(observed).all() and (observed>0).all()
    return np.log(observed)


def public_features(load, boron, layout, geometry, eq_boron):
    return np.column_stack((load, boron-eq_boron[layout, None], geometry[layout]))


def native_map(held, source, equilibrium):
    ratios = np.stack([np.stack([source[f"L{layout}_eq_p{p}"]/(p/100)/equilibrium[layout]
                                 for p in (100,90,80)]) for layout in (0,1,2)])
    statics = np.log(ratios)
    weights = np.linalg.inv(np.array([[-.1,.01],[-.2,.04]]))
    load = np.einsum("st,ltab->lsab", weights, statics[:,1:] - statics[:, :1])
    jacobian = np.stack([np.stack([
        (np.log(source[f"h{held}_L{layout}_c{c:02d}_p"]) -
         np.log(source[f"h{held}_L{layout}_c{c:02d}_m"]))/.5 for c in range(12)
    ]) for layout in (0,1,2)])
    return dict(base=statics[:,0], load_map=load, jacobian=jacobian)


class Assimilation:
    def __init__(self, held, params):
        self.physics = physical_model(held)
        self.p = params
        self.base = torch.from_numpy(params["base"])
        self.load_map = torch.from_numpy(params["load_map"])
        self.jacobian = torch.from_numpy(params["jacobian"])

    def public(self, x):
        p = self.p
        return ((x-p["public_center"]) / p["public_scale"]) @ p["prior_weights"] + p["prior_intercept"]

    def history(self, initial, loads, layout):
        z = torch.as_tensor(initial, dtype=torch.float64)
        p = torch.as_tensor(loads, dtype=torch.float64)
        # All tangent states in a call share a loading. A scalar uses one
        # native response matrix rather than copying it once per perturbation.
        b = int(layout)
        if p.ndim==1:
            p = p.expand(len(z), -1)
        ix, _, _ = self.physics.history(z * self.physics.coef_scale, p, b)
        h = self.physics.encode(ix, b) / self.physics.coef_scale
        delta = p-1
        terms = torch.stack((delta, delta.square()), dim=-1)
        y = self.base[b] + torch.einsum("bti,iac->btac", h, self.jacobian[b])
        y = y + torch.einsum("bts,sac->btac", terms, self.load_map[b])
        return y[:, NORM, :].reshape(len(z),276).numpy(), ix[:,-1].numpy()

    def update(self, loads, layout, prior, reading):
        off = self.p["prior_chol"].T * TANGENT_STEP
        readings, _ = self.history(np.vstack([prior, prior+off, prior-off]), loads, layout)
        h0 = readings[0]
        j = ((readings[1:13]-readings[13:])/(2*TANGENT_STEP)).T
        residual = (reading - self.p["bias"] - h0)/self.p["sigma"]
        x = j/self.p["sigma"][:,None]
        whitened = np.linalg.solve(np.eye(12) + x.T @ x, x.T @ residual)
        update = prior + self.p["prior_chol"] @ whitened
        y, states = self.history(np.stack((prior,update)), loads, layout)
        normalized = (reading-y-self.p["bias"])/self.p["sigma"]
        nonlinear_cost = [(normalized[0]**2).sum(),(normalized[1]**2).sum()+whitened@whitened]
        return states, dict(scan_cost=nonlinear_cost, whitened_motion=float(np.linalg.norm(whitened)),
                            jacobian_singular_values=np.linalg.svd(x, compute_uv=False).tolist())


def rmse_pct(data):
    return 100 * float(np.sqrt(np.mean(np.asarray(data)**2)))


@torch.inference_mode()
def prepare(held, source, flux, sites):
    training, _, _, _, target, _ = training_inputs(held, flux)
    fit, val = training["fit"], training["selection"]
    ids = training["ids"].tolist()
    h = f"L{held}_"
    np.testing.assert_array_equal(source[h+"ids"],ids)
    raw = [i for i in flux["ids"]]
    rows = [raw.index(cid) for cid in ids]
    layout = flux["layout"][rows]
    loads = flux["load_fraction"][rows]
    with np.load(SEQUENCE/f"L{held}"/"training_data.npz", allow_pickle=False) as inputs:
        boron = inputs["boron"][:80].astype(float)
    equilibrium = flux["equilibrium_flux"][:, sites]
    thermal = flux["region_flux"][rows][:,:,sites,:]
    steady = equilibrium[layout]
    phys = physical_model(held)
    target0 = source[h+"start_coeff"]/phys.coef_scale.numpy()
    target1 = source[h+"issue_coeff"]/phys.coef_scale.numpy()
    np.testing.assert_allclose(target1, target, atol=4e-6, rtol=1.e-5)
    features = public_features(loads, boron, layout, phys.context.numpy(), phys.eq_boron.numpy())
    center, scale = features[fit].mean(axis=0), np.maximum(features[fit].std(axis=0), 1.e-8)
    d = (features[fit]-center)/scale
    mu = target0[fit].mean(axis=0)
    weights = np.linalg.solve(d.T@d + len(fit)*BETA*np.eye(d.shape[1]), d.T@(target0[fit]-mu))
    res = target0[fit] - (d@weights + mu)
    covariance = res.T @ res / len(fit)
    chol = np.linalg.cholesky((1-SHRINK)*covariance + SHRINK*np.trace(covariance)/12*np.eye(12))
    params=dict(**native_map(held,source,equilibrium), steady=equilibrium, public_center=center, public_scale=scale,
                prior_weights=weights, prior_intercept=mu, prior_chol=chol)
    model = Assimilation(held,params)
    known = np.empty((len(ids),276))
    state = np.empty((len(ids),2,4553))
    for lay in np.unique(layout):
        mask = layout == lay
        known[mask], state[mask] = model.history(target0[mask],loads[mask],lay)
    direct = log_readings(thermal, loads, steady)
    mismatch = direct - known
    bias = mismatch[fit].mean(axis=0)
    sigma = np.sqrt(SIGMA**2 + np.mean((mismatch[fit]-bias)**2, axis=0))
    params.update(bias=bias,sigma=sigma)
    print(f"L{held} archive readout: selection error {rmse_pct(mismatch[val]):.4f}% raw; "
          f"{rmse_pct(mismatch[val]-bias):.4f}% after fit-bias subtraction", flush=True)

    clean_results = {}
    dev_labels = np.load(HERE/"physical_gru153_training_ix.npz",allow_pickle=False)
    truth_index = {cid:i for i,cid in enumerate(dev_labels["ids"])}
    stats = []
    for ii in val:
        cid = ids[ii]
        lay = int(layout[ii])
        thermal_obs = matched_noise(cid, flux["region_flux"][rows[ii]], sites, sites)
        y = log_readings(thermal_obs,loads[ii],steady[ii])
        means = model.public(features[ii:ii+1])[0]
        prediction, diagnostics = model.update(loads[ii], lay, means, y)
        native_issue = dev_labels["ix"][truth_index[cid]].astype(float)
        assert lay != held
        state_full = np.concatenate([prediction, state[ii][None]], axis=0)
        relative = 100*np.linalg.norm(state_full-native_issue,axis=-1)/np.linalg.norm(native_issue,axis=-1)
        stats.append(dict(case=cid, group=str(training["groups"][ii]), layout=lay,
                          issue_error={k:x for k,x in zip(("public_prior","assimilated","true_start_projected"),
                                                          relative.tolist())}, **diagnostics))
    dev_labels.close()
    for key in ("public_prior","assimilated","true_start_projected"):
        clean_results[key] = np.mean([r["issue_error"][key] for r in stats],axis=0).tolist()
    report=dict(fit_ids=[ids[i] for i in fit], selection_ids=[ids[i] for i in val],
                raw_log_response_rmse_pct={"fit":rmse_pct(mismatch[fit]),"selection":rmse_pct(mismatch[val])},
                calibrated_log_response_rmse_pct={"fit":rmse_pct(mismatch[fit]-bias),
                                                      "selection":rmse_pct(mismatch[val]-bias)},
                assumed_measurement_noise_pct=100*SIGMA, likelihood_sigma_pcts=[100*float(v) for v in
                      np.percentile(sigma,[5,50,95])], selection_mean_issue_I_Xe_pct=clean_results,
                selection=stats)
    return params, report


def fit():
    assert digest(ARCHIVE) == read(RECEIPT.name)["archive_sha256"]
    arrays, validation = {}, {}
    sites, _ = registered()
    with np.load(ARCHIVE,allow_pickle=False) as src, np.load(DATA,allow_pickle=False) as flux:
        for held in (0,1):
            p, data = prepare(held, src, flux, sites)
            validation[f"L{held}"] = data
            arrays.update({f"L{held}_{k}":v for k,v in p.items()})
    pending = CALIBRATION.with_suffix(".partial")
    with pending.open("wb") as stream:
        np.savez_compressed(stream,**arrays)
    pending.replace(CALIBRATION)
    report=dict(protocol_sha256=digest(RULE), fitted_parameter_sha256=digest(CALIBRATION), folds=validation)
    report["source_sha256"]={p.name:digest(p) for p in (Path(__file__), ARCHIVE, RECEIPT, DATA,
                              SCAN, HERE/"physical_gru153_training_ix.npz")}
    write(SELECTION,report)
    print(f"Frozen {SELECTION.name} before opening any evaluation archive.", flush=True)


def load_models():
    receipt=read(SELECTION.name)
    assert digest(CALIBRATION)==receipt["fitted_parameter_sha256"] and digest(RULE)==receipt["protocol_sha256"]
    with np.load(CALIBRATION,allow_pickle=False) as f:
        return [Assimilation(h,{k[3:]:f[k] for k in f.files if k.startswith(f"L{h}_")}) for h in (0,1)]


@torch.inference_mode()
def evaluate():
    models = load_models()
    sites,names=registered()
    cases={r["case"]:r for r in read("archive_window141.json")["cases"]}
    released={r["case"]:r for r in read("flux_scores150.json")["cases"]}
    choices=read("balanced_ridge_selection155.json")["folds"]
    pair_rows=read("match_public144.json")["group_disjoint_strict_pairs"]
    pairs={p[k] for p in pair_rows for k in ("a","b")}
    control155={r["case"]:r for r in read("balanced_ridge155.json")["cases"]}
    members={}
    windows=[]
    with np.load(DATA,allow_pickle=False) as f:
        ids=list(f["ids"])
        all_flux, clocks, source = f["region_flux"], f["time_h"], f["raw_sha256"]
    for cid,old in released.items():
        row=cases[cid]
        index=ids.index(cid)
        assert source[index]==row["provenance"]["trajectory_sha256"]
        held=row["layout"]
        model=models[held]
        with np.load(checked_path(cid),allow_pickle=False) as pack:
            np.testing.assert_array_equal(names, pack["assemblies"])
            np.testing.assert_allclose(clocks[index],pack["history_time_h"],rtol=0,atol=1e-8)
            request=request_for(row,pack,GRID)
            truth=pack["reference"]
        measured=matched_noise(cid,all_flux[index],sites,sites)
        request=flux_request(request,measured)
        history=request["history"]
        loads,boron=history["load_fraction"],history["boron_ppm"]
        features=public_features(loads[None],boron[None],np.asarray([held]),model.physics.context.numpy(),
                                 model.physics.eq_boron.numpy())
        y=log_readings(measured,loads,model.p["steady"][held])
        issue, info=model.update(loads,held,model.public(features)[0],y)
        ridge=fields(request,dict(fixed_scan_ridge=True))
        p155=choices[f"L{held}"]["selected_alpha"]
        z155=estimate_ridge155(held,history,p155)
        state155=model.physics.inventory(torch.from_numpy(z155)*model.physics.coef_scale,held)
        ridge155=physical_from_start(request,state155)
        np.testing.assert_allclose(errors(ridge155,truth)[1:,1].mean(),
                 control155[cid]["methods"]["selected"]["future_I_Xe_q"][1], atol=2.e-10,rtol=0)
        predictions=dict(public_prior=physical_from_start(request,issue[0]),
                         assimilated=physical_from_start(request,issue[1]), ridge150=ridge,ridge155=ridge155)
        scale=float(model.physics.eq_ix[held,1].square().sum())
        evolution=truth[1:,1]-truth[:1,1]
        record=dict(case=cid,group=row["group"],layout=held,future_signal=xe_components(evolution,scale).tolist(),
                    scan_update=info, cases={})
        for name,pred in predictions.items():
            err=errors(pred,truth)
            shift = pred[1:,1]-pred[:1,1]-evolution
            record["cases"][name]=dict(issue_I_Xe_pct=err[0,:2].tolist(), leads_I_Xe_q_pct=err[1:].tolist(),
                                     errors_change=xe_components(shift,scale).tolist())
            if name=="ridge150":
                np.testing.assert_allclose(err[1:,1].mean(),old["hourly"]["flux_ridge_physical"]["Xe_pct"],
                                           atol=2.e-10,rtol=0)
        if cid in pairs:
            members[cid]=dict(truth=truth[:,1], **{k:v[:,1] for k,v in predictions.items()})
        windows.append(record)
        if len(windows)%13==0:
            print(f"Evaluated {len(windows)}/52 archived windows",flush=True)
    pair_scores=[]
    for p in pair_rows:
        a,b=members[p["a"]],members[p["b"]]
        delta={name:decompose(a[name]-b[name])["within_layer_evolution"][-1] for name in a}
        ref=delta.pop("truth")
        pair_scores.append(dict(a=p["a"],b=p["b"],error_pct={k:float(100*np.linalg.norm(v-ref)/np.linalg.norm(ref))
                                                           for k,v in delta.items()}))
    groups=sorted({r["group"] for r in windows})
    group_rows=[[r for r in windows if r["group"]==g] for g in groups]
    def grouped(fn):
        return np.stack([np.mean([fn(r) for r in group],axis=0) for group in group_rows])
    signal=grouped(lambda r:r["future_signal"]).mean(axis=(0,1))
    assert len(windows)==52 and len(groups)==16 and len(pair_scores)==7
    summary={}
    for name in predictions:
        full=grouped(lambda r:r["cases"][name]["leads_I_Xe_q_pct"])
        err=grouped(lambda r:r["cases"][name]["errors_change"]).mean(axis=(0,1))
        summary[name]=dict(issue_I_Xe_pct=grouped(lambda r:r["cases"][name]["issue_I_Xe_pct"]).mean(axis=0).tolist(),
                  future_I_Xe_q_pct=full.mean(axis=(0,1)).tolist(), future_I_Xe_q_final_pct=full[:,-1].mean(axis=0).tolist(),
                  group_future_Xe_pct=dict(zip(groups,full[:,:,1].mean(axis=1).tolist())),
                  future_Xe_spatial_change_pct=(100*np.sqrt(err/signal)).tolist(),
                  pair_median_pct=float(np.median([r["error_pct"][name] for r in pair_scores])))
    decisions=sum(bool(r["scan_update"]["scan_cost"][1]<r["scan_update"]["scan_cost"][0]) for r in windows)
    report=dict(protocol_sha256=digest(RULE), summary=summary, pair_scores=pair_scores, windows=windows,
                exact_nonlinear_cost_lower_after_linearized_update=decisions,
                source_sha256={f.name:digest(f) for f in (Path(__file__), RULE, SELECTION, CALIBRATION, DATA,
                      HERE/"flux_scores150.json", HERE/"balanced_ridge155.json", HERE/"balanced_ridge_selection155.json",
                      HERE/"match_public144.json", HERE/"archive_window141.json")})
    print(RESULT.name,json.dumps({k:(v["future_I_Xe_q_pct"][1],v["pair_median_pct"]) for k,v in summary.items()}),flush=True)
    write(RESULT,report)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit","evaluate","all"), default="all",nargs="?")
    step=parser.parse_args().stage
    torch.set_num_threads(1)
    if step in ("fit","all"):
        fit()
    if step in ("evaluate","all"):
        evaluate()
