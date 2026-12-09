"""Run the frozen 9-frame GRU on original hourly N02_L2 history and forecast forward."""
import argparse
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
import torch

from long_forecast135 import FOLD, GEOM, HERE, R, ROOT, axial, digest, load_model, relpct, rollout, turns
from hotspot_audit135 import highest_layer
from score_hotspot135 import score as region_score

FIXED = R/"fixed_observation"
sys.path.insert(0, str(FIXED))
from datasets import CHANNELS, PUBLIC_FIELDS, common_inputs, input_features
from time_sampling import GapEncoder, REGULAR, thin
from build_data99 import schedule_at

MODELS = FIXED/"results/time_sampling"
INPUTS = [0,1,2,6,7,8,9]
PROFILE = R/"rep900_expand104/profiles/N02.json"
SCORE_FIELDS = ("i","xe","q")
HOT_THRESHOLD = 7.633127019346375e15 / 1e24


def hotspot_readout(xe, reference, z_edges):
    frames = xe.reshape(-1,29,157)
    truth = reference.reshape(-1,29,157)
    dz = np.diff(z_edges)
    volume = np.broadcast_to((dz/dz.sum()/157)[:,None],(29,157))
    height = np.broadcast_to(((z_edges[:-1]+z_edges[1:])/2)[:,None],(29,157))
    hourly = []
    near_set_matches = 0
    for t,(field,ref) in enumerate(zip(frames,truth)):
        peak = field.max()
        near = field >= peak*(1-1e-4)
        ref_near = ref >= ref.max()*(1-1e-4)
        layer_index = np.flatnonzero(near.any(axis=1))
        exact = np.flatnonzero((field == peak).any(axis=1))
        near_set_matches += int(np.array_equal(near,ref_near))
        overlap = region_score(field,ref,HOT_THRESHOLD,volume,height)["hot_dice"]
        hourly.append(dict(lead_h=t, max_atoms_cm3=float(peak*1e24),
                           strict_peak_layers=(exact+1).tolist(),
                           near_peak_layers=(layer_index+1).tolist(),
                           near_peak_height_centers_cm=height[layer_index,0].tolist(),
                           near_peak_volume_center_z_cm=float(np.average(height[near],weights=volume[near])),
                           hot_dice=overlap))
    transitions = highest_layer(frames)
    return dict(strict_peak_layer_spans=transitions,
                strict_peak_layer_changes=[dict(lead_h=after["from_h"],from_layer=before["layer"],
                    to_layer=after["layer"]) for before,after in zip(transitions,transitions[1:])],
                exact_near_peak_cells_match_hours=near_set_matches,
                mean_hot_dice={f"{lo}-{hi}h":float(np.mean([h["hot_dice"]
                    for h in hourly[lo:hi+1] if h["hot_dice"] is not None]))
                    for lo,hi in ((1,12),(13,24),(25,48),(49,72),(1,72))},hourly=hourly)


def training_inputs(art, matrix, fit_record):
    # Only original fit-set measurements are needed to recover the input scales.
    with np.load(FOLD/"training_data.npz") as dev, np.load(FIXED/"input/observations.npz") as obs:
        idx = dev["fit"]
        source = {k:dev[k][idx] for k in (*PUBLIC_FIELDS,"obs")}
        train = common_inputs(source, source["ids"], obs, art, matrix, 0)
    train["fit"] = np.arange(len(idx))
    assert train["ids"].tolist() == fit_record["fit_ids"]
    assert all(v.startswith("F") for v in fit_record["fit_ids"] + fit_record["selection_ids"])
    return train


def history_features(archive, art, train, matrix):
    clock = np.arange(19.,28.)
    with np.load(archive, allow_pickle=False) as h:
        which = []
        for t in clock:
            hit = np.flatnonzero(h["time_h"] == t)
            if len(hit) != 1:
                raise ValueError(f"Required unique, original hourly measurement at {t} h.")
            which.append(int(hit[0]))
        p = h["power"][which].astype(float)
        measured_load = p.sum(-1)/2750000.
        plan = json.loads(PROFILE.read_bytes())
        load = np.array([schedule_at(plan,t) for t in clock])
        np.testing.assert_allclose(measured_load,load,atol=2e-6,rtol=0)
        cb = h["boron"][which].astype(float)
        sha = h["sha256"][which].tolist()
        raw_paths = h["snapshot"][which].tolist()
        missing_half_h = sorted(set(np.arange(19.,27.1,.5)).difference(h["time_h"]))
    q = p/p.mean(axis=-1, keepdims=True)
    sensors = matrix[list(CHANNELS[:3])]
    obs = (q @ sensors.T)/(art["eq_q"][2] @ sensors.T) - 1.
    # Original thin() selects exactly these nine positions. NaN sentinels make
    # accidental access to unmeasured, discarded half-hour samples detectable.
    case = dict(layout=np.array([2]), obs=np.full((1,17,6),np.nan),
                power=np.full((1,17),np.nan),boron=np.full((1,17),np.nan))
    case["obs"][0,REGULAR,:3] = obs
    case["power"][0,list(REGULAR)] = load
    case["boron"][0,list(REGULAR)] = cb
    hh, context = input_features(train, case, art, 3)
    x, dt = thin(hh[...,INPUTS],REGULAR)
    assert torch.isfinite(x).all() and torch.isfinite(context).all()
    assert dt.tolist() == [[0]+[1]*8]
    return x, context, dt, dict(native_clock_h=clock.tolist(),power_fraction=load.tolist(),boron_ppm=cb.tolist(),
            regional_relative_to_equilibrium=obs.tolist(), raw_snapshot=raw_paths, snapshot_sha256=sha,
            unavailable_half_hour_grid_points=missing_half_h)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history",type=Path,default=Path(tempfile.gettempdir())/"xesine_observation_history135.npz")
    parser.add_argument("--movie-fields", type=Path, help="Optional Xe series for the first archived seed, in native units")
    args = parser.parse_args()
    torch.set_num_threads(1)
    model = load_model()
    weights_path, fit_path = MODELS/"L0_weights.pt", MODELS/"L0_fit.json"
    fit_record = json.loads(fit_path.read_bytes())
    assert digest(weights_path) == fit_record["weights_sha256"]
    weights = torch.load(weights_path,map_location="cpu",weights_only=True)["gru_dt"]
    with np.load(FOLD/"artifacts.npz") as af, np.load(GEOM/"geometry136.npz") as geometry:
        art = {k:af[k] for k in ("eq_q","eq_boron","context")}
        matrix = geometry["response_matrix"]
        aw = geometry["ao_weights"]
    train = training_inputs(art, matrix, fit_record)
    x, context, dt, hist = history_features(args.history, art, train, matrix)
    # Check input preparation against the original training pipeline: on a
    # complete fit example, throwing away all intermediate readings is exact.
    test = {k:train[k][:1].copy() for k in ("layout","power","boron","obs")}
    original, cc = input_features(train,test,art,3)
    for k in ("power","boron","obs"):
        test[k] = test[k].astype(float)
        test[k][:,1::2] = np.nan
    masked, cc2 = input_features(train,test,art,3)
    assert torch.equal(cc,cc2)
    assert torch.equal(thin(original[...,INPUTS],REGULAR)[0],thin(masked[...,INPUTS],REGULAR)[0])
    trajectories = []
    for state in weights:
        net = GapEncoder("gru").eval()
        net.load_state_dict(state)
        coeff = net(x,context,dt).double()*model.coef_scale
        ix = model.inventory(coeff,torch.tensor(2)).numpy()[0]
        trajectories.append(rollout(model,ix,72,.5))
    # All estimators and free forecasts finished before any N02 future labels are opened.
    fieldpath = HERE/"long_fields135.npz"
    meta_known = json.loads((HERE/"long_forecast135.json").read_bytes())
    assert digest(fieldpath) == meta_known["archive"]["fields_sha256"]
    with np.load(fieldpath, allow_pickle=False) as f:
        ref = np.stack([f[k+"_ref"].reshape(73,-1) for k in SCORE_FIELDS],axis=1)
        known = np.stack([f[k+"_pred"].reshape(73,-1) for k in SCORE_FIELDS],axis=1)
        eq = np.stack([f[k+"_eq"].ravel() for k in SCORE_FIELDS])
        ao_ref = f["ao_ref_pct"]
        z_edges = f["z_edges_cm"]
    np.testing.assert_allclose(np.percentile(ref[:,1],95),HOT_THRESHOLD,rtol=1e-12)
    history_final_digest = json.loads((R/"xenon3d131/review_complete137/live_review136.json").read_bytes())["modes"]["zero"]["rows"][0]["sha256"]
    assert hist["snapshot_sha256"][-1] == history_final_digest
    seeds = [r["seed"] for r in fit_record["fits"]["gru_dt"]]
    assert len(trajectories) == len(seeds) == 3
    if args.movie_fields is not None:
        movie_path = args.movie_fields.resolve()
        if movie_path == fieldpath.resolve():
            raise ValueError("Use a separate path for sparse movie fields.")
        with tempfile.NamedTemporaryFile(dir=movie_path.parent,delete=False,suffix=".npz") as f:
            temp = Path(f.name)
        try:
            np.savez_compressed(temp, time_h=np.arange(73), seed=seeds[0],
                                xe_pred=trajectories[0][:,1].reshape(73,29,157))
            temp.replace(movie_path)
        finally:
            temp.unlink(missing_ok=True)
    leads = (0,6,12,24,48,72)
    def scores(traj):
        by_field = relpct(traj,ref)
        ao = axial(traj[:,2],aw)
        return dict(relative_l2_pct={str(t):dict(zip(SCORE_FIELDS,by_field[t].tolist())) for t in leads},
                    mean_field_error_pct_h1to72=dict(zip(SCORE_FIELDS,by_field[1:].mean(0).tolist())),
                    ao_at_lead_pct={str(t):float(ao[t]) for t in leads},
                    ao_mae_pp_h1to72=float(np.mean(abs(ao[1:]-ao_ref[1:]))),ao_turns=turns(ao))
    details = {str(seed):dict(**scores(pred),hotspots=hotspot_readout(pred[:,1],ref[:,1],z_edges))
               for seed,pred in zip(seeds,trajectories)}
    mean_errors = np.mean([relpct(traj,ref) for traj in trajectories],axis=0)
    channels = json.loads((GEOM/"provenance136.json").read_bytes())["channels"]
    files = [Path(__file__), HERE/"long_forecast135.py", HERE/"fetch_observation_history135.py",
             HERE/"hotspot_audit135.py", HERE/"score_hotspot135.py", GEOM/"provenance136.json",
             FIXED/"time_sampling.py", FIXED/"datasets.py", FIXED/"input/observations.npz", FOLD/"training_data.npz",
             GEOM/"geometry136.npz", weights_path, fit_path, PROFILE, HERE/"long_forecast135.json"]
    report = dict(case="N02_L2 zero-control 72 h from native clock 27 h", history=hist,
        model="Existing 9-sample time-gap GRU, original default 600 epoch budget. Three archived validation-selected seeds, no refit or selection on N02_L2.",
        neural_inputs="Per hour: 3 regional powers normalized to the instantaneous core mean then relative to L2 equilibrium, boron minus equilibrium, load fraction, relative clock, time gap. Known L2 scalar context; remaining 24 context inputs zero. Three fixed virtual regional observations from the 24 archived candidates.",
        channel_definitions=[channels[i] for i in CHANNELS[:3]],
        channel_interpretation="Three virtual signals; each is the geometric weighted mean of three zones in one assembly. No physical detector response or instrument layout was simulated.",
        forecast="Same L2 native138 closure, 0.5 h substeps, prescribed full load, no output head, no later update. GRU reads no I/X, future power shape or future measured boron.",
        interpretation="L2 belongs to fit layouts, N02 absent from encoder fit and selection IDs. N02 prior power history differs from factorial fit histories; one trajectory. Averaging per-seed errors is not an ensemble prediction.",
        seeds=seeds,fit_records=fit_record["fits"]["gru_dt"],
        movie_seed=seeds[0],movie_seed_choice="First entry in frozen checkpoint order.",
        seed_results=details,
        across_seed_mean_relative_l2_pct={str(t):dict(zip(SCORE_FIELDS,mean_errors[t].tolist())) for t in leads},
        native_ao_turns=turns(ao_ref),known_initial=scores(known),
        hotspots=dict(threshold_atoms_cm3=HOT_THRESHOLD*1e24, threshold_use="Fixed reference-wide 95th percentile for post-forecast scoring only.",
            near_peak="Cell concentration >= 99.99% of the same frame maximum, with center heights above the active bottom.",
            dice="2*volume intersection/(predicted volume+reference volume), same assembly footprint and native layer thickness.",
            reference=hotspot_readout(ref[:,1],ref[:,1],z_edges),
            known_initial=hotspot_readout(known[:,1],ref[:,1],z_edges)),
        equilibrium_start_relative_l2_pct=dict(zip(SCORE_FIELDS,relpct(eq,ref[0]).tolist())),
        overlap_with_reference_anchor_verified=True, exact_regular_mask_replay_on_training_example=True,
        input_sha256={p.relative_to(ROOT).as_posix():digest(p) for p in files},
        history_cache_sha256=digest(args.history),long_fields135_sha256=digest(fieldpath))
    target = HERE/"sparse_start135.json"
    target.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(json.dumps({k:report[k] for k in ("across_seed_mean_relative_l2_pct","equilibrium_start_relative_l2_pct")}))
    print(json.dumps({seed:[d["ao_mae_pp_h1to72"],d["ao_turns"]] for seed,d in details.items()}))


if __name__ == "__main__":
    main()
