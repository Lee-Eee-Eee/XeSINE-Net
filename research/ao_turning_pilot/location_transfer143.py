"""Move the frozen 16-site scan to geometrically matched sites outside the neural training mask."""
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import scipy
from scipy.optimize import linear_sum_assignment
import torch

from channel_choice137 import HERE, digest, write_json
from coverage139 import GEOM, layout_order
from eval_observer142 import grouped, score_values
from field_forecast141 import SOURCE, compute_forecast, diagnostics, evaluate
from hotspot_events140 import compare, maxima
import observer142
from scan_start141 import infer_scan
from scan_timing139 import mask_for
from scan_transfer141 import CACHE, IDS, native_histories
from spatial_signal139 import geometry

CONDITIONS = ("original", "new_slot_noise", "new_site_noise", "new_neighbor_scaling",
              "ridge_original", "ridge_new_geometric_map")


def match_sites():
    training, cells = layout_order()
    original = training[:16]
    candidates = np.setdiff1d(np.arange(len(cells)), training)
    xy = np.asarray([cell["cartesian_indices_0"] for cell in cells])
    center = (xy.min(0) + xy.max(0)) / 2
    radius2 = ((xy - center) ** 2).sum(axis=1)
    distance2 = ((xy[original, None] - xy[candidates]) ** 2).sum(axis=2)
    radial_difference = abs(radius2[original, None] - radius2[candidates])
    # A one-step change in total squared distance dominates every possible summed radial tie-break.
    priority = 10000
    assert priority > len(original) * radial_difference.max()
    rows, cols = linear_sum_assignment(priority * distance2 + radial_difference)
    np.testing.assert_array_equal(rows, np.arange(16))
    relocated = candidates[cols]
    assert len(set(relocated)) == 16 and not set(relocated).intersection(training)
    return original, relocated, cells


def matched_noise(cid, native, sites, noise_sites):
    seed = int.from_bytes(hashlib.sha256(f"scan139_{cid}_0".encode()).digest()[:8], "little")
    noise = np.random.default_rng(seed).normal(size=(17, 157, 3))
    measured = native[:, sites] * (1 + .0025 * noise[:, noise_sites])
    measured[~mask_for(16, 0)] = np.nan
    return measured


def estimate_with_neighbor_scaling(public, original, relocated):
    # Keep the entire serving preprocessor. Replace only its two empirical per-site moments,
    # reusing statistics of matched training positions. Static equilibrium and coordinates stay native.
    net, physics, calibrated = observer142.prepare_spatial(public["layout"])
    scale = calibrated.copy()
    for key in ("local_mean", "local_sd"):
        values = np.full_like(calibrated[key], np.nan)
        values[relocated] = calibrated[key][original]
        scale[key] = values
    with patch.object(observer142, "prepare_spatial", return_value=(net, physics, scale)):
        return observer142.infer_spatial(**public)["initial_ix"][0]


def main():
    torch.set_num_threads(1)
    original, relocated, cells = match_sites()
    original_names = [cells[i]["coordinate"] for i in original]
    relocated_names = [cells[i]["coordinate"] for i in relocated]
    xy = np.asarray([[c["x_cm"], c["y_cm"]] for c in cells])
    distance_cm = np.linalg.norm(xy[original] - xy[relocated], axis=1)
    pairs = [dict(original=a, relocated=b, center_distance_cm=float(d))
             for a, b, d in zip(original_names, relocated_names, distance_cm, strict=True)]

    prior_file = HERE / "eval_observer142.json"
    prior = json.loads(prior_file.read_bytes())
    assert original_names == prior["positions"][:16]
    baselines = {r["case"]: r["scores"] for r in prior["cases"]}
    manifest = HERE / "archive_window141.json"
    archive = {r["case"]: r for r in json.loads(manifest.read_bytes())["cases"] if r["case"] in IDS}
    assert set(IDS) == set(baselines) == set(archive)
    if not CACHE.is_file():
        raise FileNotFoundError(f"Existing 141 native history cache required: {CACHE}")
    history = native_histories("grid", archive)
    frozen = [manifest, CACHE, HERE/"observer142.py", HERE/"observer142_L0.pt", HERE/"observer142_L1.pt",
              HERE/"observer142_scalers.npz", HERE/"network_scalers141.npz", HERE/"field_forecast141.py"]
    for f in frozen:
        assert digest(f) == prior["source_sha256"][f.name]
    weights, _ = geometry()
    with np.load(GEOM/"geometry136.npz", allow_pickle=False) as geom:
        ao = geom["ao_weights"]
    groups, reference_layers, rows = {}, {}, []
    layers = {method: {} for method in CONDITIONS}
    for j, cid in enumerate(IDS):
        item = archive[cid]
        layout = item["layout"]
        assert layout == item["held"] and layout in (0, 1)
        groups[cid] = item["group"]
        common = dict(layout=layout, time_h=history["native_time_h"][j], boron_ppm=history["boron"][j],
                      load_fraction=history["power"][j])
        ref_path = SOURCE / item["cache_name"]
        assert digest(ref_path) == item["cache_sha256"] == prior["reference_sha256"][cid]
        _, model, calibrated = observer142.prepare_spatial(layout)
        # Compare clean, actually visited signals after removing the known local
        # equilibrium shape. This measures how demanding this relocation is.
        visits = mask_for(16, 0)
        normalized = history["region_power"][j] / calibrated["eq_region"][layout] - 1.
        old_signal = normalized[:, original][visits].ravel()
        new_signal = normalized[:, relocated][visits].ravel()
        signal_similarity = dict(pearson=float(np.corrcoef(old_signal, new_signal)[0, 1]),
                                 rms_displacement_over_old_excursion=float(
                                     np.linalg.norm(new_signal-old_signal) / np.linalg.norm(old_signal)))
        initials = {}
        for method in CONDITIONS:
            sites = original if method in ("original", "ridge_original") else relocated
            noise_sites = relocated if method == "new_site_noise" else original
            measured = matched_noise(cid, history["region_power"][j], sites, noise_sites)
            assert int(np.isfinite(measured).sum()) == prior["sample_count_per_window"]["spatial_16"]
            public = dict(**common, assemblies=[cells[i]["coordinate"] for i in sites], regional_power=measured)
            if method.startswith("ridge_"):
                if method == "ridge_new_geometric_map":
                    # Express the observed fractional change at the new site as the same
                    # fractional change at its original paired input slot.
                    equilibrium = calibrated["eq_region"][layout]
                    measured = measured / equilibrium[relocated] * equilibrium[original]
                initials[method] = infer_scan(**common, regional_power=measured)["initial_ix"][0]
            elif method == "new_neighbor_scaling":
                initials[method] = estimate_with_neighbor_scaling(public, original, relocated)
            else:
                initials[method] = observer142.infer_spatial(**public)["initial_ix"][0]
        with np.load(ref_path, allow_pickle=False) as f:
            end, mean = f["future_power"][:12], f["future_interval_power"][:12]
            forecasts = {method: compute_forecast(model, ix, end, mean, layout, common["load_fraction"][-1])
                         for method, ix in initials.items()}
            truth = np.concatenate([f["ix"][:13], f["q"][:13, None, :]], axis=1)
        ref_diag = diagnostics(truth, weights, ao)
        reference_layers[cid] = maxima(truth[:, 1])
        scores = {}
        for method, fields in forecasts.items():
            per_hour = evaluate(fields, truth, ref_diag, weights, ao)
            scores[method] = {"issue": score_values(per_hour[0]),
                              "hours_1_12": score_values(per_hour[1:].mean(axis=0))}
            layers[method][cid] = maxima(fields[:, 1])
        for method, key in (("original", "spatial_16"), ("ridge_original", "ridge_scan16")):
            for period, values in scores[method].items():
                for name, value in values.items():
                    np.testing.assert_allclose(value, baselines[cid][key][period][name], atol=1e-9, rtol=1e-9)
        rows.append(dict(case=cid, group=groups[cid], layout=layout,
                         clean_signal_similarity=signal_similarity, scores=scores))
    summary = {method: {s: grouped(rows, method, s) for s in ("issue", "hours_1_12")} for method in CONDITIONS}
    events = {method: compare(reference_layers, layers[method], groups, .1)["per_event_by_tolerance_h"]["1"]
              for method in CONDITIONS}
    assert events["original"] == prior["events"]["spatial_16"]["0.1"]["at_1h"]
    files = [Path(__file__), prior_file, HERE/"train_observer142.py", GEOM/"geometry_mapping.json",
             HERE/"scan_start141.py", HERE/"scan_weights141.npz", *frozen]
    receipt = dict(
        design="Match 16 original sites one-to-one to the 109 native candidates outside the 48 sites ever "
               "used in neural training/selection inputs. Minimize summed squared lattice displacement, then "
               "summed absolute change in squared distance to core center. Original scan order and sorted "
               "native candidate IDs resolve remaining ties with SciPy linear_sum_assignment.",
        scipy_version=scipy.__version__, pairs=pairs,
        protocol="All variants share 16 archived windows, 4 history groups, both held observation-model "
                 "folds, frozen observer checkpoints, static reactor response, virtual axial bands, forecast plan, "
                 "17 half-hour frames and phase-zero 16-site scan with 276 scalar readings per window. "
                 "new_slot_noise applies exactly the original relative errors to the matched slots. "
                 "new_site_noise draws from the same seeded noise field at the new physical positions. "
                 "new_neighbor_scaling keeps new geometry and equilibrium but substitutes original partner "
                 "fit-only mean and standard deviation; its noise is paired by slot. Each common noise field "
                 "has independent relative Gaussian errors at 0.25% standard deviation. No fitted quantities "
                 "changed. Interpolation on a known and calibrated reactor; the two calibrated variants "
                 "use new-site moments from the full-core fields of the 64 fit histories. No independent "
                 "population or plant-instrument calibration is available.",
        followup_baseline="Post-hoc diagnostic following the spatial GRU site test. For each relocated slot "
                          "divide measured power by its true site equilibrium and multiply by the matched old "
                          "site equilibrium. Pass the resulting 16-slot array to the original unchanged spatially "
                          "fixed Ridge with the original acquisition order, scaling and weights. This uses the "
                          "same measured data and slot-paired noise as new_slot_noise/new_neighbor_scaling. "
                          "The geometric mapping and equilibrium are known and no output target is used.",
        scoring="Same issue and 1..12 h field/peak/shape scores as 142; equal weight by history group. "
                "Event gate: 0.1 percent Xe peak lead, transition of same layer/direction within one hour.",
        clean_signal_note="Within each window, pair the 276 noiseless readings by time, height and matched scan "
                          "slot, divide each at its own site by its known equilibrium readout and subtract one. "
                          "Pearson correlation is descriptive, and displacement is the norm of the paired "
                          "difference divided by the original excursion norm.",
        summary=summary, events=events, cases=rows, source_sha256={f.name:digest(f) for f in files},
        reference_sha256={cid:archive[cid]["cache_sha256"] for cid in IDS})
    write_json(HERE/"location_transfer143.json", receipt)
    for method in CONDITIONS:
        scores = summary[method]["hours_1_12"]["group_equal"]
        print(method, {k:round(scores[k], 6) for k in ("i_field_pct", "xe_field_pct", "q_field_pct",
              "xe_hot_layer_correct_fraction")}, events[method])


if __name__ == "__main__":
    main()
