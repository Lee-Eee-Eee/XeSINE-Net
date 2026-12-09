"""Score all sampled extrema on S01, a previously examined 28-hour flux development case."""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import gettempdir

import numpy as np
import torch

from acceptance147 import errors, read
from contrast144 import digest
from flux_data150 import project
from flux_scores150 import DATA, HERE, fields, flux_request, matched_noise
from hotspot_events140 import match
from long147 import prepare, reference
from long_axis149 import axial_offset
from match_public144 import native_schedule
from paired_gru154 import ARMS, SEEDS, weights as trained_weights
from paired_linear154 import PARAMS, estimate
from persistence148 import physical_from_start
from physical_gru153 import SpatialGRU, candidate_fields, path_for
from runtime147 import geometry, physical_model
from spatial_signal139 import geometry as transverse_geometry, traces


CASE = "S01_L0"
LEADS = np.arange(57, dtype=float) / 2
TOLERANCE = 1.


def archive_coverage():
    archive = read("archive_window141.json")["cases"]
    visible = {row["case"] for row in archive}
    for fold in read("flux_fit150.json")["folds"].values():
        for split in ("fit_ids", "selection_ids"):
            visible.update(fold["gru"][split])
    root = HERE.parent / "rep900_database82"
    by_case = {}
    for row in json.loads((root/"manifest.json").read_bytes())["cases"]:
        profile = json.loads((root/row["profile"]).read_bytes())
        anchor = row["anchor_h"]
        history = native_schedule(profile, anchor, profile.get("time_origin_h", 0)-anchor, 0.)
        by_case[row["id"]] = hashlib.sha256(json.dumps(history, separators=(",", ":")).encode()).hexdigest()
    all_plans = set(by_case.values())
    seen_plans = {by_case[cid] for cid in visible.intersection(by_case)}
    return dict(main_cases=len(by_case), exact_preissue_plans=len(all_plans),
                previously_used_preissue_plans=len(seen_plans), archive_windows=len(archive),
                beyond_12h=[{k:row[k] for k in ("case", "layout", "horizon_h", "evaluation_role")}
                            for row in archive if row["horizon_h"] > 12],
                basis="Main-case schedule fingerprints use the full original public pre-issue load schedule. "
                      "Coverage counts any appearance in the two 150 fit/selection folds or the archived "
                      "evaluation windows, across loadings. S01half repeats S01's history. N02_L2 is a "
                      "previously examined case outside the release's calibrated layouts L0 and L1.")


def extrema(values):
    """Strict internal changes of slope, exactly the sampling convention of 149."""
    differences = np.diff(values)
    indices = np.flatnonzero(differences[:-1] * differences[1:] < 0) + 1
    return [dict(lead_h=float(LEADS[i]), kind="peak" if differences[i-1] > 0 else "trough",
                 departure_pp=float(values[i])) for i in indices]


def alignment(actual, predicted, tolerance):
    a = [(event["lead_h"], event["kind"]) for event in actual]
    b = [(event["lead_h"], event["kind"]) for event in predicted]
    links = match(a, b, tolerance)
    matched = [dict(reference=actual[i], predicted=predicted[j],
                    time_error_h=b[j][0]-a[i][0],
                    amplitude_error_pp=predicted[j]["departure_pp"]-actual[i]["departure_pp"])
               for i, j in links]
    return dict(matched=matched, count=len(matched),
                misses=[evt for i, evt in enumerate(actual) if i not in {i for i, _ in links}],
                false_alarms=[evt for j, evt in enumerate(predicted) if j not in {j for _, j in links}])


def summaries(xe, edges, transverse):
    weighted_radial = np.average(xe.reshape(-1, 29, 157), axis=1, weights=np.diff(edges))
    return dict(axial=axial_offset(xe, edges), inner_outer=traces(weighted_radial, transverse)[:, 2])


def from_net(path, req):
    net = SpatialGRU().eval()
    net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return candidate_fields(req, net)


@torch.inference_mode()
def run(source, controls_only):
    raw_request, paths, _, history_frames, _ = prepare(source)
    raw_request["query_h"] = LEADS.tolist()
    with np.load(HERE / "flux_ridge150.npz", allow_pickle=False) as bank:
        sites = bank["native_indices"]
        np.testing.assert_array_equal(bank["coordinates"], raw_request["history"]["assemblies"])
    with np.load(DATA, allow_pickle=False) as observations:
        idx = observations["ids"].tolist().index(CASE)
        assert observations["raw_sha256"][idx] == digest(paths["trajectory"])
        np.testing.assert_array_equal(observations["time_h"][idx], raw_request["history"]["time_h"])
        thermal = observations["region_flux"][idx]
    protocol = read("flux_data150.json")
    with np.load(paths["trajectory"], allow_pickle=False) as data:
        before = data["flux"][history_frames, :, 1]
        expected = project(before, protocol["band_layers_1based"], protocol["band_weights"])
        np.testing.assert_allclose(thermal, expected, rtol=7e-8, atol=0)
    request = flux_request(raw_request, matched_noise(CASE, thermal, sites, sites))
    released = read("flux_fit150.json")["model_sha256"]
    for name in ("flux_ridge150.npz", "flux_gru150_L0.pt", "flux_spatial150.npz"):
        assert digest(HERE/name) == released[name]
    predictions = dict(ridge150=fields(request, {"fixed_scan_ridge": True}),
                       gru150=fields(request, {"physics_only": True}))
    # The neural comparison only changes the released issue observer.
    weights = {"physical_gru153_14207": path_for("physical", 0)}
    assert digest(weights["physical_gru153_14207"]) == read("physical_gru153.json")["fits"]["L0"]["physical"]["weight_sha256"]
    if not controls_only:
        receipts = {r["seed"]:r for r in read("paired_gru154.json")["fits"] if r["held"] == 0}
        for seed in SEEDS:
            for arm in ARMS:
                path = trained_weights(seed, 0, arm)
                assert digest(path) == receipts[seed]["best"][arm]["model_sha256"]
                weights[f"paired_gru154_{seed}_{arm}"] = path
    for name, path in weights.items():
        predictions[name] = from_net(path, request)
    if not controls_only:
        phys = physical_model(0)
        assert digest(PARAMS) == read("paired_linear154.json")["source_sha256"][PARAMS.name]
        with np.load(PARAMS, allow_pickle=False) as params:
            for method in ("issue", "individual", "paired"):
                z = estimate(0, request["history"], params, method)
                state = phys.inventory(torch.from_numpy(z)*phys.coef_scale, torch.tensor(0))
                predicted = physical_from_start(request, state)
                if method == "issue":
                    np.testing.assert_allclose(predicted, predictions["ridge150"], rtol=5e-7, atol=1e-8)
                else:
                    predictions[f"paired_linear154_{method}"] = predicted
    # Access reference after the ordinary forecasts have already been issued.
    truth, _ = reference(request, paths)
    predictions["known_initial_physics"] = physical_from_start(request, truth[0, :2])
    edges = np.asarray(geometry()[2])
    transverse, radial_geometry = transverse_geometry()
    eq = summaries(physical_model(0).eq_ix[0, 1].numpy()[None, :], edges, transverse)
    values = summaries(truth[:, 1], edges, transverse)
    baseline = {key: val-eq[key].item() for key, val in values.items()}
    actual = {key: extrema(val) for key, val in baseline.items()}
    previous = read("long_axis149.json")["records"][CASE]
    np.testing.assert_allclose(values["axial"], previous["series"]["reference"]["axial_offset_pct"], atol=1e-10)
    saved = previous["series"]["reference"]["sampled_turns"]
    assert [(v["lead_h"], v["kind"]) for v in actual["axial"]] == [(v["lead_h"], v["kind"]) for v in saved]
    result = {}
    for method, pred in predictions.items():
        outputs = summaries(pred[:, 1], edges, transverse)
        scores = {}
        for key, field in outputs.items():
            departure = field-eq[key].item()
            events = extrema(departure)
            diff = departure - baseline[key]
            scores[key] = dict(departure_pp=departure.tolist(), events=events,
                               mean_abs_error_pp=float(np.abs(diff[1:]).mean()),
                               at_one_hour=alignment(actual[key], events, TOLERANCE),
                               same_kind_without_time_cutoff=alignment(actual[key], events, LEADS[-1]))
        rel = errors(pred, truth)
        result[method] = dict(signals=scores, issue_error_pct_ixq=rel[0].tolist(),
                              xe_error_pct_halfhour_0p5_to_12=float(rel[1:25,1].mean()),
                              xe_error_pct_halfhour_12p5_to_28=float(rel[25:,1].mean()))
    observed_files = {key:digest(path) for key,path in paths.items()}
    files = [Path(__file__), DATA, *(HERE / f for f in (
        "flux_ridge150.npz", "flux_gru150_L0.pt", "flux_spatial150.npz", "flux_data150.json",
        "long_axis149.json", "archive_window141.json", "long147.py", "flux_scores150.py",
        "forecast150.py", "physical_gru153.py", "hotspot_events140.py", "spatial_signal139.py")), *weights.values()]
    if not controls_only:
        files.extend([PARAMS, HERE/"paired_linear154.py", HERE/"paired_linear154.json", HERE/"paired_gru154.json"])
    report = dict(case=CASE, effective_histories=1, source_sha256=observed_files,
                  program_and_weights_sha256={path.name:digest(path) for path in files},
                  design="Previously used S01 recovery in calibrated L0, anchor 16 h, known constant full-load plan. "
                         "All 17 historical thermal scans are native; 276 noisy flux readings, same draw for every "
                         "estimator. Predict the complete 28 h with the same uncorrected physical solver, no "
                         "future observations. Only known_initial_physics sees the true issue I and Xe.",
                  event_rule="Strict local slope reversals on the half-hour grid; last native row at repeated "
                             "times; both endpoints excluded. No threshold, smoothing or interpolation. List all "
                             "turns; match in time order, same kind only, maximum count then minimum total |dt|. "
                             "Tolerance +/-1 h; separate uncapped alignment for timing/amplitude. Two opposite "
                             "turns do not determine a period or damping. These are sampled, not continuous extrema.",
                  signals="Axial = 100*(upper-lower)/(upper+lower), with volume-weighted hemisphere means. "
                          "Inner-outer = 100*(inner-outer)/core_mean, computed on height-weighted concentrations "
                          "using the pre-existing stage-139 median-radius shells. Departures from loading equilibrium, "
                          "in percentage points. Inner-outer is a signed radial contrast, not a hotspot position.",
                  archive_coverage=archive_coverage(), radial_geometry=radial_geometry, elapsed_h=LEADS.tolist(),
                  equilibrium_pct={key:val.item() for key,val in eq.items()},
                  reference={key:dict(departure_pp=val.tolist(), events=actual[key]) for key,val in baseline.items()},
                  methods=result)
    if not controls_only:
        destination = HERE / "long_peaks154.json"
        part = destination.with_suffix(".partial")
        part.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf8")
        part.replace(destination)
    print("reference", actual)
    for method, detail in result.items():
        print(method, {key:[(e["kind"], e["lead_h"]) for e in value["events"]]
                       for key,value in detail["signals"].items()}, detail["xe_error_pct_halfhour_12p5_to_28"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, default=Path(gettempdir())/"rep900-S01-L0-audit-recovery-20261119")
    parser.add_argument("--controls-only", action="store_true", help="Self-check available frozen controls without writing the final report")
    args = parser.parse_args()
    torch.set_num_threads(1)
    run(args.source_root, args.controls_only)
