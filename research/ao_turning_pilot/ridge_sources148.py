"""Refit the published fixed-scan observer with three pre-issue information sets."""
import json
import os
from pathlib import Path
from unittest.mock import patch

os.environ.update(OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1")
import numpy as np
import torch

from acceptance147 import public_fields, request_for
from channel_choice137 import FIXED, HERE, SEQUENCE, digest, take, write_json
from contrast144 import checked_path
from coverage139 import CACHE, layer_weights, layout_order, project
from coverage_noise_aware139 import SIGMA2
from expected_ridge139 import dual_expected_ridge
from forecast147 import observation
from run_pilot import ALPHAS
from scan_start141 import MASK, WEIGHTS, fit_targets, prepare_scan
from scan_timing139 import design, normalizer
from subhour_reference146 import NATIVE


# Every method gets the same known layout for calibration, decoding, and propagation.
# The last design column is the scalar registered descriptor of that layout.
COLUMNS = {"local": np.r_[0:276, 446], "public": np.r_[276:447], "combined": np.arange(447)}


def fit_estimators(held, external):
    folder = SEQUENCE / f"L{held}"
    source = folder / "training_data.npz"
    with np.load(source, allow_pickle=False) as d:
        fit, val = d["fit"], d["selection"]
        use = np.r_[fit, val]
        np.testing.assert_array_equal(use, np.arange(80))
        ids, groups = d["ids"][use], d["group"][use]
    fit_groups, val_groups = set(groups[fit]), set(groups[val])
    assert fit_groups.isdisjoint(val_groups) and (fit_groups | val_groups).isdisjoint(external)
    with np.load(FIXED / "input/observations.npz", allow_pickle=False) as d:
        train = take(d, ids, ("ids", "layout", "history_time", "boron", "power"))
    with np.load(CACHE, allow_pickle=False) as d:
        region = take(d, ids, ("region_power",))["region_power"]
    with np.load(folder / "artifacts.npz", allow_pickle=False) as d:
        art = {k:d[k] for k in ("eq_q", "eq_boron", "context")}
    layout = train["layout"]
    assert held not in layout
    positions = layout_order()[0][:16]
    eq = project(art["eq_q"], layer_weights())
    train.update(levels=region/eq[layout, None], fit=fit, selection=val,
                 all_obs=np.zeros((len(ids), 17, 6)))
    mean, sd = normalizer(train, positions, MASK)
    x = design(train, train, art, positions, MASK, (mean, sd))
    y = fit_targets(source)
    assert x.shape == (80, 447) and y.shape == (80, 12)
    amp = (train["levels"][:, :, positions] / sd)[:, MASK].reshape(80, 276)
    fit_diag, val_diag = np.zeros(447), np.zeros(447)
    fit_diag[:276] = SIGMA2 * (amp[fit] ** 2).sum(0)
    val_diag[:276] = SIGMA2 * (amp[val] ** 2).mean(0)
    predictors, choices = {}, {}
    for method, columns in COLUMNS.items():
        predictors[method], choices[method] = dual_expected_ridge(
            x[:, columns], y, fit, val, fit_diag[columns], val_diag[columns], ALPHAS)
    original = prepare_scan(held)
    archived = (x-original["center"]) @ original["weights"] + original["offset"]
    np.testing.assert_allclose(predictors["combined"](x), archived, rtol=2e-10, atol=2e-11)
    assert choices["combined"]["alpha"] == float(original["alpha"])
    return predictors, dict(choices=choices, training_ids=ids[fit].tolist(), selection_ids=ids[val].tolist(),
                            fit_history_groups=sorted(fit_groups), selection_history_groups=sorted(val_groups),
                            max_abs_training_design_prediction_difference=float(
                                np.max(abs(predictors["combined"](x)-archived))))


def external_design(history, prep):
    reg = np.asarray(history["regional_power"])
    np.testing.assert_array_equal(np.isfinite(reg), np.broadcast_to(MASK[..., None], reg.shape))
    local = ((reg / prep["eq_region"] - prep["local_mean"]) / prep["local_sd"])[MASK].ravel()
    t = history["time_h"]
    common = np.column_stack((history["boron_ppm"]-prep["eq_boron"], history["load_fraction"],
                              t-t[-1], np.r_[0., np.diff(t)]))
    public = np.zeros((17,10), dtype=np.float32)
    public[:,6:] = (common-prep["common_mean"]) / prep["common_sd"]
    return np.r_[local, public.ravel(), prep["context"]][None]


def err(prediction, reference):
    return 100 * np.linalg.norm(prediction-reference, axis=-1) / np.linalg.norm(reference, axis=-1)


@torch.inference_mode()
def evaluate(record, archived, estimators):
    group, cid, held = record["group"], record["case"], record["layout"]
    with np.load(checked_path(cid), allow_pickle=False) as pack, np.load(NATIVE/f"{cid}.npz") as native:
        assert str(native["source_sha256"]) == archived["provenance"]["trajectory_sha256"]
        time = native["time_h"].copy()
        request = request_for(archived, pack, time)
        start, physics, counts = observation(request, True)
        features = external_design(request["history"], prepare_scan(held))
        predictions = {}
        for method, estimator in estimators.items():
            z = torch.from_numpy(estimator(features[:, COLUMNS[method]])[0])
            ix = physics.inventory(z*physics.coef_scale, torch.tensor(held))
            if method == "combined":
                np.testing.assert_allclose(ix.numpy(), start.numpy(), rtol=5e-13, atol=0)
            # Change only the initial state. Use the real, unchanged 147 physical-only forecast
            # including its event-aware clock, load segments, geometry, and units.
            with patch("forecast147.observation", return_value=(ix, physics, counts)):
                predictions[method] = public_fields(request, True, fixed_scan_ridge=True)
        hourly = np.isclose(time, np.rint(time), rtol=0, atol=1e-10)
        np.testing.assert_array_equal(time[hourly], np.arange(13))
        truth = pack["reference"]
        scores = {}
        for method, full in predictions.items():
            hourly_error = err(full[hourly], truth)
            scores[method] = {"issue_ixq":hourly_error[0].tolist(),
                              "hourly_ixq":hourly_error[1:].mean(0).tolist()}
            if not hourly.all():
                scores[method]["noninteger_ix"] = err(full[~hourly,:2], native["ix"][~hourly]).mean(0).tolist()
    return dict(case=cid, group=group, held=held, scores=scores)


def summarize(rows):
    result = {}
    for span in ("issue_ixq", "hourly_ixq", "noninteger_ix"):
        eligible = [r for r in rows if span in r["scores"]["combined"]]
        groups = sorted({r["group"] for r in eligible})
        out = {}
        for method in COLUMNS:
            by_group = [np.mean([r["scores"][method][span] for r in eligible if r["group"]==g], axis=0)
                        for g in groups]
            out[method] = np.mean(by_group, axis=0).tolist()
        result[span] = dict(windows=len(eligible), groups=len(groups), methods=out)
    return result


def main():
    torch.set_num_threads(1)
    archive = {r["case"]:r for r in json.loads((HERE/"archive_window141.json").read_bytes())["cases"]}
    panel = json.loads((HERE/"pair_fields144.json").read_bytes())["cases"]
    fit, choices = {}, {}
    for held in (0,1):
        fit[held], choices[str(held)] = fit_estimators(held, {r["group"] for r in panel if r["layout"]==held})
    rows = [evaluate(r, archive[r["case"]], fit[r["layout"]]) for r in panel]
    summary = summarize(rows)
    registered = json.loads((HERE/"acceptance147.json").read_bytes())["all_original"]
    for source, span, keys in (("hourly","hourly_ixq",("I_pct","Xe_pct","q_pct")),
                               ("noninteger","noninteger_ix",("I_pct","Xe_pct"))):
        archived = registered[source]["methods"]["ridge_physical"]["group_equal"]
        np.testing.assert_allclose(summary[span]["methods"]["combined"], [archived[k] for k in keys], atol=2e-12)
    receipt = dict(protocol="Separate refits of the stage-139/141 originally published expected-noise Ridge. "
        "Same 64 fit, 16 selection and held groups, 12 initial I/X target coefficients, per-date sensor slots "
        "and 0, 0.25%, 1% noise mixture, independent per-model selection on expected standardized-target MSE. "
        "All use true known layout and calibration, same test inputs, future declared plan and stage-147 "
        "physical-only forecast. Local-only omits boron and total-load histories from the estimator, but "
        "the observed relative power is always normalized against exact simultaneous full-core mean. "
        "Its registered scan times are implicit in column order. Public-only omits local reads; it has "
        "17 boron and load values plus fixed clock/placeholder columns. All use the layout descriptor. "
        "The forecast sees issue load for power shape and future plan in every variant. Percent relative L2, "
        "average frames per case, cases per operating history, then history groups equally.",
        columns={"local_plus_layout":277,"public_clock_placeholders_layout":171,"combined":447},
        regularization_grid=np.asarray(ALPHAS).tolist(), sigma2=SIGMA2, fits=choices, summary=summary,
        cases=rows, source_sha256={str(p):digest(p) for p in (
            Path(__file__), WEIGHTS, HERE/"acceptance147.json",HERE/"expected_ridge139.py",HERE/"acceptance147.py",
            HERE/"forecast147.py",HERE/"scan_timing139.py",HERE/"pair_fields144.json",HERE/"archive_window141.json",
            FIXED/"input/observations.npz",CACHE, *[SEQUENCE/f"L{h}"/n for h in (0,1)
                for n in ("artifacts.npz","training_data.npz","response.npz")])})
    write_json(HERE/"ridge_sources148.json", receipt)
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
