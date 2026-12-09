"""Separate observation-only replay of the matched physical-loss refinements."""
from argparse import ArgumentParser
from io import BytesIO
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import torch

import replay191 as original
from tracker191 import Tracker, update

HERE = Path(__file__).resolve().parent
BASE = original.base
WEIGHTS = HERE / "physics191.pt"
ARMS = ("refine_without_rollout", "refine_with_rollout")
COMPARATORS = ("robust_subspace", "anchored_attention", "elapsed", "refine_without_rollout")
METRICS = (
    "bias_rmse_log_pct", "long_gap_bias_log_pct", "tracker_scale_nll_excess", "spike_confidence_rank_error",
    "xenon_issue_axial_error_pp", "iodine_issue_axial_error_pp", "q24_pct",
    "q24_motion_error_relative_to_return_pct", "q24_assembly_peak_relative_error_pct", "late_rmse_pp",
)
SCOPE = ("Observation-only forecast of two matched training refinements, followed by separate reference "
         "scoring on the same previously published virtual whole-prehistory cohort as replay191.")


def paths(out):
    return out / "physics_predictions191.zip", out / "physics_predictions191.json", out / "physics_score191.json"


def original_receipt():
    forecasts, receipt, _ = original.paths(HERE)
    content = BASE.read(receipt)
    if content["predictions_sha256"] != BASE.digest(forecasts):
        raise ValueError("Original prediction archive differs from its receipt")
    return content


def identity(primary):
    fit_path = WEIGHTS.with_suffix(".json")
    fit = BASE.read(fit_path)
    weights_sha256 = BASE.digest(WEIGHTS)
    if weights_sha256 != fit["weights_sha256"]:
        raise ValueError("Physical refinement weights differ from their training receipt")
    for name, digest in fit.get("sources_sha256", {}).items():
        if BASE.digest(HERE / name) != digest:
            raise ValueError(f"Physical refinement source differs from its receipt: {name}")
    original_content = original_receipt()
    if original_content["case_ids"] != list(primary):
        raise ValueError("Cohort differs from the original forecast receipt")
    return dict(scope=SCOPE, case_ids=list(primary), conditions=list(original.RECIPES), methods=list(ARMS),
                original_prediction_sha256=original_content["predictions_sha256"],
                original_receipt_sha256=BASE.digest(original.paths(HERE)[1]),
                observations_sha256=BASE.digest(BASE.OBSERVATIONS), weights_sha256=weights_sha256,
                training_receipt_sha256=BASE.digest(fit_path), code_sha256=BASE.digest(Path(__file__)),
                replay_code_sha256=BASE.digest(Path(original.__file__)), rate_sha256=BASE.digest(BASE.WEIGHTS[0]))


def load_refinements():
    checkpoint = torch.load(WEIGHTS, weights_only=True, map_location="cpu")
    if tuple(checkpoint["models"]) != ARMS:
        raise ValueError("Expected the two prescribed matched refinement arms")
    models = {}
    for label, state_dicts in checkpoint["models"].items():
        if len(state_dicts) != 2:
            raise ValueError(f"Expected two fixed ensemble members for {label}")
        members = []
        for state in state_dicts:
            model = Tracker()
            model.load_state_dict(state)
            members.append(model.eval())
        models[label] = tuple(members)
    return models


def starts(batch, origin, basis, refinements):
    inventories, biases, precision, scales = [], [], [], []
    for models in refinements.values():
        bias, scale = (torch.stack(values).mean(0) for values in zip(*(
            model(batch, "elapsed") for model in models
        ), strict=True))
        z, _, weight = update(bias, scale, batch)
        inventories.append(origin * np.exp(z[0].numpy() @ basis).reshape(origin.shape))
        biases.append(bias[0].numpy())
        precision.append(weight[0].numpy())
        scales.append(scale[0].numpy())
    values = [np.stack(array) for array in (inventories, biases, precision, scales)]
    if any(not np.isfinite(array).all() for array in values):
        raise ValueError("Nonfinite scanner refinement")
    return values


@torch.inference_mode()
def forecast(out):
    primary, _ = BASE.roster()
    zip_path, receipt, result = paths(out)
    temporary = zip_path.with_suffix(".partial.zip")
    if any(p.exists() for p in (zip_path, receipt, result, temporary)):
        raise FileExistsError("Choose a fresh refinement replay directory")
    settings = identity(primary)
    train = BASE.source_examples("train_development")
    BASE.qualify_training(train)
    groups = {example.name: example.group for example in train}
    fit = BASE.read(WEIGHTS.with_suffix(".json"))
    if "training_groups" in fit and fit["training_groups"] != groups:
        raise ValueError("Refinement training and EIM fitting rosters differ")
    eim, refined = BASE.fit_subspace(train), load_refinements()
    physical = BASE.assimilation.load_models()
    heads = {i: BASE.TailClosure(i, BASE.load_legacy(BASE.WEIGHTS[0], i)["ridge"]) for i in (0, 1)}
    volumes = BASE.physical_basis()[1].numpy()
    sites, _ = BASE.assimilation.registered()
    xy = BASE.geometry()[1]
    positions = xy[sites] / np.abs(xy).max()
    with (
        ZipFile(BASE.OBSERVATIONS) as observations,
        ZipFile(original.paths(HERE)[0]) as initial_forecasts,
        ZipFile(temporary, "x", ZIP_DEFLATED) as archive,
    ):
        BASE.collection(observations, "observations", primary, BASE.LOCK)
        for case, row in primary.items():
            raw, audit = BASE.member(observations, case, "observation")
            request = BASE.make_request(row, raw)
            local, mask, public, ridge = BASE.raw_prefix(request)
            example = BASE.Example(case, row["group"], request, local, mask, public, ridge, None, None)
            layout = request["layout"]
            system = BASE.physical_tangent(request, physical[layout], positions)
            for recipe in original.RECIPES:
                member = f"{recipe}/{case}.npz"
                with np.load(BytesIO(initial_forecasts.read(member)), allow_pickle=False) as before:
                    perturbation = tuple(before[key] for key in ("injected_offset", "observation_valid",
                                                                  "injected_bias", "injected_scale"))
                    for key in ("site", "frame", "band"):
                        np.testing.assert_array_equal(before[key], system[0][key])
                    batch, origin, basis = original.make_batch(example, system, eim, perturbation, volumes)
                    np.testing.assert_array_equal(origin, before["initial"][0])
                    np.testing.assert_array_equal(batch["time_h"][0].numpy(), before["time_h_obs"])
                    state, bias, confidence, scale = starts(batch, origin, basis, refined)
                    prediction = BASE.forecast_record(request, audit, state, heads[layout])
                    for key in ("time_h", "power_sample_h", "return_h"):
                        np.testing.assert_array_equal(prediction[key], before[key])
                    prediction.update(methods=np.asarray(ARMS), estimated_bias=bias,
                                      estimated_precision=confidence, predicted_tracker_log_scale=scale)
                stream = BytesIO()
                np.savez(stream, **prediction)
                archive.writestr(member, stream.getvalue())
            print(f"{case}: both refinements forecast on every fixed recipe", flush=True)
    temporary.rename(zip_path)
    BASE.write(receipt, {**settings, "predictions_sha256": BASE.digest(zip_path)})


def metrics(prediction, before, reference, row, initial_score, volumes, edges, xy):
    scored = BASE.score_case(prediction, reference, row)
    at_start = np.flatnonzero(reference["time_h"] == 0.).item()
    at_last = np.flatnonzero(reference["time_h"] == prediction["power_sample_h"][-1]).item()
    actual = reference["ix"][at_start]
    actual_assembly = original.assembly_shapes(reference["power"][at_last], np.diff(edges))
    new_assemblies = original.assembly_shapes(prediction["qe"][:, -1], np.diff(edges))
    assembly = 100. * np.max(np.abs(new_assemblies / actual_assembly - 1.), axis=-1)
    valid = before["observation_valid"]
    truth = before["injected_bias"]
    spikes = before["injected_scale"] >= 4.
    long_gap = valid & (original.revisit_gaps(before) >= 2.5)
    methods = {key: initial_score["methods"][key] for key in COMPARATORS if key not in ARMS}
    for i, (name, state) in enumerate(zip(ARMS, prediction["initial"], strict=True)):
        issue = np.abs(BASE.signal_axes(state, edges, xy) - BASE.signal_axes(actual, edges, xy))
        error = 100. * (prediction["estimated_bias"][i] - truth)
        difference = prediction["predicted_tracker_log_scale"][i][valid] - np.log(before["injected_scale"][valid])
        headline = scored["methods"][name]["native"]
        methods[name] = dict(headline, q24_pct=headline["q24_redistribution_pct"],
                             q24_assembly_peak_relative_error_pct=float(assembly[i]),
                             iodine_issue_axial_error_pp=float(issue[0]), xenon_issue_axial_error_pp=float(issue[1]),
                             bias_rmse_log_pct=float(np.sqrt(np.mean(error[valid] ** 2))),
                             tracker_scale_nll_excess=float(np.mean(difference + .5 * np.expm1(-2.*difference))),
                             spike_confidence_rank_error=original.spike_rank_error(
                                 prediction["estimated_precision"][i], spikes, valid
                             ),
                             long_gap_bias_log_pct=(
                                 float(np.sqrt(np.mean(error[long_gap] ** 2))) if long_gap.any() else None
                             ), **BASE.field_scores(state, actual, volumes))
    return {**initial_score, "methods": methods}


def summarize(cases):
    groups = sorted({row["group"] for row in cases.values()})
    result = {}
    for arm in (*COMPARATORS[:-1], *ARMS):
        totals = {}
        for metric in METRICS:
            values = [row["methods"][arm][metric] for row in cases.values() if row["methods"][arm][metric] is not None]
            if not values:
                continue
            compare = {}
            for control in COMPARATORS:
                paired = {}
                for group in groups:
                    scored = [(row["methods"][control][metric], row["methods"][arm][metric])
                              for row in cases.values() if row["group"] == group]
                    gains = [old - new for old, new in scored if old is not None and new is not None]
                    if gains:
                        paired[group] = float(np.mean(gains))
                if not paired:
                    continue
                deltas = np.asarray(list(paired.values()))
                samples = np.random.default_rng(19100).choice(deltas, (10_000, len(deltas)))
                interval = np.quantile(np.median(samples, axis=1), [.025, .975])
                compare[control] = dict(wins=int((deltas > 0.).sum()), n_groups=len(deltas),
                                        median_paired_gain=float(np.median(deltas)),
                                        descriptive_95_interval=interval.tolist(), gain_by_group=paired)
            totals[metric] = dict(median=float(np.median(values)), against=compare)
        result[arm] = totals
    return result


def score(out):
    primary, all_rows = BASE.roster()
    zip_path, receipt_path, destination = paths(out)
    if destination.exists():
        raise FileExistsError(destination)
    receipt = BASE.read(receipt_path)
    if receipt != {**identity(primary), "predictions_sha256": BASE.digest(zip_path)}:
        raise ValueError("Refinement forecast receipt differs from current inputs")
    original_zip, _, original_score = original.paths(HERE)
    old = BASE.read(original_score)
    if old["receipt"] != original_receipt() or old["references_sha256"] != BASE.digest(BASE.REFERENCES):
        raise ValueError("Original score differs from the frozen predictions or references")
    edges, xy = BASE.geometry()[2], BASE.transverse_geometry()[0]
    volumes = BASE.physical_basis()[1].numpy()
    records = {recipe: {} for recipe in original.RECIPES}
    with ZipFile(zip_path) as predictions, ZipFile(original_zip) as initial_forecasts, ZipFile(BASE.REFERENCES) as refs:
        BASE.collection(refs, "references", all_rows, BASE.LOCK)
        for case, row in primary.items():
            raw, _ = BASE.member(refs, case, "trajectory")
            with np.load(BytesIO(raw), allow_pickle=False) as truth:
                reference = {key: truth[key] for key in ("time_h", "ix", "power")}
            for recipe in original.RECIPES:
                key = f"{recipe}/{case}.npz"
                with (
                    np.load(BytesIO(predictions.read(key)), allow_pickle=False) as new,
                    np.load(BytesIO(initial_forecasts.read(key)), allow_pickle=False) as before,
                ):
                    records[recipe][case] = metrics(new, before, reference, row,
                                                  old["results"][recipe]["cases"][case], volumes, edges, xy)
    BASE.write(destination, dict(receipt=receipt, references_sha256=old["references_sha256"],
                                 original_score_sha256=BASE.digest(original_score),
                                 results={recipe: dict(summary=summarize(cases), cases=cases)
                                          for recipe, cases in records.items()}))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("forecast", "score"))
    parser.add_argument("--output-dir", type=Path, default=HERE)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    if args.command == "forecast":
        forecast(args.output_dir)
    else:
        score(args.output_dir)


if __name__ == "__main__":
    main()
