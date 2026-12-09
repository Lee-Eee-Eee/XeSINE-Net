"""Observation-only replay of frozen 188 assimilation on the previously released 184 cohort."""

import argparse
from io import BytesIO
from pathlib import Path
import sys
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parent
ASSIM_DIR = RESEARCH / "neural_assimilation188"
STUDY = RESEARCH / "diagnostics184"
sys.path[:0] = [str(ASSIM_DIR), str(STUDY)]

from anchor188 import PRIOR_PRECISION
from compare168 import TailClosure, load_legacy
from evaluate188 import field_scores, summarize
from observer185 import Example, raw_prefix, registered_history, source_examples
from observer188 import Observer, assimilation, corrupt, physical_basis, tensors
from subspace188 import fit as fit_subspace
from unseen184 import (WEIGHTS, collection, digest, geometry, LoadPlan, make_request, member, physical_model,
                       read, replay, roster, score_case, signal_axes, transverse_geometry, write)

LOCK = STUDY / "frozen184r1.json"
OBSERVATIONS = STUDY / "observations184.zip"
REFERENCES = STUDY / "references184.zip"
WEIGHT_PATH = ASSIM_DIR / "anchored188.pt"
WEIGHT_RECEIPT = ASSIM_DIR / "anchored188.json"
METHODS = ("robust_subspace", "anchored_huber", "anchored_attention")
CONDITIONS = ("archived_scan", "synthetic_distortion", "upper_band_outage")
SCOPE = "Retrospective transfer to previously released 184 reference cohort, excluded from the 188 fit."


def qualify_training(train):
    selections = read(ASSIM_DIR / "result188.json")["groups"]
    expected = selections["fit"]
    if {example.name: example.group for example in train} != expected or len(train) != 44:
        raise ValueError("Training histories differ from the 188 receipt")
    if digest(WEIGHT_PATH) != read(WEIGHT_RECEIPT)["weights_sha256"]:
        raise ValueError("Frozen attention weight checksum differs")


def weight_models():
    result = []
    for state in torch.load(WEIGHT_PATH, map_location="cpu", weights_only=True):
        network = Observer()
        network.load_state_dict(state)
        result.append(network.eval())
    if len(result) != 2:
        raise ValueError("Expected the two frozen attention seeds")
    return result


def physical_tangent(request, model, positions):
    layout = request["layout"]
    history, raw, names, bands, scan = registered_history(layout, request["history"])
    if names != scan["coordinates"].tolist() or tuple(bands) != ("lower", "middle", "upper"):
        raise ValueError("Registered observation order differs")
    load, boron = (np.asarray(history[key]) for key in ("load_fraction", "boron_ppm"))
    features = assimilation.public_features(load[None], boron[None], np.array([layout]),
                                            model.physics.context.numpy(), model.physics.eq_boron.numpy())
    prior = model.public(features)[0]
    off = model.p["prior_chol"].T * assimilation.TANGENT_STEP
    readings, fields = model.history(np.vstack((prior, prior + off, prior - off)), load, layout)
    step, sigma = 2. * assimilation.TANGENT_STEP, model.p["sigma"]
    y = assimilation.log_readings(raw, load, model.p["steady"][layout])
    jac_obs = ((readings[1:13] - readings[13:]) / step / sigma).T
    fields = np.log(fields)
    jac_field = (fields[1:13] - fields[13:]) / step
    frame, site, band = np.nonzero(np.isfinite(raw))
    geometry_features = np.column_stack((positions[site], band - 1., frame / 8. - 1.,
                                         (load[frame] - .95) * 5., np.log(sigma / .01)))
    row = dict(site=site, frame=frame, band=band, position=geometry_features, sigma=sigma, jac=jac_obs,
               residual=(y - readings[0] - model.p["bias"]) / sigma)
    return row, fields[0], jac_field


def anchored_starts(example, system, eim, perturbation, volumes, models):
    row, public_start, jac = system
    offset, valid = perturbation
    origin = eim(example, offset, valid, robust=True)
    mismatch = np.log(origin) - public_start
    flat = jac.reshape(12, -1)
    gram = (flat * (np.tile(volumes, 2) * .5)) @ flat.T
    center_rhs = np.einsum("min,in,n->m", jac, mismatch, volumes / 2.)
    center = np.linalg.solve(gram + 1e-8 * np.eye(12), center_rhs)
    divisor = np.sqrt(PRIOR_PRECISION)
    anchored = dict(row, residual=row["residual"] - row["jac"] @ center, jac=row["jac"] / divisor)
    inputs = tensors([anchored], [perturbation])
    huber = inputs[-1][0][0]
    learned = torch.stack([model(*inputs)[0] for model in models]).mean(0)[0]
    update_basis = flat / divisor
    return np.stack((origin, origin * np.exp(huber.numpy() @ update_basis).reshape(origin.shape),
                     origin * np.exp(learned.numpy() @ update_basis).reshape(origin.shape)))


def forecast_record(request, audit, inventory, head):
    clock = np.asarray(audit["future_time_h"], dtype=float)
    layout = request["layout"]
    plan = LoadPlan(request["plan"], float(request["history"]["load_fraction"][-1]))
    start = float(plan.starts[-1])
    probes = start + np.array([0., 24.])
    at = np.searchsorted(clock, probes)
    np.testing.assert_array_equal(clock[at], probes)
    if clock[0] != 0. or clock[-1] != 72. or start > 12. or plan.terminal != 1.:
        raise ValueError("Unexpected continuation trajectory")
    edges, xy = geometry()[2], transverse_geometry()[0]
    eq = signal_axes(physical_model(layout).eq_ix[layout, 1:2].numpy(), edges, xy)[0]
    fields = [replay(clock, state, layout, plan, head) for state in inventory]
    axes = np.stack([signal_axes(field[:, 1], edges, xy) - eq for field in fields])
    return dict(methods=np.asarray(METHODS), time_h=clock, return_h=start, power_sample_h=probes,
                qe=np.stack([field[at, 2] for field in fields]), xe_axial_pp=axes,
                qe_refined=np.empty((0,)), xe_axial_refined_pp=np.empty((0,)),
                eim_status="qualified", nearest_training_plan_rms_pct_rated=0.,
                initial=inventory)


def assessment_paths(out):
    return out / "predictions189.zip", out / "predictions189.json", out / "replay189.json"


def receipt_header(primary):
    return dict(scope=SCOPE, case_ids=list(primary), conditions=CONDITIONS,
                stress_seed=18824, upper_band_outage="all upper-band scheduled readings absent",
                code_sha256=digest(Path(__file__)), observations_sha256=digest(OBSERVATIONS),
                lock184_sha256=digest(LOCK), weights_sha256=digest(WEIGHT_PATH),
                weights_fit_record_sha256=digest(WEIGHT_RECEIPT), rates_sha256=digest(WEIGHTS[0]))


@torch.inference_mode()
def forecast(out):
    primary, _ = roster()
    paths = assessment_paths(out)
    if any(path.exists() for path in paths):
        raise FileExistsError("Use a fresh output location for the archive replay")
    train = source_examples("train_development")
    qualify_training(train)
    if {row["group"] for row in primary.values()} & {example.group for example in train}:
        raise ValueError("Fit and replay profiles overlap")
    networks, eim = weight_models(), fit_subspace(train)
    models = assimilation.load_models()
    heads = {layout: TailClosure(layout, load_legacy(WEIGHTS[0], layout)["ridge"]) for layout in (0, 1)}
    sites, _ = assimilation.registered()
    xy = geometry()[1]
    positions = xy[sites] / np.abs(xy).max()
    volumes = physical_basis()[1].numpy()
    rng = np.random.default_rng(18824)
    temporary = paths[0].with_suffix(".partial.zip")
    with ZipFile(OBSERVATIONS) as obs, ZipFile(temporary, "x", ZIP_DEFLATED) as archive:
        collection(obs, "observations", primary, LOCK)
        for name, row in primary.items():
            raw, audit = member(obs, name, "observation")
            request = make_request(row, raw)
            local, mask, public, ridge = raw_prefix(request)
            example = Example(name, row["group"], request, local, mask, public, ridge, None, None)
            system = physical_tangent(request, models[request["layout"]], positions)
            unstressed = corrupt(system[0], rng, False)
            distorted = corrupt(system[0], rng, True)
            upper_band_removed = (unstressed[0], system[0]["band"] != 2)
            for condition, perturbation in zip(CONDITIONS, (unstressed, distorted, upper_band_removed), strict=True):
                states = anchored_starts(example, system, eim, perturbation, volumes, networks)
                forecast = forecast_record(request, audit, states, heads[request["layout"]])
                stream = BytesIO()
                np.savez(stream, **forecast, observation_valid=perturbation[1])
                archive.writestr(f"{condition}/{name}.npz", stream.getvalue())
            print(f"{name}: three input-only replays complete", flush=True)
    temporary.rename(paths[0])
    write(paths[1], dict(**receipt_header(primary), predictions_sha256=digest(paths[0])))


def evaluated_case(prediction, reference, row, volumes):
    record = score_case(prediction, reference, row)
    actual = reference["ix"][reference["time_h"] == 0.][0]
    edges, xy = geometry()[2], transverse_geometry()[0]
    methods = {}
    for name, initial in zip(METHODS, prediction["initial"], strict=True):
        method = record["methods"][name]["native"].copy()
        method["q24_pct"] = method["q24_redistribution_pct"]
        axis_error = np.abs(signal_axes(initial, edges, xy) - signal_axes(actual, edges, xy))
        methods[name] = dict(method, iodine_issue_axial_error_pp=float(axis_error[0]),
                             xenon_issue_axial_error_pp=float(axis_error[1]),
                             **field_scores(initial, actual, volumes))
    return dict(group=record["group"], layout=record["layout"], rated_at_h=record["rated_at_h"],
                original_q24_movement_pct_of_return=record["true_q24_redistribution_pct_of_return"],
                time_h=record["time_h"], reference_axis_pp=record["reference_axis_pp"],
                valid_readings=int(prediction["observation_valid"].sum()), methods=methods)


def score(out):
    primary, all_rows = roster()
    prediction_path, receipt_path, destination = assessment_paths(out)
    receipt = read(receipt_path)
    if receipt != json_ready(dict(**receipt_header(primary), predictions_sha256=digest(prediction_path))):
        raise ValueError("Observation-only replay receipt differs from current inputs or output")
    if destination.exists():
        raise FileExistsError(destination)
    volumes = physical_basis()[1].numpy()
    cases = {condition: {} for condition in CONDITIONS}
    with ZipFile(prediction_path) as predictions, ZipFile(REFERENCES) as references:
        audited = collection(references, "references", all_rows, LOCK)
        previous = read(STUDY / "predictions184.json")
        if audited["prediction_sha256"] != previous["prediction_sha256"]:
            raise ValueError("Reference archive differs from the original 184 receipt")
        with np.load(BytesIO(member(references, next(iter(primary)), "trajectory")[0]), allow_pickle=False) as first:
            if first["ix"].shape[1:] != (2, 4553):
                raise ValueError("Reference trajectory shape differs")
        for name, row in primary.items():
            payload, _ = member(references, name, "trajectory")
            with np.load(BytesIO(payload), allow_pickle=False) as trajectory:
                reference = {key: trajectory[key] for key in ("time_h", "ix", "power")}
            for condition in CONDITIONS:
                with np.load(BytesIO(predictions.read(f"{condition}/{name}.npz")), allow_pickle=False) as pred:
                    cases[condition][name] = evaluated_case(pred, reference, row, volumes)
    results = {}
    for condition, values in cases.items():
        baselines = ("robust_subspace", "anchored_huber")
        subgroups = {
            subgroup: summarize({key: row for key, row in values.items() if (row["rated_at_h"] == 0.) == rated},
                                METHODS, baselines)
            for subgroup, rated in (("already_rated", True), ("varying_plans", False))
        }
        results[condition] = dict(summary=summarize(values, METHODS, baselines), by_plan=subgroups, cases=values)
    write(destination, dict(scope=SCOPE, receipt=receipt, references_sha256=digest(REFERENCES), results=results))


def json_ready(payload):
    """Convert the receipt's immutable condition tuple to its JSON representation."""
    return {**payload, "conditions": list(payload["conditions"])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("forecast", "score", "run"))
    parser.add_argument("--output-dir", type=Path, default=HERE)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    if args.command in ("forecast", "run"):
        forecast(args.output_dir)
    if args.command in ("score", "run"):
        score(args.output_dir)


if __name__ == "__main__":
    main()
