"""Input-only archive replay and separate paired reference score for scan tracking."""
from argparse import ArgumentParser
from io import BytesIO
from pathlib import Path
import sys
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "final189"))
import replay189 as base
from fault190 import assembly_shapes

from faults191 import faults
from tracker191 import BASELINE_KINDS, analytic_nuisance, load_models, update

WEIGHTS = HERE / "trackers191.pt"
RECIPES = ("nominal", "path_and_late_gap", "intermittent_recovery")
METHODS = ("robust_subspace", "anchored_huber", "anchored_attention", *BASELINE_KINDS, "elapsed_clamped")
COMPARATORS = tuple(method for method in METHODS if method != "elapsed")
SCOPE = ("Observation-only prediction before re-scoring the previously released 184 reference cohort. "
         "Simulated structured acquisition disturbances and virtual paths; no field qualification.")


def paths(out):
    return out / "predictions191.zip", out / "predictions191.json", out / "score191.json"


def identity(primary):
    fit_path = WEIGHTS.with_suffix(".json")
    fit_receipt = base.read(fit_path)
    weights_sha256 = base.digest(WEIGHTS)
    trained_sources = fit_receipt["sources_sha256"]
    if weights_sha256 != fit_receipt["weights_sha256"] or any(
        base.digest(HERE / name) != expected for name, expected in trained_sources.items()
    ):
        raise ValueError("Stage 191 training checkpoint or source checksum differs")
    return dict(
        scope=SCOPE, conditions=list(RECIPES), methods=list(METHODS), case_ids=list(primary),
        fault_seed_rule="19120 plus operating-profile index; shared by the two loadings and all methods",
        source_sha256={p.name: base.digest(p) for p in (Path(__file__), HERE / "faults191.py",
                                                        HERE / "tracker191.py", Path(base.__file__))},
        training_receipt_sha256=base.digest(fit_path), checkpoint_sha256=weights_sha256,
        attention_checkpoint_sha256=base.digest(base.WEIGHT_PATH),
        observations_sha256=base.digest(base.OBSERVATIONS), rate_closure_sha256=base.digest(base.WEIGHTS[0]),
        lock184_sha256=base.digest(base.LOCK),
    )


def make_batch(example, system, eim, noise, volumes):
    row, public_start, field_jac = system
    offset, valid, _, _ = noise
    origin = eim(example, offset, valid, robust=True)
    mismatch = np.log(origin) - public_start
    flat = field_jac.reshape(12, -1)
    gram = (flat * (np.tile(volumes, 2) / 2.)) @ flat.T
    center_rhs = np.einsum("min,in,n->m", field_jac, mismatch, volumes / 2.)
    center = np.linalg.solve(gram + 1e-8 * np.eye(12), center_rhs)
    divisor = np.sqrt(base.PRIOR_PRECISION)
    anchored = dict(row, residual=row["residual"] - row["jac"] @ center, jac=row["jac"] / divisor)
    batch = dict(zip(("jac", "residual", "position", "valid", "robust"),
                     base.tensors([anchored], [(offset, valid)]), strict=True))
    history = example.request["history"]
    time = np.asarray(history["time_h"])[row["frame"]]
    batch.update({key: torch.as_tensor(np.asarray(row[key])[None])
                  for key in ("frame", "site", "band")})
    batch["sigma"] = torch.tensor(row["sigma"][None], dtype=torch.float32)
    batch["time_h"] = torch.tensor(time[None], dtype=torch.float32)
    public_residual = np.where(valid, row["residual"] + offset / row["sigma"], 0.)
    batch["tracker_residual"] = torch.tensor(public_residual[None], dtype=torch.float32)
    return batch, origin, flat / divisor


def estimate(example, system, eim, noise, volumes, attention, trackers):
    batch, origin, basis = make_batch(example, system, eim, noise, volumes)
    controls = [method(*(batch[key] for key in ("jac", "residual", "position", "valid", "robust")))
                for method in attention]
    attention_z, attention_precision, attention_bias = (
        torch.stack(values).mean(0) for values in zip(*controls, strict=True)
    )
    robust_z, robust_precision, _ = batch["robust"]
    zero_z = torch.zeros_like(robust_z)
    zero_bias = torch.zeros_like(attention_bias)
    solutions = [
        (zero_z, zero_bias, batch["valid"].float()),
        (robust_z, zero_bias, robust_precision),
        (attention_z, attention_bias, attention_precision),
    ]
    tracker_specs = [(kind, trackers[kind]) for kind in BASELINE_KINDS]
    tracker_specs.append(("fixed_time", trackers["elapsed"]))
    scales = []
    for kind, models in tracker_specs:
        if kind == "analytic":
            mean, log_scale = analytic_nuisance(batch, models)
        else:
            predictions = [model(batch, kind) for model in models]
            mean, log_scale = (torch.stack(values).mean(0) for values in zip(*predictions, strict=True))
        solutions.append(update(mean, log_scale, batch))
        scales.append(log_scale)
    states = np.stack([origin * np.exp(z[0].detach().numpy() @ basis).reshape(origin.shape)
                       for z, _, _ in solutions])
    biases = torch.cat([bias * batch["sigma"] for _, bias, _ in solutions]).detach().numpy()
    precision = torch.cat([weights for _, _, weights in solutions]).detach().numpy()
    if np.any(~np.isfinite(biases)) or np.any(~np.isfinite(precision)) or np.any(~np.isfinite(states)):
        raise ValueError(f"{example.name}: nonfinite tracker prediction")
    return states, biases, precision, torch.cat(scales).detach().numpy()


@torch.inference_mode()
def forecast(out):
    primary, _ = base.roster()
    zip_path, receipt_path, result_path = paths(out)
    temporary = zip_path.with_suffix(".partial.zip")
    if any(path.exists() for path in (zip_path, receipt_path, result_path, temporary)):
        raise FileExistsError("Choose a fresh archive output directory")
    settings = identity(primary)
    train = base.source_examples("train_development")
    base.qualify_training(train)
    fit_groups = base.read(WEIGHTS.with_suffix(".json"))["training_groups"]
    if {example.name: example.group for example in train} != fit_groups:
        raise ValueError("Replay EIM fitting roster differs from the tracker training receipt")
    if {row["group"] for row in primary.values()} & {example.group for example in train}:
        raise ValueError("Fit and replay profiles overlap")
    attention, eim = base.weight_models(), base.fit_subspace(train)
    tracker_models = load_models(WEIGHTS)
    models = base.assimilation.load_models()
    heads = {i: base.TailClosure(i, base.load_legacy(base.WEIGHTS[0], i)["ridge"]) for i in (0, 1)}
    volumes = base.physical_basis()[1].numpy()
    sites, _ = base.assimilation.registered()
    xy = base.geometry()[1]
    positions = xy[sites] / np.abs(xy).max()
    with ZipFile(base.OBSERVATIONS) as obs, ZipFile(temporary, "x", ZIP_DEFLATED) as archive:
        base.collection(obs, "observations", primary, base.LOCK)
        for name, row in primary.items():
            raw, audit = base.member(obs, name, "observation")
            request = base.make_request(row, raw)
            local, mask, public, ridge = base.raw_prefix(request)
            example = base.Example(name, row["group"], request, local, mask, public, ridge, None, None)
            layout = request["layout"]
            system = base.physical_tangent(request, models[layout], positions)
            system[0]["time_h"] = np.asarray(request["history"]["time_h"])[system[0]["frame"]]
            seed = 19120 + ord(row["group"][-1]) - ord("A")
            for recipe in RECIPES:
                noise = faults(system[0], seed, recipe)
                offset, valid, truth_bias, scale = noise
                state, bias, precision, log_scale = estimate(example, system, eim, noise, volumes,
                                                             attention, tracker_models)
                record = base.forecast_record(request, audit, state, heads[layout])
                record.update(methods=np.asarray(METHODS), observation_valid=valid, site=system[0]["site"],
                              frame=system[0]["frame"], band=system[0]["band"], time_h_obs=system[0]["time_h"],
                              injected_offset=offset, injected_bias=truth_bias, injected_scale=scale,
                              estimated_bias=bias, estimated_precision=precision,
                              predicted_tracker_log_scale=log_scale)
                stream = BytesIO()
                np.savez(stream, **record)
                archive.writestr(f"{recipe}/{name}.npz", stream.getvalue())
            print(f"{name}: input-only forecasts sealed for {len(RECIPES)} scan conditions", flush=True)
    temporary.rename(zip_path)
    base.write(receipt_path, {**settings, "predictions_sha256": base.digest(zip_path)})


def revisit_gaps(prediction):
    time, site, valid = (prediction[key] for key in ("time_h_obs", "site", "observation_valid"))
    gaps = np.zeros_like(time, dtype=np.float64)
    for path in np.unique(site[valid]):
        mask = (site == path) & valid
        visits, index = np.unique(time[mask], return_inverse=True)
        intervals = np.r_[0., np.diff(visits)]
        gaps[mask] = intervals[index]
    return gaps


def spike_rank_error(precision, spikes, valid):
    """Pairwise rank error for the injected impulse class, where low weight is favorable."""
    signal = precision[valid & spikes]
    background = precision[valid & ~spikes]
    if not len(signal) or not len(background):
        return None
    order = signal[:, None] - background[None]
    return float(np.mean((order > 0.) + .5 * (order == 0.)))


def scored_case(prediction, reference, row, volumes, edges, xy):
    record = base.score_case(prediction, reference, row)
    at_start = np.flatnonzero(reference["time_h"] == 0.).item()
    at_last = np.flatnonzero(reference["time_h"] == prediction["power_sample_h"][-1]).item()
    actual = reference["ix"][at_start]
    actual_assembly = assembly_shapes(reference["power"][at_last], np.diff(edges))
    new_assemblies = assembly_shapes(prediction["qe"][:, -1], np.diff(edges))
    assembly_errors = 100. * np.max(np.abs(new_assemblies / actual_assembly - 1.), axis=-1)
    valid = prediction["observation_valid"]
    truth_bias = prediction["injected_bias"]
    spikes = prediction["injected_scale"] >= 4.
    gaps = revisit_gaps(prediction)
    long_gap = valid & (gaps >= 2.5)
    methods = {}
    for i, (name, initial) in enumerate(zip(METHODS, prediction["initial"], strict=True)):
        method = record["methods"][name]["native"].copy()
        issue = np.abs(base.signal_axes(initial, edges, xy) - base.signal_axes(actual, edges, xy))
        error = 100. * (prediction["estimated_bias"][i] - truth_bias)
        excess = None
        if i >= 3:
            scale_difference = (prediction["predicted_tracker_log_scale"][i - 3][valid]
                                - np.log(prediction["injected_scale"][valid]))
            excess = float(np.mean(scale_difference + .5 * np.expm1(-2. * scale_difference)))
        methods[name] = dict(method,
                             q24_pct=method["q24_redistribution_pct"],
                             q24_assembly_peak_relative_error_pct=float(assembly_errors[i]),
                             iodine_issue_axial_error_pp=float(issue[0]),
                             xenon_issue_axial_error_pp=float(issue[1]),
                             bias_rmse_log_pct=float(np.sqrt(np.mean(error[valid] ** 2))),
                             tracker_scale_nll_excess=excess,
                             spike_confidence_rank_error=spike_rank_error(prediction["estimated_precision"][i],
                                                                          spikes, valid),
                             long_gap_bias_log_pct=(
                                 float(np.sqrt(np.mean(error[long_gap] ** 2))) if long_gap.any() else None
                             ), **base.field_scores(initial, actual, volumes))
    return dict(group=record["group"], layout=record["layout"], rated_at_h=record["rated_at_h"],
                valid_readings=int(valid.sum()), valid_paths=int(np.unique(prediction["site"][valid]).size),
                long_gap_readings=int(long_gap.sum()), spike_readings=int((valid & spikes).sum()),
                final_observation_age_h=float(-np.max(prediction["time_h_obs"][valid])),
                max_revisit_gap_h=float(gaps.max()),
                reference_axis_pp=record["reference_axis_pp"], time_h=record["time_h"], methods=methods)


def paired_extra(cases, method, metric):
    values = [row["methods"][method][metric] for row in cases.values()]
    groups = sorted({row["group"] for row in cases.values()})
    against = {}
    for control in COMPARATORS:
        if any(row["methods"][control][metric] is None for row in cases.values()):
            continue
        paired = {group: float(np.mean([
            row["methods"][control][metric] - row["methods"][method][metric]
            for row in cases.values() if row["group"] == group
        ])) for group in groups}
        gains = np.asarray(list(paired.values()))
        sampled = np.random.default_rng(19100).choice(gains, (10_000, len(gains)))
        interval = np.quantile(np.median(sampled, axis=1), [.025, .975])
        against[control] = dict(median_paired_gain=float(np.median(gains)),
                                wins=int((gains > 0.).sum()), n_groups=len(groups),
                                descriptive_95_interval=interval.tolist(), gain_by_group=paired)
    return dict(median=float(np.median(values)), against=against)


def summary(cases):
    summaries = base.summarize(cases, METHODS, COMPARATORS)
    additional = ("bias_rmse_log_pct", "late_rmse_pp", "q24_pct", "q24_assembly_peak_relative_error_pct",
                  "q24_motion_error_relative_to_return_pct")
    has_long_gap = {key: row for key, row in cases.items() if row["long_gap_readings"]}
    has_spikes = {key: row for key, row in cases.items() if row["spike_readings"]}
    for name in METHODS:
        for metric in additional:
            summaries[name][metric] = paired_extra(cases, name, metric)
        if has_long_gap:
            summaries[name]["long_gap_bias_log_pct"] = paired_extra(has_long_gap, name, "long_gap_bias_log_pct")
        if has_spikes:
            summaries[name]["spike_confidence_rank_error"] = paired_extra(has_spikes, name,
                                                                          "spike_confidence_rank_error")
        if name in (*BASELINE_KINDS, "elapsed_clamped"):
            summaries[name]["tracker_scale_nll_excess"] = paired_extra(cases, name, "tracker_scale_nll_excess")
    return summaries


def score(out):
    primary, all_rows = base.roster()
    prediction_path, receipt_path, destination = paths(out)
    if destination.exists():
        raise FileExistsError(destination)
    receipt = base.read(receipt_path)
    if receipt != {**identity(primary), "predictions_sha256": base.digest(prediction_path)}:
        raise ValueError("Observation-only receipt differs from current inputs or prediction archive")
    volumes = base.physical_basis()[1].numpy()
    edges, xy = base.geometry()[2], base.transverse_geometry()[0]
    cases = {recipe: {} for recipe in RECIPES}
    with ZipFile(prediction_path) as predictions, ZipFile(base.REFERENCES) as references:
        audit = base.collection(references, "references", all_rows, base.LOCK)
        if audit["prediction_sha256"] != base.read(base.STUDY / "predictions184.json")["prediction_sha256"]:
            raise ValueError("Reference archive differs from the original 184 release")
        for name, row in primary.items():
            raw, _ = base.member(references, name, "trajectory")
            with np.load(BytesIO(raw), allow_pickle=False) as truth:
                reference = {key: truth[key] for key in ("time_h", "ix", "power")}
            for recipe in RECIPES:
                with np.load(BytesIO(predictions.read(f"{recipe}/{name}.npz")), allow_pickle=False) as pred:
                    cases[recipe][name] = scored_case(pred, reference, row, volumes, edges, xy)
    base.write(destination, dict(scope=SCOPE, receipt=receipt, references_sha256=base.digest(base.REFERENCES),
                                 results={recipe: dict(summary=summary(records), cases=records)
                                          for recipe, records in cases.items()}))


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
