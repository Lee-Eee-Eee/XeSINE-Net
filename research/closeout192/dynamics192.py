"""Swap archived issue inventories and isolate the calibrated power readout."""

from argparse import ArgumentParser
from io import BytesIO
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
TRACKER = HERE.parent / "tracker191"
sys.path.insert(0, str(TRACKER))

import replay191 as tracker
import replay_physics191 as refined
from physics191 import forecast, frozen_operators

BASE = tracker.base
CHECKPOINTS = ("elapsed", "elapsed_clamped", *refined.ARMS)
REPORT_COMPARISONS = (
    ("refine_with_rollout", "elapsed"),
    ("refine_with_rollout", "refine_without_rollout"),
    ("elapsed", "elapsed_clamped"),
)
METRICS = (
    "q24_pct", "q24_over_return_pct", "worst_assembly_pct", "late_xe_pp",
    "return_shape_pct", "endpoint_shape_pct", "issue_xe_axial_pp", "issue_i_axial_pp",
    "issue_i_field_pct", "issue_xe_field_pct",
)


def fields_from_zip(archive, case, prefix):
    with np.load(BytesIO(archive.read(f"{prefix}/{case}.npz")), allow_pickle=False) as record:
        fields = ("time_h", "power_sample_h", "return_h", "initial", "qe", "xe_axial_pp", "methods")
        return {key: record[key] for key in fields}


def verify_receipts():
    source, source_receipt, old_score = tracker.paths(TRACKER)
    follow, follow_receipt, follow_score = refined.paths(TRACKER)
    receipts = ((source, source_receipt, old_score), (follow, follow_receipt, follow_score))
    refs = BASE.digest(BASE.REFERENCES)
    for prediction_file, receipt_file, score_file in receipts:
        receipt = BASE.read(receipt_file)
        score = BASE.read(score_file)
        if (BASE.digest(prediction_file) != receipt["predictions_sha256"]
                or score["receipt"] != receipt or score["references_sha256"] != refs):
            raise ValueError(f"Invalid source provenance: {prediction_file}")
    follow_header = BASE.read(follow_receipt)
    if follow_header["original_prediction_sha256"] != BASE.digest(source):
        raise ValueError("Refinements derive from a different source archive")
    return source, follow, {file.name: BASE.digest(file) for file in (
        source, source_receipt, follow, follow_receipt, old_score, follow_score, BASE.REFERENCES,
        BASE.OBSERVATIONS, BASE.WEIGHTS[0], TRACKER / "physics191.py", Path(__file__),
    )}


def load_reference(archive, case, clock):
    raw, _ = BASE.member(archive, case, "trajectory")
    with np.load(BytesIO(raw), allow_pickle=False) as reference:
        native = reference["time_h"] >= 0.
        np.testing.assert_array_equal(reference["time_h"][native], clock)
        inventories = reference["ix"][native]
        power = reference["power"][native]
    return inventories, power / power.mean(axis=-1, keepdims=True)


def powers_from_reference(inventories, in_case, layout, plan):
    physics, _ = frozen_operators(layout, torch.device("cpu"))
    shape = []
    for hour, inventory in zip(in_case, inventories, strict=True):
        field = torch.as_tensor(inventory, dtype=torch.float64)
        q = physics.closure(field, field.new_tensor(plan.endpoint(hour)), layout)[0]
        shape.append(q.numpy())
    return np.stack(shape)


def paired_by_group(cases, compare, new, key):
    grouped = {}
    for record in cases.values():
        a, b = (record["methods"][method][key] for method in (compare, new))
        grouped.setdefault(record["group"], []).append(a - b)
    gains = {group: float(np.mean(values)) for group, values in grouped.items()}
    values = np.asarray(list(gains.values()))
    resamples = np.random.default_rng(19201).choice(values, (10_000, len(values)), replace=True)
    bounds = np.quantile(np.median(resamples, axis=1), [.025, .975])
    return dict(wins=int((values > 0).sum()), n_groups=len(values), median_gain=float(np.median(values)),
                descriptive_95=bounds.tolist(), gains=gains)


def summarize(cases):
    first = next(iter(cases.values()))
    medians = {
        method: {key: float(np.median([row["methods"][method][key] for row in cases.values()]))
                 for key in METRICS if key in metrics}
        for method, metrics in first["methods"].items()
    }
    comparisons = list(REPORT_COMPARISONS)
    comparisons += [("oracle_issue_dual", "oracle_issue_static")]
    for name in CHECKPOINTS:
        comparisons.extend((f"{name}_{suffix}", name) for suffix in ("oracle_i", "oracle_xe"))
        comparisons.append(("oracle_issue_dual", name))
    comparisons = {
        f"{new}__vs__{old}": {metric: paired_by_group(cases, old, new, metric) for metric in METRICS}
        for new, old in comparisons
    }
    decomposition = {
        method: {
            "median": {metric: float(np.median([row["q24_error_decomposition"][method][metric]
                                               for row in cases.values()]))
                       for metric in first["q24_error_decomposition"][method]},
            "start_larger_than_readout_cases": sum(
                row["q24_error_decomposition"][method]["issue_norm_pct"]
                > row["q24_error_decomposition"][method]["readout_norm_pct"] for row in cases.values()),
            "start_aligned_with_total_cases": sum(
                row["q24_error_decomposition"][method]["issue_share"] > 0. for row in cases.values()),
            "propagation_aligned_with_total_cases": sum(
                row["q24_error_decomposition"][method]["evolution_share"] > 0. for row in cases.values()),
            "readout_aligned_with_total_cases": sum(
                row["q24_error_decomposition"][method]["readout_share"] > 0. for row in cases.values()),
        }
        for method in first["q24_error_decomposition"]
    }
    return dict(medians=medians, comparisons=comparisons, q24_error_decomposition=decomposition,
                cases=cases)


def relative_power_metrics(q, truth_q, thickness):
    before_norm = np.linalg.norm(truth_q[0])
    end_norm = np.linalg.norm(truth_q[1])
    weak_motion = np.linalg.norm(truth_q[1] - truth_q[0])
    error_motion = np.diff(q - truth_q, axis=0)[0]
    numerator = np.linalg.norm(error_motion)
    predicted_assembly = tracker.assembly_shapes(q[1], thickness)
    actual_assembly = tracker.assembly_shapes(truth_q[1], thickness)
    return dict(q24_pct=float(100. * numerator / weak_motion),
                q24_over_return_pct=float(100. * numerator / before_norm),
                worst_assembly_pct=float(100. * np.max(np.abs(predicted_assembly / actual_assembly - 1.))),
                return_shape_pct=float(100. * np.linalg.norm(q[0] - truth_q[0]) / before_norm),
                endpoint_shape_pct=float(100. * np.linalg.norm(q[1] - truth_q[1]) / end_norm))


def inventory_metrics(state, reference, log_axes, volumes, edges, xy, late_clock):
    field = BASE.field_scores(state, reference[0], volumes)
    issue = np.abs(BASE.signal_axes(state, edges, xy) - BASE.signal_axes(reference[0], edges, xy))
    reference_late = BASE.signal_axes(reference[late_clock[0]:, 1], edges, xy)
    error = log_axes - reference_late
    rmse = np.sqrt(np.trapezoid(error ** 2, late_clock[1]) / (late_clock[1][-1] - late_clock[1][0]))
    return dict(issue_i_field_pct=field["iodine_relative_rmse_pct"],
                issue_xe_field_pct=field["xenon_relative_rmse_pct"],
                issue_i_axial_pp=float(issue[0]), issue_xe_axial_pp=float(issue[1]), late_xe_pp=float(rmse))


def decomposition(predicted, oracle, diagnosed, truth):
    start = np.diff(predicted - oracle, axis=0)[0]
    evolution = np.diff(oracle - diagnosed, axis=0)[0]
    readout = np.diff(diagnosed - truth, axis=0)[0]
    total = np.diff(predicted - truth, axis=0)[0]
    scale = 100. / np.linalg.norm(np.diff(truth, axis=0)[0])
    np.testing.assert_allclose(total, start + evolution + readout, rtol=0., atol=4e-15)
    signed = {name: float((value @ total) / (total @ total))
              for name, value in (("issue", start), ("evolution", evolution), ("readout", readout))}
    return dict(**{f"{name}_share": value for name, value in signed.items()},
                issue_norm_pct=float(scale * np.linalg.norm(start)),
                evolution_norm_pct=float(scale * np.linalg.norm(evolution)),
                readout_norm_pct=float(scale * np.linalg.norm(readout)),
                total_norm_pct=float(scale * np.linalg.norm(total)))


@torch.inference_mode()
def assess(primary, observations, references, original, follow, conditions):
    all_cases = {condition: {} for condition in conditions}
    edges, xy = BASE.geometry()[2], BASE.transverse_geometry()[0]
    volumes = BASE.physical_basis()[1].numpy()
    for case, row in primary.items():
        raw, audit = BASE.member(observations, case, "observation")
        request = BASE.make_request(row, raw)
        layout = request["layout"]
        plan = BASE.LoadPlan(request["plan"], float(request["history"]["load_fraction"][-1]))
        clock = np.asarray(audit["future_time_h"], dtype=np.float64)
        power_hours = plan.starts[-1] + np.array((0., 24.))
        at_power = np.searchsorted(clock, power_hours)
        np.testing.assert_array_equal(clock[at_power], power_hours)
        late = int(np.searchsorted(clock, 28.))
        queries = np.union1d(power_hours, clock[late:])
        query_power = np.searchsorted(queries, power_hours)
        query_late = np.searchsorted(queries, clock[late:])
        truth, true_q = load_reference(references, case, clock)
        q_ref = true_q[at_power]
        q_oracle_readout = powers_from_reference(truth[at_power], power_hours, layout, plan)
        eq = BASE.signal_axes(BASE.physical_model(layout).eq_ix[layout, 1:2].numpy(), edges, xy)[0]
        static = BASE.replay(clock, truth[0], layout, plan, None)
        q_static = static[at_power, 2]
        axis_static = BASE.signal_axes(static[late:, 1], edges, xy)
        hybrid = {"oracle_issue_dual": truth[0]}
        checks = {}
        records = {}
        for condition in conditions:
            left = fields_from_zip(original, case, condition)
            right = fields_from_zip(follow, case, condition)
            estimates = {}
            for archive in (left, right):
                np.testing.assert_array_equal(archive["time_h"], clock)
                np.testing.assert_array_equal(archive["power_sample_h"], power_hours)
                np.testing.assert_array_equal(archive["return_h"], power_hours[0])
                for i, name in enumerate(archive["methods"].tolist()):
                    estimates[name] = (archive["initial"][i], archive["qe"][i], archive["xe_axial_pp"][i])
            for name in CHECKPOINTS:
                state = estimates[name][0]
                for number, suffix in ((0, "oracle_i"), (1, "oracle_xe")):
                    changed = state.copy()
                    changed[number] = truth[0, number]
                    hybrid[f"{condition}/{name}_{suffix}"] = changed
            records[condition] = estimates
        checks["untouched_check"] = records["intermittent_recovery"]["elapsed"]
        selected = {**hybrid, **{name: tuple_[0] for name, tuple_ in checks.items()}}
        inventory, power = forecast(torch.as_tensor(np.stack(list(selected.values())), dtype=torch.float64),
                                    layout, plan, clock, queries)
        axes = BASE.signal_axes(inventory[:, query_late, 1, :].numpy(), edges, xy)
        axes = axes.reshape(len(selected), len(query_late))
        outputs = dict(zip(selected, zip(power[:, query_power].numpy(), axes, strict=True), strict=True))
        q_check, axis_check = outputs["untouched_check"]
        np.testing.assert_allclose(q_check, checks["untouched_check"][1], rtol=4e-13, atol=3e-15)
        np.testing.assert_allclose(axis_check - eq, checks["untouched_check"][2][late:], rtol=0., atol=1e-11)
        q_oracle, axis_oracle = outputs["oracle_issue_dual"]

        def metric(state, q, axis):
            return {**relative_power_metrics(q, q_ref, np.diff(edges)),
                    **inventory_metrics(state, truth, axis, volumes, edges, xy, (late, clock[late:]))}

        for condition in conditions:
            choices = records[condition]
            keep = ("robust_subspace", "anchored_attention", *CHECKPOINTS)
            metrics = {name: metric(choices[name][0], choices[name][1], choices[name][2][late:] + eq)
                       for name in keep}
            parts = {name: decomposition(choices[name][1], q_oracle, q_oracle_readout, q_ref) for name in keep}
            for name in CHECKPOINTS:
                for suffix in ("oracle_i", "oracle_xe"):
                    value = f"{condition}/{name}_{suffix}"
                    metrics[f"{name}_{suffix}"] = metric(hybrid[value], *outputs[value])
            metrics["oracle_issue_dual"] = metric(truth[0], q_oracle, axis_oracle)
            metrics["oracle_issue_static"] = metric(truth[0], q_static, axis_static)
            metrics["oracle_readout"] = relative_power_metrics(q_oracle_readout, q_ref, np.diff(edges))
            all_cases[condition][case] = dict(
                group=row["group"], layout=row["layout"], power_hours=power_hours.tolist(),
                parity_max_power_abs=float(np.max(np.abs(q_check - checks["untouched_check"][1]))),
                parity_max_late_xe_pp=float(np.max(np.abs(axis_check - eq - checks["untouched_check"][2][late:]))),
                methods=metrics, q24_error_decomposition=parts)
        print(f"{case}: issue and readout swaps scored on {len(conditions)} conditions", flush=True)
    return {condition: summarize(cases) for condition, cases in all_cases.items()}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE / "dynamics192.json")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Destination file already exists")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    first, second, checksums = verify_receipts()
    primary, references = BASE.roster()
    with (ZipFile(first) as original, ZipFile(second) as follow,
          ZipFile(BASE.OBSERVATIONS) as observed, ZipFile(BASE.REFERENCES) as expected):
        BASE.collection(observed, "observations", primary, BASE.LOCK)
        BASE.collection(expected, "references", references, BASE.LOCK)
        results = assess(primary, observed, expected, original, follow, tracker.RECIPES)
    BASE.write(args.out, dict(source_checksums=checksums, results=results,
                              scope="Post hoc diagnostics on the existing 191 scans, eight prehistories × two "
                                    "calibrated loadings. Oracle swaps use DONJON states only for attribution. "
                                    "Model weights, observation records, horizon, and forecasts remain frozen."))


if __name__ == "__main__":
    main()
