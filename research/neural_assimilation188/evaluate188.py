"""Compare issue inventories using the same frozen 72 h linear-rate forecast."""

from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "architecture185"))
from observer185 import FROZEN_ROSTERS, field_scores, source_examples
from rate163 import physical_basis
from score183 import HANDOVER, LoadPlan, WEIGHTS, digest, geometry, measured_cycles
from score183 import physical_model, replay, rmse, signal_axes, transverse_geometry
from compare168 import TailClosure, load_legacy


SCALARS = ("late_rmse_pp", "q24_pct", "xenon_issue_axial_error_pp",
           "iodine_issue_axial_error_pp", "xenon_relative_rmse_pct", "iodine_relative_rmse_pct")


def score(estimate, example, head, edges, transverse, volumes):
    case = example.archived
    state = np.asarray(estimate, dtype=np.float64)
    if state.shape != example.truth.shape or not np.all(np.isfinite(state) & (state > 0.)):
        raise ValueError(f"{example.name}: expected a positive finite issue inventory {example.truth.shape}")
    layout = case.layout
    clock = case.clock
    plan = LoadPlan(example.request["plan"], float(example.request["history"]["load_fraction"][-1]))
    if clock[0] != 0. or clock[-1] != 72. or case.return_h > HANDOVER:
        raise ValueError(f"{example.name}: expected the native 72 h development trajectory")
    probes = case.return_h + np.array([0., 24.])
    indices = np.searchsorted(clock, probes)
    np.testing.assert_array_equal(clock[indices], probes)
    prediction = replay(clock, state, layout, plan, head)
    issue_offset = signal_axes(state, edges, transverse) - signal_axes(example.truth, edges, transverse)
    equilibrium = signal_axes(physical_model(layout).eq_ix[layout, 1:2].numpy(), edges, transverse)[0]
    reference = signal_axes(case.fields[:, 1], edges, transverse) - equilibrium
    forecast = signal_axes(prediction[:, 1], edges, transverse) - equilibrium
    late = clock >= 28.
    actual_motion = case.fields[indices[1], 2] - case.fields[indices[0], 2]
    forecast_motion = prediction[indices[1], 2] - prediction[indices[0], 2]
    if not np.linalg.norm(actual_motion) > 0.:
        raise ValueError(f"{example.name}: reference power redistribution is zero")
    return dict(
        **field_scores(state, example.truth, volumes),
        xenon_issue_axial_error_pp=float(abs(issue_offset[1])),
        iodine_issue_axial_error_pp=float(abs(issue_offset[0])),
        late_rmse_pp=rmse(clock[late], forecast[late] - reference[late]),
        q24_pct=float(100. * np.linalg.norm(forecast_motion - actual_motion) / np.linalg.norm(actual_motion)),
        **measured_cycles(clock, clock >= case.return_h, reference, forecast),
    )


def summarize(cases, methods, baselines):
    summary = {}
    groups = sorted({row["group"] for row in cases.values()})
    for method in methods:
        rows = [row["methods"][method] for row in cases.values()]
        totals = {"matched_cycles": sum(len(row["cycles"]) for row in rows),
                  "missed_cycles": sum(row["missed_cycles"] for row in rows),
                  "false_cycles": sum(row["false_cycle"] for row in rows)}
        for key in SCALARS:
            values = [row[key] for row in rows]
            against = {}
            for baseline in baselines:
                paired = {
                    group: float(np.mean([row["methods"][baseline][key] - row["methods"][method][key]
                                         for row in cases.values() if row["group"] == group]))
                    for group in groups
                }
                gains = list(paired.values())
                against[baseline] = dict(median_paired_gain=float(np.median(gains)),
                                         wins=sum(value > 0. for value in gains), n_groups=len(groups),
                                         gain_by_group=paired)
            totals[key] = dict(median=float(np.median(values)), against=against)
        summary[method] = totals
    return summary


def evaluate(estimates, examples=None, *, include_reference=True, baselines=("ridge",)):
    """Score candidate inventories grouped as estimates[case_id][method] on the original 12 cases."""
    examples = source_examples("validation") if examples is None else examples
    roster = {case.name: case.group for case in examples}
    canonical = json.dumps(roster, sort_keys=True, separators=(",", ":")).encode("utf-8")
    roster_hash = sha256(canonical).hexdigest()
    if roster_hash != FROZEN_ROSTERS[1] or estimates.keys() != roster.keys():
        raise ValueError("Use all 12 original development cases and no other cohort")
    names = list(next(iter(estimates.values())))
    if "reference_issue" in names or any(set(row) != set(names) for row in estimates.values()):
        raise ValueError("Supply the same method names for every case; reference_issue is reserved")
    methods = list(dict.fromkeys(["ridge", *names, *(["reference_issue"] if include_reference else [])]))
    if not set(baselines).issubset(methods):
        raise ValueError("The comparison baseline must be available on every case")
    heads = {layout: TailClosure(layout, load_legacy(WEIGHTS[0], layout)["ridge"]) for layout in (0, 1)}
    edges, transverse, volumes = geometry()[2], transverse_geometry()[0], physical_basis()[1].numpy()
    results = {}
    for case in examples:
        layout = case.archived.layout
        inputs = {"ridge": case.ridge, **estimates[case.name]}
        if include_reference:
            inputs["reference_issue"] = case.truth
        methods_result = {
            method: score(state, case, heads[layout], edges, transverse, volumes)
            for method, state in inputs.items()
        }
        results[case.name] = dict(group=case.group, layout=layout, rated_at_h=case.archived.return_h,
                                  methods=methods_result)
    return dict(scope="original stage-183 development cases, paired by prehistory",
                roster_sha256=roster_hash, rate_weights_sha256=digest(WEIGHTS[0]),
                summary=summarize(results, methods, baselines), cases=results)
