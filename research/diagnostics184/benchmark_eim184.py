"""Replay the frozen space-time LS comparator from pre-issue inputs only."""

from argparse import ArgumentParser
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parent
UPGRADE = RESEARCH / "upgrade183"
sys.path.insert(0, str(UPGRADE))
from eim183 import Evaluation, FLUX_KEY, GRID, Subspace, development, informative_blocks
from eim183 import frozen_rows, holdout, interpolate, native_schedule, observation_request

RANK = 20
RELATIVE_PENALTY = .01
STAGE183_RECEIPT_SHA256 = "7bd0f1d6f9acf69348340a0195f243e31d8b2c24510076fa7053aea98229c92a"
TRAINING_ROSTER_SHA256 = "201eeda454eb5cf4226aee2b9f1ad80a55014db0f10e8f4ab75e71bce330cd00"
PLAN_DISTANCE_TOLERANCE = 1e-12


@dataclass
class FrozenEIM:
    models: dict
    case_ids: dict
    training_plan: dict


def plan_block(plan):
    """The same 288 quarter-hour exposure-averaged fractions used in stage 183."""
    segments = np.asarray(plan["segments"], dtype=np.float64)
    if segments.ndim != 2 or not len(segments) or segments.shape[1] != 3:
        raise ValueError("Expected [start hour, end hour, load fraction] segments")
    if not np.isfinite(segments).all() or np.any(segments[:, 2] <= 0.):
        raise ValueError("Planned fractions must be finite and positive")
    if segments[0, 0] != 0. or segments[-1, 1] != 72. or np.any(segments[:, 0] >= segments[:, 1]):
        raise ValueError("Planned intervals must cover the fixed 0–72 h horizon")
    np.testing.assert_allclose(segments[:-1, 1], segments[1:, 0], rtol=0., atol=1e-8)
    left = np.arange(0., 72., .25)
    overlap = np.maximum(0., np.minimum(left[:, None] + .25, segments[:, 1])
                         - np.maximum(left[:, None], segments[:, 0]))
    np.testing.assert_allclose(overlap.sum(axis=1), .25, rtol=0., atol=1e-8)
    return overlap @ segments[:, 2] * 4.


def fit_frozen():
    """Rebuild the stage-183 representation from its 44 allowed training histories."""
    # Check the frozen receipt by bytes without loading its previously scored outcomes.
    if holdout.digest(UPGRADE / "eim183.json") != STAGE183_RECEIPT_SHA256:
        raise ValueError("Stage-183 selection receipt changed")
    roster = {name: row["group"] for name, row in frozen_rows("train_development").items()}
    serialized = json.dumps(roster, sort_keys=True, separators=(",", ":")).encode("utf-8")
    if sha256(serialized).hexdigest() != TRAINING_ROSTER_SHA256:
        raise ValueError("Stage-183 training roster changed")
    trained = development("train_development")
    assert roster == {case.name: case.group for case in trained}
    volumes = Evaluation().volumes
    models, case_ids, training_plan = {}, {}, {}
    for layout in (0, 1):
        members = [case for case in trained if case.layout == layout]
        assert len(members) == 22
        models[layout] = Subspace(members, volumes)
        case_ids[layout] = tuple(case.name for case in members)
        training_plan[layout] = np.stack([plan_block(case.request["plan"]) for case in members])
        np.testing.assert_array_equal(training_plan[layout],
                                      np.stack([informative_blocks(case.request)[-1] for case in members]))
    return FrozenEIM(models, case_ids, training_plan)


def predict(loaded, request, output_clock):
    """Return (time, [I, Xe, relative power], layer-major node) on the requested clock."""
    clock = np.asarray(output_clock, dtype=np.float64)
    if clock.ndim != 1 or len(clock) == 0 or not np.isfinite(clock).all() or np.any(np.diff(clock) <= 0.):
        raise ValueError("Expected a finite, ordered forecast clock")
    if clock[0] < 0. or clock[-1] > 72.:
        raise ValueError("Forecast clock must be within 0–72 hours after issue")
    layout = request["layout"]
    history = request["history"]
    scan = holdout.fixed_parameters(layout)
    expected_mask = np.broadcast_to(scan["mask"][..., None], (17, 16, 3))
    time = np.asarray(history["time_h"])
    np.testing.assert_array_equal(time - time[-1], np.arange(-16, 1) / 2.)
    np.testing.assert_array_equal(np.isfinite(history[FLUX_KEY]), expected_mask)
    if "assemblies" in history:
        np.testing.assert_array_equal(history["assemblies"], scan["coordinates"])
    for key in ("load_fraction", "boron_ppm"):
        values = np.asarray(history[key])
        if values.shape != (17,) or not np.isfinite(values).all():
            raise ValueError(f"Expected 17 finite observed {key} values")
    plan_block(request["plan"])
    model = loaded.models[layout]
    coefficients = model.weights(request, RANK, RELATIVE_PENALTY)
    estimate = interpolate(model.predict(coefficients), GRID, clock)
    if not np.isfinite(estimate).all() or np.any(estimate <= 0.):
        raise ArithmeticError("Frozen EIM produced a nonphysical estimate")
    np.testing.assert_allclose(estimate[:, 2].mean(axis=1), 1., rtol=0., atol=3e-7)
    return estimate


def plan_support(loaded, layout, plan):
    """Measure known-plan support without inspecting any simulated output."""
    difference = loaded.training_plan[layout] - plan_block(plan)
    distance = np.linalg.norm(difference, axis=1)
    positive = np.flatnonzero(distance > PLAN_DISTANCE_TOLERANCE)

    def closest(indices):
        if len(indices) == 0:
            return None
        smallest = distance[indices].min()
        ties = indices[np.abs(distance[indices] - smallest) <= PLAN_DISTANCE_TOLERANCE]
        index = ties[0]
        return dict(training_cases=sorted(loaded.case_ids[layout][i] for i in ties),
                    load_fraction_l2=float(distance[index]),
                    load_difference_rms_pct_rated=float(100. * distance[index] / np.sqrt(len(difference[index]))),
                    load_difference_max_pct_rated=float(100. * np.max(np.abs(difference[index]))))

    return dict(nearest=closest(np.arange(len(distance))), nearest_positive=closest(positive),
                exact_training_plans=int(np.count_nonzero(distance <= PLAN_DISTANCE_TOLERANCE)))


def known_plan_support(loaded, prospective_rows):
    result = {}
    for row in prospective_rows:
        if row["numerical_role"] != "primary":
            continue
        issue = float(row["issue_h"])
        until = float(row["stop_h"] - issue)
        plan = dict(segments=native_schedule(row["profile"], issue, 0., until))
        group = result.setdefault(row["group"], {})
        group[row["layout"]] = plan_support(loaded, int(row["layout"][-1]), plan)
    return result


def smoke_development_observations(loaded):
    """Read the 12 development observation inputs alone for a shape and clock check."""
    root = RESEARCH / "modular164" / "received"
    clock = np.asarray([0., .25, .5, 12., 28., 72.])
    names = []
    for name, row in frozen_rows("validation").items():
        request = observation_request(row, root / name, clock)
        estimate = predict(loaded, request, clock)
        assert estimate.shape == (len(clock), 3, 4553)
        names.append(name)
    return names


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--split", type=Path, default=HERE / "split184.json")
    parser.add_argument("--smoke-development", action="store_true")
    args = parser.parse_args()
    start = perf_counter()
    loaded = fit_frozen()
    report = dict(split_sha256=holdout.digest(args.split),
                  support=known_plan_support(loaded, json.loads(args.split.read_bytes())["cases"]))
    if args.smoke_development:
        report["development_observation_smoke"] = smoke_development_observations(loaded)
    report["runtime_seconds"] = perf_counter() - start
    print(json.dumps(report, indent=2))
