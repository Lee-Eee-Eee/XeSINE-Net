"""Fit a fixed-sensor space-time subspace control on the existing 44/12/16 split."""

import argparse
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parent
sys.path[:0] = [str(RESEARCH / name) for name in ("holdout171", "modular164", "corrections181")]
import evaluate171 as holdout
from cases164 import frozen_rows, load_received
from late_peaks181 import pair
from observer164 import FLUX_KEY, matched_noise, native_schedule, observation_request, sensor_geometry
from recovery_score158 import SOURCE_S01, qualification_reference, saved_history

GRID = np.arange(73.)
GRID_SIZE = 4553
RANKS = (2, 4, 6, 8, 12, 16, 20)
PENALTIES = (.001, .01, .1, 1.)
POWER_METRIC = "redistribution_error_pct_of_native_change"


@dataclass
class Case:
    name: str
    group: str
    layout: int
    return_h: float
    request: dict
    clock: np.ndarray
    fields: np.ndarray


def read(path):
    return json.loads(path.read_bytes())


def normalize_power(ix, power):
    return np.concatenate((ix, (power / power.mean(axis=-1, keepdims=True))[:, None]), axis=1)


def interpolate(values, source_clock, target_clock):
    positions = np.searchsorted(source_clock, target_clock, side="right")
    positions = np.clip(positions, 1, len(source_clock) - 1)
    before, after = source_clock[positions - 1], source_clock[positions]
    if np.any(target_clock < source_clock[0]) or np.any(target_clock > source_clock[-1]):
        raise ValueError("Unexpected extrapolation")
    weight = (target_clock - before) / (after - before)
    weight = weight.reshape((len(weight),) + (1,) * (values.ndim - 1))
    return values[positions - 1] * (1. - weight) + values[positions] * weight


def archived_case(row, flux_data):
    name = row["case"]
    constant_root = RESEARCH / "long_constant158" / "received" / name
    constant = (constant_root / "receipt.json").exists()
    root = constant_root if constant else RESEARCH / "long_plans159" / "received" / name
    receipt = read(root / "receipt.json")
    issue = receipt["issue_h"]
    path = root / "tail" / "trajectory.npz"
    audit = read(path.with_name("audit.json"))
    assert receipt["status"] == audit["status"] == "passed"
    assert holdout.digest(path) == audit["native_trajectory_sha256"]
    with np.load(path, allow_pickle=False) as arc:
        tail_clock = arc["time_h"] - issue
        tail = normalize_power(arc["ix"], arc["power"])
        np.testing.assert_array_equal(arc["power_mw"], 2750.)
    if constant:
        request = saved_history(name, [0., 72.], SOURCE_S01)
        prefix_clock, prefix = qualification_reference(name, SOURCE_S01)
    else:
        directory = RESEARCH / "long_plans159" / "prefixes" / name
        record = read(directory / "archive.json")
        assert record["archive_sha256"] == receipt["archive_sha256"]
        assert holdout.digest(directory / "prefix.npz") == record["prefix_sha256"]
        assert holdout.digest(directory / "profile.json") == record["profile_sha256"]
        sites, _, _ = sensor_geometry()
        idx = flux_data["ids"].tolist().index(name)
        assert flux_data["raw_sha256"][idx] == record["archive_sha256"]
        measured = matched_noise(name, flux_data["region_flux"][idx], sites, sites)
        with np.load(directory / "prefix.npz", allow_pickle=False) as arc:
            prefix_clock = arc["time_h"] - issue
            prefix = normalize_power(arc["ix"], arc["power"])
            observation_clock = arc["observation_clock"]
            load, boron = arc["observation_power"] / 2750., arc["observation_boron"]
        np.testing.assert_array_equal(observation_clock, flux_data["time_h"][idx])
        np.testing.assert_allclose(load, flux_data["load_fraction"][idx], rtol=0., atol=2e-6)
        plan = native_schedule(read(directory / "profile.json"), issue, 0., float(prefix_clock[-1]))
        assert plan[-1][2] == 1.
        plan[-1][1] = 72.
        request = dict(history={FLUX_KEY: measured, "time_h": observation_clock - issue,
                                "load_fraction": load, "boron_ppm": boron},
                       plan=dict(segments=plan, terminal_load_fraction=1.))
    join = np.flatnonzero(np.isclose(prefix_clock, tail_clock[0], rtol=0., atol=1e-9))
    if len(join) != 1:
        raise ValueError(f"{name}: no accepted prefix/tail join")
    join_idx = join[0]
    np.testing.assert_allclose(prefix[join_idx], tail[0], rtol=2e-6, atol=0.)
    clock, fields = np.r_[prefix_clock[:join_idx], tail_clock], np.concatenate((prefix[:join_idx], tail))
    if np.isclose(clock[0], 0.) and np.isclose(clock[-1], 72.) and np.all(np.diff(clock) > 0.):
        return Case(name, row["group"], int(row["layout"][-1]), request["plan"]["segments"][-1][0],
                    request, clock, fields)
    raise ValueError(f"{name}: incomplete training clock")


def development(role):
    data = []
    with np.load(RESEARCH / "ao_turning_pilot" / "flux_data150.npz", allow_pickle=False) as arc:
        cached = {key: arc[key] for key in ("ids", "raw_sha256", "region_flux", "time_h", "load_fraction")}
    root = RESEARCH / "modular164" / "received"
    for name, row in frozen_rows(role).items():
        if row.get("already_examined_at_72h"):
            data.append(archived_case(row, cached))
        else:
            case = load_received(name, row, root, full=True)
            use = case.time_h >= 0.
            request = observation_request(row, root / name, [0.])
            field = np.concatenate((case.fields["ix"].numpy(), case.fields["q"].numpy()[:, None]), axis=1)
            data.append(Case(name, row["group"], case.layout, row["last_load_change_h_after_issue"],
                             request, case.time_h[use], field[use]))
    return data


def revealed_observations():
    roster = holdout.rows()
    requests = {}
    with ZipFile(holdout.HERE / "observations171.zip") as obs:
        holdout.collection(obs, roster)
        for name, row in roster.items():
            proof = holdout.json_member(obs, f"{name}/audit.json")
            raw = obs.read(f"{name}/observation.npz")
            assert proof["status"] == "passed" and sha256(raw).hexdigest() == proof["observation_sha256"]
            requests[name] = holdout.make_request(row, raw)
    return roster, requests


def revealed_references(roster, requests):
    with ZipFile(holdout.HERE / "references171.zip") as ref:
        holdout.collection(ref, roster)
        for name, row in roster.items():
            proof = holdout.json_member(ref, f"{name}/audit.json")
            raw = ref.read(f"{name}/trajectory.npz")
            assert proof["status"] == "passed" and sha256(raw).hexdigest() == proof["trajectory_sha256"]
            with np.load(BytesIO(raw), allow_pickle=False) as arc:
                use = arc["time_h"] >= 0.
                yield Case(name, row["group"], int(row["layout"][-1]), row["last_load_change_h_after_issue"],
                           requests[name], arc["time_h"][use], normalize_power(arc["ix"][use], arc["power"][use]))


def informative_blocks(request):
    history = request["history"]
    flux = history[FLUX_KEY]
    values = flux[np.isfinite(flux)]
    assert len(values) == 276 and (values > 0.).all()
    segments = np.asarray(request["plan"]["segments"])
    # Quarter-hour exposure averages preserve the applied schedule cadence on this archive.
    left = np.arange(0., 72., .25)
    overlap = np.maximum(0., np.minimum(left[:, None] + .25, segments[:, 1])
                         - np.maximum(left[:, None], segments[:, 0]))
    np.testing.assert_allclose(overlap.sum(axis=1), .25, rtol=0., atol=1e-8)
    return (np.log(values), history["load_fraction"], history["boron_ppm"],
            overlap @ segments[:, 2] * 4.)


class Subspace:
    def __init__(self, cases, volumes):
        blocks = list(zip(*(informative_blocks(case.request) for case in cases), strict=True))
        self.centers = [np.mean(block, axis=0) for block in blocks]
        centered = [np.asarray(block) - center for block, center in zip(blocks, self.centers, strict=True)]
        self.scales = [max(float(np.sqrt(np.mean(np.sum(block**2, axis=1)))), 1e-8)
                       for block in centered]
        self.measurements = np.column_stack(
            [block / scale for block, scale in zip(centered, self.scales, strict=True)])
        values = np.stack([interpolate(case.fields, case.clock, GRID).astype(np.float32) for case in cases])
        self.mean = values.mean(axis=0, dtype=np.float64).astype(np.float32)
        self.deviations = values - self.mean
        gram = np.zeros((len(cases), len(cases)), dtype=np.float64)
        for index in range(3):
            relative = (self.deviations[:, :, index] / self.mean[:, index] * np.sqrt(volumes)).reshape(len(cases), -1)
            block_gram = relative @ relative.T
            gram += block_gram / np.trace(block_gram)
        self.modes = np.linalg.eigh(gram)[1][:, ::-1]

    def weights(self, request, rank, penalty):
        basis = self.modes[:, :min(rank, len(self.modes) - 1)]
        observed_modes = self.measurements.T @ basis
        observed = np.concatenate([(value - center) / scale for value, center, scale in
                                   zip(informative_blocks(request), self.centers, self.scales, strict=True)])
        gram = observed_modes.T @ observed_modes
        regularizer = penalty * np.trace(gram) / len(basis.T)
        coefficient = np.linalg.solve(gram + regularizer * np.eye(len(basis.T)), observed_modes.T @ observed)
        return basis @ coefficient

    def predict(self, weights):
        transform = self.deviations.reshape(len(self.modes), -1)
        result = self.mean + (weights.astype(np.float32) @ transform).reshape(self.mean.shape)
        return result


class Evaluation:
    def __init__(self):
        self.edges, self.transverse = holdout.geometry()[2], holdout.transverse_geometry()[0]
        with np.load(holdout.GEOMETRY, allow_pickle=False) as geo:
            self.ao = geo["ao_weights"]
        self.volumes = np.repeat(np.diff(self.edges), 157)
        self.volumes /= self.volumes.sum()

    def score(self, case, estimate, cycles=False):
        aligned = interpolate(estimate, GRID, case.clock)
        if not np.isfinite(aligned).all() or np.any(aligned <= 0.):
            raise ArithmeticError(f"Nonphysical subspace reconstruction for {case.name}")
        np.testing.assert_allclose(aligned[:, 2].mean(axis=1), 1., atol=3e-7, rtol=0.)
        truth = case.fields
        late = case.clock >= 28.
        truth_ao = holdout.signal_axes(truth[:, 1], self.edges, self.transverse)
        estimate_ao = holdout.signal_axes(aligned[:, 1], self.edges, self.transverse)
        late_rmse = np.sqrt(np.trapezoid((estimate_ao[late] - truth_ao[late])**2, case.clock[late])
                            / (case.clock[-1] - case.clock[late][0]))
        probe_h = case.return_h + holdout.LEADS
        native_idx = np.searchsorted(case.clock, probe_h)
        np.testing.assert_array_equal(case.clock[native_idx], probe_h)
        power = holdout.power_score(aligned[native_idx, 2], truth[native_idx, 2], self.ao)
        issue = 100. * np.sqrt(np.sum((aligned[0, :2] - truth[0, :2])**2 * self.volumes, axis=1)
                               / np.sum(truth[0, :2]**2 * self.volumes, axis=1))
        result = dict(xe_late_axial_rmse_pp=float(late_rmse), power=power,
                      issue_relative_field_error_pct=dict(iodine=float(issue[0]), xenon=float(issue[1])))
        if cycles:
            rated = case.clock >= case.return_h
            eq = holdout.physical_model(case.layout).eq_ix[case.layout, 1:2].numpy()
            offset = holdout.signal_axes(eq, self.edges, self.transverse)[0]
            reference = holdout.event_stats(case.clock[rated], truth_ao[rated] - offset)
            prediction = holdout.event_stats(case.clock[rated], estimate_ao[rated] - offset)
            result["rated_cycles"] = holdout.rated_comparison(reference, prediction)
            result["reference_cycle_count"] = len(reference["cycles"])
            result["peak_trough_peak_errors"] = [
                pair(match["reference"]["events"], match["predicted"]["events"])
                for match in result["rated_cycles"]["matched_cycles"]
                if [event["kind"] for event in match["reference"]["events"]] == ["peak", "trough", "peak"]
            ]
        return result


def select(models, validation, evaluator):
    scores = []
    scale = []
    for case in validation:
        model = models[case.layout]
        score = evaluator.score(case, model.mean)
        scale.append((score["xe_late_axial_rmse_pp"], score["power"]["24"][POWER_METRIC], case.return_h > 0.))
    rows = np.asarray(scale)
    scales = np.median(rows[:, 0]), np.median(rows[rows[:, 2] == 1., 1])
    for rank in RANKS:
        for penalty in PENALTIES:
            measures = []
            for case in validation:
                model = models[case.layout]
                try:
                    score = evaluator.score(case, model.predict(model.weights(case.request, rank, penalty)))
                except ArithmeticError:
                    break
                measures.append((score["xe_late_axial_rmse_pp"], score["power"]["24"][POWER_METRIC]))
            if len(measures) != len(validation):
                scores.append(dict(rank=rank, penalty=penalty, validation_score=None))
                continue
            values = np.asarray(measures)
            axial = np.median(values[:, 0])
            power = np.median(values[rows[:, 2] == 1., 1])
            scores.append(dict(rank=rank, penalty=penalty, validation_axial_pp=float(axial),
                               validation_varying_power_pct=float(power),
                               validation_score=float(.5 * (axial / scales[0] + power / scales[1]))))
    viable = [score for score in scores if score["validation_score"] is not None]
    return min(viable, key=lambda score: score["validation_score"]), scores


def summary(cases, older):
    results = {}
    for method in ("fixed_sensor_spacetime_ls", "physics", "tail_fixed_gate164"):
        data = [row if method == "fixed_sensor_spacetime_ls" else older[name]["methods"][method]
                for name, row in cases.items()]
        varying = [row["power"]["24"][POWER_METRIC]
                   for row, case in zip(data, cases.values(), strict=True) if case["return_h"] > 0.]
        rated = [row["power"]["24"][POWER_METRIC]
                 for row, case in zip(data, cases.values(), strict=True) if case["return_h"] == 0.]
        matched = [pair(m["reference"]["events"], m["predicted"]["events"])
                   for row in data for m in row["rated_cycles"]["matched_cycles"]
                   if [event["kind"] for event in m["reference"]["events"]] == ["peak", "trough", "peak"]]
        results[method] = dict(
            median_late_axial_rmse_pp=float(np.median([row["xe_late_axial_rmse_pp"] for row in data])),
            median_varying_24h_power_change_error_pct=float(np.median(varying)),
            median_already_rated_24h_power_change_error_pct=float(np.median(rated)),
            matched_cycles=sum(len(row["rated_cycles"]["matched_cycles"]) for row in data),
            missed_cycles=sum(row["rated_cycles"]["missed_cycles"] for row in data),
            false_cycle_on_negative_cases=sum(row["rated_cycles"]["false_cycle_in_negative_case"] for row in data),
            matched_peak_trough_peak=len(matched),
            median_abs_late_peak_error_h=float(np.median([abs(m["late_peak_error_h"]) for m in matched]))
            if matched else None,
            median_abs_amplitude_ratio_error=float(np.median([abs(m["amplitude_ratio_error"]) for m in matched]))
            if matched else None,
        )
    results["fixed_sensor_spacetime_ls"]["median_issue_error_pct"] = {
        key: float(np.median([case["issue_relative_field_error_pct"][key] for case in cases.values()]))
        for key in ("iodine", "xenon")
    }
    return results


def main(out):
    evaluator = Evaluation()
    train = development("train_development")
    print(f"Verified {len(train)} training trajectories", flush=True)
    validation = development("validation")
    groups = set(case.group for case in train)
    assert len(groups) == 44 and not groups.intersection(case.group for case in validation)
    models = {layout: Subspace([case for case in train if case.layout == layout], evaluator.volumes)
              for layout in (0, 1)}
    choice, grid = select(models, validation, evaluator)
    print("Locked on validation:", choice, flush=True)
    roster, requests = revealed_observations()
    assert not set(row["group"] for row in roster.values()) & (groups | {case.group for case in validation})
    forecasts = {name: models[request["layout"]].predict(models[request["layout"]].weights(
        request, choice["rank"], choice["penalty"])) for name, request in requests.items()}
    cases = {}
    for case in revealed_references(roster, requests):
        cases[case.name] = dict(evaluator.score(case, forecasts[case.name], cycles=True),
                                layout=case.layout, group=case.group, return_h=case.return_h)
    old = read(holdout.HERE / "results171.json")
    for name, row in cases.items():
        assert row["reference_cycle_count"] == old["cases"][name]["reference_cycle_count"]
    output = dict(
        method="Fixed-sensor space-time POD with regularized coefficient fitting (EIM-inspired control)",
        scope="Post-reveal comparison on archived simulator data with an existing sensor scan. "
              "Not a reproduction of adaptive EIM measurement-point selection.",
        inputs="276 matched-noise thermal flux values, 17 observed load and boron values, loading ID, "
               "and the planned load encoded as 15-min exposure averages.",
        validation_objective="Mean of median +28–72 h Xe axial RMSE and median +24 h power redistribution "
                             "error in varying-load cases, each divided by its training-mean-field "
                             "baseline median on the 12 validation groups.",
        output_sampling="Hourly space-time snapshots aligned to each exact native evaluation clock via "
                        "linear interpolation; same published native truths and cycle criteria.",
        training_groups={case.name: case.group for case in train},
        validation_groups={case.name: case.group for case in validation},
        revealed_groups=len(cases), selected=choice, selection_grid=grid,
        source_hashes={name: holdout.digest(holdout.HERE / name) for name in
                       ("observations171.zip", "references171.zip", "results171.json")},
        summary=summary(cases, old["cases"]), cases=cases,
    )
    with out.open("x", encoding="utf-8") as stream:
        json.dump(output, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(output["summary"], indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Use a new results pathname")
    main(args.out)
