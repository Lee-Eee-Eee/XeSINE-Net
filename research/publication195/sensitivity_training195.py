"""Phase B: fixed-physics sensitivity-weighted observer training.

--freeze-h4 materializes the Stage 194 readout once at its archived penalties.
--cache-only builds the 44/12 derivative cache. --screen selects shared weights
on development data. --confirm consumes that lock and fits all three seeds.
--evaluate {184,171,both} consumes the completed confirmation receipt.
--smoke writes a separate cache for one training and one validation history.
"""
from __future__ import annotations

from argparse import ArgumentParser
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import sys
from time import perf_counter
from zipfile import ZipFile

sys.dont_write_bytecode = True

from observability_sensitivity195 import (
    HERE, STAGE194, EndpointForecast, IODINE_3D, archive_result, canonical_digest,
    existing_record, hash_file, legacy, read_json, replay194, spatial_blocks,
)

import numpy as np
import torch
from torch import nn

import evaluate171 as holdout
import power_readout194 as readout

CACHE = HERE / "phase_b_cache"
RUN = HERE / "phase_b"
SMOKE = HERE / "phase_b_smoke"
H4_PATH = CACHE / "frozen_h4_194.json"
METHODS = {"anchored_attention": legacy.Observer, **replay194.CLASSES}
SEEDS = (18801, 18802, 18803)
CONDITIONS = ("nominal_window", "upper_band_outage")
METRICS = ("iodine_within_layer_3d_log_rmse", "xenon_issue_axial_error_pp",
           "q24_pct", "q24_over_return_pct")
EPOCHS, VIEWS = 70, 6
FD = 0.01
Q_FLOOR_NODE_RMS = 1e-6
BOOTSTRAP_SEED, BOOTSTRAP_DRAWS = 19502, 10_000
ROW_FIELDS = ("jac", "residual", "position", "sigma", "gram", "projection",
              "constant", "ax_jac", "ax_target")
HOLDOUT = HERE.parent / "holdout171"


@dataclass(frozen=True)
class Objective:
    name: str
    iodine: float = 0.
    power: float = 0.

    def record(self):
        return dict(name=self.name, iodine=self.iodine, power=self.power)


L0 = Objective("L0_cont")


def roster_identity(rows):
    return [(row.name, row.group, int(row.layout)) for row in rows]


def verify_development(rows, expected, role):
    actual = roster_identity(rows)
    target = [(row["case"], row["group"], int(row["layout"])) for row in expected]
    if actual != target or len({group for _, group, _ in actual}) != len(target):
        raise ValueError(f"Stage 194 {role} roster differs")


def h4_provenance():
    sources = (STAGE194 / "power_readout194.py", replay194.READOUT_ARCHIVE,
               legacy.WEIGHTS[0], *(HERE.parent / f"xenon_split{k}/xenon_split{k}.json" for k in (161, 162)))
    return {p.relative_to(HERE.parent).as_posix(): hash_file(p) for p in sources}


def h4_predict(states, loads, weights, arrays):
    np.testing.assert_array_equal(loads, 1.)
    scale = arrays["sqrt_volume"]
    log_ix = np.log(states / arrays["eq_ix"]) - arrays["mean_log_ix"]
    latent = (log_ix * scale).reshape(len(states), -1) @ arrays["inventory_modes"].T
    features = np.column_stack((np.ones(len(latent)), latent))
    log_q = arrays["mean_log_q"] + (features @ weights) @ arrays["power_modes"] / scale
    raw = arrays["ref_q"] * np.exp(np.clip(log_q, -3., 3.))
    return raw / raw.mean(axis=-1, keepdims=True)


def freeze_h4():
    """One-time coefficient reconstruction at the published layout-specific alpha."""
    sources = h4_provenance()
    fingerprint = canonical_digest(sources)
    if existing_record(H4_PATH, fingerprint):
        print("Frozen Stage 194 H4 already verified", flush=True)
        return
    target = read_json(replay194.READOUT_ARCHIVE)
    training, _ = readout.development_cases("train_development")
    validation, _ = readout.development_cases("validation")
    verify_development(training, target["split"]["fit_cases"], "H4 fit")
    verify_development(validation, target["split"]["validation_cases"], "H4 parity")
    if (len(training), len(validation)) != (44, 12) or {c.group for c in training} & {c.group for c in validation}:
        raise ValueError("Expected the original disjoint Stage 194 44/12 roster")
    volume = legacy.physical_basis()[1].numpy()
    thickness = np.diff(legacy.geometry()[2])
    snapshots = readout.collect_training_snapshots(training, volume)
    output, parity = {}, {}
    for layout, items in snapshots.items():
        state = readout.physical_model(layout)
        eq_ix = state.eq_ix[layout].numpy()
        ref_q = state.native_base_q[layout].numpy()
        scale = np.sqrt(volume)
        ix = np.concatenate([r["ix"] for r in items])
        q = np.concatenate([r["q"] for r in items])
        log_ix = np.log(ix / eq_ix)
        mean_ix = log_ix.mean(axis=0)
        centered_ix = ((log_ix - mean_ix) * scale).reshape(len(ix), -1)
        inventory_modes = np.linalg.svd(centered_ix, full_matrices=False)[2][:24]
        pod = centered_ix @ inventory_modes.T
        log_q = np.log(np.clip(q, 1e-12, None) / ref_q)
        log_q -= log_q.mean(axis=-1, keepdims=True)
        mean_q = log_q.mean(axis=0)
        centered_q = (log_q - mean_q) * scale
        power_modes = np.linalg.svd(centered_q, full_matrices=False)[2][:20]
        pair_ix, pair_q = [], []
        for item in items:
            _, pair = readout.scored_endpoints(item["hours"], item["hours"][0])
            pair_ix.append(np.diff(np.log(item["ix"][pair] / eq_ix), axis=0)[0])
            endpoint_log_q = np.log(item["q"][pair] / ref_q)
            endpoint_log_q -= endpoint_log_q.mean(axis=-1, keepdims=True)
            pair_q.append(np.diff(endpoint_log_q, axis=0)[0])
        delta_pod = (np.asarray(pair_ix) * scale).reshape(len(items), -1) @ inventory_modes.T
        features = np.vstack((np.column_stack((np.ones(len(pod)), pod)),
                              np.column_stack((np.zeros(len(items)), delta_pod)) * readout.PAIR_WEIGHT))
        response = np.vstack((centered_q @ power_modes.T,
                              ((np.asarray(pair_q) * scale) @ power_modes.T) * readout.PAIR_WEIGHT))
        archived = target["validation_tuning_by_layout"][str(layout)]["H4"]
        alpha = archived["alpha"]
        expected = archived["candidates"][str(alpha)]["cases"]
        weights = readout.fit_ridge_map(features, response, alpha, len(pod))
        arrays = dict(eq_ix=eq_ix, ref_q=ref_q, sqrt_volume=scale, mean_log_ix=mean_ix,
                      inventory_modes=inventory_modes, mean_log_q=mean_q, power_modes=power_modes)
        actual = {}
        for case in validation:
            if case.layout != layout:
                continue
            _, at = readout.scored_endpoints(case.clock, case.return_h)
            predicted = h4_predict(case.fields[at, :2], np.ones(2), weights, arrays)
            truth = case.fields[at, 2]
            truth = truth / truth.mean(axis=-1, keepdims=True)
            actual[case.name] = readout.relative_power_metrics(predicted, truth, thickness)["q24_pct"]
        if actual.keys() != expected.keys():
            raise ValueError("H4 parity roster differs")
        delta = [abs(actual[name] - expected[name]) for name in actual]
        if max(delta) > 1e-5:
            raise ValueError(f"L{layout} fixed-alpha H4 replay differs by {max(delta):.6g}")
        parity[str(layout)] = dict(alpha=alpha, maximum_q24_parity_error=max(delta), validation=actual)
        output.update({f"L{layout}__{k}": v for k, v in dict(arrays, weights=weights).items()})
    archive_result(H4_PATH, dict(sources=sources, parity=parity, fit_count=44, parity_count=12),
                   output, fingerprint)
    print("Materialized Stage 194 H4 at archived penalties with 12-case parity", flush=True)


def load_frozen_h4():
    receipt = existing_record(H4_PATH, canonical_digest(h4_provenance()))
    if receipt is None:
        raise FileNotFoundError("Run --freeze-h4 once to materialize the original Stage 194 coefficients")
    result = {}
    with np.load(H4_PATH.with_suffix(".npz"), allow_pickle=False) as saved:
        for layout in (0, 1):
            prefix = f"L{layout}__"
            values = {key.removeprefix(prefix): saved[key] for key in saved.files if key.startswith(prefix)}
            weights = values.pop("weights")
            for array in (*values.values(), weights):
                array.setflags(write=False)

            def predict(states, loads, w, arrays=values):
                return h4_predict(states, loads, w, arrays)

            result[layout] = dict(pred_h4=predict, w_h4=weights)
    return result, receipt


def read_development():
    train, models, coords, volumes = replay194.prepare_training()
    development = legacy.base.source_examples("validation")
    arch = read_json(replay194.READOUT_ARCHIVE)["split"]
    verify_development([e.archived for e in train], arch["fit_cases"], "Phase B fit")
    verify_development([e.archived for e in development], arch["validation_cases"], "Phase B validation")
    if len(train) != 44 or len(development) != 12 or {e.group for e in train} & {e.group for e in development}:
        raise ValueError("The 44/12 development groups must be disjoint")
    return train, development, models, coords, volumes


def plan_for(request):
    return legacy.LoadPlan(request["plan"], float(request["history"]["load_fraction"][-1]))


def condition_masks(system):
    row = system[0]
    return np.stack((np.ones(len(row["band"]), dtype=bool), row["band"] != 2))


def normalized_reference(power):
    return np.asarray(power / power.mean(axis=-1, keepdims=True), dtype=np.float64)


def directional_response(forecast, truth_log, direction):
    plus = forecast.change(forecast.inventories(truth_log + FD * direction))
    minus = forecast.change(forecast.inventories(truth_log - FD * direction))
    return (plus - minus) / (2 * FD)


def projected_iodine(field, volume, layers):
    return spatial_blocks(field, volume, layers)[IODINE_3D, 0]


@torch.inference_mode()
def cached_history(example, role, prior, model, coords, volumes, h4, rng, cache, fingerprint):
    system = legacy.tangent(example, model, coords, volumes)
    # Draw all training views before checking for a cache hit to preserve original RNG order.
    if role == "training":
        perturbations = [legacy.corrupt(system[0], rng, k > 0) for k in range(VIEWS)]
    else:
        perturbations = [(np.zeros(276), valid) for valid in condition_masks(system)]
    path = cache / f"{role}__{example.name}.json"
    case_fingerprint = canonical_digest([fingerprint, role, example.name, example.group])
    found = existing_record(path, case_fingerprint)
    if found:
        with np.load(path.with_suffix(".npz"), allow_pickle=False) as stored:
            return found, dict(stored)
    if prior is None:
        raise ValueError("An uncached history requires the frozen development prior")
    start = perf_counter()
    case = example.archived
    forecast = EndpointForecast(case.clock, plan_for(example.request), case.layout, h4)
    np.testing.assert_array_equal(forecast.hours, (case.return_h, case.return_h + 24.))
    truth_log = np.log(np.asarray(example.truth, dtype=np.float64))
    expected = normalized_reference(case.fields[forecast.at, 2])
    scale = np.sqrt(volumes / 2.)
    layers = len(coords[1]) - 1
    origins, rows = [], []
    for perturbation in perturbations:
        anchored, _, origin, basis = legacy.anchored(example, system, prior, perturbation)
        rows.append(anchored)
        origins.append(origin)
    origins = np.stack(origins)
    offsets = np.log(origins) - truth_log
    iodine_basis = np.stack([projected_iodine(v, volumes, layers) for v in basis])
    iodine_offset = np.stack([projected_iodine(v, volumes, layers) for v in offsets])
    arrays = {key: np.stack([r[key] for r in rows]) for key in ROW_FIELDS}
    arrays.update(
        B_a=basis, K_B_a=np.stack([directional_response(forecast, truth_log, v) for v in basis]),
        K_prior_offset=np.stack([directional_response(forecast, truth_log, v) for v in offsets]),
        iodine_basis=iodine_basis, iodine_prior_offset=iodine_offset,
        weighted_iodine_basis=iodine_basis * scale, weighted_iodine_prior_offset=iodine_offset * scale,
        prior_issue=origins, observed_offset=np.stack([r[0] for r in perturbations]),
        valid=np.stack([r[1] for r in perturbations]), reference_endpoint_power=expected)
    if not all(np.isfinite(item).all() for item in arrays.values()):
        raise ArithmeticError(f"{example.name}: non-finite cache")
    record = dict(case=example.name, group=example.group, role=role, layout=int(case.layout),
                  endpoints=forecast.hours.tolist(), views=len(rows), elapsed_s=perf_counter() - start,
                  reference_power_change_l2=float(np.linalg.norm(expected[1] - expected[0])))
    if record["reference_power_change_l2"] <= 0.:
        raise ValueError(f"{example.name}: reference 24 h power change is zero")
    record = archive_result(path, record, arrays, case_fingerprint)
    print(f"Cached {role} {example.name} in {record['elapsed_s']:.2f}s", flush=True)
    return record, arrays



def weights_194():
    candidates = [
        path for path in replay194.CACHE.iterdir()
        if path.is_dir() and all((path / f"{name}_{seed}.pt").is_file()
                                 for name in replay194.CLASSES for seed in SEEDS[:2])
    ]
    if len(candidates) != 1:
        raise ValueError("Expected one Stage 194 cache with all four matched baseline weights")
    attention = legacy.base.WEIGHT_PATH
    if hash_file(attention) != read_json(attention.with_suffix(".json"))["weights_sha256"]:
        raise ValueError("Stage 188 attention checkpoint differs from its receipt")
    return attention, candidates[0]


def receipt_sources(h4_receipt, weight_locations, threads):
    attention, baseline = weight_locations
    paths = [
        Path(__file__), HERE / "observability_sensitivity195.py",
        STAGE194 / "attribution_replay194.py", STAGE194 / "attribution_replay194_core.py",
        STAGE194 / "ablation_baselines194.py", replay194.READOUT_ARCHIVE,
        legacy.assimilation.CALIBRATION, legacy.WEIGHTS[0], attention,
        *(baseline / f"{method}_{seed}.pt" for method in replay194.CLASSES for seed in SEEDS[:2]),
        *(HERE.parent / path for path in (
            "direct167/score167.py", "neural_assimilation188/anchor188.py",
            "neural_assimilation188/observer188.py", "neural_assimilation188/subspace188.py",
            "neural_assimilation188/result188.json", "upgrade183/eim183.py",
            "xenon_split161/xenon_split161.json", "xenon_split162/xenon_split162.json",
        )),
    ]
    return dict(source_sha256={p.relative_to(HERE.parent).as_posix(): hash_file(p) for p in paths},
                frozen_h4_sha256=h4_receipt["npz_sha256"], fd_step=FD, epochs=EPOCHS,
                torch_threads=threads, seeds=list(SEEDS), views=VIEWS,
                numpy=np.__version__, torch=str(torch.__version__),
                optimizer=dict(name="AdamW", lr=.0008, weight_decay=.03, gradient_clip=1., batches_per_epoch=4),
                view_seed=18825)


def cache_development(context, h4, location, fingerprint, smoke=False):
    train, validation, models, coords, volumes = context
    rng = np.random.default_rng(18825)
    fit_prior = legacy.base.fit_subspace(train)
    training, development = [], []
    for role, examples, destination in (("training", train, training), ("validation", validation, development)):
        for example in (examples[:1] if smoke else examples):
            needs_prior = not (location / f"{role}__{example.name}.json").exists() or not (
                location / f"{role}__{example.name}.npz").exists()
            if role == "training" and needs_prior:
                prior = legacy.base.fit_subspace([e for e in train if e.group != example.group])
            else:
                prior = fit_prior if role == "validation" else None
            layout = example.request["layout"]
            record, data = cached_history(
                example, role, prior, models[layout], coords, volumes, h4[layout], rng, location, fingerprint)
            destination.append((example, record, data))
    norms = [record["reference_power_change_l2"] for _, record, _ in (*training, *development)]
    floor = Q_FLOOR_NODE_RMS * np.sqrt(training[0][2]["K_B_a"].shape[1])
    normalization = dict(s_q=float(max(np.median(norms), floor)), minimum_s_q=float(floor),
                         definition="Common median L2 norm of reference power change over the fixed 44/12 "
                         "development union, with an absolute floor. Full-cohort metrics retain their own denominators.",
                         n_training=len(training), n_validation=len(development))
    replay194.save_json(location / "normalization.json", normalization)
    return training, development, normalization


@dataclass(frozen=True)
class View:
    row: dict
    perturbation: tuple
    iodine_basis: np.ndarray
    iodine_prior_offset: np.ndarray
    power_basis: np.ndarray
    power_prior_offset: np.ndarray


def training_views(cached):
    return [
        View({key: arrays[key][idx] for key in ROW_FIELDS},
             (arrays["observed_offset"][idx], arrays["valid"][idx]),
             arrays["weighted_iodine_basis"], arrays["weighted_iodine_prior_offset"][idx],
             arrays["K_B_a"], arrays["K_prior_offset"][idx])
        for _, _, arrays in cached for idx in range(VIEWS)
    ]


def state_path(method, seed, directory, objective=None):
    key = "initial" if objective is None else canonical_digest(objective.record())[:14]
    return directory / f"{method}__{seed}__{key}.pt"


def save_state(path, network, receipt):
    replay194.atomic_write(path, lambda stream: torch.save(network.state_dict(), stream))
    result = dict(receipt, sha256=hash_file(path), checkpoint=path.name)
    replay194.save_json(path.with_suffix(".json"), result)
    return result


def load_state_record(path, expected):
    receipt = path.with_suffix(".json")
    if not receipt.exists() or not path.exists():
        return None
    record = read_json(receipt)
    if record["fingerprint"] != expected or record["sha256"] != hash_file(path):
        raise ValueError(f"Checkpoint hash or training fingerprint differs for {path.name}")
    return record


def start_state(method, seed, weight_locations, views, directory, fingerprint):
    attention, baseline = weight_locations
    if seed in SEEDS[:2]:
        if method == "anchored_attention":
            return torch.load(attention, map_location="cpu", weights_only=True)[SEEDS.index(seed)]
        return torch.load(baseline / f"{method}_{seed}.pt", map_location="cpu", weights_only=True)
    path = state_path(method, seed, directory)
    identity = canonical_digest([fingerprint, method, seed, "original_L0_recipe"])
    if load_state_record(path, identity) is None:
        samples = [(view.row, view.perturbation) for view in views]
        if method == "anchored_attention":
            from anchor188 import fit
            model, _ = fit(samples, seed)
        else:
            model = legacy.fit_assimilator(METHODS[method], samples, seed)
        save_state(path, model, dict(fingerprint=identity, recipe="Stage 188/194 L0 from scratch"))
    return torch.load(path, map_location="cpu", weights_only=True)


def to_tensors(values):
    return torch.as_tensor(np.stack(values), dtype=torch.float32)


class TrainingData:
    def __init__(self, views, s_q):
        self.views = views
        self.s_q = s_q
        self.n_histories = len(views) // VIEWS
        self.normalization = max(float(np.mean([v.row["constant"] for v in views])), 1e-12)
        self.axial_norm = torch.as_tensor(np.maximum(
            np.mean(np.square([v.row["ax_target"] for v in views]), axis=0), 1e-8), dtype=torch.float32)

    def batches(self, rng):
        indices = rng.integers(0, VIEWS, self.n_histories) + np.arange(0, len(self.views), VIEWS)
        for bucket in np.array_split(rng.permutation(indices), min(4, self.n_histories)):
            yield [self.views[index] for index in bucket]

    def losses(self, network, views):
        z, _, bias = network(*legacy.tensors([v.row for v in views], [v.perturbation for v in views]))
        gram, rhs, constant, axial, target = (
            to_tensors([view.row[key] for view in views])
            for key in ("gram", "projection", "constant", "ax_jac", "ax_target"))
        field = ((z * ((gram @ z.unsqueeze(-1)).squeeze(-1) - 2. * rhs)).sum(-1) + constant).mean()
        axis = (((axial @ z.unsqueeze(-1)).squeeze(-1) - target).square() / self.axial_norm).mean()
        original = .5 * field / self.normalization + .5 * axis + .025 * z.square().mean() + .02 * bias.square().mean()
        iodine = torch.einsum("bm,bmn->bn", z, to_tensors([v.iodine_basis for v in views]))
        iodine = iodine + to_tensors([v.iodine_prior_offset for v in views])
        power = torch.einsum("bm,bmn->bn", z, to_tensors([v.power_basis for v in views]))
        power = power + to_tensors([v.power_prior_offset for v in views])
        return original, iodine.square().sum(dim=-1).mean(), power.square().sum(dim=-1).mean() / self.s_q**2


def train_member(method, seed, objective, starting, data, epochs, check_gradients=False):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    network = METHODS[method]()
    network.load_state_dict(starting)
    network.train()
    optimizer = torch.optim.AdamW(network.parameters(), lr=.0008, weight_decay=.03)
    initial = {k: v.detach().clone() for k, v in network.named_parameters()} if check_gradients else None
    history, gradient_audit = [], None
    for _ in range(epochs):
        values = []
        for batch in data.batches(rng):
            original, iodine, power = data.losses(network, batch)
            components = torch.stack((original, iodine, power))
            total = original + objective.iodine * iodine + objective.power * power
            if not torch.isfinite(components).all() or not torch.isfinite(total):
                raise ArithmeticError(f"{method}/{objective.name}: non-finite loss")
            if check_gradients:
                norms = []
                for part in (original, iodine, power):
                    grads = torch.autograd.grad(part, tuple(network.parameters()), retain_graph=True)
                    norm = torch.linalg.vector_norm(torch.stack([g.norm() for g in grads]))
                    norms.append(float(norm))
                if not all(np.isfinite(norms)) or min(norms) <= 0.:
                    raise ArithmeticError(f"{method}: one cached penalty does not backpropagate")
                gradient_audit = dict(component_gradient_l2=norms)
            optimizer.zero_grad(set_to_none=True)
            total.backward()
            grad_norm = nn.utils.clip_grad_norm_(network.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            values.append([float(x.detach()) for x in (*components, total, grad_norm)])
        history.append(np.mean(values, axis=0).tolist())
    if check_gradients:
        shifts = [float((v.detach() - initial[k]).norm()) for k, v in network.named_parameters()]
        gradient_audit["maximum_parameter_shift_l2"] = max(shifts)
        if max(shifts) <= 0.:
            raise ArithmeticError("No observer weights updated")
    return network.eval(), history, gradient_audit


@torch.inference_mode()
def score_state(start, truth, forecast, q_ref, coords, volumes):
    edges, transverse = coords[1:]
    error = projected_iodine(np.log(start / truth), volumes, len(edges) - 1)
    iodine = np.sqrt(np.sum(volumes * error**2) / volumes.sum())
    xenon = abs(legacy.signal_axes(start, edges, transverse)[1] -
                legacy.signal_axes(truth, edges, transverse)[1])
    q = forecast.readout(forecast.inventories(np.log(start)))
    scores = readout.relative_power_metrics(q, q_ref, np.diff(edges))
    values = dict(iodine_within_layer_3d_log_rmse=float(iodine),
                  xenon_issue_axial_error_pp=float(xenon),
                  q24_pct=float(scores["q24_pct"]), q24_over_return_pct=float(scores["q24_over_return_pct"]))
    if not all(np.isfinite(list(values.values()))):
        raise ArithmeticError("Non-finite score from frozen H4")
    return values


@torch.inference_mode()
def predict_issue(networks, arrays):
    rows = [{key: arrays[key][idx] for key in ROW_FIELDS if key in arrays}
            for idx in range(len(arrays["valid"]))]
    inputs = legacy.tensors(rows, list(zip(arrays["observed_offset"], arrays["valid"], strict=True)))
    coords = torch.stack([network(*inputs)[0] for network in networks]).mean(0).numpy()
    return arrays["prior_issue"] * np.exp(np.einsum("vm,min->vin", coords, arrays["B_a"]))


def score_development(networks, dev_cases, coords, volumes, h4):
    results = {}
    for example, _, arrays in dev_cases:
        case = example.archived
        forecast = EndpointForecast(case.clock, plan_for(example.request), case.layout, h4[case.layout])
        starts = predict_issue(networks, arrays)
        results[example.name] = dict(group=example.group, conditions={
            condition: score_state(start, example.truth, forecast, arrays["reference_endpoint_power"], coords, volumes)
            for condition, start in zip(CONDITIONS, starts, strict=True)})
    return results


def medians(records):
    return {condition: {metric: float(np.median([case["conditions"][condition][metric]
                                                 for case in records.values()]))
                        for metric in METRICS} for condition in CONDITIONS}


def fit_candidate(method, seed, objective, starting, data, validation, coords, volumes, h4,
                  directory, training_fingerprint):
    checkpoint = state_path(method, seed, directory, objective)
    identity = canonical_digest([training_fingerprint, method, seed, objective.record()])
    record = load_state_record(checkpoint, identity)
    if record:
        return record
    beginning = perf_counter()
    network, loss, _ = train_member(method, seed, objective, starting, data, EPOCHS)
    values = score_development([network], validation, coords, volumes, h4)
    record = save_state(checkpoint, network, dict(
        fingerprint=identity, method=method, seed=seed, objective=objective.record(), epochs=EPOCHS,
        validation=values, validation_medians=medians(values), loss_history=loss,
        seconds=perf_counter() - beginning))
    print(f"{method} {seed} {objective.name} ({objective.iodine:g}, {objective.power:g}) ready", flush=True)
    return record


def select_shared(candidates, control, primary, secondary):
    def rank(candidate):
        objective, by_method = candidate
        return tuple(float(np.mean([
            rec["validation_medians"][condition][metric]
            / max(control[method]["validation_medians"][condition][metric], 1e-12)
            for method, rec in by_method.items() for condition in CONDITIONS
        ])) for metric in (primary, secondary)) + (objective.iodine, objective.power)
    return min(candidates, key=rank)[0]


def screen(args, data, validation, coords, volumes, h4, weight_locations, identity):
    lock_path = RUN / "screen.lock.json"
    if lock_path.exists():
        if read_json(lock_path)["data_fingerprint"] != identity:
            raise ValueError("Existing screen lock differs from the current development fingerprint")
        print("Screen is already locked. Use --confirm to consume the existing selection.", flush=True)
        return
    directory = RUN / "models"
    directory.mkdir(parents=True, exist_ok=True)
    iodine = [Objective("L_iodine", x) for x in args.lambda_i]
    joint = [Objective("L_joint", x, q) for x in args.lambda_i for q in args.lambda_q]
    starting = {m: start_state(m, SEEDS[0], weight_locations, data.views, directory, identity) for m in METHODS}

    def fit(target):
        return {m: fit_candidate(m, SEEDS[0], target, starting[m], data, validation, coords,
                                 volumes, h4, directory, identity) for m in METHODS}

    control = fit(L0)
    iodine_runs = [(target, fit(target)) for target in iodine]
    joint_runs = [(target, fit(target)) for target in joint]
    winners = [L0, select_shared(iodine_runs, control, METRICS[0], "q24_pct"),
               select_shared(joint_runs, control, "q24_pct", METRICS[0])]
    replay194.save_json(lock_path, dict(
        scope="12-history development validation only", data_fingerprint=identity, seed=SEEDS[0],
        objectives=[target.record() for target in winners],
        criterion="Shared lambdas. Mean ratio to the same architecture's L0 validation medians across "
        "three architectures and two scan conditions. Iodine RMSE first for L_iodine. q24_pct first "
        "for L_joint. The other metric breaks ties, then the smaller lambdas.",
        all_candidates=[
            dict(objective=target.record(), medians={m: r["validation_medians"] for m, r in runs.items()})
            for target, runs in [(L0, control), *iodine_runs, *joint_runs]]))
    print("Locked one validation-selected lambda combination per objective", flush=True)


def confirm(data, validation, coords, volumes, h4, weight_locations, identity, source_fingerprint):
    lock_path = RUN / "screen.lock.json"
    lock = read_json(lock_path)
    if lock["data_fingerprint"] != identity:
        raise ValueError("Screening lock belongs to different code, imported weights or development cache")
    models_dir = RUN / "models"
    models = {}
    for method in METHODS:
        models[method] = {}
        for seed in SEEDS:
            start = start_state(method, seed, weight_locations, data.views, models_dir, identity)
            for row in lock["objectives"]:
                objective = Objective(**row)
                record = fit_candidate(method, seed, objective, start, data, validation, coords,
                                       volumes, h4, models_dir, identity)
                models[method].setdefault(objective.name, {})[str(seed)] = {
                    key: record[key] for key in ("checkpoint", "sha256", "validation_medians")
                }
    replay194.save_json(RUN / "confirmation.json", dict(
        data_fingerprint=identity, source_fingerprint=source_fingerprint,
        selection_sha256=hash_file(lock_path), seeds=list(SEEDS),
        budget_epochs=EPOCHS, objectives=lock["objectives"], models=models))
    print("Completed the three paired seeds with validation-only locks", flush=True)



def holdout171_roster():
    roster = holdout.rows()
    receipt = read_json(HOLDOUT / "protocol171.json")
    expected_groups = {f"G{index:02d}" for index in (*range(36, 44), *range(84, 92))}
    groups = {name: row["group"] for name, row in roster.items()}
    if groups != receipt["held_out_groups"] or set(groups.values()) != expected_groups:
        raise ValueError("Stage 171 independent-history roster differs from its frozen protocol")
    return roster


def qualified_171_member(bundle, collection, case, name, hash_key):
    raw = bundle.read(f"{case}/{name}.npz")
    audit = holdout.json_member(bundle, f"{case}/audit.json")
    if audit != collection["cases"][case] or audit["status"] != "passed" or audit[hash_key] != sha256(raw).hexdigest():
        raise ValueError(f"{case}: unqualified Stage 171 {name} member")
    return raw, audit


def collections_171(obs, ref, roster):
    metadata = tuple(holdout.collection(bundle, roster) for bundle in (obs, ref))
    expected = hash_file(HOLDOUT / "protocol171.json")
    for phase, receipt in zip(("observations", "references"), metadata, strict=True):
        if (receipt["phase"] != phase or receipt["protocol_sha256"] != expected
                or receipt["case_ids"] != list(roster)):
            raise ValueError(f"171 {phase} receipt differs from the registered cohort")
    if metadata[1]["observations_sha256"] != hash_file(HOLDOUT / "observations171.zip"):
        raise ValueError("171 references link to a different observation ZIP")
    return metadata


def read_holdout171_case(case, row, obs, ref, receipts):
    obs_raw, obs_audit = qualified_171_member(obs, receipts[0], case, "observation", "observation_sha256")
    ref_raw, ref_audit = qualified_171_member(ref, receipts[1], case, "trajectory", "trajectory_sha256")
    request = holdout.make_request(row, obs_raw)
    with np.load(BytesIO(ref_raw), allow_pickle=False) as ar:
        native = ar["time_h"] >= 0.
        clock, totals = ar["time_h"][native], ar["power_mw"][native]
        history_ix, power = ar["ix"][native], ar["power"][native]
    for audit in (obs_audit, ref_audit):
        if audit["case"] != case or audit["group"] != row["group"]:
            raise ValueError(f"{case}: Stage 171 history identity mismatch")
        np.testing.assert_array_equal(clock, audit["future_time_h"])
    hours, endpoint = readout.scored_endpoints(clock, row["last_load_change_h_after_issue"])
    np.testing.assert_allclose(totals[endpoint], 2750., atol=1e-7, rtol=0.)
    np.testing.assert_allclose(power[endpoint].sum(axis=-1) / 1000., totals[endpoint], atol=0., rtol=2e-6)
    if history_ix.shape[1:] != (2, 4553) or clock[0] != 0. or np.any(history_ix[0] <= 0.):
        raise ValueError(f"{case}: incomplete Stage 171 issue inventory")
    return request, clock, history_ix[0], normalized_reference(power[endpoint]), hours


def read_184_case(case, row, obs, ref, _):
    request, reference, clock, _ = replay194.case_inputs(case, row, obs, ref)
    native = reference["time_h"] >= 0.
    np.testing.assert_array_equal(reference["time_h"][native], clock)
    hours, endpoint = readout.scored_endpoints(clock, row["last_load_change_h_after_issue"])
    return request, clock, reference["ix"][native][0], normalized_reference(reference["power"][native][endpoint]), hours


@torch.inference_mode()
def inference_inputs(name, row, request, models, coords, volumes, prior):
    """Build the observer input from released prefix data only."""
    flux, mask, public, ridge = legacy.base.raw_prefix(request)
    example = legacy.base.Example(name, row["group"], request, flux, mask, public, ridge, None, None)
    system = legacy.base.physical_tangent(request, models[request["layout"]], coords[0])
    physical, public_log, field_jac = system
    masks = condition_masks(system)
    offset = np.zeros(276)
    origins = np.stack([prior(example, offset, valid, robust=True) for valid in masks])
    jac = field_jac.reshape(12, -1)
    weighted = jac * (np.tile(volumes, 2) / 2.)
    gram = weighted @ jac.T
    delta = (np.log(origins) - public_log).reshape(len(origins), -1)
    centre = np.linalg.solve(gram + 1e-8 * np.eye(12), weighted @ delta.T)
    divisor = np.sqrt(legacy.PRIOR_PRECISION)
    return dict(jac=np.stack([physical["jac"] / divisor] * len(masks)),
                residual=physical["residual"] - (physical["jac"] @ centre).T,
                position=np.stack([physical["position"]] * len(masks)),
                sigma=np.stack([physical["sigma"]] * len(masks)),
                B_a=field_jac / divisor, prior_issue=origins,
                valid=masks, observed_offset=np.zeros_like(masks, dtype=float))


def trained_networks(confirmation, source_fingerprint):
    lock_path = RUN / "screen.lock.json"
    if confirmation["selection_sha256"] != hash_file(lock_path) or confirmation["source_fingerprint"] != source_fingerprint:
        raise ValueError("Confirmation does not match the fixed Stage 195 selection and source files")
    if confirmation["seeds"] != list(SEEDS) or confirmation["budget_epochs"] != EPOCHS:
        raise ValueError("Incomplete three-seed confirmation")
    entries = {}
    for method in METHODS:
        for objective in confirmation["objectives"]:
            name = objective["name"]
            details = confirmation["models"][method][name]
            group = {}
            for seed in SEEDS:
                source = details[str(seed)]
                path = RUN / "models" / source["checkpoint"]
                expected_path = state_path(method, seed, RUN / "models", Objective(**objective))
                if path != expected_path or hash_file(path) != source["sha256"]:
                    raise ValueError("Confirmation checkpoint differs from its frozen receipt")
                network = METHODS[method]()
                network.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
                group[str(seed)] = network.eval()
            entries[f"{method}__{name}"] = group
    return entries


def paired_contrast(cases, condition, baseline, candidate, metric):
    grouped = {}
    for row in cases.values():
        before = baseline(row)[condition][metric]
        after = candidate(row)[condition][metric]
        grouped.setdefault(row["group"], []).append(before - after)
    means = {group: float(np.mean(values)) for group, values in sorted(grouped.items())}
    stat = np.asarray(list(means.values()))
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    draw = rng.integers(0, len(stat), size=(BOOTSTRAP_DRAWS, len(stat)))
    interval = np.quantile(np.median(stat[draw], axis=1), [.025, .975])
    return dict(n_groups=len(stat), wins=int(np.count_nonzero(stat > 0.)), ties=int(np.count_nonzero(stat == 0.)),
                median_gain=float(np.median(stat)), descriptive_95=interval.tolist(), gain_by_group=means)


def evaluation_summary(cases, methods):
    comparisons = {}
    for method in METHODS:
        for baseline, candidate in (("L0_cont", "L_iodine"), ("L0_cont", "L_joint"), ("L_iodine", "L_joint")):
            comparisons[f"{method}__{candidate}_vs_{baseline}"] = (
                f"{method}__{baseline}", f"{method}__{candidate}")
    for objective in ("L0_cont", "L_iodine", "L_joint"):
        for baseline in replay194.CLASSES:
            comparisons[f"anchored_attention_vs_{baseline}__{objective}"] = (
                f"{baseline}__{objective}", f"anchored_attention__{objective}")
    cohorts = {}
    for mode in ("ensemble", *map(str, SEEDS)):
        cohorts[mode] = dict(
            trajectory_absolute_medians={
                method: medians({case: {"conditions": row["models"][method][mode]}
                                 for case, row in cases.items()}) for method in methods
            },
            paired_comparisons={
                label: {condition: {
                    metric: paired_contrast(cases, condition,
                                            lambda row: row["models"][before][mode],
                                            lambda row: row["models"][after][mode], metric)
                    for metric in METRICS} for condition in CONDITIONS
                } for label, (before, after) in comparisons.items()
            })
    return dict(n_cases=len(cases), n_groups=len({row["group"] for row in cases.values()}),
                true_issue_trajectory_absolute_medians={
                    metric: float(np.median([row["true_issue"][metric] for row in cases.values()]))
                    for metric in METRICS},
                bootstrap=dict(draws=BOOTSTRAP_DRAWS, seed=BOOTSTRAP_SEED,
                               unit="operating history group",
                               interval="95% descriptive percentile interval of paired group-median gain",
                               gain="baseline absolute error minus candidate absolute error"),
                results=cohorts)


def evaluate(cohort, h4, source_fingerprint):
    receipt_path = RUN / "confirmation.json"
    confirmation = read_json(receipt_path)
    methods = trained_networks(confirmation, source_fingerprint)
    train, models, coords, volumes = replay194.prepare_training()
    prior = legacy.base.fit_subspace(train)
    development_groups = {e.group for e in train} | {
        row["group"] for row in read_json(replay194.READOUT_ARCHIVE)["split"]["validation_cases"]
    }
    for label in (("184", "171") if cohort == "both" else (cohort,)):
        if label == "171":
            roster = holdout171_roster()
            obs_path, ref_path = (HOLDOUT / f"{stem}171.zip" for stem in ("observations", "references"))
            reader = read_holdout171_case
        else:
            roster, all_rows = legacy.roster()
            replay194.verify_archives(roster, all_rows)
            obs_path, ref_path = legacy.base.OBSERVATIONS, legacy.base.REFERENCES
            reader = read_184_case
        group_counts = list({g: sum(row["group"] == g for row in roster.values())
                             for g in {row["group"] for row in roster.values()}}.values())
        if group_counts != ([2] * 8 if label == "184" else [1] * 16):
            raise ValueError(f"{label}: unexpected independent-history grouping")
        if development_groups & {row["group"] for row in roster.values()}:
            raise ValueError("Evaluation groups overlap the development fit")
        results = {}
        with ZipFile(obs_path) as obs, ZipFile(ref_path) as ref:
            collections = collections_171(obs, ref, roster) if label == "171" else None
            for case, row in roster.items():
                request, clock, truth, q_ref, hours = reader(case, row, obs, ref, collections)
                layout = request["layout"]
                forecast = EndpointForecast(clock, plan_for(request), layout, h4[layout])
                np.testing.assert_array_equal(forecast.hours, hours)
                arrays = inference_inputs(case, row, request, models, coords, volumes, prior)
                info = dict(group=row["group"], layout=layout, endpoint_hours=hours.tolist(),
                            true_issue=score_state(truth, truth, forecast, q_ref, coords, volumes), models={})
                for key, networks in methods.items():
                    member_starts = {seed: predict_issue([network], arrays) for seed, network in networks.items()}
                    starts = dict(member_starts, ensemble=np.exp(np.mean(
                        [np.log(item) for item in member_starts.values()], axis=0)))
                    info["models"][key] = {
                        seed: {condition: score_state(start, truth, forecast, q_ref, coords, volumes)
                               for condition, start in zip(CONDITIONS, issue, strict=True)}
                        for seed, issue in starts.items()
                    }
                results[case] = info
                print(f"Evaluated locked models on {label}/{case}", flush=True)
        replay194.save_json(RUN / f"evaluation{label}.json", dict(
            cohort=label, scope="retrospective locked-model evaluation; Stage 171 was opened in Stage 171",
            confirmation_sha256=hash_file(receipt_path), observations_sha256=hash_file(obs_path),
            references_sha256=hash_file(ref_path), cases=results, summary=evaluation_summary(results, methods)))


def smoke_check(data, validation, coords, volumes, h4, weight_locations):
    smoke_start = perf_counter()
    outputs = {}
    objectives = (L0, Objective("L_iodine", 1000.), Objective("L_joint", 1000., 0.1))
    for method in METHODS:
        starting = start_state(method, SEEDS[0], weight_locations, data.views, SMOKE, "")
        outputs[method] = {}
        for objective in objectives:
            model, losses, gradients = train_member(
                method, SEEDS[0], objective, starting, data, epochs=1, check_gradients=True)
            outputs[method][objective.name] = dict(loss=losses[0], gradient=gradients,
                                                   validation=score_development(
                                                       [model], validation, coords, volumes, h4))
    roster = holdout171_roster()
    name = next(iter(roster))
    with ZipFile(HOLDOUT / "observations171.zip") as obs, ZipFile(HOLDOUT / "references171.zip") as ref:
        receipts = collections_171(obs, ref, roster)
        request, clock, truth, q_ref, hours = read_holdout171_case(name, roster[name], obs, ref, receipts)
    layout = request["layout"]
    forecast = EndpointForecast(clock, plan_for(request), layout, h4[layout])
    np.testing.assert_array_equal(forecast.hours, hours)
    check = dict(case=name, group=roster[name]["group"], layout=layout, endpoints=hours.tolist(),
                 n_native_frames=len(clock), issue_inventory_shape=list(truth.shape),
                 normalized_endpoint_power_shape=list(q_ref.shape),
                 n_valid_scan_readings=276)
    return dict(mini_epoch=outputs, holdout171_loader_check=check, smoke_fit_and_loader_s=perf_counter() - smoke_start,
                loss_order=["L0", "iodine_penalty", "normalized_power_penalty", "total", "gradient_l2"])


def main():
    parser = ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--freeze-h4", action="store_true")
    mode.add_argument("--cache-only", action="store_true")
    mode.add_argument("--screen", action="store_true")
    mode.add_argument("--confirm", action="store_true")
    mode.add_argument("--evaluate", choices=("184", "171", "both"))
    mode.add_argument("--smoke", action="store_true")
    parser.add_argument("--lambda-i", type=float, nargs="+", default=(1000., 10000.))
    parser.add_argument("--lambda-q", type=float, nargs="+", default=(0.1, 1.0))
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.threads < 1 or any(not np.isfinite(x) or x <= 0. for x in (*args.lambda_i, *args.lambda_q)):
        parser.error("Use at least one CPU thread and finite positive penalty weights")
    started = perf_counter()
    replay194.set_threads(args.threads)
    if args.freeze_h4:
        CACHE.mkdir(exist_ok=True)
        freeze_h4()
        print(f"Frozen H4 check finished in {perf_counter() - started:.2f}s", flush=True)
        return
    h4, frozen = load_frozen_h4()
    weight_locations = weights_194()
    sources = receipt_sources(frozen, weight_locations, args.threads)
    fingerprint = canonical_digest(sources)
    if args.evaluate:
        evaluate(args.evaluate, h4, fingerprint)
        return
    destination = SMOKE / "cache" if args.smoke else CACHE
    destination.mkdir(parents=True, exist_ok=True)
    context = read_development()
    _, _, _, coords, volumes = context
    training, validation, scale = cache_development(context, h4, destination, fingerprint, args.smoke)
    if args.cache_only:
        print(f"Prepared 44 training and 12 validation caches in {perf_counter() - started:.2f}s", flush=True)
        return
    data = TrainingData(training_views(training), scale["s_q"])
    if args.smoke:
        checked = smoke_check(data, validation, coords, volumes, h4, weight_locations)
        report = dict(checked, sources=sources, normalization=scale,
                      cached_training=training[0][1], cached_validation=validation[0][1],
                      wall_time_s=perf_counter() - started)
        replay194.save_json(SMOKE / "smoke.json", report)
        print(f"Phase B smoke passed in {report['wall_time_s']:.2f}s", flush=True)
        return
    identity = canonical_digest([fingerprint, scale,
                                 [record["npz_sha256"] for _, record, _ in (*training, *validation)]])
    RUN.mkdir(exist_ok=True)
    if args.screen:
        screen(args, data, validation, coords, volumes, h4, weight_locations, identity)
    else:
        confirm(data, validation, coords, volumes, h4, weight_locations, identity, fingerprint)


if __name__ == "__main__":
    main()

