"""Fit matched prefix-only issue observers and diagnose the original development set."""

from argparse import ArgumentParser
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parent
sys.path.insert(0, str(RESEARCH / "upgrade183"))
from eim183 import development, holdout
from forecast147 import observation
from forecast150 import FLUX_KEY
from forecast155 import selected_scan
from rate163 import physical_basis
from runtime147 import HEIGHTS, public_history

SEEDS = (18501, 18502)
EPOCHS = 250
METHODS = ("recurrent", "stateless")
SOURCE_RECEIPT = RESEARCH / "upgrade183" / "eim183.json"
FROZEN_ROSTERS = (
    "201eeda454eb5cf4226aee2b9f1ad80a55014db0f10e8f4ab75e71bce330cd00",
    "31036b9b1d3333f4572eaa1830981a9aeb8327dcc4357b813b8a0e75275f246e",
)
LAYOUTS = 2
SITE_CHANNELS = 16 * 3
FRAMES = 17
NODES = 157 * 29


@dataclass
class Example:
    name: str
    group: str
    request: dict
    flux: np.ndarray
    mask: np.ndarray
    public: np.ndarray
    ridge: np.ndarray
    truth: np.ndarray
    archived: object


class Observer(nn.Module):
    def __init__(self, variant):
        super().__init__()
        self.variant = variant
        self.local_frame = nn.Sequential(nn.Linear(2 * SITE_CHANNELS, 16), nn.SiLU())
        if variant == "recurrent":
            self.flux_time = nn.GRU(16, 16, batch_first=True)
            self.public_time = nn.LSTM(2, 8, batch_first=True)
        elif variant == "stateless":
            self.flux_time = nn.Sequential(nn.Linear(FRAMES, 6, bias=False), nn.SiLU(),
                                           nn.Flatten(), nn.Linear(16 * 6, 16, bias=False))
            self.public_time = nn.Sequential(nn.Linear(FRAMES, 11), nn.SiLU(),
                                             nn.Flatten(), nn.Linear(2 * 11, 8))
        else:
            raise ValueError(f"Unknown observer: {variant}")
        self.fusion = nn.Sequential(nn.Linear(16 + 8 + LAYOUTS, 16), nn.SiLU(), nn.Dropout(.05),
                                    nn.Linear(16, 12))
        nn.init.zeros_(self.fusion[-1].weight)
        nn.init.zeros_(self.fusion[-1].bias)

    def forward(self, local, public, layout):
        local = self.local_frame(local)
        if self.variant == "recurrent":
            flux_summary = self.flux_time(local)[1][-1]
            public_summary = self.public_time(public)[1][0][-1]
        else:
            flux_summary = self.flux_time(local.transpose(1, 2))
            public_summary = self.public_time(public.transpose(1, 2))
        return self.fusion(torch.cat((flux_summary, public_summary, layout), dim=-1)).reshape(-1, 2, 6)


def registered_history(layout, source):
    calibr = selected_scan(layout)
    history = dict(source)
    # Legacy source-hashed archives store the registered positions in scan order.
    history.setdefault("assemblies", calibr["coordinates"].tolist())
    public_history(history)
    values = np.asarray(history[FLUX_KEY], dtype=np.float64)
    valid = np.asarray(history.get("valid_mask", np.isfinite(values)), dtype=bool)
    if values.shape != (FRAMES, 16, 3) or valid.shape != values.shape:
        raise ValueError("Expected the registered 17 frames, 16 positions and three bands")
    names, bands = list(history["assemblies"]), list(history.get("height_bands", HEIGHTS))
    if set(names) != set(calibr["coordinates"].tolist()) or set(bands) != set(HEIGHTS):
        raise ValueError("The frozen Ridge start requires the calibrated fixed scan")
    return history, np.where(valid, values, np.nan), names, bands, calibr


@torch.inference_mode()
def raw_prefix(request):
    layout = request["layout"]
    history, readings, names, bands, calibr = registered_history(layout, request["history"])
    _, boron, load = public_history(history)
    per_load = readings / load[:, None, None]
    iq, _, counts = observation(
        dict(layout=layout, history=dict(history, **{FLUX_KEY: per_load})), True,
        scan_parameters=selected_scan, reading_key=FLUX_KEY)
    if counts.sum() != 276:
        raise ValueError("Expected 276 readings from the original scan")
    sorted_flux = per_load[:, [names.index(site) for site in calibr["coordinates"].tolist()]][
        :, :, [bands.index(band) for band in HEIGHTS]]
    mask = np.isfinite(sorted_flux)
    ratio = np.divide(sorted_flux, calibr["eq_region"], out=np.ones_like(sorted_flux), where=mask)
    local = np.log(ratio).reshape(FRAMES, SITE_CHANNELS)
    public = np.column_stack((load, boron - calibr["eq_boron"]))
    return local, mask.reshape(FRAMES, SITE_CHANNELS), public, iq.numpy()


def source_examples(role):
    result = []
    for case in development(role):
        request = dict(case.request, layout=case.layout, case_id=case.name)
        local, mask, public, ridge = raw_prefix(request)
        if case.clock[0] != 0. or case.fields.shape[1:] != (3, NODES):
            raise ValueError(f"{case.name}: incomplete reference issue inventory")
        truth = case.fields[0, :2]
        result.append(Example(case.name, case.group, request, local, mask, public, ridge, truth, case))
    return result


def preprocess(state, local, mask, public, layout):
    local = np.where(mask, (local - state["flux_mean"]) / state["flux_std"], 0.)
    public = (public - state["public_mean"]) / state["public_std"]
    return (torch.from_numpy(np.concatenate((local, mask), axis=-1).astype(np.float32)),
            torch.from_numpy(public.astype(np.float32)),
            torch.from_numpy(np.eye(LAYOUTS, dtype=np.float32)[layout]))


def train_preprocess(examples):
    local, mask, public = (np.stack([getattr(case, key) for case in examples])
                           for key in ("flux", "mask", "public"))
    count = mask.sum(axis=(0, 1))
    assert np.all(count > 0)
    mean = local.sum(axis=(0, 1)) / count
    deviation = np.where(mask, (local - mean) ** 2, 0.)
    return dict(flux_mean=mean, flux_std=np.maximum(np.sqrt(deviation.sum(axis=(0, 1)) / count), .001),
                public_mean=public.mean(axis=(0, 1)),
                public_std=np.maximum(public.std(axis=(0, 1)), [.001, 1.]))


def inputs(examples, state):
    return tuple(torch.stack(items) for items in zip(*[
        preprocess(state, case.flux, case.mask, case.public, case.request["layout"]) for case in examples],
        strict=True))


def fit_member(variant, x, target, seed):
    torch.manual_seed(seed)
    network = Observer(variant)
    optimizer = torch.optim.AdamW(network.parameters(), lr=.0015, weight_decay=.01)
    network.train()
    losses = []
    for _ in range(EPOCHS):
        optimizer.zero_grad(set_to_none=True)
        loss = (network(*x) - target).square().mean()
        if not torch.isfinite(loss):
            raise ArithmeticError("Nonfinite observer training loss")
        loss.backward()
        nn.utils.clip_grad_norm_(network.parameters(), 1.)
        optimizer.step()
        losses.append(float(loss.detach()))
    return network.state_dict(), dict(seed=seed, first_mse=losses[0], final_mse=losses[-1],
                                     parameters=sum(p.numel() for p in network.parameters()))


@dataclass
class IssueObserver:
    state: dict
    basis: np.ndarray
    members: dict

    def __call__(self, request, method="recurrent"):
        return infer(self, request, method)


def load_observer(path):
    """Load the two ensembles from an observer185 checkpoint."""
    state = torch.load(path, weights_only=True, map_location="cpu")
    if state["source_receipt_sha256"] != holdout.digest(SOURCE_RECEIPT):
        raise ValueError("Frozen predecessor receipt differs")
    nets = {}
    for variant in METHODS:
        nets[variant] = []
        for params in state["parameters"][variant]:
            net = Observer(variant)
            net.load_state_dict(params)
            nets[variant].append(net.eval())
    arrays = {name: value.numpy() for name, value in state["normalization"].items()}
    basis = physical_basis()[0].numpy()
    return IssueObserver(arrays, basis, nets)


def decode(ridge, modes, loaded):
    field = (modes * loaded.state["target_scale"]) @ loaded.basis.T
    limits = loaded.state["correction_bound"]
    return ridge * np.exp(np.clip(field, -limits, limits))


@torch.inference_mode()
def infer(loaded, request, method="recurrent"):
    """Return positive issue inventories (I, Xe) × 4553 in the solver's native units."""
    local, mask, public, ridge = raw_prefix(request)
    if method == "ridge":
        return ridge
    features = [arg[None] for arg in preprocess(loaded.state, local, mask, public, request["layout"])]
    modes = torch.stack([network(*features)[0] for network in loaded.members[method]]).mean(0)
    state = decode(ridge, modes.numpy(), loaded)
    if not np.isfinite(state).all() or (state <= 0.).any():
        raise ArithmeticError("Observer produced a nonpositive or nonfinite inventory")
    return state


def field_scores(state, truth, volumes):
    error = state - truth
    numer = np.sum(error**2 * volumes, axis=-1)
    denom = np.sum(truth**2 * volumes, axis=-1)
    values = 100. * np.sqrt(numer / denom)
    return dict(iodine_relative_rmse_pct=float(values[0]), xenon_relative_rmse_pct=float(values[1]))


def assess(example, states, oracle_projection, volumes, propagate):
    edges = holdout.geometry()[2]
    transverse = holdout.transverse_geometry()[0]
    layout = example.request["layout"]
    case = example.archived
    plan = holdout.LoadPlan(example.request["plan"], float(example.request["history"]["load_fraction"][-1]))
    actual = holdout.signal_axes(case.fields[:, 1], edges, transverse)
    late = case.clock >= 28.
    probes = case.return_h + np.array((0., 24.))
    idx = np.searchsorted(case.clock, probes)
    np.testing.assert_array_equal(case.clock[idx], probes)
    truth_power = case.fields[idx, 2]
    truth_motion = truth_power[1] - truth_power[0]
    result = {}
    for method, estimate in {**states, "oracle_issue_basis_projection": oracle_projection}.items():
        metric = field_scores(estimate, example.truth, volumes)
        issue_xe = holdout.signal_axes(estimate[1:2], edges, transverse)[0]
        metric["xenon_issue_axial_error_pp"] = float(abs(issue_xe - actual[0]))
        if propagate and method != "oracle_issue_basis_projection":
            evolved = holdout.replay(case.clock, estimate, layout, plan, None)
            forecast = holdout.signal_axes(evolved[:, 1], edges, transverse)
            late_squared = (actual[late] - forecast[late])**2
            metric["same_static_solver_xe_late_axial_rmse_pp"] = float(np.sqrt(
                np.trapezoid(late_squared, case.clock[late]) / np.ptp(case.clock[late])))
            movement = evolved[idx, 2][1] - evolved[idx, 2][0]
            metric["same_static_solver_q24_change_error_pct"] = float(
                100. * np.linalg.norm(movement - truth_motion) / np.linalg.norm(truth_motion))
        result[method] = metric
    return dict(group=example.group, layout=layout, rated_at_h=case.return_h, methods=result)


def summarize(cases):
    results = {}
    for name in next(iter(cases.values()))["methods"]:
        measurements = [case["methods"][name] for case in cases.values()]
        results[name] = {}
        for key in measurements[0]:
            values = np.array([m[key] for m in measurements])
            baseline = np.array([row["methods"]["ridge"][key] for row in cases.values()])
            gain = baseline - values
            sample = np.random.default_rng(18500).choice(gain, size=(10000, len(gain)), replace=True)
            results[name][key] = dict(median=float(np.median(values)), wins_vs_ridge=int((gain > 0.).sum()),
                                      median_paired_gain=float(np.median(gain)),
                                      descriptive_paired95=np.quantile(
                                          np.median(sample, axis=1), [.025, .975]).tolist())
    return results


def main(path, propagate=True):
    start = perf_counter()
    path = Path(path)
    training, validation = source_examples("train_development"), source_examples("validation")
    groups = ({case.name: case.group for case in phase} for phase in (training, validation))
    train_groups, validation_groups = groups
    for roster, fingerprint in zip((train_groups, validation_groups), FROZEN_ROSTERS, strict=True):
        canonical = json.dumps(roster, sort_keys=True, separators=(",", ":")).encode("utf-8")
        if sha256(canonical).hexdigest() != fingerprint:
            raise ValueError("A development roster differs from the frozen predecessor")
    assert not (set(train_groups.values()) & set(validation_groups.values()))
    print(f"{len(training)} audited training prefixes and {len(validation)} development prefixes", flush=True)
    basis, volumes = [value.numpy() for value in physical_basis()]
    scale = train_preprocess(training)
    residual = np.stack([np.log(case.truth / case.ridge) for case in training])
    projection = (residual * volumes) @ basis
    scale["target_scale"] = np.maximum(np.sqrt(np.mean(projection**2, axis=(0, 2))), 1e-6)[:, None]
    scale["correction_bound"] = np.max(np.abs(residual), axis=(0, 2))[:, None]
    target = torch.from_numpy((projection / scale["target_scale"]).astype(np.float32))
    x = inputs(training, scale)
    fitted, receipts = {}, {}
    for variant in METHODS:
        fits = [fit_member(variant, x, target, seed) for seed in SEEDS]
        fitted[variant], receipts[variant] = [list(rows) for rows in zip(*fits, strict=True)]
        print(variant, receipts[variant], flush=True)
    receipt = dict(train_groups=train_groups, validation_groups=validation_groups, architecture="observer185-v1",
                   source_receipt_sha256=holdout.digest(SOURCE_RECEIPT), source_sha256=holdout.digest(Path(__file__)),
                   frozen_ridge_sha256=holdout.digest(RESEARCH / "ao_turning_pilot" / "balanced_ridge155.npz"),
                   epochs=EPOCHS, training=receipts)
    with path.open("xb") as stream:
        torch.save(dict(receipt, normalization={k: torch.from_numpy(v) for k, v in scale.items()},
                        parameters=fitted), stream)
    loaded = load_observer(path)
    cases = {}
    for example in validation:
        # The legacy request path is only a consistency check on the frozen Ridge start.
        if not cases:
            legacy, _ = holdout.from_public(dict(example.request, query_h=[0.]), "ridge")
            np.testing.assert_allclose(example.ridge, legacy[0, :2], rtol=2e-14, atol=0.)
        states = {name: infer(loaded, example.request, name) for name in ("ridge", *METHODS)}
        projected = (np.log(example.truth / example.ridge) * volumes) @ basis
        oracle = example.ridge * np.exp(projected @ basis.T)
        cases[example.name] = assess(example, states, oracle, volumes, propagate)
    report = dict(
        **receipt, weights_sha256=holdout.digest(path), method="Prefix-only residual over stage-155 Ridge",
        scope="Training on 44 independent development history groups; one fixed comparison on 12 designated "
              "development groups. No previously opened or prospective test groups used.",
        shared_inputs="17 half-hour frames of known total load and boron, plus 276 thermal-flux readings with "
                      "explicit scan flags and the registered loading. The future plan is used only by the "
                      "common downstream solver, never by this observer.",
        metrics="Issue errors are volume-weighted relative full-field RMSE and axial xenon offset error. "
                "Oracle projects the actual stage-155 issue residual onto the unmodified six-mode physical "
                "basis for each isotope and is a representation diagnostic, not an available-observation model.",
        summary=summarize(cases), cases=cases, runtime_seconds=perf_counter() - start,
    )
    with path.with_suffix(".json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(report["summary"], indent=2), flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=HERE / "observer185.pt", type=Path)
    parser.add_argument("--issue-only", action="store_true")
    options = parser.parse_args()
    if options.out.exists() or options.out.with_suffix(".json").exists():
        parser.error("Use a new checkpoint and results path")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    main(options.out, not options.issue_only)
