"""Fit one spatial GRU per registered loading fold, using issue-state supervision only."""
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn.utils import clip_grad_norm_

from coverage139 import CACHE, DEPTHS, layer_weights, layout_order, project
from channel_choice137 import FIXED, HERE, SEQUENCE, digest, take, write_json
from network_start141 import SCALERS, atompack
from observer142 import SpatialGRU, normalized_xy
from scan_start141 import fit_targets


SEED = 14207
COUNTS = (4, 8, 16, 32, 48)
EPOCHS = 150
BATCH = 16
CHECK_EVERY = 5
PATIENCE = 45
SIGMA = .0025
SCALER_OUT = HERE / "observer142_scalers.npz"


def as_float(values):
    return torch.as_tensor(values, dtype=torch.float32)


def load_training(held):
    folder = SEQUENCE / f"L{held}"
    training = folder / "training_data.npz"
    receipt = FIXED / f"results/time_sampling/L{held}_fit.json"
    split = json.loads(receipt.read_bytes())
    with np.load(training, allow_pickle=False) as d:
        fit, selection = d["fit"], d["selection"]
        np.testing.assert_array_equal(np.r_[fit, selection], np.arange(80))
        ids = d["ids"][:80]
    assert ids[fit].tolist() == split["fit_ids"] and ids[selection].tolist() == split["selection_ids"]
    with np.load(FIXED / "input/observations.npz", allow_pickle=False) as d:
        public = take(d, ids, ("layout", "group", "history_time", "boron", "power"))
    layouts, groups = public["layout"], public["group"]
    assert held not in layouts and set(groups[fit]).isdisjoint(groups[selection])
    with np.load(CACHE, allow_pickle=False) as d:
        readings = take(d, ids, ("region_power",))["region_power"]
    with np.load(folder / "artifacts.npz", allow_pickle=False) as art:
        equilibrium = project(art["eq_q"], layer_weights())
        eq_boron = art["eq_boron"][layouts]
        context = art["context"][layouts]
    ratio = readings / equilibrium[layouts, None]
    local_mean = ratio[fit].mean(axis=(0, 1))
    local_sd = np.maximum(ratio[fit].std(axis=(0, 1)), 1e-7)
    timestamps = public["history_time"].astype(float)
    age = timestamps - timestamps[:, -1:]
    duration = np.diff(timestamps, axis=1, prepend=timestamps[:, :1])
    np.testing.assert_allclose(age, np.tile(np.linspace(-8, 0, 17), (80, 1)), atol=1e-6)
    raw = np.stack([public["boron"] - eq_boron[:, None], public["power"], age, duration], axis=-1)
    with np.load(SCALERS, allow_pickle=False) as norms:
        prefix = f"L{held}_"
        common = (raw - norms[prefix+"mean"][6:]) / norms[prefix+"scale"][6:]
        geometry = (context - norms[prefix+"geom_mean"]) / norms[prefix+"geom_scale"]
    order = np.array(layout_order()[0], dtype=int)
    # Training only needs the nested 48-position array. The public normalization also
    # covers other native positions, where an accuracy claim needs separate evidence.
    data = dict(ratio=ratio[:, :, order], mean=local_mean[order], sd=local_sd[order],
                xy=as_float(np.asarray(normalized_xy())[order]), common=as_float(common),
                context=as_float(geometry[:, None]), target=as_float(fit_targets(training)),
                ids=ids, groups=groups, fit=fit, selection=selection)
    scales = dict(eq_region=equilibrium, local_mean=local_mean, local_sd=local_sd)
    return data, scales, [training, folder/"artifacts.npz", receipt]


def sample_batch(data, rows, count, rng):
    """Select measured sites first; mark missing bands, visits and entire frames explicitly."""
    n = len(rows)
    positions = np.arange(count)
    batches = math.ceil(count/6)
    phase = rng.integers(batches, size=(n, 1, 1))
    scan = positions[None, None, :]//6 == (np.arange(17)[None, :, None]+phase) % batches
    visible = np.broadcast_to(scan[..., None], (n, 17, count, 3)).copy()
    visible &= rng.random(visible.shape) >= .025
    for row in range(n):
        if rng.random() < .25:
            visible[row, :, rng.integers(count), :] = False
        if rng.random() < .25:
            start = rng.integers(16)
            visible[row, start:start+rng.integers(1, 4)] = False
        if rng.random() < .06:
            visible[row] = False
    raw = data["ratio"][rows, :, :count].copy()
    raw *= 1. + SIGMA * rng.standard_normal(raw.shape)
    normalized = (raw-data["mean"][:count])/data["sd"][:count]
    inputs = (as_float(np.where(visible, normalized, 0.)), torch.from_numpy(visible),
              data["xy"][:count], data["common"][rows], data["context"][rows])
    return inputs, data["target"][rows]


@torch.no_grad()
def validate(net, batches):
    net.eval()
    terms = [(net(*inputs)-target).square().mean().item() for inputs, target in batches]
    return float(np.mean(terms))


def train_fold(held, *, training=None, weights=None):
    data, scales, sources = load_training(held) if training is None else training
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    # The same five fixed corrupted views on the 16 selection cases at every checkpoint.
    # No held-loading observations, targets, or evaluation scores enter model selection.
    val_rng = np.random.default_rng(SEED+1)
    validation = [sample_batch(data, data["selection"], count, val_rng) for count in COUNTS]
    net = SpatialGRU()
    optimizer = torch.optim.AdamW(net.parameters(), lr=.002, weight_decay=.001)
    curve, best, best_epoch, state = [], math.inf, 0, None
    started = perf_counter()
    for epoch in range(1, EPOCHS+1):
        net.train()
        order = rng.permutation(data["fit"])
        for j, start in enumerate(range(0, len(order), BATCH)):
            count = COUNTS[((epoch-1)*4+j) % len(COUNTS)]
            sample, target = sample_batch(data, order[start:start+BATCH], count, rng)
            optimizer.zero_grad(set_to_none=True)
            loss = (net(*sample)-target).square().mean()
            if not torch.isfinite(loss):
                raise FloatingPointError(f"L{held} epoch {epoch} nonfinite training loss")
            loss.backward()
            clip_grad_norm_(net.parameters(), max_norm=1., error_if_nonfinite=True)
            optimizer.step()
        if epoch == 1 or epoch % CHECK_EVERY == 0:
            score = validate(net, validation)
            curve.append(dict(epoch=epoch, validation_mse=score))
            if score < best:
                best, best_epoch = score, epoch
                state = {k: v.detach().clone() for k, v in net.state_dict().items()}
            if epoch-best_epoch >= PATIENCE:
                break
    if state is None:
        raise FloatingPointError("No finite selection loss")
    net.load_state_dict(state)
    np.testing.assert_allclose(validate(net, validation), best, rtol=1e-6)
    if weights is None:
        weights = HERE/f"observer142_L{held}.pt"
    tmp = weights.with_suffix(".tmp")
    torch.save(net.state_dict(), tmp)
    tmp.replace(weights)
    report = dict(fit_ids=data["ids"][data["fit"]].tolist(),
                  fit_groups=sorted(set(data["groups"][data["fit"]].tolist())),
                  selection_ids=data["ids"][data["selection"]].tolist(),
                  selection_groups=sorted(set(data["groups"][data["selection"]].tolist())),
                  best_epoch=best_epoch, completed_epochs=epoch,
                  selection_standardized_coordinate_mse=best, selection_curve=curve,
                  parameter_count=sum(v.numel() for v in net.parameters()),
                  weight_sha256=digest(weights), seconds=perf_counter()-started)
    print(f"L{held} selected epoch {best_epoch}/{epoch}, validation MSE {best:.5g}, "
          f"{report['seconds']:.1f} s", flush=True)
    return scales, report, sources


def main():
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    scales, folds = {}, {}
    sources = [Path(__file__), HERE/"observer142.py", SCALERS, CACHE, FIXED/"input/observations.npz"]
    for held in (0, 1):
        fold_scales, folds[f"L{held}"], dependencies = train_fold(held)
        sources.extend(dependencies)
        scales.update({f"L{held}_{k}":v for k, v in fold_scales.items()})
    atompack(SCALER_OUT, **scales)
    sources.append(SCALER_OUT)
    root = HERE.parent.parent
    fingerprints = {(s.relative_to(root).as_posix() if s.is_relative_to(root) else s.name): digest(s)
                    for s in sources}
    write_json(HERE/"train_observer142.json", dict(
        seed=SEED, folds=folds, torch_version=str(torch.__version__), numpy_version=np.__version__,
        selection="One seed, AdamW 0.002, weight decay 0.001, 16 cases per batch, four steps/epoch. "
                  "At most 150 epochs; early stop at 45 epochs without improved selection MSE. "
                  "Each checkpoint scores five deterministic views (4,8,16,32,48 sites) of 16 distinct selection trajectories. "
                  "Every component of the 12 standardized issue-state coordinates and each view receives equal weight.",
        training="64 registered unique trajectories per held-loading fold. Training loss uses the 12 archived issue-state "
                 "coordinates only; no forecast labels are used for fitting or selection. The network returns "
                 "coefficients in the existing standardized inventory basis.",
        acquisition=dict(counts=COUNTS, height_bands=DEPTHS, hours_before_issue=8, frames=17,
                         positions="Nested original 139 geometries. Per-history uniformly random starting phase, "
                                   "at most six positions per frame; no permutation or coordinate extrapolation training.",
                         corruption="0.25% independent relative Gaussian noise, 2.5% per-reading dropout; independently, "
                                    "25% chance of losing one position for the whole window, 25% chance of 1-3 lost frames, "
                                    "6% chance of no local readings at all. These are synthetic training draws."),
        preprocessing="Each absolute relative spatial readout divided by its layout-specific equilibrium readout, "
                      "then centered/scaled for that assembly and band over the 64 fit histories, all 17 frames. "
                      "Missing values are zeroed after scaling; membership separately supplied to network. "
                      "Historical boron offset, total load, issue-relative hours, first difference in hours with "
                      "leading zero and scalar geometry context reuse the fitted 141 normalization.",
        source_sha256=fingerprints))


if __name__ == "__main__":
    main()
