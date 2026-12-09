"""Train the same attention update with a leave-history-out robust subspace prior."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

from observer188 import (HERE, SEEDS, Observer, corrupt, physical_inputs, source_examples,
                         geometry, transverse_geometry, physical_basis, tensors, assimilation)
from evaluate188 import evaluate
from evaluate171 import signal_axes
from subspace188 import fit as subspace_fit

import numpy as np
import torch
from torch import nn

EPOCHS = 70
PRIOR_PRECISION = 25.
VIEWS = 6


class RecordedTangent:
    """Keep the issue fields returned by the existing observation linearization."""
    def __init__(self, model):
        self.model = model
        self.p = model.p
        self.physics = model.physics
        self.public = model.public

    def history(self, initial, loads, layout):
        readings, self.fields = self.model.history(initial, loads, layout)
        return readings, self.fields


@torch.inference_mode()
def tangent(example, model, coords, volumes):
    source = RecordedTangent(model)
    row = physical_inputs(example, source, coords, volumes)
    logs = np.log(source.fields)
    delta = (logs[1:13] - logs[13:]) / (2. * assimilation.TANGENT_STEP)
    return row, logs[0], delta


def anchored(example, tangent_result, prior, noise):
    row, public_start, jac = tangent_result
    offset, valid = noise
    origin = prior(example, offset, valid, robust=True)
    volume = physical_basis()[1].numpy()
    edges, xy = geometry()[2], transverse_geometry()[0]
    mismatch = np.log(origin) - public_start
    center_rhs = np.einsum("min,in,n->m", jac, mismatch, volume / 2.)
    center = np.linalg.solve(row["gram"] + 1e-8 * np.eye(12), center_rhs)
    # Use the calibrated residual at the projected subspace start and a tighter local prior.
    update_basis = jac / np.sqrt(PRIOR_PRECISION)
    target_log = np.log(example.truth / origin)
    update_rhs = np.einsum("min,in,n->m", update_basis, target_log, volume / 2.)
    target_axial = signal_axes(example.truth, edges, xy) - signal_axes(origin, edges, xy)
    anchored_row = dict(row, residual=row["residual"] - row["jac"] @ center,
                        jac=row["jac"] / np.sqrt(PRIOR_PRECISION),
                        gram=row["gram"] / PRIOR_PRECISION, projection=update_rhs,
                        constant=float(np.sum(target_log**2 * volume) / 2.),
                        ax_jac=row["ax_jac"] / np.sqrt(PRIOR_PRECISION), ax_target=target_axial)
    return anchored_row, noise, origin, update_basis


def fit(examples, seed):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    model = Observer()
    optim = torch.optim.AdamW(model.parameters(), lr=.0008, weight_decay=.03)
    rows = [row for row, _ in examples]
    normalization = max(float(np.mean([row["constant"] for row in rows])), 1e-12)
    axial_norm = torch.tensor(np.maximum(np.mean(np.square([row["ax_target"] for row in rows]),
                                                  axis=0), 1e-8), dtype=torch.float32)
    loss_log = []
    for epoch in range(EPOCHS):
        losses = []
        chosen = rng.integers(0, VIEWS, len(examples) // VIEWS) + np.arange(0, len(examples), VIEWS)
        for bucket in np.array_split(rng.permutation(chosen), 4):
            selected = [examples[index] for index in bucket]
            rows, noise = zip(*selected, strict=True)
            args = tensors(rows, noise)
            z, _, bias = model(*args)
            gram, rhs, const, axle, ax_target = (
                torch.tensor(np.asarray([row[key] for row in rows]), dtype=z.dtype)
                for key in ("gram", "projection", "constant", "ax_jac", "ax_target")
            )
            field = ((z * ((gram @ z.unsqueeze(-1)).squeeze(-1) - 2. * rhs)).sum(-1) + const).mean()
            axial = (((axle @ z.unsqueeze(-1)).squeeze(-1) - ax_target).square() / axial_norm).mean()
            loss = .5 * field / normalization + .5 * axial + .025 * z.square().mean() + .02 * bias.square().mean()
            optim.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optim.step()
            losses.append(float(loss.detach()))
        loss_log.append(float(np.mean(losses)))
        if epoch + 1 in (1, 35, EPOCHS):
            print(f"anchored {seed} epoch {epoch + 1}: {loss_log[-1]:.4f}", flush=True)
    return model.eval(), loss_log


@torch.inference_mode()
def estimates(examples, systems, prior, models, stress):
    rng = np.random.default_rng(18824)
    batch = [anchored(ex, system, prior, corrupt(system[0], rng, stress))
             for ex, system in zip(examples, systems, strict=True)]
    rows, perturbations, priors, bases = zip(*batch, strict=True)
    args = tensors(rows, perturbations)
    huber = args[-1][0]
    learned = torch.stack([model(*args)[0] for model in models]).mean(0)
    return {ex.name: dict(robust_subspace=origin,
                          anchored_huber=origin * np.exp(huber[idx].numpy() @ basis.reshape(12, -1)).reshape(origin.shape),
                          anchored_attention=origin * np.exp(learned[idx].numpy() @ basis.reshape(12, -1)).reshape(origin.shape))
            for idx, (ex, origin, basis) in enumerate(zip(examples, priors, bases, strict=True))}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    weights = args.out.with_suffix(".pt")
    if any(path.exists() for path in (args.out, weights)):
        parser.error("Choose a new result and weight path")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    train, dev = (source_examples(role) for role in ("train_development", "validation"))
    assert len(train) == 44 and len(dev) == 12
    assert {ex.group for ex in train}.isdisjoint(ex.group for ex in dev)
    models = assimilation.load_models()
    _, xy, edges = geometry()
    sites, _ = assimilation.registered()
    coordinates = (xy[sites] / np.abs(xy).max(), edges, transverse_geometry()[0])
    volumes = physical_basis()[1].numpy()
    train_systems, dev_systems = (
        [tangent(ex, models[ex.request["layout"]], coordinates, volumes) for ex in examples]
        for examples in (train, dev)
    )
    rng = np.random.default_rng(18825)
    training = []
    for ex, system in zip(train, train_systems, strict=True):
        lodo = subspace_fit([other for other in train if other.group != ex.group])
        for i in range(VIEWS):
            noise = corrupt(system[0], rng, i > 0)
            row, _, _, _ = anchored(ex, system, lodo, noise)
            training.append((row, noise))
    print(f"anchored: {len(train)} held-history-out priors, {len(training)} observation views", flush=True)
    fitted, losses = zip(*(fit(training, seed) for seed in SEEDS), strict=True)
    with weights.open("xb") as stream:
        torch.save([net.state_dict() for net in fitted], stream)
    robust_subspace = subspace_fit(train)
    scores = {}
    for name, stress in (("archived_scan", False), ("synthetic_distortion", True)):
        states = estimates(dev, dev_systems, robust_subspace, fitted, stress)
        scores[name] = evaluate(states, examples=dev, include_reference=False,
                                baselines=("robust_subspace", "anchored_huber"))
        for row in scores[name]["cases"].values():
            del row["methods"]["ridge"]
        del scores[name]["summary"]["ridge"]
        print(f"anchored {name}: 72 h forecast scores complete", flush=True)
    report = dict(scope="Development of the same 44/12 split after the first comparison",
                  epochs=EPOCHS, seeds=SEEDS, views_per_fit_history=VIEWS, prior_precision=PRIOR_PRECISION,
                  weights_sha256=sha256(weights.read_bytes()).hexdigest(), losses=losses, cases=scores)
    with args.out.open("x", encoding="utf8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
