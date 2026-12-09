"""Train a selectively damped state-space residual on the frozen stage-164 rate labels."""

import argparse
from dataclasses import replace
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parent
sys.path.insert(0, str(RESEARCH / "holdout171"))
from evaluate171 import WEIGHTS, digest, verify_lock
from compare168 import TailClosure, load_legacy
from heads164 import SEEDS, fit_linear, load_cases, rate_examples, sample_weights

VARIANTS = ("real", "rotating")
EPOCHS = 120
WIDTH = 12
# Decay lifetimes of I-135 and Xe-135 are initialization scales, not latent-state identities.
TAU_H = (2., 4., 6.57 / math.log(2.), 9.14 / math.log(2.),
         2. * 6.57 / math.log(2.), 2. * 9.14 / math.log(2.))


def flow(state, center, decay, frequency, dt):
    """Exact affine flow for a held center, decay and rotation frequency."""
    offset = state - center
    angle = frequency * dt
    c, s = torch.cos(angle), torch.sin(angle)
    x, y = offset.unbind(-1)
    rotated = torch.stack((c * x - s * y, s * x + c * y), dim=-1)
    return center + torch.exp(-decay * dt).unsqueeze(-1) * rotated


class SelectiveClosure(nn.Module):
    def __init__(self, rotate):
        super().__init__()
        self.rotate = rotate
        self.features = nn.Sequential(nn.Linear(WIDTH, 24), nn.SiLU())
        self.center = nn.Linear(24, WIDTH)
        self.dynamics = nn.Linear(24, WIDTH)
        self.iodine_source = nn.Linear(36, 6)
        self.xenon_capture = nn.Linear(36, 6)
        self.register_buffer("anchor_decay", torch.tensor(TAU_H).reciprocal())
        for layer in (self.dynamics, self.iodine_source, self.xenon_capture):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def drive(self, features):
        encoded = self.features(features)
        center = self.center(encoded).tanh().unflatten(-1, (6, 2))
        log_rate, frequency = self.dynamics(encoded).chunk(2, dim=-1)
        decay = self.anchor_decay * torch.exp(math.log(2.) * torch.tanh(log_rate))
        frequency = math.pi / 6. * frequency.tanh()
        if not self.rotate:
            frequency = frequency * 0.
        return encoded, center, decay, frequency

    def readout(self, encoded, state):
        combined = torch.cat((encoded, state.flatten(-2)), dim=-1)
        return torch.cat((self.iodine_source(combined), self.xenon_capture(combined)), dim=-1)

    def forward(self, u, memory, elapsed_h):
        encoded, center, decay, frequency = self.drive(u)
        if memory.shape[-1] == WIDTH:
            # At handover elapsed_h is zero and no prior anchor exists yet.
            previous_center, previous_decay, previous_frequency = center, decay, frequency
            state = memory.unflatten(-1, (6, 2))
        else:
            state, prior, previous_decay, previous_frequency = torch.split(memory, (12, 12, 6, 6), dim=-1)
            state = state.unflatten(-1, (6, 2))
            previous_center = prior.unflatten(-1, (6, 2))
        state = flow(state, previous_center, previous_decay, previous_frequency, elapsed_h)
        saved = torch.cat((state.flatten(-2), center.flatten(-2), decay, frequency), dim=-1)
        return self.readout(encoded, state), saved

    def sequence(self, u, elapsed):
        encoded, centers, decay, frequency = self.drive(u)
        state = torch.zeros_like(centers[0])
        states = [state]
        for center, a, b, dt in zip(centers[:-1], decay[:-1], frequency[:-1], elapsed[1:], strict=True):
            state = flow(state, center, a, b, dt)
            states.append(state)
        return self.readout(encoded, torch.stack(states))


def verify_flow():
    generator = torch.Generator().manual_seed(18300)
    state = torch.randn((16, 6, 2), generator=generator, dtype=torch.float64)
    center = torch.randn((16, 6, 2), generator=generator, dtype=torch.float64)
    decay = torch.rand((16, 6), generator=generator, dtype=torch.float64) + .05
    freq = torch.randn((16, 6), generator=generator, dtype=torch.float64) * .4
    d1, d2 = .37, 1.19
    exact = flow(state, center, decay, freq, d1 + d2)
    split = flow(flow(state, center, decay, freq, d1), center, decay, freq, d2)
    np.testing.assert_allclose(exact.numpy(), split.numpy(), rtol=0., atol=2e-15)
    np.testing.assert_allclose(flow(state, center, decay, freq, 0.).numpy(), state.numpy(),
                               rtol=0., atol=1e-15)
    assert torch.all(torch.linalg.vector_norm(exact - center, dim=-1) <=
                     torch.linalg.vector_norm(state - center, dim=-1) + 1e-15)
    check = SelectiveClosure(True).double()
    u = torch.randn((5, 3, WIDTH), generator=generator, dtype=torch.float64)
    h = u.new_zeros((3, WIDTH))
    delta = u.new_tensor((0., .5, .37, .6, 1.))[:, None, None].expand(-1, 3, -1)
    predictions = []
    with torch.no_grad():
        check.iodine_source.weight.normal_(generator=generator)
        check.xenon_capture.weight.normal_(generator=generator)
        check.dynamics.weight.normal_(std=.1, generator=generator)
        for features, dt in zip(u, delta, strict=True):
            pred, h = check(features, h, dt)
            predictions.append(pred)
        torch.testing.assert_close(check.sequence(u, delta), torch.stack(predictions))
    return float(torch.max(torch.abs(exact - split)))


def cadence_batch(examples, fitted, stride):
    rows = []
    for example in examples:
        clock = example["dt"][:, 0].cumsum(0)
        positions = np.unique(np.r_[np.arange(0, len(clock), stride), len(clock)-1])
        clock = clock[positions]
        standardized = (example["x"][positions] - fitted["center"]) / fitted["scale"]
        linear = fitted["weight"][0] + standardized @ fitted["weight"][1:]
        residual = (example["y"][positions] - linear) / fitted["residual_scale"]
        elapsed = torch.cat((clock.new_zeros(1), torch.diff(clock)))[:, None]
        weights = torch.from_numpy(sample_weights(clock.numpy()))[:, None] / len(examples)
        rows.append((standardized.float(), residual.float(), elapsed.float(), weights.float()))
    return tuple(pad_sequence(field) for field in zip(*rows, strict=True))


def optimize(batches, variant, seed):
    torch.manual_seed(seed)
    network = SelectiveClosure(rotate=variant == "rotating")
    optimizer = torch.optim.AdamW(network.parameters(), lr=.003, weight_decay=.01)
    losses = []
    for _ in range(EPOCHS):
        optimizer.zero_grad(set_to_none=True)
        views = []
        for x, target, elapsed, weight in batches:
            estimate = network.sequence(x, elapsed)
            views.append(((estimate - target).square().mean(-1, keepdim=True) * weight).sum())
        loss = torch.stack(views).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(network.parameters(), 1.)
        optimizer.step()
        losses.append(float(loss.detach()))
    if not np.isfinite(losses).all():
        raise ValueError(f"Unstable {variant} training for seed {seed}")
    return network.state_dict(), dict(seed=seed, first=losses[0], last=losses[-1])


def train(out):
    verify_lock(RESEARCH / "holdout171/protocol171.json")
    flow_error = verify_flow()
    train_cases = load_cases("train_development")
    if len(train_cases) != 44:
        raise ValueError("Expected the original 44 rate fitting histories")
    frozen = torch.load(WEIGHTS[0], map_location="cpu", weights_only=True)
    if set(train_cases) != frozen["cases"].keys():
        raise ValueError("Frozen and experimental rate fitting rosters differ")
    parameters = {}
    receipts = {}
    for layout in (0, 1):
        examples = rate_examples(train_cases, layout)
        linear, _ = fit_linear(examples)
        for key, value in linear.items():
            torch.testing.assert_close(value, frozen["layouts"][str(layout)][key], rtol=0., atol=0.)
        views = tuple(cadence_batch(examples, linear, stride) for stride in (1, 2))
        parameters[str(layout)] = {}
        receipts[str(layout)] = {}
        for variant in VARIANTS:
            fitted = [optimize(views, variant, seed) for seed in SEEDS]
            parameters[str(layout)][variant] = [row[0] for row in fitted]
            receipts[str(layout)][variant] = [row[1] for row in fitted]
            print(layout, variant, receipts[str(layout)][variant], flush=True)
    receipt = dict(layouts=receipts, epochs=EPOCHS, train_case_ids=list(train_cases), seeds=list(SEEDS),
                   time_constant_anchors_h=list(TAU_H), max_angular_rate_rad_per_h=math.pi/6.,
                   frozen_base_sha256=digest(WEIGHTS[0]), code_sha256=digest(Path(__file__)),
                   held_input_composition_max_error=flow_error,
                   train_views="Original and every-second observed native frame of each rated tail, "
                               "with the final frame retained. Independent duration weights by trajectory.",
                   trainable_per_member=sum(p.numel() for p in SelectiveClosure(True).parameters()))
    with out.open("xb") as fh:
        torch.save(dict(receipt, parameters=parameters), fh)
    out.with_suffix(".json").write_text(json.dumps(dict(receipt, weights_sha256=digest(out)), indent=2),
                                      encoding="utf-8")


def make_heads(path):
    trained = torch.load(path, map_location="cpu", weights_only=True)
    if trained["frozen_base_sha256"] != digest(WEIGHTS[0]):
        raise ValueError("Frozen stage-164 calibrations or linear base changed")
    results = {}
    for layout in (0, 1):
        linear = load_legacy(WEIGHTS[0], layout)["ridge"]
        results[layout] = {}
        for variant, params in trained["parameters"][str(layout)].items():
            members = []
            for state in params:
                net = SelectiveClosure(rotate=variant == "rotating")
                net.load_state_dict(state)
                members.append(net.eval())
            results[layout][variant] = TailClosure(layout, replace(linear, networks=tuple(members), memory=()))
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    if args.out.exists() or args.out.with_suffix(".json").exists():
        p.error("Use a new weights pathname")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    train(args.out)
