"""Event-driven log-gain tracking and a fixed physical assimilation update."""

import math
from pathlib import Path
import sys

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "neural_assimilation188"))
from observer188 import posterior

BASELINE_KINDS = ("analytic", "gru", "fixed_time", "elapsed")
LEARNED = BASELINE_KINDS[1:]
FRAMES, PATHS, BANDS = 17, 16, 3
HIDDEN = 12
LOG_UNIT = .01
NOMINAL_REVISIT_H = 1.5


def pack(batch):
    shape = batch["valid"].shape
    indices = (batch["frame"] * PATHS + batch["site"]) * BANDS + batch["band"]

    def cube(values):
        dense = values.new_zeros(shape[0], FRAMES * PATHS * BANDS)
        return dense.scatter(1, indices, values).reshape(shape[0], FRAMES, PATHS, BANDS)

    valid = cube(batch["valid"])
    event = valid.any(-1)
    count = valid.sum(-1, keepdim=True).clamp_min(1)
    values = cube(batch["tracker_residual"] * batch["sigma"] / LOG_UNIT).masked_fill(~valid, 0.)
    means = values.sum(-1, keepdim=True) / count
    dispersion = ((values - means).square().masked_fill(~valid, 0.).sum(-1, keepdim=True) / count).sqrt()
    spatial = [(cube(batch["position"][..., col]) * valid).sum(-1, keepdim=True) / count
               for col in (0, 1, 4, 5)]
    sensitivity = cube(torch.linalg.vector_norm(batch["jac"], dim=-1)).masked_fill(~valid, 0.)
    features = torch.cat((torch.asinh(values), valid.to(values), *spatial, torch.asinh(sensitivity),
                          torch.asinh(means), torch.asinh(dispersion)), dim=-1)
    # Each frame has scheduled rows even when every one of their readings is missing.
    stamp = batch.get("time_h", batch["frame"].to(values) * .5 - 8.)
    planned = cube(torch.ones_like(stamp)).sum(dim=(-1, -2)).clamp_min(1)
    clock = cube(stamp).sum(dim=(-1, -2)) / planned
    return values, valid, event, clock, indices, features


class Tracker(nn.Module):
    """Learn a masked discrete update and an input-dependent elapsed-time relaxation."""

    def __init__(self):
        super().__init__()
        self.embed = nn.Sequential(nn.Linear(15, 16), nn.SiLU())
        self.update = nn.GRUCell(16, HIDDEN)
        self.tau = nn.Linear(HIDDEN, HIDDEN)
        self.bias = nn.Linear(HIDDEN, 1)
        self.scale = nn.Sequential(nn.Linear(HIDDEN + 16, 12), nn.SiLU(), nn.Linear(12, 3))
        nn.init.zeros_(self.tau.weight)
        nn.init.zeros_(self.tau.bias)
        nn.init.zeros_(self.bias.weight)
        nn.init.zeros_(self.bias.bias)
        nn.init.zeros_(self.scale[-1].weight)
        nn.init.zeros_(self.scale[-1].bias)

    def forward(self, batch, kind):
        values, _, event, clock, indices, features = pack(batch)
        embedded = self.embed(features)
        h = values.new_zeros(len(values), PATHS, HIDDEN)
        last_time = clock[:, :1].expand(-1, PATHS)
        biases, scales = [], []
        for index in range(FRAMES):
            live = event[:, index]
            at = clock[:, index:index+1]
            delta = (at - last_time).clamp_min(0.)
            if kind != "gru":
                if kind == "fixed_time":
                    delta = torch.full_like(delta, NOMINAL_REVISIT_H)
                tau = .35 + 11.65 * self.tau(h).sigmoid()
                prior = h * torch.exp(-delta[..., None] / tau)
            else:
                prior = h
            current = embedded[:, index]
            changed = self.update(current.flatten(0, 1), prior.flatten(0, 1)).reshape_as(h)
            h = torch.where(live[..., None], changed, h)
            last_time = torch.where(live, at, last_time)
            biases.append(5. * self.bias(h).tanh().expand(-1, -1, BANDS))
            scales.append(.2 + 2.1 * self.scale(torch.cat((h, current), dim=-1)).tanh())
        mean = torch.stack(biases, dim=1).flatten(1).gather(1, indices)
        log_scale = torch.stack(scales, dim=1).flatten(1).gather(1, indices)
        return mean * LOG_UNIT, log_scale


def analytic_nuisance(batch, parameters=(5., 1.10, .95)):
    """Robust scalar OU/Kalman path estimate based on the same public innovation."""
    tau, stationary_sd, measurement_sd = parameters
    values, valid, event, clock, indices, _ = pack(batch)
    mean = values.new_zeros(len(values), PATHS)
    variance = torch.full_like(mean, stationary_sd**2)
    last = clock[:, :1].expand_as(mean)
    biases, scales = [], []
    for index in range(FRAMES):
        live = event[:, index]
        at = clock[:, index:index+1]
        decay = torch.exp(-(at - last).clamp_min(0.) / tau)
        predicted = decay * mean
        pred_var = decay.square() * variance + (1. - decay.square()) * stationary_sd**2
        raw = values[:, index].masked_fill(~valid[:, index], torch.nan)
        observation = torch.nanmedian(raw, dim=-1).values.nan_to_num()
        delta = observation - predicted
        total = (pred_var + measurement_sd**2).sqrt()
        gain = pred_var / total.square()
        corrected = predicted + gain * torch.clamp(delta, min=-2.5 * total, max=2.5 * total)
        mean = torch.where(live, corrected, mean)
        variance = torch.where(live, (1. - gain) * pred_var, variance)
        last = torch.where(live, at, last)
        biases.append(mean[..., None].expand(-1, -1, BANDS))
        branch = (raw - observation[..., None]).abs().nan_to_num()
        scales.append(torch.log1p((branch / measurement_sd).square()) * .5)
    mean_log = torch.stack(biases, dim=1).flatten(1).gather(1, indices) * LOG_UNIT
    scale_log = torch.stack(scales, dim=1).flatten(1).gather(1, indices)
    return mean_log, scale_log


def update(bias, log_scale, batch):
    """Use the fixed physical tangent with robust weighting after bias subtraction."""
    residual = batch["residual"] - bias / batch["sigma"]
    jac = batch["jac"]
    base = batch["valid"] * (-2. * log_scale).clamp(-4., 1.).exp()
    z = posterior(jac, residual, base)
    for _ in range(4):
        innovation = residual - (jac @ z.unsqueeze(-1)).squeeze(-1)
        precision = base * (1.5 / innovation.abs().clamp_min(1.5))
        z = posterior(jac, residual, precision)
    return z, bias / batch["sigma"], precision


def assimilate(models, batch, kind):
    """Return physical increment, standardized bias, and effective whitening weight."""
    if kind == "analytic":
        bias, scale = analytic_nuisance(batch, models)
    else:
        outputs = [model(batch, kind) for model in models]
        bias, scale = (torch.stack(values).mean(0) for values in zip(*outputs, strict=True))
    return update(bias, scale, batch)


def load_models(path):
    checkpoint = torch.load(path, weights_only=True, map_location="cpu")
    result = {}
    for kind, weights in checkpoint["models"].items():
        result[kind] = []
        for member in weights:
            net = Tracker()
            net.load_state_dict(member)
            result[kind].append(net.eval())
    result["analytic"] = tuple(checkpoint["analytic"])
    return result
