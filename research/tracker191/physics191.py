"""Differentiable replay of the frozen calibrated two-rate physical forecast."""
from copy import deepcopy
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np
import torch

RESEARCH = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RESEARCH / "modular168"))

from compare168 import HANDOVER_H, load_legacy, physical_model
from model137 import step
from rate163 import state_features

GRID_SIZE = 29 * 157
WEIGHTS = RESEARCH / "modular164" / "weights164.pt"


@lru_cache(maxsize=4)
@torch.inference_mode(False)
def frozen_operators(layout, device):
    """Cache ordinary, frozen tensors even when initialized inside inference mode."""
    physical = deepcopy(physical_model(layout)).to(device).requires_grad_(False)
    correction = load_legacy(WEIGHTS, layout)["ridge"]
    affine = tuple(getattr(correction, name).to(device) for name in
                   ("basis", "volume", "center", "scale", "weight", "bounds"))
    return physical, affine


def rates(state, load, layout, physical, affine, tail):
    """Apply the frozen affine correction to iodine production and xenon absorption."""
    _, source, capture, _ = physical.closure(state, state.new_tensor(load), layout)
    if not tail:
        return source, capture
    basis, volume, center, scale, weight, bounds = affine
    moments = state_features(state, physical.eq_ix[layout], basis, volume)
    modes = weight[0] + ((moments - center) / scale) @ weight[1:]
    correction = modes.reshape(*state.shape[:-2], 2, -1) @ basis.T
    factor = torch.exp(correction.clamp(min=-bounds, max=bounds))
    return (torch.stack((source[..., 0, :] * factor[..., 0, :], source[..., 1, :]), -2),
            torch.stack((capture[..., 0, :], capture[..., 1, :] * factor[..., 1, :]), -2))


def forecast(start, layout, plan, clock, probes):
    """Return [batch, probe, isotope, cell] inventories and [batch, probe, cell] power.

    A batch shares one layout, load plan and native integration clock. Query times
    are sampled from that clock in the order supplied. All calibrated physical and
    affine coefficients are fixed, and gradients flow to the starting inventories.
    """
    if start.ndim != 3 or tuple(start.shape[1:]) != (2, GRID_SIZE) or start.dtype != torch.float64:
        raise ValueError("Expected float64 native inventories with shape [batch, 2, 4553]")
    clock, probes = np.asarray(clock, dtype=float), np.asarray(probes, dtype=float)
    if (clock.ndim != 1 or not clock.size or clock[0] != 0.
            or not np.isfinite(clock).all() or np.any(np.diff(clock) <= 0.)):
        raise ValueError("The native clock must start at zero and increase strictly")
    if probes.ndim != 1 or not probes.size or not np.isin(probes, clock).all():
        raise ValueError("Every requested probe must be an exact native clock point")
    if clock[-1] > plan.horizon:
        raise ValueError("The load plan must cover the native clock")

    physical, affine = frozen_operators(int(layout), start.device)
    decay = physical.lam[layout]
    requested = set(probes)
    inventory = start
    outputs = {}

    def save(hour, state):
        load = state.new_tensor(plan.endpoint(hour))
        power = physical.closure(state, load, layout)[0]
        outputs[hour] = (state, power)

    if 0. in requested:
        save(0., inventory)
    last = float(probes.max())
    anchors = np.union1d(clock, plan.starts)
    anchors = anchors[anchors <= last]
    elapsed = hour = 0.
    for left, right in zip(anchors[:-1], anchors[1:], strict=True):
        interval = float(right - left)
        load = float(plan.interval(left, right))
        hour += elapsed
        tail = hour >= HANDOVER_H
        if tail and abs(load - 1.) > 1e-7:
            raise ValueError("Tail correction at +12 h requires a rated continuation")
        source, capture = rates(inventory, load, layout, physical, affine, tail)
        midpoint = step(inventory, source, capture, decay, 1800. * interval)
        source, capture = rates(midpoint, load, layout, physical, affine, tail)
        inventory = step(inventory, source, capture, decay, 3600. * interval)
        if right in requested:
            save(right, inventory)
        elapsed = interval
    inventories, powers = zip(*(outputs[probe] for probe in probes), strict=True)
    return torch.stack(inventories, dim=1), torch.stack(powers, dim=1)
