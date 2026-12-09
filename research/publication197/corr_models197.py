"""Row-local scan features and matched neural heads for the correlated solver."""

from pathlib import Path
import sys

sys.dont_write_bytecode = True

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from woodbury197 import corr_robust_start, decompose_covariance, woodbury_posterior


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "publication194"))
from ablation_baselines194 import DeepSetPoolLikelihood, Observer, PointwiseLikelihoodMLP


MODEL_NAMES = ("XeSINE-Corr", "PointwiseMLP-Corr", "DeepSet-Corr")
BACKBONES = dict(zip(MODEL_NAMES, (Observer, PointwiseLikelihoodMLP, DeepSetPoolLikelihood), strict=True))
CONTEXT_WIDTH = 24
TRAIN_LABELS = ("gram", "projection", "constant", "ax_jac", "ax_target")


def prepare_case(source):
    """Build all views of a cache record with double-precision physical fields."""
    if isinstance(source, (str, Path)):
        with np.load(source, allow_pickle=False) as arrays:
            return prepare_case(arrays)

    jac = torch.from_numpy(np.asarray(source["jac"], dtype=np.float64))
    valid = torch.from_numpy(source["valid"].astype(bool, copy=False))
    d_array = np.asarray(source["diagonal_R"], dtype=np.float64)
    r = source["residual"] + source["observed_offset"] / source["sigma"]
    r_c = torch.from_numpy(np.where(source["valid"], r - source["mean"], 0.0).astype(np.float64))
    U = torch.from_numpy(decompose_covariance(source["R"], d_array))
    U = U.expand(jac.shape[0], -1, -1)
    d = torch.from_numpy(d_array).expand_as(r_c)
    sqrt_d = d.sqrt()
    delta, q, innovation = corr_robust_start(jac, r_c, d, valid, U)
    r_scaled = r_c / sqrt_d
    extras = torch.stack((r_scaled.asinh(), innovation.asinh(), q, r_scaled.abs().asinh()), dim=-1)
    features = torch.cat((torch.from_numpy(source["position"]), jac.asinh(), extras), dim=-1)
    features = features.float().masked_fill(~valid[..., None], 0.0)
    if features.shape[-1] != 22:
        raise ValueError(f"Expected 22 per-reading features, got {features.shape[-1]}")

    rows = dict(jac=jac, r_c=r_c, sqrt_d=sqrt_d, valid=valid, U=U, z0=delta, q0=q,
                u=innovation, features=features)
    for key in TRAIN_LABELS:
        if key in source:
            rows[key] = torch.from_numpy(np.asarray(source[key], dtype=np.float32))
    return rows


def stack_cases(cases):
    """Flatten fixed-length case records into one training row table."""
    return {key: torch.cat([case[key] for case in cases], dim=0) for key in cases[0]}


def masked_mean(x, valid):
    masked = x.masked_fill(~valid[..., None], 0.0)
    return masked.sum(dim=1) / valid.sum(dim=1, keepdim=True).clamp_min(1)


class CorrelatedObserver(nn.Module):
    """Predict row-specific diagonal precision and bias around correlated Huber."""

    def __init__(self, name, scale=2.0, gate=False):
        super().__init__()
        if scale not in (2.0, 3.0):
            raise ValueError(f"Unknown precision scale: {scale}")
        self.name = name
        self.scale = float(scale)
        self.backbone = BACKBONES[name]()
        self.gate = nn.Linear(CONTEXT_WIDTH, 1) if gate else None
        if self.gate is not None:
            nn.init.zeros_(self.gate.weight)
            nn.init.zeros_(self.gate.bias)

    def encode(self, x, z0, valid):
        net = self.backbone
        if self.name == "XeSINE-Corr":
            tokens = net.tokens(x)
            modes = net.mode + net.state(z0.unsqueeze(-1))
            # A scan with zero valid rows contributes zero precision in the solver.
            padding = ~valid
            padding = padding & ~((~valid.any(dim=1, keepdim=True)) &
                                  (torch.arange(valid.shape[1], device=valid.device) == 0))
            updates = net.encode(modes, tokens, tokens, key_padding_mask=padding,
                                 need_weights=False)[0]
            Z = net.latent(modes + updates)
            context = net.decode(tokens, Z, Z, need_weights=False)[0]
            return net.readout(torch.cat((tokens, context), dim=-1)), Z.mean(dim=1)

        if self.name == "PointwiseMLP-Corr":
            state = z0.unsqueeze(1).expand(-1, x.shape[1], -1)
            features = torch.cat((x, state), dim=-1).masked_fill(~valid[..., None], 0.0)
            hidden = net.net[:-1](features)
            context = masked_mean(hidden, valid) if self.gate is not None else None
            return net.net[-1](hidden), context

        hidden = net.enc(x).masked_fill(~valid[..., None], 0.0)
        context = masked_mean(hidden, valid) + net.z_proj(z0)
        expanded = context.unsqueeze(1).expand_as(hidden)
        return net.dec(torch.cat((hidden, expanded), dim=-1)), context

    def forward(self, rows, ids=None, *, gate_strength=1.0):
        idx = slice(None) if ids is None else ids
        jac, r_c, sqrt_d, valid, U, z0, q0, x = (
            rows[key][idx] for key in ("jac", "r_c", "sqrt_d", "valid", "U", "z0", "q0", "features")
        )
        adjust, context = self.encode(x, z0.asinh().to(x), valid)
        a, c = adjust.to(jac).unbind(dim=-1)
        inv_diag = (q0 * torch.exp(self.scale * a.tanh()) / (0.5 * sqrt_d.square()))
        inv_diag = inv_diag.masked_fill(~valid, 0.0)
        bias = (2.5 * sqrt_d * c.tanh()).masked_fill(~valid, 0.0)
        if self.gate is not None and gate_strength != 0.0:
            if context.shape[-1] != CONTEXT_WIDTH:
                # A fixed representation resampling keeps the learned gate at 25
                # parameters for all three backbone widths.
                context = F.adaptive_avg_pool1d(context.unsqueeze(1), CONTEXT_WIDTH).squeeze(1)
            gamma = torch.sigmoid(self.gate(context).to(jac) + 2.0)
            # Strength 0 is the exact baseline check at initialization. Strength 1
            # gives the prescribed gate. A first-epoch ramp joins the two.
            gate_weight = 1.0 - gate_strength + gate_strength * gamma
            U = U * gate_weight.sqrt().unsqueeze(-1)
        return woodbury_posterior(jac, r_c - bias, inv_diag, U), inv_diag, bias


def new_model(name, scale=2.0, gate=False):
    return CorrelatedObserver(name, scale, gate)
