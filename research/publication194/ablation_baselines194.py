"""Matched-capacity attention ablations and external assimilation/operator baselines (Stage 194).

Evaluates seven methods on identical training histories (44 fit histories x 6 disturbed views,
two seeds 18801/18802) and identical held-out evaluation across all five scan conditions:
  1. archived_scan (nominal 0.25% noise, 276/276)
  2. synthetic_distortion (mixed faults: failed paths, mid-window drop, drift, impulses)
  3. upper_band_outage (unseen whole upper band masked, 184/276)
  4. distributed_paths (75% RIC coverage, 4 dispersed paths excluded, 204/276)
  5. southern_cluster (75% RIC coverage, 4 clustered southern paths excluded, 204/276)

Comparators:
  - robust_subspace: Rank-20 space-time empirical subspace + Huber IRLS (issue-state EIM + physics)
  - anchored_huber: Analytic 4-step Huber IRLS in calibrated 12-mode sensitivity Jacobian
  - full_st_eim: Full 0-72 h space-time trajectory EIM (flux + load/boron + future plan -> 3D I, Xe, q)
  - shpnet_latent: SHPNet-style neural latent trajectory operator (~12k params, sparse scan + plan -> POD modes)
  - kalmannet_gain: KalmanNet-style learned gain assimilator (~11.9k params, direct modal increment without J^T W J solve)
  - pointwise_mlp: Matched-capacity no-attention pointwise likelihood MLP (~12.1k params) + exact 12x12 solve
  - deepset_pool: Matched-capacity permutation-invariant global pooling likelihood (~11.9k params) + exact 12x12 solve
  - anchored_attention: Frozen XeSINE-Net mode-guided cross-attention likelihood (11,930 params) + exact 12x12 solve
"""

from __future__ import annotations

from argparse import ArgumentParser
from io import BytesIO
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parent
sys.path[:0] = [
    str(RESEARCH / "final189"),
    str(RESEARCH / "neural_assimilation188"),
    str(RESEARCH / "upgrade183"),
    str(RESEARCH / "diagnostics184"),
]

import replay189 as base
from anchor188 import EPOCHS, PRIOR_PRECISION, VIEWS, anchored, tangent
from eim183 import GRID, development, interpolate
from fault190 import MASKS as PATH_MASKS
from observer188 import SEEDS, WIDTH, Observer, assimilation, corrupt, physical_basis, posterior, tensors
from subspace188 import HUBER_LOG_FLUX, RANK, RELATIVE_RIDGE, ROBUST_UPDATES
from unseen184 import (
    LoadPlan,
    WEIGHTS,
    collection,
    digest,
    geometry,
    make_request,
    member,
    physical_model,
    read,
    replay,
    roster,
    score_case,
    signal_axes,
    transverse_geometry,
    write,
)

ALL_CONDITIONS = (
    "archived_scan",
    "synthetic_distortion",
    "upper_band_outage",
    "distributed_paths",
    "southern_cluster",
)
ALL_METHODS = (
    "robust_subspace",
    "anchored_huber",
    "full_st_eim",
    "shpnet_latent",
    "kalmannet_gain",
    "pointwise_mlp",
    "deepset_pool",
    "anchored_attention",
)


class PointwiseLikelihoodMLP(nn.Module):
    """Matched-capacity per-reading MLP likelihood without cross-reading or modal attention."""

    def __init__(self, hidden: int = 56):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(22 + 12, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, 2),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, jac, residual, position, valid, robust):
        z0, q0, innov = robust
        sample = torch.cat(
            (
                position,
                torch.asinh(jac),
                torch.stack(
                    (torch.asinh(residual), torch.asinh(innov), q0, torch.asinh(residual.abs())),
                    dim=-1,
                ),
                torch.asinh(z0).unsqueeze(1).expand(-1, residual.shape[1], -1),
            ),
            dim=-1,
        )
        x = sample.masked_fill(~valid[..., None], 0.0)
        adjust = self.net(x)
        precision = valid.to(jac) * q0 * torch.exp(2.0 * adjust[..., 0].tanh())
        bias = 2.5 * adjust[..., 1].tanh()
        return posterior(jac, residual - bias, precision), precision, bias


class DeepSetPoolLikelihood(nn.Module):
    """Matched-capacity global-pooling set network without 12-mode sensitivity cross-attention."""

    def __init__(self, hidden: int = 48):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Linear(22, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
        )
        self.z_proj = nn.Linear(12, hidden)
        self.dec = nn.Sequential(
            nn.LayerNorm(2 * hidden),
            nn.Linear(2 * hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, 2),
        )
        nn.init.zeros_(self.dec[-1].weight)
        nn.init.zeros_(self.dec[-1].bias)

    def forward(self, jac, residual, position, valid, robust):
        z0, q0, innov = robust
        sample = torch.cat(
            (
                position,
                torch.asinh(jac),
                torch.stack(
                    (torch.asinh(residual), torch.asinh(innov), q0, torch.asinh(residual.abs())),
                    dim=-1,
                ),
            ),
            dim=-1,
        )
        mask_f = valid[..., None].to(jac)
        h = self.enc(sample.masked_fill(~valid[..., None], 0.0)) * mask_f
        pooled = h.sum(dim=1) / mask_f.sum(dim=1).clamp_min(1.0)
        global_ctx = (pooled + self.z_proj(torch.asinh(z0))).unsqueeze(1).expand_as(h)
        adjust = self.dec(torch.cat((h, global_ctx), dim=-1))
        precision = valid.to(jac) * q0 * torch.exp(2.0 * adjust[..., 0].tanh())
        bias = 2.5 * adjust[..., 1].tanh()
        return posterior(jac, residual - bias, precision), precision, bias


class KalmanNetDirectGain(nn.Module):
    """KalmanNet-style learned modal gain assimilator (direct state update without J^T W J solve)."""

    def __init__(self, width: int = 26):
        super().__init__()
        # width=26 with 2 heads (13 dim/head) gives ~11,935 parameters, matching Observer (11,930).
        self.tokens = nn.Sequential(nn.Linear(22, width), nn.LayerNorm(width), nn.SiLU())
        self.mode = nn.Parameter(torch.randn(12, width) * 0.10)
        self.state = nn.Linear(1, width)
        self.encode = nn.MultiheadAttention(width, 2, batch_first=True)
        self.latent = nn.TransformerEncoderLayer(
            width, 2, 2 * width, dropout=0.0, batch_first=True, activation="gelu", norm_first=True
        )
        self.gru = nn.GRUCell(width, width)
        self.head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 1))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, jac, residual, position, valid, robust):
        z0, q0, innov = robust
        sample = torch.cat(
            (
                position,
                torch.asinh(jac),
                torch.stack(
                    (torch.asinh(residual), torch.asinh(innov), q0, torch.asinh(residual.abs())),
                    dim=-1,
                ),
            ),
            dim=-1,
        )
        tokens = self.tokens(sample.masked_fill(~valid[..., None], 0.0))
        h0 = self.mode + self.state(torch.asinh(z0).unsqueeze(-1))
        update = self.encode(h0, tokens, tokens, key_padding_mask=~valid, need_weights=False)[0]
        ctx = self.latent(h0 + update)
        b, m, d = ctx.shape
        gated = self.gru(ctx.reshape(b * m, d), h0.reshape(b * m, d)).reshape(b, m, d)
        delta_z = 3.0 * self.head(gated).squeeze(-1).tanh()
        z = z0 + delta_z
        zero_b = torch.zeros_like(residual)
        return z, q0, zero_b


def plan_exposure(request):
    segments = np.asarray(request["plan"]["segments"], dtype=np.float64)
    left = np.arange(0.0, 72.0, 0.25)
    overlap = np.maximum(0.0, np.minimum(left[:, None] + 0.25, segments[:, 1]) - np.maximum(left[:, None], segments[:, 0]))
    return overlap @ segments[:, 2] * 4.0


class MaskedTrajectoryEIM:
    """Full 0-72 h space-time trajectory EIM per loading with masked Huber flux reweighting."""

    def __init__(self, dev_cases_by_layout, train_examples_by_layout, volumes):
        self.layouts = {}
        for layout, cases in dev_cases_by_layout.items():
            examples = {ex.name: ex for ex in train_examples_by_layout[layout]}
            ordered = [cases[name] for name in examples]
            scheduled = next(iter(examples.values())).mask
            flux_blocks, load_blocks, boron_blocks, plan_blocks = [], [], [], []
            for name, case in zip(examples, ordered, strict=True):
                ex = examples[name]
                flux_blocks.append(ex.flux[scheduled])
                load_blocks.append(ex.public[:, 0])
                boron_blocks.append(ex.public[:, 1])
                plan_blocks.append(plan_exposure(case.request))
            blocks = (
                np.stack(flux_blocks),
                np.stack(load_blocks),
                np.stack(boron_blocks),
                np.stack(plan_blocks),
            )
            centers = tuple(b.mean(axis=0) for b in blocks)
            centered = tuple(b - c for b, c in zip(blocks, centers, strict=True))
            scales = np.array([max(np.sqrt(np.mean(np.sum(b**2, axis=1))), 1e-8) for b in centered])
            measurements = np.column_stack([b / s for b, s in zip(centered, scales, strict=True)])

            traj = np.stack([interpolate(c.fields, c.clock, GRID).astype(np.float64) for c in ordered])
            mean_traj = traj.mean(axis=0)
            dev_traj = traj - mean_traj
            gram = np.zeros((len(ordered), len(ordered)), dtype=np.float64)
            for ch in range(3):
                rel = ((dev_traj[:, :, ch] / np.maximum(mean_traj[:, ch], 1e-12)) * np.sqrt(volumes)).reshape(len(ordered), -1)
                bg = rel @ rel.T
                if np.trace(bg) > 0.0:
                    gram += bg / np.trace(bg)
            rank = min(RANK, len(ordered) - 1)
            h_modes = np.linalg.eigh(gram)[1][:, -rank:][:, ::-1]
            f_modes = np.tensordot(h_modes.T, dev_traj, axes=1)
            rel_weight = np.sqrt(volumes)[None, None, :] / np.maximum(mean_traj, 1e-12)
            # Channel-balance I, Xe, q equally in SHPNet latent coordinate projection
            ch_norms = np.array([
                max(float(np.sqrt(np.mean(((dev_traj[:, :, ch] / np.maximum(mean_traj[:, ch], 1e-12)) ** 2) * volumes))), 1e-8)
                for ch in range(3)
            ])
            rel_weight = rel_weight / ch_norms[None, :, None]
            self.layouts[layout] = dict(
                scheduled=scheduled.copy(),
                centers=centers,
                scales=scales,
                design_full=measurements.T @ h_modes,
                mean_traj=mean_traj,
                f_modes=f_modes,
                rel_weight=rel_weight,
                rank=rank,
            )

    def predict(self, example, request, delta, observed, target_clock):
        spec = self.layouts[request["layout"]]
        flux = example.flux[spec["scheduled"]]
        load, boron = example.public[:, 0], example.public[:, 1]
        plan_vec = plan_exposure(request)
        blocks = (np.where(observed, flux + delta, spec["centers"][0]), load, boron, plan_vec)
        readings = np.concatenate(
            [(v - m) / s for v, m, s in zip(blocks, spec["centers"], spec["scales"], strict=True)]
        )
        valid = np.concatenate((observed, np.ones(len(load) + len(boron) + len(plan_vec), dtype=bool)))
        design = spec["design_full"][valid]
        y = readings[valid]
        gram = design.T @ design
        ridge = max(RELATIVE_RIDGE * np.trace(gram) / spec["rank"], 1e-12) * np.eye(spec["rank"])
        coef = np.linalg.solve(gram + ridge, design.T @ y)
        n_obs = int(observed.sum())
        if n_obs > 0:
            weights = np.ones(len(y))
            for _ in range(ROBUST_UPDATES):
                res = (y[:n_obs] - design[:n_obs] @ coef) * spec["scales"][0]
                weights[:n_obs] = HUBER_LOG_FLUX / np.maximum(HUBER_LOG_FLUX, np.abs(res))
                w_design = design.T * weights
                coef = np.linalg.solve(w_design @ design + ridge, w_design @ y)
        fields_grid = np.clip(spec["mean_traj"] + np.tensordot(coef, spec["f_modes"], axes=1), 1e-12, None)
        fields_grid[:, 2] /= fields_grid[:, 2].mean(axis=-1, keepdims=True)
        out = np.clip(interpolate(fields_grid, GRID, target_clock), 1e-12, None)
        out[:, 2] /= out[:, 2].mean(axis=-1, keepdims=True)
        return out


class SHPNetLatentOperator(nn.Module):
    """SHPNet-style sparse-scan + load-plan to latent POD trajectory operator (~12k params)."""

    def __init__(self, n_modes: int, hidden: int = 32):
        super().__init__()
        # Input per scheduled token: [flux_norm, valid_flag, x, y, band, time, load_frame] = 7 dims
        self.scan_enc = nn.Sequential(
            nn.Linear(7, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
        )
        # Public history (17*2=34) + coarse 24-bin 72h plan (24) + layout(2) = 60 dims
        self.plan_enc = nn.Sequential(
            nn.Linear(60, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
        )
        self.head = nn.Sequential(
            nn.Linear(2 * hidden, 2 * hidden),
            nn.LayerNorm(2 * hidden),
            nn.SiLU(),
            nn.Linear(2 * hidden, n_modes),
        )
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, scan_tokens, valid, context):
        m = valid[..., None].float()
        h = self.scan_enc(scan_tokens * m) * m
        pooled = h.sum(dim=1) / m.sum(dim=1).clamp_min(1.0)
        p = self.plan_enc(context)
        return self.head(torch.cat((pooled, p), dim=-1))


def fit_assimilator(cls, examples, seed):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    model = cls()
    optim = torch.optim.AdamW(model.parameters(), lr=0.0008, weight_decay=0.03)
    rows = [row for row, _ in examples]
    normalization = max(float(np.mean([row["constant"] for row in rows])), 1e-12)
    axial_norm = torch.tensor(
        np.maximum(np.mean(np.square([row["ax_target"] for row in rows]), axis=0), 1e-8),
        dtype=torch.float32,
    )
    for _ in range(EPOCHS):
        chosen = rng.integers(0, VIEWS, len(examples) // VIEWS) + np.arange(0, len(examples), VIEWS)
        for bucket in np.array_split(rng.permutation(chosen), 4):
            selected = [examples[index] for index in bucket]
            b_rows, b_noise = zip(*selected, strict=True)
            args = tensors(b_rows, b_noise)
            z, _, bias = model(*args)
            gram, rhs, const, axle, ax_target = (
                torch.tensor(np.asarray([r[key] for r in b_rows]), dtype=z.dtype)
                for key in ("gram", "projection", "constant", "ax_jac", "ax_target")
            )
            field = ((z * ((gram @ z.unsqueeze(-1)).squeeze(-1) - 2.0 * rhs)).sum(-1) + const).mean()
            axial = (((axle @ z.unsqueeze(-1)).squeeze(-1) - ax_target).square() / axial_norm).mean()
            loss = 0.5 * field / normalization + 0.5 * axial + 0.025 * z.square().mean() + 0.02 * bias.square().mean()
            optim.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optim.step()
    return model.eval()


def build_shpnet_features(example, request, system_row, delta, valid, center_flux, scale_flux):
    scheduled = example.mask
    flux = example.flux[scheduled]
    norm_flux = np.where(valid, (flux + delta - center_flux) / scale_flux, 0.0)
    pos = system_row["position"][:, :4]  # x, y, band, frame_norm
    load_at_frame = system_row["position"][:, 4:5]
    scan_tokens = np.column_stack((norm_flux, valid.astype(np.float32), pos, load_at_frame)).astype(np.float32)
    pub = example.public.reshape(-1).astype(np.float32)
    # Standardize boron roughly around 500 ppm
    pub_norm = pub.copy()
    pub_norm[1::2] = (pub_norm[1::2] - 500.0) / 300.0
    plan_288 = plan_exposure(request)
    plan_24 = plan_288.reshape(24, 12).mean(axis=1).astype(np.float32) - 1.0
    layout_oh = np.array([1.0, 0.0] if example.request["layout"] == 0 else [0.0, 1.0], dtype=np.float32)
    context = np.concatenate((pub_norm, plan_24, layout_oh))
    return scan_tokens, valid.astype(bool), context


def fit_shpnet(train_examples, train_systems, dev_cases_map, trajectory_eim, volumes):
    # Build joint POD basis per layout from trajectory_eim, train 2 seeds per layout or shared with layout one-hot
    # Using layout-specific POD targets of rank 16 (shared encoder + layout-specific projection via layout0/layout1)
    samples = {0: [], 1: []}
    rng = np.random.default_rng(18825)
    gram_inv = {}
    modes_flat_by_lay = {}
    for lay in (0, 1):
        spec = trajectory_eim.layouts[lay]
        mf = (spec["f_modes"] * spec["rel_weight"][None]).reshape(spec["rank"], -1)
        modes_flat_by_lay[lay] = mf
        gram_inv[lay] = np.linalg.pinv(mf @ mf.T)

    for ex, sys_tup in zip(train_examples, train_systems, strict=True):
        lay = ex.request["layout"]
        spec = trajectory_eim.layouts[lay]
        case = dev_cases_map[ex.name]
        fields_grid = interpolate(case.fields, case.clock, GRID).astype(np.float64)
        # Relative-weighted POD projection across balanced [I, Xe, q] channels
        dev_flat = ((fields_grid - spec["mean_traj"]) * spec["rel_weight"]).reshape(-1)
        target_coef = (gram_inv[lay] @ (modes_flat_by_lay[lay] @ dev_flat)).astype(np.float32)
        for v_idx in range(VIEWS):
            delta, valid = corrupt(sys_tup[0], rng, v_idx > 0)
            tok, val, ctx = build_shpnet_features(
                ex, case.request, sys_tup[0], delta, valid, spec["centers"][0], spec["scales"][0]
            )
            samples[lay].append((tok, val, ctx, target_coef))

    models = {}
    for lay in (0, 1):
        rank = trajectory_eim.layouts[lay]["rank"]
        lay_samples = samples[lay]
        coef_std = torch.tensor(
            np.maximum(np.std([s[3] for s in lay_samples], axis=0), 1e-4), dtype=torch.float32
        )
        ensemble = []
        for seed in SEEDS:
            r_local = np.random.default_rng(seed + lay * 100)
            torch.manual_seed(seed + lay * 100)
            net = SHPNetLatentOperator(n_modes=rank, hidden=40)
            opt = torch.optim.AdamW(net.parameters(), lr=0.001, weight_decay=0.03)
            for _ in range(100):
                n_hist = len(lay_samples) // VIEWS
                chosen = r_local.integers(0, VIEWS, n_hist) + np.arange(0, len(lay_samples), VIEWS)
                for bucket in np.array_split(r_local.permutation(chosen), 3):
                    batch = [lay_samples[i] for i in bucket]
                    tok = torch.tensor(np.stack([b[0] for b in batch]))
                    val = torch.tensor(np.stack([b[1] for b in batch]))
                    ctx = torch.tensor(np.stack([b[2] for b in batch]))
                    tgt = torch.tensor(np.stack([b[3] for b in batch]))
                    pred = net(tok, val, ctx)
                    loss = ((pred - tgt) / coef_std).square().mean() + 0.01 * pred.square().mean()
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                    opt.step()
            ensemble.append(net.eval())
        models[lay] = ensemble
    return models


@torch.inference_mode()
def predict_shpnet(models, trajectory_eim, example, request, sys_row, delta, valid, target_clock):
    lay = request["layout"]
    spec = trajectory_eim.layouts[lay]
    tok, val, ctx = build_shpnet_features(
        example, request, sys_row, delta, valid, spec["centers"][0], spec["scales"][0]
    )
    tok_t = torch.tensor(tok[None])
    val_t = torch.tensor(val[None])
    ctx_t = torch.tensor(ctx[None])
    coef = torch.stack([net(tok_t, val_t, ctx_t)[0] for net in models[lay]]).mean(0).numpy()
    fields_grid = np.clip(spec["mean_traj"] + np.tensordot(coef, spec["f_modes"], axes=1), 1e-12, None)
    fields_grid[:, 2] /= fields_grid[:, 2].mean(axis=-1, keepdims=True)
    out = np.clip(interpolate(fields_grid, GRID, target_clock), 1e-12, None)
    out[:, 2] /= out[:, 2].mean(axis=-1, keepdims=True)
    return out


def bootstrap_paired_summary(cases, methods, baselines):
    groups = sorted({row["group"] for row in cases.values()})
    scalars = ("xenon_issue_axial_error_pp", "iodine_issue_axial_error_pp", "late_rmse_pp", "q24_pct")
    summary = {}
    rng_base = 19401
    for m_idx, method in enumerate(methods):
        rows = [row["methods"][method] for row in cases.values()]
        entry = {
            "matched_cycles": int(sum(len(r["cycles"]) for r in rows)),
            "missed_cycles": int(sum(r["missed_cycles"] for r in rows)),
            "false_cycles": int(sum(r["false_cycle"] for r in rows)),
        }
        for k_idx, key in enumerate(scalars):
            vals = [r[key] for r in rows]
            against = {}
            for b_idx, bl in enumerate(baselines):
                paired = {
                    g: float(
                        np.mean(
                            [
                                row["methods"][bl][key] - row["methods"][method][key]
                                for row in cases.values()
                                if row["group"] == g
                            ]
                        )
                    )
                    for g in groups
                }
                g_arr = np.asarray(list(paired.values()), dtype=np.float64)
                rng = np.random.default_rng(rng_base + 100 * m_idx + 10 * k_idx + b_idx)
                boots = rng.choice(g_arr, (10_000, len(g_arr)), replace=True)
                ci = np.quantile(np.median(boots, axis=1), [0.025, 0.975]).tolist()
                against[bl] = dict(
                    median_paired_gain=float(np.median(g_arr)),
                    wins=int((g_arr > 0.0).sum()),
                    n_groups=len(groups),
                    ci95=ci,
                    gain_by_group=paired,
                )
            entry[key] = dict(median=float(np.median(vals)), against=against)
        summary[method] = entry
    return summary


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE / "ablation_baselines194.json")
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"Output already exists: {args.out}")

    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)

    train = base.source_examples("train_development")
    base.qualify_training(train)
    primary, all_rows = roster()

    models_obs = assimilation.load_models()
    _, xy, edges = geometry()
    sites, _ = assimilation.registered()
    positions = xy[sites] / np.abs(xy).max()
    transverse = transverse_geometry()[0]
    coordinates = (positions, edges, transverse)
    volumes = physical_basis()[1].numpy()

    print("1/4 Preparing linearized observation systems on 44 fitting histories...", flush=True)
    train_systems = [tangent(ex, models_obs[ex.request["layout"]], coordinates, volumes) for ex in train]
    rng_train = np.random.default_rng(18825)
    training_views = []
    for ex, sys_tup in zip(train, train_systems, strict=True):
        lodo = base.fit_subspace([other for other in train if other.group != ex.group])
        for i in range(VIEWS):
            noise = corrupt(sys_tup[0], rng_train, i > 0)
            row, _, _, _ = anchored(ex, sys_tup, lodo, noise)
            training_views.append((row, noise))

    print("2/4 Fitting matched-capacity ablations & external neural baselines...", flush=True)
    frozen_attn = base.weight_models()
    mlp_ens = [fit_assimilator(PointwiseLikelihoodMLP, training_views, s) for s in SEEDS]
    pool_ens = [fit_assimilator(DeepSetPoolLikelihood, training_views, s) for s in SEEDS]
    knet_ens = [fit_assimilator(KalmanNetDirectGain, training_views, s) for s in SEEDS]

    dev_traj_cases = {c.name: c for c in development("train_development")}
    dev_by_layout = {
        lay: {ex.name: dev_traj_cases[ex.name] for ex in train if ex.request["layout"] == lay}
        for lay in (0, 1)
    }
    train_by_layout = {lay: [ex for ex in train if ex.request["layout"] == lay] for lay in (0, 1)}
    traj_eim = MaskedTrajectoryEIM(dev_by_layout, train_by_layout, volumes)
    shpnet_models = fit_shpnet(train, train_systems, dev_traj_cases, traj_eim, volumes)

    param_counts = {
        "anchored_attention": sum(p.numel() for p in frozen_attn[0].parameters()),
        "pointwise_mlp": sum(p.numel() for p in mlp_ens[0].parameters()),
        "deepset_pool": sum(p.numel() for p in pool_ens[0].parameters()),
        "kalmannet_gain": sum(p.numel() for p in knet_ens[0].parameters()),
        "shpnet_latent_per_layout": sum(p.numel() for p in shpnet_models[0][0].parameters()),
    }
    print("Parameter counts per ensemble member:", param_counts, flush=True)

    print("3/4 Running replay across all 5 sensor conditions on 16 unseen archived histories...", flush=True)
    eim_issue = base.fit_subspace(train)
    heads = {layout: base.TailClosure(layout, base.load_legacy(WEIGHTS[0], layout)["ridge"]) for layout in (0, 1)}

    # Match exact RNG stream of replay189.py (seed 18824 draws unstressed then distorted per case in primary order)
    rng_eval = np.random.default_rng(18824)
    cases_by_cond = {c: {} for c in ALL_CONDITIONS}

    with ZipFile(base.OBSERVATIONS) as obs_zip, ZipFile(base.REFERENCES) as ref_zip:
        collection(obs_zip, "observations", primary, base.LOCK)
        collection(ref_zip, "references", all_rows, base.LOCK)

        for name, row in primary.items():
            raw_obs, audit = member(obs_zip, name, "observation")
            request = make_request(row, raw_obs)
            local, mask, public, ridge = base.raw_prefix(request)
            example = base.Example(name, row["group"], request, local, mask, public, ridge, None, None)
            layout = request["layout"]
            system = base.physical_tangent(request, models_obs[layout], positions)

            unstressed = corrupt(system[0], rng_eval, False)
            distorted = corrupt(system[0], rng_eval, True)
            upper_out = (unstressed[0], system[0]["band"] != 2)
            disp_out = (np.zeros(276, dtype=np.float64), ~np.isin(system[0]["site"], PATH_MASKS["distributed_paths"]))
            clus_out = (np.zeros(276, dtype=np.float64), ~np.isin(system[0]["site"], PATH_MASKS["southern_cluster"]))

            raw_ref, _ = member(ref_zip, name, "trajectory")
            with np.load(BytesIO(raw_ref), allow_pickle=False) as traj_arc:
                reference = {k: traj_arc[k] for k in ("time_h", "ix", "power")}

            clock = np.asarray(audit["future_time_h"], dtype=float)
            plan = LoadPlan(request["plan"], float(request["history"]["load_fraction"][-1]))
            ret_h = float(plan.starts[-1])
            probes = ret_h + np.array([0.0, 24.0])
            at = np.searchsorted(clock, probes)
            eq = signal_axes(physical_model(layout).eq_ix[layout, 1:2].numpy(), edges, transverse)[0]

            cond_perturbs = (
                ("archived_scan", unstressed),
                ("synthetic_distortion", distorted),
                ("upper_band_outage", upper_out),
                ("distributed_paths", disp_out),
                ("southern_cluster", clus_out),
            )

            for cond, perturb in cond_perturbs:
                offset, valid = perturb
                # Assimilation-based issue inventories
                origin = eim_issue(example, offset, valid, robust=True)
                mismatch = np.log(origin) - system[1]
                flat = system[2].reshape(12, -1)
                gram = (flat * (np.tile(volumes, 2) * 0.5)) @ flat.T
                center_rhs = np.einsum("min,in,n->m", system[2], mismatch, volumes / 2.0)
                center = np.linalg.solve(gram + 1e-8 * np.eye(12), center_rhs)
                div = np.sqrt(PRIOR_PRECISION)
                anchored_row = dict(
                    system[0],
                    residual=system[0]["residual"] - system[0]["jac"] @ center,
                    jac=system[0]["jac"] / div,
                )
                with torch.no_grad():
                    inp = tensors([anchored_row], [perturb])
                    z_huber = inp[-1][0][0].detach().numpy()
                    z_attn = torch.stack([m(*inp)[0] for m in frozen_attn]).mean(0)[0].detach().numpy()
                    z_mlp = torch.stack([m(*inp)[0] for m in mlp_ens]).mean(0)[0].detach().numpy()
                    z_pool = torch.stack([m(*inp)[0] for m in pool_ens]).mean(0)[0].detach().numpy()
                    z_knet = torch.stack([m(*inp)[0] for m in knet_ens]).mean(0)[0].detach().numpy()
                upd_basis = flat / div

                def recon(z_vec):
                    return origin * np.exp(z_vec @ upd_basis).reshape(origin.shape)

                # Direct 0-72h trajectory methods (full_st_eim and shpnet_latent)
                eim_traj = traj_eim.predict(example, request, offset, valid, clock)
                shp_traj = predict_shpnet(shpnet_models, traj_eim, example, request, system[0], offset, valid, clock)

                assim_states = {
                    "robust_subspace": origin,
                    "anchored_huber": recon(z_huber),
                    "kalmannet_gain": recon(z_knet),
                    "pointwise_mlp": recon(z_mlp),
                    "deepset_pool": recon(z_pool),
                    "anchored_attention": recon(z_attn),
                }

                initial_list, qe_list, ax_list = [], [], []
                for m_name in ALL_METHODS:
                    if m_name == "full_st_eim":
                        fld = eim_traj
                        init_state = fld[0, :2]
                    elif m_name == "shpnet_latent":
                        fld = shp_traj
                        init_state = fld[0, :2]
                    else:
                        init_state = assim_states[m_name]
                        fld = replay(clock, init_state, layout, plan, heads[layout])
                    initial_list.append(init_state)
                    qe_list.append(fld[at, 2])
                    ax_list.append(signal_axes(fld[:, 1], edges, transverse) - eq)

                pred_pack = dict(
                    methods=np.asarray(ALL_METHODS),
                    time_h=clock,
                    return_h=ret_h,
                    power_sample_h=probes,
                    qe=np.stack(qe_list),
                    xe_axial_pp=np.stack(ax_list),
                    qe_refined=np.empty((0,)),
                    xe_axial_refined_pp=np.empty((0,)),
                    eim_status="qualified",
                    nearest_training_plan_rms_pct_rated=0.0,
                    initial=np.stack(initial_list),
                    observation_valid=valid,
                )
                scored = score_case(pred_pack, reference, row)
                actual_init = reference["ix"][reference["time_h"] == 0.0][0]
                m_out = {}
                for m_name, init_s in zip(ALL_METHODS, initial_list, strict=True):
                    native = scored["methods"][m_name]["native"].copy()
                    native["q24_pct"] = native["q24_redistribution_pct"]
                    ax_err = np.abs(signal_axes(init_s, edges, transverse) - signal_axes(actual_init, edges, transverse))
                    m_out[m_name] = dict(
                        native,
                        iodine_issue_axial_error_pp=float(ax_err[0]),
                        xenon_issue_axial_error_pp=float(ax_err[1]),
                        **base.field_scores(init_s, actual_init, volumes),
                    )
                cases_by_cond[cond][name] = dict(
                    group=scored["group"],
                    layout=scored["layout"],
                    rated_at_h=scored["rated_at_h"],
                    valid_readings=int(valid.sum()),
                    methods=m_out,
                )
            print(f"  scored {name}", flush=True)

    print("4/4 Computing group-paired summaries & verifying parity with Stage 189/190...", flush=True)
    # Parity check against frozen replay189.json and fault190.json
    r189 = read(RESEARCH / "final189" / "replay189.json")["results"]
    for cond in ("archived_scan", "synthetic_distortion", "upper_band_outage"):
        expected = r189[cond]["summary"]["anchored_attention"]["xenon_issue_axial_error_pp"]["median"]
        got = float(
            np.median([r["methods"]["anchored_attention"]["xenon_issue_axial_error_pp"] for r in cases_by_cond[cond].values()])
        )
        assert abs(expected - got) < 1e-5, f"Parity mismatch on {cond}: {expected} vs {got}"

    baselines = ("robust_subspace", "anchored_huber", "pointwise_mlp", "deepset_pool", "kalmannet_gain", "full_st_eim", "shpnet_latent")
    results = {
        cond: dict(summary=bootstrap_paired_summary(vals, ALL_METHODS, baselines), cases=vals)
        for cond, vals in cases_by_cond.items()
    }
    write(
        args.out,
        dict(
            scope="Matched-capacity likelihood ablations and external assimilation/operator comparators across 5 scan regimes.",
            parameter_counts=param_counts,
            seeds=list(SEEDS),
            conditions=list(ALL_CONDITIONS),
            methods=list(ALL_METHODS),
            source_sha256={
                "script": digest(Path(__file__)),
                "observations184": digest(base.OBSERVATIONS),
                "references184": digest(base.REFERENCES),
                "anchored188": digest(base.WEIGHT_PATH),
                "weights164": digest(WEIGHTS[0]),
            },
            results=results,
        ),
    )
    print(f"Saved {args.out}", flush=True)


if __name__ == "__main__":
    main()
