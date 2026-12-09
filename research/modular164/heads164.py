"""Fit paired rate-head ablations on the audited rated tails of frozen training histories."""
import argparse
from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence

from cases164 import HERE, digest, frozen_rows, load_cases
from rate163 import RIDGE, physical_basis, sample_weights, state_features, physical_model
from runtime147 import CfCCell

SEEDS = (16401, 16402)
EPOCHS = 120
FIXED_DT_H = 1.
HIDDEN = 12
VARIANTS = ("cfc", "fixed_gate")


class ResidualCell(nn.Module):
    """CfC with a zero-initialized residual on top of the fitted linear rate map."""

    def __init__(self, fixed_gate=False):
        super().__init__()
        self.fixed_gate = fixed_gate
        self.cell = CfCCell(12, HIDDEN, backbone_units=16, backbone_layers=1)
        self.readout = nn.Linear(HIDDEN, 12)
        nn.init.zeros_(self.readout.weight)
        nn.init.zeros_(self.readout.bias)

    def forward(self, features, hidden, elapsed_h):
        gate_dt = torch.full_like(elapsed_h, FIXED_DT_H) if self.fixed_gate else elapsed_h
        hidden, _ = self.cell(features, hidden, gate_dt)
        return self.readout(hidden), hidden


@dataclass
class RateCorrection:
    layout: int
    center: torch.Tensor
    scale: torch.Tensor
    weight: torch.Tensor
    bounds: torch.Tensor
    residual_scale: torch.Tensor
    basis: torch.Tensor
    volume: torch.Tensor
    networks: tuple
    memory: tuple = ()

    def reset(self):
        self.memory = ()

    def _rates(self, model, inventory, source, capture, layout, elapsed_h, commit):
        if layout != self.layout:
            raise ValueError("Rate correction requested for a different calibrated loading")
        x = state_features(inventory, model.eq_ix[layout], self.basis, self.volume)
        x = (x - self.center) / self.scale
        log_modes = self.weight[0] + x @ self.weight[1:]
        if self.networks:
            z = x.float().reshape(1, -1)
            dt = z.new_tensor([[elapsed_h]])
            memory = self.memory or tuple(z.new_zeros(1, HIDDEN) for _ in self.networks)
            predictions = [net(z, h, dt) for net, h in zip(self.networks, memory, strict=True)]
            delta = torch.stack([pred[0][0] for pred in predictions]).mean(dim=0)
            if commit:
                self.memory = tuple(pred[1] for pred in predictions)
            log_modes = log_modes + delta.double() * self.residual_scale
        correction = log_modes.reshape(2, -1) @ self.basis.T
        factor = torch.exp(correction.clamp(min=-self.bounds, max=self.bounds))
        return (torch.stack((source[0] * factor[0], source[1])),
                torch.stack((capture[0], capture[1] * factor[1])))

    @torch.inference_mode()
    def begin(self, model, inventory, source, capture, layout, elapsed_h):
        return self._rates(model, inventory, source, capture, layout, elapsed_h, commit=True)

    @torch.inference_mode()
    def midpoint(self, model, inventory, source, capture, layout, half_step_h):
        return self._rates(model, inventory, source, capture, layout, half_step_h, commit=False)


def load_heads(weights_path, layout):
    bundle = torch.load(weights_path, map_location="cpu", weights_only=True)
    fit = bundle["layouts"][str(layout)]
    basis, volume = physical_basis()
    shared = tuple(fit[key] for key in ("center", "scale", "weight", "bounds", "residual_scale"))
    methods = {"ridge": RateCorrection(layout, *shared, basis, volume, ())}
    for name in VARIANTS:
        nets = []
        for params in fit[name]:
            net = ResidualCell(fixed_gate=name == "fixed_gate")
            net.load_state_dict(params)
            nets.append(net.eval())
        methods[name] = RateCorrection(layout, *shared, basis, volume, tuple(nets))
    return methods


@torch.inference_mode()
def rate_examples(cases, layout):
    model = physical_model(layout)
    basis, volume = physical_basis()
    examples = []
    for case, record in cases.items():
        if layout != record.layout:
            continue
        window = record.rated_slice()
        clock = record.time_h[window]
        fields = record.fields
        state = fields["ix"][window]
        _, source, capture, _ = model.closure(state, state.new_tensor(1.), layout)
        reference = torch.stack((fields["source"][window, 0], fields["capture"][window, 1]), dim=1)
        baseline = torch.stack((source[:, 0], capture[:, 1]), dim=1)
        ratio = torch.log(reference / baseline)
        if not torch.isfinite(ratio).all():
            raise ValueError(f"Invalid rate ratios: {case}")
        modes = ((ratio * volume) @ basis).flatten(start_dim=1)
        examples.append(dict(case=case, x=state_features(state, model.eq_ix[layout], basis, volume),
                             y=modes, bounds=ratio.abs().amax(dim=(0, 2))[:, None],
                             time_weights=torch.from_numpy(sample_weights(clock)),
                             dt=torch.from_numpy(np.r_[0., np.diff(clock)][:, None])))
    return examples


def fit_linear(examples):
    total = len(examples)
    x = torch.cat([e["x"] for e in examples])
    y = torch.cat([e["y"] for e in examples])
    weights = torch.cat([e["time_weights"] for e in examples])[:, None] / total
    center = (x * weights).sum(dim=0)
    scale = ((x - center).square() * weights).sum(dim=0).sqrt().clamp_min(1e-6)
    features = (x - center) / scale
    design = torch.cat((torch.ones_like(features[:, :1]), features), dim=1)
    penalty = RIDGE * torch.eye(design.shape[1], dtype=design.dtype)
    penalty[0, 0] = 0.
    coefficient = torch.linalg.solve(design.T @ (weights * design) + penalty, design.T @ (weights * y))
    residual = y - design @ coefficient
    rms = (residual.square() * weights).sum(0).mean().sqrt().clamp_min(1e-8)
    fit = dict(center=center, scale=scale, weight=coefficient, residual_scale=rms,
               bounds=torch.stack([e["bounds"] for e in examples]).amax(dim=0))
    lengths = [len(e["dt"]) for e in examples]
    padded_x = pad_sequence([part.float() for part in features.split(lengths)])
    padded_y = pad_sequence([part.float() for part in (residual / rms).split(lengths)])
    padded_dt = pad_sequence([e["dt"].float() for e in examples])
    padded_w = pad_sequence([part.float() for part in weights.split(lengths)])
    return fit, (padded_x, padded_y, padded_dt, padded_w)


def fit_cell(batch, name, seed, epochs):
    torch.manual_seed(seed)
    features, targets, elapsed, weights = batch
    net = ResidualCell(fixed_gate=name == "fixed_gate")
    optimizer = torch.optim.AdamW(net.parameters(), lr=.003, weight_decay=.01)
    losses = []
    for _ in range(epochs):
        hidden = features.new_zeros(features.shape[1], HIDDEN)
        corrections = []
        for x, dt in zip(features, elapsed, strict=True):
            value, hidden = net(x, hidden, dt)
            corrections.append(value)
        error = torch.stack(corrections) - targets
        loss = (error.square().mean(-1, keepdim=True) * weights).sum()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
        optimizer.step()
        losses.append(float(loss.detach()))
    if not np.isfinite(losses).all():
        raise ValueError(f"Non-finite {name} training loss, seed={seed}")
    return net.state_dict(), dict(seed=seed, first=losses[0], last=losses[-1])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--received", type=Path, default=HERE / "received")
    parser.add_argument("--out", type=Path, default=HERE / "weights164.pt")
    parser.add_argument("--smoke", action="store_true", help="Existing 12 development histories, two epochs")
    args = parser.parse_args()
    if args.smoke and args.out == HERE / "weights164.pt":
        raise ValueError("Use a separate output path for a smoke run")
    if args.out.exists():
        raise FileExistsError(args.out)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    rows = frozen_rows("train_development")
    examples_for_smoke = [k for k, row in rows.items() if row.get("already_examined_at_72h")]
    cases = load_cases("train_development", args.received, examples_for_smoke if args.smoke else None)
    fit_scope = "smoke_12" if args.smoke else "frozen_train_44"
    epochs = 2 if args.smoke else EPOCHS
    seeds = SEEDS[:1] if args.smoke else SEEDS
    layouts, info = {}, {}
    for layout in (0, 1):
        examples = rate_examples(cases, layout)
        fit, batch = fit_linear(examples)
        runs = {}
        for name in VARIANTS:
            results = [fit_cell(batch, name, seed, epochs) for seed in seeds]
            fit[name] = [result[0] for result in results]
            runs[name] = [result[1] for result in results]
        layouts[str(layout)] = fit
        steps = Counter(float(t) for e in examples for t in e["dt"][1:, 0])
        info[str(layout)] = dict(cases=[e["case"] for e in examples], native_frames=sum(len(e["dt"]) for e in examples),
                                 native_interval_counts=dict(sorted(steps.items())),
                                 runs=runs)
        print(layout, len(examples), info[str(layout)], flush=True)
    bundle = dict(fit_scope=fit_scope, layouts=layouts, seed=list(seeds), epochs=epochs,
                  cases={k: row.source for k, row in cases.items()}, ridge_penalty=RIDGE,
                  fixed_gate_h=FIXED_DT_H, source_sha256=digest(Path(__file__)))
    pending = args.out.with_suffix(".pending")
    with pending.open("xb") as stream:
        torch.save(bundle, stream)
    pending.rename(args.out)
    receipt = dict(fit_scope=fit_scope, epochs=epochs, seeds=seeds, weights_sha256=digest(args.out),
                   train_histories=len(cases), layouts=info, ridge_penalty=RIDGE, fixed_gate_h=FIXED_DT_H,
                   model_source_sha256=bundle["source_sha256"])
    args.out.with_suffix(".json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
