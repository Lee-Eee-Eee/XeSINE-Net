"""Fit a state-space history correction on top of the frozen two-rate MLP."""

import argparse
from dataclasses import replace
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parent
sys.path.insert(0, str(RESEARCH / "upgrade183"))
from state183 import (EPOCHS, SEEDS, TAU_H, VARIANTS, WEIGHTS, TailClosure, cadence_batch,
                      digest, fit_linear, flow, load_cases, load_legacy, rate_examples, verify_lock)
from mlp164 import CurrentStateMLP

BASE_MLP = RESEARCH / "upgrade183/stateless183.pt"
PROTOCOL = HERE / "lag_protocol184.json"


class LagClosure(nn.Module):
    """Identical fresh-state output to the instantaneous MLP, with two additive rate outputs."""

    def __init__(self, parameters, rotate):
        super().__init__()
        self.instantaneous = CurrentStateMLP()
        self.instantaneous.load_state_dict(parameters)
        self.instantaneous.requires_grad_(False)
        self.center = nn.Sequential(nn.Linear(12, 18), nn.SiLU(), nn.Linear(18, 12), nn.Tanh())
        self.damping = nn.Parameter(torch.zeros(6))
        self.rotation = nn.Parameter(torch.zeros(6), requires_grad=rotate)
        self.iodine = nn.Linear(12, 6, bias=False)
        self.xenon = nn.Linear(12, 6, bias=False)
        self.register_buffer("reference_decay", torch.tensor(TAU_H).reciprocal())
        nn.init.zeros_(self.iodine.weight)
        nn.init.zeros_(self.xenon.weight)

    def rates(self):
        decay = self.reference_decay * torch.exp(math.log(2.) * self.damping.tanh())
        frequency = math.pi / 6. * self.rotation.tanh()
        return decay, frequency

    def correction(self, memory, center):
        lag = (memory - center).flatten(-2)
        return torch.cat((self.iodine(lag), self.xenon(lag)), dim=-1)

    def forward(self, x, saved, elapsed):
        center = self.center(x).unflatten(-1, (6, 2))
        if saved.shape[-1] == 12:
            memory = center
        else:
            state, preceding = saved.unflatten(-1, (2, 12)).unbind(-2)
            decay, frequency = self.rates()
            memory = flow(state.unflatten(-1, (6, 2)), preceding.unflatten(-1, (6, 2)),
                          decay, frequency, elapsed)
        instantaneous, _ = self.instantaneous(x, saved, elapsed)
        return instantaneous + self.correction(memory, center), torch.cat(
            (memory.flatten(-2), center.flatten(-2)), dim=-1)

    def sequence(self, features, elapsed):
        center = self.center(features).unflatten(-1, (6, 2))
        decay, frequency = self.rates()
        memory = center[0]
        memories = [memory]
        for drive, dt in zip(center[:-1], elapsed[1:], strict=True):
            memory = flow(memory, drive, decay, frequency, dt)
            memories.append(memory)
        instantaneous, _ = self.instantaneous(features, None, None)
        return instantaneous + self.correction(torch.stack(memories), center)


def fit_member(views, params, variant, seed):
    torch.manual_seed(seed + 18400)
    net = LagClosure(params, variant == "rotating")
    optimizer = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad], lr=.003, weight_decay=.01)
    losses = []
    for _ in range(EPOCHS):
        loss = torch.stack([((net.sequence(x, dt) - target).square().mean(-1, keepdim=True) * weight).sum()
                            for x, target, dt, weight in views]).mean()
        if not torch.isfinite(loss):
            raise ArithmeticError("Nonfinite training loss")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
        optimizer.step()
        losses.append(float(loss.detach()))
    with torch.no_grad():
        x = torch.randn(5, 3, 12)
        dt = torch.tensor((0., .25, .5, 1., 1.25))[:, None, None].expand(-1, 3, -1)
        saved = torch.zeros(3, 12)
        single = []
        for state, duration in zip(x, dt, strict=True):
            y, saved = net(state, saved, duration)
            single.append(y)
        temporal_result = torch.stack(single)
        torch.testing.assert_close(net.sequence(x, dt), temporal_result, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(net.sequence(x[:1].expand_as(x), dt),
                                   net.instantaneous(x[:1].expand_as(x), None, None)[0], rtol=0, atol=1e-6)
        torch.testing.assert_close(net.instantaneous(x[0], None, None)[0], temporal_result[0], rtol=0, atol=0)
    parameters = sum(p.numel() for p in net.parameters() if p.requires_grad)
    return net.state_dict(), dict(seed=seed, initial_loss=losses[0], final_loss=losses[-1],
                                  trained_parameters=parameters, held_input_check_atol=1e-6,
                                  initial_input_check="bitwise MLP")


def train(out):
    protocol_hash = digest(PROTOCOL)
    verify_lock(RESEARCH / "holdout171/protocol171.json")
    cases = load_cases("train_development")
    base = torch.load(BASE_MLP, weights_only=True, map_location="cpu")
    frozen = torch.load(WEIGHTS[0], weights_only=True, map_location="cpu")
    if len(cases) != 44 or set(cases) != set(base["train_case_ids"]) or set(cases) != set(frozen["cases"]):
        raise ValueError("Fitting histories differ from the frozen rosters")
    output, receipts = {}, {}
    for layout in (0, 1):
        examples = rate_examples(cases, layout)
        fit, _ = fit_linear(examples)
        key = str(layout)
        for name, value in fit.items():
            torch.testing.assert_close(value, frozen["layouts"][key][name], rtol=0., atol=0.)
        views = [cadence_batch(examples, fit, stride) for stride in (1, 2)]
        output[key], receipts[key] = {}, {}
        for variant in VARIANTS:
            fits = [fit_member(views, params, variant, seed)
                    for params, seed in zip(base["parameters"][key], SEEDS, strict=True)]
            output[key][variant] = [params for params, _ in fits]
            receipts[key][variant] = [proof for _, proof in fits]
            print(layout, variant, receipts[key][variant], flush=True)
    if digest(PROTOCOL) != protocol_hash:
        raise ValueError("Development protocol changed during fitting")
    proof = dict(stage=184, training_histories=list(cases), layouts=receipts,
                 protocol_sha256=protocol_hash, source_sha256=digest(Path(__file__)),
                 base_mlp_sha256=digest(BASE_MLP), frozen_rate_sha256=digest(WEIGHTS[0]))
    with out.open("xb") as stream:
        torch.save(dict(proof, parameters=output), stream)
    with out.with_suffix(".json").open("x", encoding="utf-8") as stream:
        json.dump(dict(proof, weights_sha256=digest(out)), stream, indent=2, allow_nan=False)
        stream.write("\n")


def load_heads(path):
    trained = torch.load(path, weights_only=True, map_location="cpu")
    if (trained["base_mlp_sha256"] != digest(BASE_MLP) or trained["frozen_rate_sha256"] != digest(WEIGHTS[0])
            or trained["protocol_sha256"] != digest(PROTOCOL)):
        raise ValueError("Changed architecture, MLP or calibration inputs")
    base = torch.load(BASE_MLP, weights_only=True, map_location="cpu")["parameters"]
    heads = {}
    for layout in (0, 1):
        linear = load_legacy(WEIGHTS[0], layout)["ridge"]
        heads[layout] = {}
        for variant, params in trained["parameters"][str(layout)].items():
            nets = [LagClosure(mlp, variant == "rotating") for mlp in base[str(layout)]]
            for net, state in zip(nets, params, strict=True):
                net.load_state_dict(state)
                net.eval()
            heads[layout][variant] = TailClosure(layout, replace(linear, networks=tuple(nets), memory=()))
    return heads


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.out.exists() or args.out.with_suffix(".json").exists():
        parser.error("Use fresh output paths")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    train(args.out)
