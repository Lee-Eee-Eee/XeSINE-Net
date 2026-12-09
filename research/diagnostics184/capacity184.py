"""Give a stateless residual the same 612 added parameters as the selected lag branch."""

import argparse
from dataclasses import replace
import json
import math
from pathlib import Path

import torch

from lag184 import (BASE_MLP, EPOCHS, RESEARCH, SEEDS, WEIGHTS, LagClosure, TailClosure, cadence_batch,
                    digest, fit_linear, load_cases, load_legacy, rate_examples, verify_lock)


class StaticResidual(LagClosure):
    def __init__(self, parameters):
        super().__init__(parameters, rotate=False)

    def sequence(self, x, elapsed):
        features = self.center(x).unflatten(-1, (6, 2))
        gain = torch.exp(math.log(2.) * self.damping.tanh())
        current = features * gain.unsqueeze(-1)
        instantaneous, _ = self.instantaneous(x, None, None)
        return instantaneous + self.correction(current, torch.zeros_like(features))

    def forward(self, x, memory, elapsed):
        return self.sequence(x, elapsed), memory


def fit(views, base, seed):
    torch.manual_seed(seed + 18400)
    network = StaticResidual(base)
    parameters = [p for p in network.parameters() if p.requires_grad]
    if sum(p.numel() for p in parameters) != 612:
        raise ValueError("The static residual budget differs from the selected memory model")
    optimizer = torch.optim.AdamW(parameters, lr=.003, weight_decay=.01)
    losses = []
    for _ in range(EPOCHS):
        losses_by_clock = [((network.sequence(x, dt) - target).square().mean(-1, keepdim=True) * weight).sum()
                           for x, target, dt, weight in views]
        loss = torch.stack(losses_by_clock).mean()
        if not torch.isfinite(loss):
            raise ArithmeticError("Nonfinite capacity-control loss")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters, 1.)
        optimizer.step()
        losses.append(float(loss.detach()))
    return network.state_dict(), dict(seed=seed, initial_loss=losses[0], final_loss=losses[-1])


def train(out):
    verify_lock(RESEARCH / "holdout171/protocol171.json")
    base = torch.load(BASE_MLP, weights_only=True, map_location="cpu")
    frozen = torch.load(WEIGHTS[0], weights_only=True, map_location="cpu")
    cases = load_cases("train_development")
    if len(cases) != 44 or set(cases) != set(base["train_case_ids"]) or set(cases) != set(frozen["cases"]):
        raise ValueError("The capacity control needs the same training groups")
    states, traces = {}, {}
    for layout in (0, 1):
        key = str(layout)
        examples = rate_examples(cases, layout)
        original, _ = fit_linear(examples)
        for name, field in original.items():
            torch.testing.assert_close(field, frozen["layouts"][key][name], rtol=0., atol=0.)
        views = [cadence_batch(examples, original, stride) for stride in (1, 2)]
        learned = [fit(views, params, seed) for params, seed in zip(base["parameters"][key], SEEDS, strict=True)]
        states[key], traces[key] = (list(x) for x in zip(*learned, strict=True))
        print(layout, traces[key], flush=True)
    receipt = dict(training_histories=list(cases), base_sha256=digest(BASE_MLP),
                   frozen_rates_sha256=digest(WEIGHTS[0]), script_sha256=digest(Path(__file__)),
                   additional_parameters=612, epochs=EPOCHS, fitting=traces)
    with out.open("xb") as stream:
        torch.save(dict(receipt, parameters=states), stream)
    with out.with_suffix(".json").open("x", encoding="utf-8") as stream:
        json.dump(dict(receipt, weights_sha256=digest(out)), stream, indent=2, allow_nan=False)
        stream.write("\n")


def capacity_heads(path):
    trained = torch.load(path, weights_only=True, map_location="cpu")
    if trained["base_sha256"] != digest(BASE_MLP) or trained["frozen_rates_sha256"] != digest(WEIGHTS[0]):
        raise ValueError("Capacity-control inputs differ from fit")
    base = torch.load(BASE_MLP, weights_only=True, map_location="cpu")
    heads = {}
    for layout in (0, 1):
        label = str(layout)
        original = load_legacy(WEIGHTS[0], layout)["ridge"]
        networks = []
        for saved, proposal in zip(base["parameters"][label], trained["parameters"][label], strict=True):
            net = StaticResidual(saved)
            net.load_state_dict(proposal)
            networks.append(net.eval())
        heads[layout] = TailClosure(layout, replace(original, networks=tuple(networks), memory=()))
    return heads


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    if args.out.exists() or args.out.with_suffix(".json").exists():
        p.error("Use fresh output paths")
    torch.set_num_threads(1)
    train(args.out)
