"""Refit the frozen MLP architecture on the state-space model's two training views."""

import argparse
from dataclasses import replace
import json
from pathlib import Path

import torch

from state183 import (
    EPOCHS, HERE, RESEARCH, SEEDS, WEIGHTS, TailClosure, cadence_batch, digest,
    fit_linear, load_cases, load_legacy, rate_examples, verify_lock,
)
from mlp164 import CurrentStateMLP, fit_mlp


def merge_view_batches(native, coarse):
    """Give the two cadence views equal weight in the original MLP loss."""
    fields = []
    for full, subsampled in zip(native, coarse, strict=True):
        padding = subsampled.new_zeros(full.shape[0] - subsampled.shape[0], *subsampled.shape[1:])
        padded = torch.cat((subsampled, padding), dim=0)
        fields.append(torch.cat((full, padded), dim=1))
    fields[-1] = fields[-1] / 2.
    return tuple(fields)


def train(out):
    verify_lock(RESEARCH / "holdout171/protocol171.json")
    train_cases = load_cases("train_development")
    frozen = torch.load(WEIGHTS[0], map_location="cpu", weights_only=True)
    if len(train_cases) != 44 or train_cases.keys() != frozen["cases"].keys():
        raise ValueError("Frozen and matched-MLP rate fitting rosters differ")

    parameters = {}
    receipts = {}
    for layout in (0, 1):
        examples = rate_examples(train_cases, layout)
        linear, _ = fit_linear(examples)
        for key, value in linear.items():
            torch.testing.assert_close(value, frozen["layouts"][str(layout)][key], rtol=0., atol=0.)
        batch = merge_view_batches(cadence_batch(examples, linear, 1), cadence_batch(examples, linear, 2))
        fitted = [fit_mlp(batch, seed) for seed in SEEDS]
        parameters[str(layout)] = [model.state_dict() for model, _ in fitted]
        receipts[str(layout)] = [receipt for _, receipt in fitted]
        print(layout, receipts[str(layout)], flush=True)

    receipt = dict(
        layouts=receipts, epochs=EPOCHS, train_case_ids=list(train_cases), seeds=list(SEEDS),
        frozen_base_sha256=digest(WEIGHTS[0]), code_sha256=digest(Path(__file__)),
        state183_sha256=digest(HERE / "state183.py"), mlp164_sha256=digest(RESEARCH / "modular164/mlp164.py"),
        train_views="Original and every-second observed native frame of each rated tail, "
                    "with the final frame retained. Independent duration weights by trajectory.",
        trainable_per_member=sum(p.numel() for p in CurrentStateMLP().parameters()),
    )
    with out.open("xb") as stream:
        torch.save(dict(receipt, parameters=parameters), stream)
    with out.with_suffix(".json").open("x", encoding="utf-8") as stream:
        json.dump(dict(receipt, weights_sha256=digest(out)), stream, indent=2)
        stream.write("\n")


def make_stateless_heads(path):
    trained = torch.load(path, map_location="cpu", weights_only=True)
    if trained["frozen_base_sha256"] != digest(WEIGHTS[0]):
        raise ValueError("Frozen stage-164 calibrations or linear base changed")
    result = {}
    for layout in (0, 1):
        linear = load_legacy(WEIGHTS[0], layout)["ridge"]
        members = []
        for parameters in trained["parameters"][str(layout)]:
            net = CurrentStateMLP()
            net.load_state_dict(parameters)
            members.append(net.eval())
        result[layout] = TailClosure(layout, replace(linear, networks=tuple(members), memory=()))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.out.exists() or args.out.with_suffix(".json").exists():
        parser.error("Use a new weights pathname")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    train(args.out)
