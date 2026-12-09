"""Post hoc matched non-recurrent rate-head control for the stage 164 comparison."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn

from cases164 import HERE, digest, load_cases
from heads164 import EPOCHS, SEEDS, RateCorrection, ResidualCell, fit_linear, physical_basis, rate_examples
from observer164 import observation_request
from score164 import aggregate, handover_h, paired_result, score_cases, verify_fit, write_score


class LeCunTanh(nn.Module):
    def forward(self, x):
        return 1.7159 * torch.tanh(.666 * x)


class CurrentStateMLP(nn.Module):
    def __init__(self):
        super().__init__()
        first = nn.Linear(12, 32)
        second = nn.Linear(32, 21)
        output = nn.Linear(21, 12)
        for layer in (first, second):
            nn.init.xavier_uniform_(layer.weight)
        nn.init.zeros_(output.weight)
        nn.init.zeros_(output.bias)
        self.map = nn.Sequential(first, LeCunTanh(), second, nn.Tanh(), output)

    def forward(self, features, hidden, elapsed_h):
        return self.map(features), hidden


def fit_mlp(batch, seed):
    torch.manual_seed(seed)
    features, targets, _, weights = batch
    net = CurrentStateMLP()
    optimizer = torch.optim.AdamW(net.parameters(), lr=.003, weight_decay=.01)
    losses = []
    for _ in range(EPOCHS):
        prediction = net.map(features)
        loss = ((prediction - targets).square().mean(-1, keepdim=True) * weights).sum()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
        optimizer.step()
        losses.append(float(loss.detach()))
    if not np.isfinite(losses).all():
        raise ValueError(f"Non-finite MLP loss for seed {seed}")
    return net.eval(), dict(seed=seed, first=losses[0], last=losses[-1])


def fitted_models(weights):
    cases = load_cases("train_development")
    bundle = torch.load(weights, map_location="cpu", weights_only=True)
    if tuple(bundle["seed"]) != SEEDS or bundle["epochs"] != EPOCHS:
        raise ValueError("CfC and MLP optimizer seeds and budget must match")
    basis, volume = physical_basis()
    heads = {}
    trained = {}
    receipts = {}
    for layout in (0, 1):
        samples = rate_examples(cases, layout)
        shared, batch = fit_linear(samples)
        original = bundle["layouts"][str(layout)]
        for item, tensor in shared.items():
            torch.testing.assert_close(tensor, original[item], atol=0., rtol=0.)
        runs = [fit_mlp(batch, seed) for seed in SEEDS]
        nets = tuple(net for net, _ in runs)
        head = RateCorrection(layout, shared["center"], shared["scale"], shared["weight"],
                              shared["bounds"], shared["residual_scale"], basis, volume, nets)
        heads[layout] = {"mlp": head}
        trained[str(layout)] = [net.state_dict() for net in nets]
        receipts[str(layout)] = dict(training_cases=[e["case"] for e in samples], runs=[info for _, info in runs])
    return heads, trained, receipts


def compare(control, original):
    for case, row in control["cases"].items():
        primary = original["cases"][case]
        if (row["native_time_h"], row["source"]) != (primary["native_time_h"], primary["source"]):
            raise ValueError(f"{case}: validation inputs changed since the original comparison")
        for start, values in row["starts"].items():
            old = primary["starts"][start]
            for name in ("reference", "initial_relative_rms_pct"):
                if values[name] != old[name]:
                    raise ValueError(f"{case}/{start}: {name} differs from the original evaluation")
            if values.get("observation") != old.get("observation"):
                raise ValueError(f"{case}/{start}: observer fingerprints differ")
            if values["methods"]["physics"] != old["methods"]["physics"]:
                raise ValueError(f"{case}/{start}: uncorrected physics differs")
            values["methods"].update(old["methods"])
    result = aggregate(control["cases"])
    for start, values in result.items():
        windows = [row["starts"][start] for row in control["cases"].values()]
        for method in ("physics", "ridge", "cfc", "fixed_gate"):
            values["paired"][f"{method}_vs_mlp"] = paired_result(windows, method, "mlp", "axial")
    return result


def main():
    import json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=HERE / "weights164.pt")
    parser.add_argument("--validation", type=Path, default=HERE / "validation164.json")
    parser.add_argument("--out", type=Path, default=HERE / "mlp164.json")
    args = parser.parse_args()
    weights_out = args.out.with_suffix(".pt")
    if args.out.exists() or weights_out.exists():
        raise FileExistsError(f"Choose new MLP result files: {args.out}, {weights_out}")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    verify_fit(args.weights)
    heads, trained, receipts = fitted_models(args.weights)
    train_record = dict(scope="same_frozen_44_training_histories", epochs=EPOCHS, seeds=SEEDS,
                        layouts=receipts, mlp_parameters=sum(p.numel() for p in CurrentStateMLP().parameters()),
                        cfc_parameters=sum(p.numel() for p in ResidualCell().parameters()),
                        rate_head_bundle_sha256=digest(args.weights))
    with weights_out.open("xb") as stream:
        torch.save(dict(train_record, parameters=trained), stream)
    print("Fitted parameter-matched MLP", train_record, flush=True)

    cases = load_cases("validation")
    requests = {case: observation_request(record.row, HERE / "received" / case, [0., handover_h(case)])
                for case, record in cases.items()}
    validation = score_cases(cases, heads, requests, ("ridge", "gru"))
    original = json.loads(args.validation.read_bytes())
    if set(cases) != original["cases"].keys() or original["source_sha256"][args.weights.name] != digest(args.weights):
        raise ValueError("Original validation case or weight collection differs")
    results = compare(validation, original)
    write_score(args.out, dict(
        protocol="post_hoc_exploration_same_validation_no_blind",
        source_sha256={path.name: digest(path) for path in (
            Path(__file__), args.weights, args.validation, weights_out,
            HERE / "score164.py", HERE / "heads164.py"
        )},
        training=train_record,
        original_physics_bitwise_score_match=True,
        aggregate=results,
        cases={case: {start: values["methods"]["mlp"] for start, values in row["starts"].items()}
               for case, row in validation["cases"].items()},
    ))


if __name__ == "__main__":
    main()
