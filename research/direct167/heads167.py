"""Direct learned fission and removal rates for a conservative iodine–xenon rollout."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "modular164"))
from cases164 import digest, frozen_rows, load_cases
from rate163 import physical_basis, physical_model, sample_weights, state_features
from runtime147 import CfCCell

METHODS = ("linear", "mlp", "gru", "cfc", "fixed_gate")
MODES = 6
INPUT = 2 * MODES + 2
OUTPUT = 5 * MODES
HIDDEN = 12
RIDGE = 1e-5
REFERENCE_MW = 2750.
DEFAULT_SEEDS = (16701, 16702)


def input_features(inventory, equilibrium, basis, volume, load):
    state = state_features(inventory, equilibrium, basis, volume)
    deviation = load.unsqueeze(-1) - 1.
    return torch.cat((state, deviation, deviation.square()), dim=-1)


class ClosureNet(nn.Module):
    """Linear direct map with a jointly trained nonlinear path and the same physical readout."""

    def __init__(self, method):
        super().__init__()
        self.method = method
        self.skip = nn.Linear(INPUT, OUTPUT)
        if method == "mlp":
            self.mlp = nn.Sequential(nn.Linear(INPUT, 24), nn.SiLU(), nn.Linear(24, 26),
                                     nn.SiLU(), nn.Linear(26, OUTPUT))
        elif method == "gru":
            self.cell = nn.GRUCell(INPUT + 1, HIDDEN)
        elif method in ("cfc", "fixed_gate"):
            self.cell = CfCCell(INPUT, HIDDEN, backbone_units=16, backbone_layers=1)
        if method in ("gru", "cfc", "fixed_gate"):
            self.readout = nn.Linear(HIDDEN, OUTPUT)
        if method != "linear":
            last = self.mlp[-1] if method == "mlp" else self.readout
            nn.init.zeros_(last.weight)
            nn.init.zeros_(last.bias)

    def transition(self, x, hidden, elapsed):
        if self.method == "gru":
            hidden = self.cell(torch.cat((x, elapsed), dim=-1), hidden)
        else:
            duration = torch.ones_like(elapsed) if self.method == "fixed_gate" else elapsed
            hidden, _ = self.cell(x, hidden, duration)
        return hidden

    def sequence(self, x, elapsed):
        result = self.skip(x)
        if self.method == "linear":
            return result
        if self.method == "mlp":
            return result + self.mlp(x)
        hidden = x.new_zeros(x.shape[1], HIDDEN)
        states = []
        for current, step in zip(x.unbind(), elapsed.unbind(), strict=True):
            hidden = self.transition(current, hidden, step)
            states.append(hidden)
        return result + self.readout(torch.stack(states))


class ClosureHead:
    def __init__(self, layout, method, fit, networks):
        physical = physical_model(layout)
        self.equilibrium = physical.eq_ix[layout]
        self.base_q = physical.native_base_q[layout]
        self.base_rate = physical.native_base_rate[layout].reshape(4, -1)
        self.basis, self.volume = physical_basis()
        self.fit = fit
        self.method = method
        self.networks = networks
        self.reset()

    def reset(self):
        self.memory = tuple(torch.zeros(1, HIDDEN) for _ in self.networks)

    def _predict(self, inventory, load, elapsed_h, commit):
        load = inventory.new_tensor(load)
        fit = self.fit
        x = input_features(inventory, self.equilibrium, self.basis, self.volume, load)
        x = ((x - fit["center_x"]) / fit["scale_x"]).float()[None]
        elapsed = x.new_tensor([[elapsed_h]])
        modes = []
        next_memory = []
        for net, memory in zip(self.networks, self.memory, strict=True):
            output = net.skip(x)
            if self.method == "mlp":
                output = output + net.mlp(x)
            elif self.method != "linear":
                memory = net.transition(x, memory, elapsed)
                output = output + net.readout(memory)
            modes.append(output[0])
            next_memory.append(memory)
        if commit:
            self.memory = tuple(next_memory)
        log_modes = torch.stack(modes).mean(0).double() * fit["scale_y"] + fit["center_y"]
        fields = log_modes.reshape(5, MODES) @ self.basis.T
        factors = fields.clamp(-fit["bounds"], fit["bounds"]).exp()
        power_shape = self.base_q * factors[0]
        power_shape = power_shape / power_shape.mean()
        rates = self.base_rate * load * (power_shape / self.base_q) * factors[1:]
        return power_shape, rates[:2], rates[2:]

    @torch.inference_mode()
    def begin(self, inventory, load, elapsed_h):
        return self._predict(inventory, load, elapsed_h, commit=True)

    @torch.inference_mode()
    def preview(self, inventory, load, elapsed_h):
        return self._predict(inventory, load, elapsed_h, commit=False)


def load_heads(weights_path, layout):
    bundle = torch.load(weights_path, map_location="cpu", weights_only=True)
    if bundle.get("version") != 167:
        raise ValueError("Unexpected closure checkpoint version")
    fit = bundle["layouts"][str(layout)]
    result = {}
    for method in METHODS:
        networks = []
        for state in fit[method]:
            net = ClosureNet(method)
            net.load_state_dict(state)
            networks.append(net.eval())
        result[method] = ClosureHead(layout, method, fit, networks)
    return result


def assemble_training(cases, layout):
    physics = physical_model(layout)
    basis, volume = physical_basis()
    equilibrium = physics.eq_ix[layout]
    base_power = physics.native_base_q[layout]
    base_rates = physics.native_base_rate[layout].reshape(4, -1)
    sequences = []
    for case, record in cases.items():
        if record.layout != layout:
            continue
        window = record.time_h >= 0.
        indices = np.flatnonzero(window)
        clock = record.time_h[window]
        if clock[0] != 0. or clock[-1] != 72.:
            raise ValueError(f"{case} omits part of the 72 h rollout")
        load = record.fields["power_mw"][indices] / REFERENCE_MW
        inventory = record.fields["ix"][indices]
        q = record.fields["q"][indices]
        rates = torch.cat((record.fields["source"][indices], record.fields["capture"][indices]), dim=1)
        raw = torch.log(rates / (base_rates * load[:, None, None]))
        log_q = torch.log(q / base_power)
        fields = torch.cat((log_q[:, None], raw - log_q[:, None]), dim=1)
        x = input_features(inventory, equilibrium, basis, volume, load)
        y = ((fields * volume) @ basis).flatten(start_dim=1)
        if not (torch.isfinite(x).all() and torch.isfinite(fields).all()):
            raise ValueError(f"Nonpositive or nonfinite state, power or rate in {case}")
        sequences.append((x, y, torch.from_numpy(np.r_[0., np.diff(clock)][:, None]),
                          torch.from_numpy(sample_weights(clock))[:, None],
                          fields.abs().amax(dim=(0, 2))[:, None]))
    features, targets, elapsed, weights, bounds = zip(*sequences, strict=True)
    x = torch.cat(features)
    y = torch.cat(targets)
    w = torch.cat(weights) / len(sequences)
    center_x = (x * w).sum(0)
    center_y = (y * w).sum(0)
    scale_x = ((x - center_x).square() * w).sum(0).sqrt().clamp_min(1e-6)
    scale_y = ((y - center_y).square() * w).sum(0).reshape(5, MODES).mean(-1).sqrt()
    scale_y = scale_y.clamp_min(1e-5).repeat_interleave(MODES)
    x = (x - center_x) / scale_x
    y = (y - center_y) / scale_y

    design = torch.cat((x, torch.ones_like(x[:, :1])), dim=-1)
    penalty = torch.eye(design.shape[1], dtype=design.dtype) * RIDGE
    penalty[-1, -1] = 0.
    beta = torch.linalg.solve(design.T @ (w * design) + penalty, design.T @ (w * y))
    lengths = [len(seq) for seq in features]
    batch = tuple(pad_sequence([part.float() for part in entry]) for entry in
                  (x.split(lengths), y.split(lengths), elapsed, w.split(lengths)))
    fit = dict(center_x=center_x, center_y=center_y, scale_x=scale_x, scale_y=scale_y,
               bounds=torch.stack(bounds).amax(dim=0).clamp_min(0.005) * 2.)
    return fit, beta.float(), batch


def fit_variant(method, seed, epochs, beta, batch):
    torch.manual_seed(seed)
    net = ClosureNet(method)
    with torch.no_grad():
        net.skip.weight.copy_(beta[:-1].T)
        net.skip.bias.copy_(beta[-1])
    x, y, dt, weights = batch
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.001)
    for _ in range(epochs if method != "linear" else 0):
        optimizer.zero_grad(set_to_none=True)
        loss = (weights * (net.sequence(x, dt) - y).square()).sum() / OUTPUT
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.)
        optimizer.step()
    with torch.no_grad():
        loss = (weights * (net.sequence(x, dt) - y).square()).sum().item() / OUTPUT
    return net.state_dict(), {"loss": loss, "parameters": sum(p.numel() for p in net.parameters())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=115)
    parser.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    args = parser.parse_args()
    if args.epochs < 1 or args.out.exists():
        parser.error("Provide positive epochs and a new checkpoint path")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    rows = frozen_rows("train_development")
    ids = [case for case, row in rows.items() if not row.get("already_examined_at_72h")]
    cases = load_cases("train_development", include=ids, full=True)
    bundle = {"version": 167, "epochs": args.epochs, "seeds": list(args.seeds),
              "training_cases": {name: case.source["trajectory_sha256"] for name, case in cases.items()},
              "layouts": {}}
    results = {}
    for layout in (0, 1):
        fit, beta, batch = assemble_training(cases, layout)
        results[str(layout)] = {}
        for method in METHODS:
            fit[method] = []
            measurements = []
            for seed in (args.seeds[:1] if method == "linear" else args.seeds):
                state, metrics = fit_variant(method, seed, args.epochs, beta, batch)
                fit[method].append(state)
                measurements.append(dict(seed=seed, **metrics))
                print(f"L{layout} {method} {seed} loss={metrics['loss']:.6g} "
                      f"parameters={metrics['parameters']}", flush=True)
            results[str(layout)][method] = measurements
        bundle["layouts"][str(layout)] = fit
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.out.with_suffix(".tmp")
    torch.save(bundle, temporary)
    temporary.replace(args.out)
    report = {"epochs": args.epochs, "weights_sha256": digest(args.out), "results": results,
              "training_cases": bundle["training_cases"]}
    args.out.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {args.out}", flush=True)


if __name__ == "__main__":
    main()
