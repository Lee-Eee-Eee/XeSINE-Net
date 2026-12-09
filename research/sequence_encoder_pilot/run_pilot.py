"""Development-only comparison of history encoders with one frozen physical rollout."""

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
import numpy as np
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parent
sys.path[:0] = [str(RESEARCH / name) for name in ("sensor_physics137", "rep900_factorial113")]
from common137 import load, metrics, sha
from model138 import NativePhysics138
from networks137 import Encoder

SEEDS = (13711, 13729, 13747)
ALPHAS = np.logspace(-8, 2, 11)


class AttentionEncoder(nn.Module):
    """Read the history at its final token, then estimate the current state."""

    def __init__(self):
        super().__init__()
        self.embed = nn.Linear(7, 40)
        self.position = nn.Parameter(torch.empty(17, 40))
        nn.init.normal_(self.position, std=0.02)
        self.attention = nn.TransformerEncoderLayer(
            d_model=40, nhead=4, dim_feedforward=80, dropout=0.0,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.final_norm = nn.LayerNorm(40)
        self.readout = nn.Sequential(nn.Linear(65, 64), nn.GELU(), nn.Linear(64, 12))

    def forward(self, history, context):
        tokens = self.attention(self.embed(history) + self.position)
        last = self.final_norm(tokens[:, -1])
        return self.readout(torch.cat([last, context], dim=-1))


def fit_encoder(kind, history, context, target, fit, selection, seed, epochs):
    torch.manual_seed(seed)
    net = AttentionEncoder() if kind == "transformer" else Encoder(7, kind, 12)
    optim = torch.optim.AdamW(net.parameters(), lr=0.003)
    x_fit, c_fit, y_fit = history[fit], context[fit], target[fit]
    x_val, c_val, y_val = history[selection], context[selection], target[selection]
    best_loss = float("inf")
    start = time.perf_counter()
    for epoch in range(1, epochs + 1):
        net.train()
        optim.zero_grad()
        loss = (net(x_fit, c_fit) - y_fit).square().mean()
        if not torch.isfinite(loss):
            raise FloatingPointError(f"{kind} {seed} epoch {epoch}")
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        optim.step()
        net.eval()
        with torch.no_grad():
            val = float((net(x_val, c_val) - y_val).square().mean())
        if val < best_loss:
            best_loss, best_epoch = val, epoch
            best_weights = {key: value.detach().clone() for key, value in net.state_dict().items()}
    net.load_state_dict(best_weights)
    return net, {
        "seed": seed, "best_epoch": best_epoch, "selection_mse": best_loss,
        "training_seconds": time.perf_counter() - start,
        "parameters": sum(p.numel() for p in net.parameters()),
    }


def fit_ridge(x, y, fit, selection):
    start = time.perf_counter()
    offset_x = x[fit].mean(axis=0)
    offset_y = y[fit].mean(axis=0)
    u, s, vt = np.linalg.svd(x[fit] - offset_x, full_matrices=False)
    rhs = u.T @ (y[fit] - offset_y)
    candidates = []
    for alpha in ALPHAS:
        weight = vt.T @ ((s / (s**2 + alpha))[:, None] * rhs)
        error = (x[selection] - offset_x) @ weight + offset_y - y[selection]
        candidates.append((float(np.mean(error**2)), alpha, weight))
    loss, alpha, weight = min(candidates, key=lambda row: row[0])
    return (lambda z: (z - offset_x) @ weight + offset_y), {
        "alpha": float(alpha), "selection_mse": loss,
        "training_seconds": time.perf_counter() - start,
    }


def encoder_inputs(data, art, held):
    ids, group, layout = (data[key] for key in ("ids", "group", "layout"))
    fit, val, ev = (data[key] for key in ("fit", "selection", "evaluation"))
    partitions = (fit, val, ev)
    assert len(set(ids)) == 104 and set(np.concatenate(partitions)) == set(range(104))
    assert [len(p) for p in partitions] == [64, 16, 24]
    assert len(set(group)) == sum(len(set(group[p])) for p in partitions) == 24
    assert not any(str(cid).startswith(("N06", "N07")) for cid in ids)
    assert not np.any(layout[fit] == held) and sum(layout[ev] == held) == 8
    assert data["obs"].shape == (len(ids), 17, 3)
    time_grid = np.broadcast_to(np.linspace(-8, 0, 17), (len(ids), 17))
    time_step = np.broadcast_to(np.r_[0., np.full(16, .5)], time_grid.shape)
    history = np.concatenate([
        data["obs"], (data["boron"] - art["eq_boron"][layout, None])[..., None],
        data["power"][..., None], time_grid[..., None], time_step[..., None],
    ], axis=-1)
    center = history[fit].mean(axis=(0, 1))
    spread = np.maximum(history[fit].std(axis=(0, 1)), 1e-7)
    x = torch.as_tensor((history - center) / spread, dtype=torch.float32)
    context = art["context"][layout]
    context = (context - context[fit].mean()) / max(context[fit].std(), 1e-7)
    c = torch.zeros((len(ids), 25), dtype=torch.float32)
    c[:, -1] = torch.as_tensor(context)
    y = torch.as_tensor(data["curr_standardized"], dtype=torch.float32)
    assert y.shape == (104, 12)
    assert np.allclose(data["current"] / art["coef_scale"], y.numpy(), atol=1e-6)
    return x, c, y, partitions


def fit_fold(held, input_dir, epochs, cache):
    training_path = input_dir / f"L{held}" / "training_data.npz"
    data = load(training_path)
    x, c, y, (fit, val, _) = encoder_inputs(data, data, held)
    models = {}
    for kind in ("transformer", "gru", "cfc"):
        models[kind] = []
        for seed in SEEDS:
            net, record = fit_encoder(kind, x, c, y, fit, val, seed, epochs)
            models[kind].append(dict(weights=net.state_dict(), record=record))
            print(f"L{held} {kind} seed={seed} selected={record['best_epoch']} "
                  f"val={record['selection_mse']:.6g}", flush=True)
    torch.save(dict(epochs=epochs, training_sha256=sha(training_path), models=models), cache)


def run_fold(held, input_dir, epochs, cache):
    folder = input_dir / f"L{held}"
    data, art, response, fit_data = (load(folder / f"{key}.npz")
                                    for key in ("data", "artifacts", "response", "training_data"))
    x, c, y, partitions = encoder_inputs(data, art, held)
    fit_x, fit_c, fit_y, _ = encoder_inputs(fit_data, fit_data, held)
    assert np.array_equal(data["ids"], fit_data["ids"])
    assert torch.equal(x, fit_x) and torch.equal(c, fit_c) and torch.equal(y, fit_y)
    ids, group, layout = (data[key] for key in ("ids", "group", "layout"))
    fit, val, ev = partitions
    assert data["fields"].shape == (len(ev), 13, 3, 4553)
    model = NativePhysics138(art, response)
    truth = data["fields"].astype(np.float64)
    held_mask = layout[ev] == held

    def score(predictions):
        result = metrics(predictions, truth, ids[ev], group[ev], layout[ev], held, data["ao_weights"])
        q, ref = predictions[:, 1:, 2], truth[:, 1:, 2]
        peak = ref.max(axis=-1)
        peak_error = 100 * np.abs(q.max(axis=-1) - peak) / peak
        max_node_error = 100 * np.max(np.abs(q - ref), axis=-1) / peak
        for i, row in enumerate(result["per_case"]):
            row["peak_power_percent"] = float(peak_error[i].mean())
            row["max_node_power_percent"] = float(max_node_error[i].mean())
        for role, mask in [("held", held_mask), ("all", np.ones(len(ev), bool)), ("other", ~held_mask)]:
            result[role]["peak_power_percent"] = float(peak_error[mask].mean())
            result[role]["max_node_power_percent"] = float(max_node_error[mask].mean())
        assert result["finite"] and result["positive"]
        return result

    @torch.no_grad()
    def rollout(coeff, indices):
        loc = torch.as_tensor(layout[indices], dtype=torch.long)
        ix = model.inventory(torch.as_tensor(coeff, dtype=torch.float64) * model.coef_scale, loc)
        p = torch.as_tensor(data["power"][indices, -1], dtype=torch.float64)
        q, _, _, _ = model.closure(ix, p, loc)
        current = torch.cat([ix, q[:, None]], dim=1)
        future = model.forecast(ix, torch.as_tensor(data["future_power"][indices], dtype=torch.float64),
                               torch.as_tensor(data["future_interval_power"][indices], dtype=torch.float64), loc)
        return torch.cat([current[:, None], future], dim=1).numpy()

    def evaluate(predict, record):
        coeff = predict(ev)
        record["evaluation"] = score(rollout(coeff, ev))
        one = ev[held_mask][:1]
        rollout(predict(one), one)
        start = time.perf_counter()
        for _ in range(30):
            predict(one)
        record["encoder_ms_single_cpu"] = 1000 * (time.perf_counter() - start) / 30
        start = time.perf_counter()
        for _ in range(5):
            rollout(predict(one), one)
        record["total_ms_single_cpu"] = 1000 * (time.perf_counter() - start) / 5
        return record

    models = {}
    saved = torch.load(cache, map_location="cpu", weights_only=True)
    assert saved["epochs"] == epochs and saved["training_sha256"] == sha(folder / "training_data.npz")
    for kind, entries in saved["models"].items():
        rows = []
        for entry in entries:
            net = AttentionEncoder() if kind == "transformer" else Encoder(7, kind, 12)
            net.load_state_dict(entry["weights"])
            net.eval()
            record = entry["record"]

            @torch.no_grad()
            def predict(indices):
                return net(x[indices], c[indices]).numpy()

            rows.append(evaluate(predict, record))
            print(f"L{held} {kind} {record['seed']} {record['evaluation']['held']['future_percent']}", flush=True)
        models[kind] = rows
    flat = np.column_stack([x.flatten(1).numpy(), c[:, -1].numpy()]).astype(np.float64)
    ridge, record = fit_ridge(flat, data["curr_standardized"], fit, val)
    models["ridge_same_rollout"] = [evaluate(lambda indices: ridge(flat[indices]), record)]
    models["projected_true_initial_diagnostic"] = [dict(evaluation=score(rollout(y[ev].numpy(), ev)))]

    # Supplying true I/X at each forecast hour isolates instantaneous closure error.
    with torch.no_grad():
        ix = torch.as_tensor(truth[:, :, :2])
        operating_power = np.column_stack([data["power"][ev, -1], data["future_power"][ev]])
        q, _, _, _ = model.closure(ix, torch.as_tensor(operating_power),
                                   torch.as_tensor(layout[ev, None]).expand(-1, 13))
    instant_diagnostic = score(np.concatenate([truth[:, :, :2], q[:, :, None].numpy()], axis=2))

    archive = json.loads((RESEARCH / "training_control142" / "evaluation142.json").read_text(encoding="utf-8"))
    archived = archive["folds"][str(held)]
    archived_rows = next(iter(archived["models"].values()))["300"]["per_case"]
    assert {str(cid) for cid in ids[ev]} == {row["id"] for row in archived_rows}
    budget_check = {}
    for kind in ("gru", "cfc"):
        prior = [archived["models"][f"L{held}_{kind}_physics_{seed}_noplan"] for seed in SEEDS]
        budget_check[kind] = {
            "archive_1200_future_percent": np.mean([m["1200"]["held"]["future_percent"] for m in prior], axis=0).tolist(),
            "local_vs_archive_300_future_max_gap": float(np.max(np.abs(
                np.asarray([row["evaluation"]["held"]["future_percent"] for row in models[kind]]) -
                np.asarray([row["300"]["held"]["future_percent"] for row in prior])))),
        }
    return {
        "files_sha256": {path.name: sha(path) for path in sorted(folder.glob("*.npz"))},
        "ids_by_role": {role: ids[idx].tolist() for role, idx in zip(("fit", "selection", "evaluation"), partitions)},
        "models": models, "true_hourly_state_diagnostic": instant_diagnostic["held"], "budget_check": budget_check,
        "archived_full_pipeline_references": {key: archived[key] for key in ("assimilation_reference", "ridge_reference")},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=HERE / "input")
    parser.add_argument("--output", type=Path, default=HERE / "results.json")
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--held", type=int, choices=(0, 1), nargs="+", default=[0, 1])
    parser.add_argument("--stage", choices=("all", "fit", "evaluate"), default="all")
    args = parser.parse_args()
    if args.epochs < 1 or args.output.exists():
        parser.error("epochs must be positive and output must be a new file")
    torch.set_num_threads(1)
    results = {
        "test_used": False, "epochs": args.epochs, "seeds": SEEDS, "torch": torch.__version__,
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "folds": {},
    }
    for held in args.held:
        cache = args.output.parent / f"weights_L{held}_{args.epochs}.pt"
        if args.stage in ("all", "fit"):
            if cache.exists():
                raise FileExistsError(cache)
            fit_fold(held, args.input, args.epochs, cache)
        if args.stage == "fit":
            continue
        results["folds"][str(held)] = run_fold(held, args.input, args.epochs, cache)
        temp = args.output.with_suffix(".tmp")
        temp.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        temp.replace(args.output)


if __name__ == "__main__":
    main()
