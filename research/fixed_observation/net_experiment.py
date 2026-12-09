"""Refit the existing GRU on nested fixed layouts and reuse the physical rollout."""
import argparse
import json
from time import perf_counter

from datasets import BUDGETS, CHANNELS, HERE, input_features, load_fold, sources
from run import Encoder, SEEDS, forecast, metrics, sha, write_json
import numpy as np
import torch
from torch import nn

EPOCHS = 1200


def fit(train, art, budget, seed):
    x, ctx = input_features(train, train, art, budget)
    y = torch.as_tensor(train["target"], dtype=torch.float32)
    fi, sel = train["fit"], train["selection"]
    xf, cf, yf = x[fi], ctx[fi], y[fi]
    xs, cs, ys = x[sel], ctx[sel], y[sel]
    torch.manual_seed(seed)
    net = Encoder(x.shape[-1], "gru", 12)
    optimizer = torch.optim.AdamW(net.parameters(), lr=.003)
    best_loss, epoch_best, weights = float("inf"), None, None
    begin = perf_counter()
    for epoch in range(1, EPOCHS + 1):
        net.train()
        optimizer.zero_grad()
        loss = (net(xf, cf) - yf).square().mean()
        if not torch.isfinite(loss):
            raise FloatingPointError(f"nonfinite GRU loss, channels {budget}, seed {seed}, epoch {epoch}")
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        net.eval()
        with torch.no_grad():
            validation_loss = float((net(xs, cs) - ys).square().mean())
        if validation_loss < best_loss:
            best_loss, epoch_best = validation_loss, epoch
            weights = {k: v.detach().clone() for k, v in net.state_dict().items()}
    if weights is None:
        raise ValueError("No finite validation checkpoint")
    return weights, dict(epoch=epoch_best, validation_coordinate_mse=best_loss,
                         training_seconds=perf_counter()-begin,
                         parameters=sum(p.numel() for p in net.parameters()))


def inventory_metrics(initial, fields, truth, ids):
    err0 = 100*np.linalg.norm(initial-truth["initial"], axis=-1)/np.linalg.norm(truth["initial"], axis=-1)
    err = 100*np.linalg.norm(fields-truth["ix"], axis=-1)/np.linalg.norm(truth["ix"], axis=-1)
    return dict(initial_mean=err0.mean((0, 1)).tolist(), future_mean=err.mean((0, 1, 2)).tolist(),
                initial_per_case={cid: err0[:, i].mean(0).tolist() for i, cid in enumerate(ids)},
                future_per_case={cid: err[:, i].mean((0, 1)).tolist() for i, cid in enumerate(ids)},
                initial_by_seed=err0.mean(1).tolist(), future_by_seed=err.mean((1, 2)).tolist())


def run_fold(held, score_only):
    dst = HERE / "results" / f"L{held}"
    dst.mkdir(parents=True, exist_ok=True)
    weights_path, record_path = dst / "gru_weights.pt", dst / "gru_fit.json"
    if not score_only:
        art, _, train, cohort, _, _, _ = load_fold(held, include_truth=False)
        fitted, records = {}, {}
        for budget in BUDGETS:
            fitted[budget], records[str(budget)] = {}, {}
            for seed in SEEDS:
                weights, info = fit(train, art, budget, seed)
                fitted[budget][seed] = weights
                records[str(budget)][str(seed)] = info
                print(f"L{held} {budget} channels seed {seed} {info}", flush=True)
        torch.save(fitted, weights_path)
        write_json(record_path, dict(channels=list(CHANNELS), budgets=list(BUDGETS), seeds=list(SEEDS),
                                     fit_ids=train["ids"][train["fit"]].tolist(),
                                     validation_ids=train["ids"][train["selection"]].tolist(),
                                     archive_cases=cohort["archive"]["ids"].tolist(),
                                     variable_cases=cohort["variable"]["ids"].tolist(),
                                     epochs=EPOCHS, weight_sha256=sha(weights_path), per_budget=records))
    info = json.loads(record_path.read_text(encoding="utf-8"))
    assert sha(weights_path) == info["weight_sha256"]
    art, model, train, cohort, truths, _, ao = load_fold(held)
    fitted = torch.load(weights_path, map_location="cpu", weights_only=True)
    scores, exported_coef = {}, {}
    for name, cases in cohort.items():
        scores[name] = {}
        truth = truths[name]
        for budget in BUDGETS:
            x, ctx = input_features(train, cases, art, budget)
            outputs, states, coords, elapsed = [], [], [], []
            for seed in SEEDS:
                net = Encoder(x.shape[-1], "gru", 12).eval()
                net.load_state_dict(fitted[budget][seed])
                begin = perf_counter()
                with torch.no_grad():
                    coeff = net(x, ctx).numpy()
                ix, future = forecast(model, cases, coeff=coeff)
                elapsed.append((perf_counter()-begin)/len(coeff))
                outputs.append(future)
                states.append(ix)
                coords.append(coeff)
            ids, group = cases["ids"], cases["group"]
            fields = np.asarray(outputs)
            power = metrics(fields[:, :, :, 2], truth["q"], ids, group, ao)["metrics"]
            isotope = inventory_metrics(np.asarray(states), fields[:, :, :, :2], truth, ids)
            scores[name][str(budget)] = dict(power=power, isotope=isotope, seconds_per_case=elapsed)
            exported_coef[f"{name}_budget{budget}"] = np.asarray(coords)
            print(f"L{held} {name} {budget} channels q {power['power_l2_percent']:.4f} %", flush=True)
        exported_coef[f"{name}_ids"] = cases["ids"]
    np.savez_compressed(dst / "gru_estimated_coordinates.npz", **exported_coef)
    write_json(dst / "gru_score.json", dict(input_hashes=sources(), weight_sha256=info["weight_sha256"],
                                           score=scores, labels_used_only_to_score=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layout", type=int, nargs="+", default=[0, 1], choices=(0, 1))
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    for loc in args.layout:
        run_fold(loc, args.score_only)
