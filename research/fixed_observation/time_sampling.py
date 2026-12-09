"""Compare time-gap-aware GRU and CfC on identical archived, thinned histories."""
import argparse
import itertools
from time import perf_counter

from datasets import HERE, input_features, load_fold, sources
from model_factorial113 import TimeCell
from net_experiment import inventory_metrics
from run import SEEDS, forecast, metrics, sha, write_json
from run_pilot import fit_ridge
import numpy as np
import torch
from torch import nn

REGULAR = (0, 2, 4, 6, 8, 10, 12, 14, 16)
TEST = {
    "regular": (REGULAR,),
    "irregular": ((0, 1, 3, 4, 6, 10, 12, 15, 16), (0, 2, 3, 5, 8, 9, 13, 14, 16)),
    "gap3h": ((0, 1, 3, 4, 5, 11, 13, 15, 16), (0, 2, 4, 5, 11, 12, 14, 15, 16)),
}
VAL = (REGULAR, (0, 2, 3, 5, 7, 11, 13, 14, 16), (0, 3, 4, 7, 8, 10, 13, 15, 16))
EPOCHS = 600
CHECK_EVERY = 5


class GapEncoder(nn.Module):
    """Use the same physical output and 64-state readout for both cells."""
    def __init__(self, kind):
        super().__init__()
        self.cell = TimeCell(kind, 7, 64, cfc_width=42)
        self.head = nn.Sequential(nn.Linear(89, 64), nn.GELU(), nn.Linear(64, 12))

    def forward(self, x, context, dt):
        h = x.new_zeros((len(x), 64))
        for j in range(x.shape[1]):
            h = self.cell(x[:, j], h, dt[:, j])
        return self.head(torch.cat([h, context], dim=-1))


def sample_pool():
    held = set(VAL) | {s for scenarios in TEST.values() for s in scenarios}
    candidates = ((0, *mask, 16) for mask in itertools.combinations(range(1, 16), 7))
    return np.array([mask for mask in candidates if mask not in held and max(np.diff(mask)) <= 4])


def thin(history, mask):
    indices = np.asarray(mask)
    assert indices.shape[-1] == 9 and np.all(indices[..., 0] == 0) and np.all(indices[..., -1] == 16)
    assert (np.diff(indices, axis=-1) > 0).all()
    assert indices.ndim == 1 or indices.shape == (len(history), 9)
    indices = np.broadcast_to(indices, (len(history), 9)).copy()
    dt = np.diff(indices, axis=-1, prepend=0) * .5
    taken = history[torch.arange(len(history))[:, None], torch.from_numpy(indices)].clone()
    # Both receive the same dimensionless time-gap feature, with scale fixed
    # in hours. The CfC gate also receives that exact duration in raw hours.
    taken[..., -1] = torch.as_tensor(dt / 2., dtype=taken.dtype)
    return taken, torch.as_tensor(dt, dtype=history.dtype)


def design(x, context):
    return np.column_stack([x.flatten(1).numpy(), context[:, -1].numpy()]).astype(np.float64)


def fit_model(kind, x, context, y, fi, sel, pool, seed, epochs):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed + 1100)
    net = GapEncoder(kind)
    optimizer = torch.optim.AdamW(net.parameters(), lr=.003)
    best, epoch_best, weights = float("inf"), None, None
    val = [thin(x[sel], ids) for ids in VAL]
    cx = context[fi]
    cy = context[sel].repeat(len(val), 1)
    vx = torch.cat([value[0] for value in val])
    vd = torch.cat([value[1] for value in val])
    vy = y[sel].repeat(len(val), 1)
    started = perf_counter()
    for epoch in range(1, epochs + 1):
        rows = pool[rng.integers(len(pool), size=len(fi))].copy()
        rows[rng.choice(len(fi), size=len(fi)//3, replace=False)] = REGULAR
        tx, td = thin(x[fi], rows)
        net.train()
        optimizer.zero_grad()
        loss = (net(tx, cx, td) - y[fi]).square().mean()
        if not torch.isfinite(loss):
            raise FloatingPointError(f"{kind}: nonfinite loss at epoch {epoch}")
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        if epoch == 1 or epoch % CHECK_EVERY == 0 or epoch == epochs:
            net.eval()
            with torch.no_grad():
                error = float((net(vx, cy, vd) - vy).square().mean())
            if error < best:
                best, epoch_best = error, epoch
                weights = {k: v.detach().clone() for k, v in net.state_dict().items()}
    assert weights is not None
    net.load_state_dict(weights)
    return net, dict(epoch=epoch_best, validation_coordinate_mse=best,
                     parameters=sum(p.numel() for p in net.parameters()), elapsed=perf_counter()-started)


def fit_linear(x, c, y, fi, sel, pool):
    rng = np.random.default_rng(812)
    masks = [REGULAR]*16 + [pool[k] for k in rng.choice(len(pool), 32, replace=False)]
    design_fit = [design(thin(x[fi], choice)[0], c[fi]) for choice in masks]
    design_val = [design(thin(x[sel], choice)[0], c[sel]) for choice in VAL]
    xfit, xval = np.concatenate(design_fit), np.concatenate(design_val)
    yall = np.concatenate([np.tile(y[fi].numpy(), (len(masks), 1)), np.tile(y[sel].numpy(), (len(VAL), 1))])
    return fit_ridge(np.concatenate([xfit, xval]), yall, np.arange(len(xfit)),
                     len(xfit) + np.arange(len(xval)))


@torch.no_grad()
def score(model, cohort, truth, history, context, nets, ridge, masks, ao):
    fields, states, times = {k: [] for k in (*nets, "ridge")}, {}, {}
    for key in fields:
        states[key], times[key] = [], []
    for mask in masks:
        x, dt = thin(history, mask)
        assert x.shape[1] == 9 and torch.allclose(dt.sum(-1), torch.full((len(x),), 8.))
        for name, candidates in list(nets.items()) + [("ridge", [ridge])]:
            for net in candidates:
                start = perf_counter()
                coeff = net(x, context, dt).numpy() if name != "ridge" else net(design(x, context))
                times[name].append((perf_counter() - start)/len(x))
                initial, full = forecast(model, cohort, coeff=coeff)
                states[name].append(initial)
                fields[name].append(full)
    result = {}
    ids, groups = cohort["ids"], cohort["group"]
    for kind, scans in fields.items():
        values = np.stack(scans)
        q = metrics(values[:, :, :, 2], truth["q"], ids, groups, ao)["metrics"]
        result[kind] = dict(power=q, isotope=inventory_metrics(np.array(states[kind]), values[:, :, :, :2], truth, ids),
                            seconds_encoder_per_case=times[kind],
                            coordinate_runs=len(scans))
    return result


def run_fold(held, epochs):
    art, model, train, _, _, _, _ = load_fold(held, include_truth=False)
    h10, ctx = input_features(train, train, art, 3)
    inputs = [0, 1, 2, 6, 7, 8, 9]
    hist = h10[..., inputs]
    target = torch.as_tensor(train["target"], dtype=torch.float32)
    fi, sel = train["fit"], train["selection"]
    pool = sample_pool()
    dst = HERE / "results" / "time_sampling"
    if epochs != EPOCHS:
        dst = dst / f"epochs{epochs}"
    dst.mkdir(parents=True, exist_ok=True)
    nets, record = {}, {}
    for kind in ("gru_dt", "cfc"):
        cell = "gru" if kind == "gru_dt" else "cfc"
        nets[kind], record[kind] = [], []
        for seed in SEEDS:
            net, info = fit_model(cell, hist, ctx, target, fi, sel, pool, seed, epochs)
            nets[kind].append(net.eval())
            record[kind].append(dict(seed=seed, **info))
            print(f"L{held} {kind} {seed} {info}", flush=True)
    linear, record["ridge"] = fit_linear(hist, ctx, target, fi, sel, pool)
    checkpoint = dst / f"L{held}_weights.pt"
    torch.save({kind: [net.state_dict() for net in runs] for kind, runs in nets.items()}, checkpoint)
    write_json(dst / f"L{held}_fit.json",
               dict(fit_ids=train["ids"][fi].tolist(), selection_ids=train["ids"][sel].tolist(),
                    epochs=epochs, patterns_fitting_pool=len(pool), weights_sha256=sha(checkpoint), fits=record))
    _, _, _, cohorts, truth, _, ao = load_fold(held)
    results = {}
    for name, data in cohorts.items():
        hh, cc = input_features(train, data, art, 3)
        results[name] = {scenario: score(model, data, truth[name], hh[..., inputs], cc, nets, linear, masks, ao)
                         for scenario, masks in TEST.items()}
        print(held, name, {k: {m: v["power"]["power_l2_percent"] for m, v in w.items()}
                           for k, w in results[name].items()}, flush=True)
    write_json(dst / f"L{held}_score.json",
               dict(sources=sources(), weight_sha256=sha(checkpoint), validation_masks=VAL, test_masks=TEST,
                    test_labels_used_for_score_only=True, results=results))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--layout", type=int, choices=(0, 1), nargs="+", default=[0, 1])
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    args = ap.parse_args()
    if args.epochs <= 0:
        ap.error("--epochs must be positive")
    torch.set_num_threads(1)
    for held in args.layout:
        run_fold(held, args.epochs)
