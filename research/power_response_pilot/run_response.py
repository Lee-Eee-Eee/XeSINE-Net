"""Compare instantaneous power corrections on the frozen REP900 development splits."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parent
sys.path.insert(0, str(RESEARCH / "sequence_encoder_pilot"))
from run_pilot import Encoder, NativePhysics138, SEEDS, encoder_inputs, fit_ridge, load, sha
import numpy as np
import torch
from torch import nn

INPUT = RESEARCH / "sequence_encoder_pilot" / "input"
ALPHAS = np.logspace(-6, 3, 10)


def local_features(coeff, power):
    dp = (power - 1)[..., None].astype(np.float64)
    iodine, xenon = coeff[..., :6], coeff[..., 6:]
    load_terms = np.concatenate([dp, dp**2], axis=-1)
    additive = np.concatenate([load_terms, xenon], axis=-1)
    mixed = np.concatenate([additive, dp * xenon], axis=-1)
    return dict(load_only=load_terms, additive_xe=additive, mixed_xe=mixed,
                mixed_ix=np.concatenate([mixed, iodine, dp * iodine], axis=-1))


def fit_local(x, y, fit, selection):
    """Ridge with no intercept so equilibrium at full power remains fixed."""
    scale = np.maximum(np.sqrt(np.mean(x[fit]**2, axis=(0, 1))), 1e-8)
    train = (x[fit] / scale).reshape(-1, x.shape[-1])
    target = y[fit].reshape(-1, y.shape[-1])
    u, s, vt = np.linalg.svd(train, full_matrices=False)
    rhs = u.T @ target
    choices = []
    for alpha in ALPHAS:
        weight = vt.T @ ((s / (s*s + alpha))[:, None] * rhs) / scale[:, None]
        errors = x[selection] @ weight - y[selection]
        choices.append((float(np.mean(errors**2)), float(alpha), weight))
    loss, alpha, weight = min(choices, key=lambda item: item[0])
    return dict(weight=weight.tolist(), alpha=alpha, selection_mse=loss)


def prefix_inputs(initial, context):
    masked = np.broadcast_to(context[:, None, :], (len(initial), 12, 25)).copy()
    for hour in range(12):
        masked[:, hour, hour+1:12] = 0
        masked[:, hour, 12+hour+1:24] = 0
    time = np.broadcast_to(np.arange(1, 13, dtype=np.float32)[None, :, None] / 12, (len(initial), 12, 1))
    return np.concatenate([np.broadcast_to(initial[:, None, :], (len(initial), 12, 12)), masked, time], axis=-1)


def prefix_scale(x, center, spread):
    features = ((x - center) / spread).astype(np.float32)
    for hour in range(12):
        features[:, hour, 13+hour:24] = 0
        features[:, hour, 25+hour:36] = 0
    return features


def head_model():
    return nn.Sequential(nn.Linear(38, 64), nn.GELU(), nn.Linear(64, 6))


@torch.no_grad()
def predict_prefix(raw, checkpoint):
    x = prefix_scale(raw, checkpoint["xmean"], checkpoint["xscale"])
    net = head_model()
    net.load_state_dict(checkpoint["weights"])
    return net.eval()(torch.from_numpy(x)).numpy() * checkpoint["yscale"] + checkpoint["ymean"]


def refit_prefix(raw, target, fit, selection, seed):
    center, spread = raw[fit].mean((0, 1)), np.maximum(raw[fit].std((0, 1)), 1e-6)
    mean = target[fit].mean((0, 1))
    scale = float(max(np.sqrt(np.mean((target[fit] - mean)**2)), 1e-6))
    x = torch.from_numpy(prefix_scale(raw, center, spread))
    y = torch.as_tensor((target - mean) / scale, dtype=torch.float32)
    torch.manual_seed(seed + 500)
    net = head_model()
    opt = torch.optim.AdamW(net.parameters(), lr=.002, weight_decay=.01)
    best = float("inf")
    for epoch in range(1, 601):
        net.train()
        opt.zero_grad()
        loss = (net(x[fit]) - y[fit]).square().mean()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        if epoch == 1 or epoch % 25 == 0:
            with torch.no_grad():
                score = float((net.eval()(x[selection]) - y[selection]).square().mean())
            if score < best:
                best, best_epoch = score, epoch
                weights = {k: v.clone() for k, v in net.state_dict().items()}
    return dict(weights=weights, xmean=center, xscale=spread, ymean=mean, yscale=scale,
                selection_standardized_mse=best, epoch=best_epoch)


def correction(q, coeff, basis):
    adjusted = q * np.exp(np.clip(coeff @ basis.T, -3, 3))
    return adjusted * (adjusted.shape[-1] / adjusted.sum(axis=-1, keepdims=True))


@torch.no_grad()
def physical_forecast(model, coeff, layout, end, interval):
    q = np.empty((*end.shape, model.eq_q.shape[-1]), dtype=np.float64)
    states = np.empty((*end.shape, 12), dtype=np.float64)
    for loc in np.unique(layout):
        rows = layout == loc
        scalar = torch.tensor(loc, dtype=torch.long)
        ix = model.inventory(torch.as_tensor(coeff[rows], dtype=torch.float64) * model.coef_scale, scalar)
        future = model.forecast(ix, torch.as_tensor(end[rows], dtype=torch.float64),
                                torch.as_tensor(interval[rows], dtype=torch.float64), scalar)
        q[rows] = future[..., 2, :].numpy()
        states[rows] = (model.encode(future[..., :2, :], scalar) / model.coef_scale).numpy()
    return q, states


@torch.no_grad()
def true_hourly_state(model, field, layout, end):
    q = np.empty_like(field[:, 1:, 2], dtype=np.float64)
    z = np.empty((*field.shape[:2], 12), dtype=np.float64)
    for loc in np.unique(layout):
        keep = layout == loc
        scalar = torch.tensor(loc, dtype=torch.long)
        ix = torch.as_tensor(field[keep, :, :2], dtype=torch.float64)
        p = torch.as_tensor(end[keep], dtype=torch.float64)
        q[keep] = model.closure(ix[:, 1:], p, scalar)[0].numpy()
        z[keep] = (model.encode(ix, scalar) / model.coef_scale).numpy()
    return q, z


def metrics(predictions, truth, ids, groups, ao):
    predictions = np.asarray(predictions, dtype=np.float64)
    assert predictions.ndim == 4 and predictions.shape[1:] == truth.shape
    assert np.isfinite(predictions).all() and np.min(predictions) > 0
    assert np.allclose(predictions.mean(axis=-1), 1., atol=2e-7, rtol=0.)
    err = predictions - truth
    peak = truth.max(axis=-1)
    vectors = {
        "power_l2_percent": 100*np.linalg.norm(err, axis=-1) / np.linalg.norm(truth, axis=-1),
        "peak_error_percent": 100*np.abs(predictions.max(axis=-1) - peak) / peak,
        "max_node_error_percent": 100*np.abs(err).max(axis=-1) / peak,
        "ao_mae_pp": 100*np.abs((predictions @ ao)/predictions.sum(-1) - (truth @ ao)/truth.sum(-1)),
    }
    return dict(metrics={**{k: float(arr.mean()) for k, arr in vectors.items()},
                         "per_group": {str(gr): {k: float(arr[:, groups == gr].mean()) for k, arr in vectors.items()}
                                       for gr in np.unique(groups)},
                         "per_case": {str(cid): {k: float(arr[:, i].mean()) for k, arr in vectors.items()}
                                      for i, cid in enumerate(ids)},
                         "hourly": {k: arr.mean((0, 1)).tolist() for k, arr in vectors.items()},
                         "runs": [{k: float(arr[j].mean()) for k, arr in vectors.items()}
                                  for j in range(len(predictions))]},
                cases=len(ids))


def locked_file(folder, name, hashes):
    path = folder / name
    assert sha(path) == hashes[name], f"frozen SHA mismatch for {path}"
    return torch.load(path, map_location="cpu", weights_only=False), hashes[name]


def archived_assimilation(held, ids):
    baseline = HERE / "input" / "frozen_4dvar_same_case_metrics.json"
    archive = json.loads(baseline.read_text(encoding="utf-8"))["folds"][f"L{held}"]
    names = dict(power_l2_percent="relative_l2_pct", peak_error_percent="peak_value_error_pct",
                 max_node_error_percent="max_node_abs_error_pct", ao_mae_pp="ao_abs_error_pp")

    def convert(row):
        return {name: row[original] for name, original in names.items()}

    results = {}
    for name, label in (("four_d_var", "base"), ("four_d_var_prefix", "mlp_seed_mean"),
                        ("four_d_var_linear", "ridge")):
        row = archive[label]
        assert set(row["cases"]) == set(ids)
        results[name] = dict(cases=len(ids), metrics={**convert(row["mean"]),
                             "per_group": {group: convert(vals) for group, vals in row["groups"].items()},
                             "per_case": {cid: convert(vals["mean"]) for cid, vals in row["cases"].items()},
                             "hourly": {k: np.mean([c["per_hour"][v] for c in row["cases"].values()], axis=0).tolist()
                                        for k, v in names.items()},
                             "runs": [convert(archive[f"mlp_{seed}"]["mean"]) for seed in SEEDS]
                             if label == "mlp_seed_mean" else [convert(row["mean"])]})
    return results


def run_fold(held, output):
    folder = INPUT / f"L{held}"
    data, art, response = (load(folder / f"{name}.npz") for name in ("data", "artifacts", "response"))
    sup_path = folder / "future_supervision.npz"
    sup = load(sup_path)
    hist, context_zero, _, (fit, selection, ev) = encoder_inputs(data, art, held)
    trained = np.r_[fit, selection]
    assert np.array_equal(trained, np.arange(len(trained)))
    for key in ("ids", "group", "layout", "original_index"):
        assert np.array_equal(data[key][trained], sup[key])
    assert np.allclose(sup["true_coeff_standardized"][:, 0], data["curr_standardized"][trained], atol=1e-7)
    assert np.array_equal(sup["fit"], fit) and np.array_equal(sup["selection"], selection)
    model = NativePhysics138(art, response)
    layout, p, interval = (data[k] for k in ("layout", "future_power", "future_interval_power"))
    basis, eq = art["basis_q"], art["eq_q"][layout, None]
    truth_target = sup["target_basis_residual_fixed"]
    assert truth_target.shape == (80, 12, 6)
    state_truth = sup["true_coeff_standardized"]
    oracle_train = local_features(state_truth[:, 1:], p[trained])
    local_models = {name: fit_local(feat, truth_target, fit, selection) for name, feat in oracle_train.items()}
    chosen = min(("mixed_xe", "mixed_ix"), key=lambda name: local_models[name]["selection_mse"])
    w = np.asarray(local_models[chosen]["weight"])
    print(f"L{held} oracle choice {chosen}", flush=True)

    ck_dir = HERE / "input" / f"L{held}" / "frozen"
    frozen = json.loads((RESEARCH / "closeout144" / "frozen_manifest144.json").read_text(encoding="utf-8"))
    hashes = {Path(k).name: v for k, v in frozen["source_sha256"].items()}
    real_ctx = np.column_stack([p, interval, art["context"][layout]])
    idx = ev[layout[ev] == held]
    true_fields = data["fields"][layout[ev] == held]
    true_q = true_fields[:, 1:, 2].astype(np.float64)
    oracle_q, oracle_z = true_hourly_state(model, true_fields, layout[idx], p[idx])
    oracle_f = local_features(oracle_z[:, 1:], p[idx])
    oracle = {"native": [oracle_q], "prefix_frozen": [], "prefix_refit": []}
    oracle.update({name: [correction(oracle_q, oracle_f[name] @ np.asarray(rec["weight"]), basis)]
                   for name, rec in local_models.items()})
    oracle["state_load"] = oracle[chosen]
    ablations = ("load_only", "additive_xe", "mixed_xe")
    e2e = {name: [] for name in ("gru_native", "gru_prefix", "gru_state_load", "gru_state_load_refit",
                                 *(f"gru_{name}" for name in ablations))}
    archive = json.loads((RESEARCH / "closeout144" / "dev_reproduction144.json").read_text(encoding="utf-8"))
    saved = dict(oracle_variants=local_models, chosen_oracle_variant=chosen, prefix_oracle={}, gru_refits={})
    checkpoint_hashes = {}
    for seed in SEEDS:
        code = f"L{held}_gru_physics_{seed}"
        name = f"{code}_noplan_budget1200.pt"
        cp, digest = locked_file(ck_dir, name, hashes)
        checkpoint_hashes[name] = digest
        name = f"{code}_head.pt"
        hc, digest_head = locked_file(ck_dir, name, hashes)
        checkpoint_hashes[name] = digest_head
        assert hc["encoder_checkpoint_sha256"] == digest
        ctx = ((real_ctx - cp["context_mean"]) / cp["context_scale"]).astype(np.float32)
        expected_hist, expected_ctx = frozen_gru_inputs(data, art, cp, ctx)
        assert torch.allclose(hist, expected_hist, rtol=1e-5, atol=1e-6)
        assert torch.allclose(context_zero, expected_ctx, rtol=1e-5, atol=1e-6)
        net = Encoder(7, "gru", 12)
        net.load_state_dict(cp["weights"])
        with torch.no_grad():
            c = net.eval()(expected_hist, expected_ctx).numpy()
        oracle_x = prefix_inputs(state_truth[:, 0].astype(np.float32), ctx[trained])
        oracle_h = refit_prefix(oracle_x, truth_target, fit, selection, seed)
        oracle_eval_x = prefix_inputs(oracle_z[:, 0].astype(np.float32), ctx[idx])
        for key, head in (("prefix_frozen", hc), ("prefix_refit", oracle_h)):
            oracle[key].append(correction(oracle_q, predict_prefix(oracle_eval_x, head), basis))
        saved["prefix_oracle"][str(seed)] = {k: v for k, v in oracle_h.items() if k in ("epoch", "selection_standardized_mse")}
        torch.save(oracle_h, output / f"oracle_prefix_L{held}_{seed}.pt")

        q, z = physical_forecast(model, c, layout, p, interval)
        forecast_features = local_features(z, p)
        fx = forecast_features[chosen]
        e2e["gru_native"].append(q[idx])
        base_float = q[idx].astype(np.float32)
        old = predict_prefix(prefix_inputs(c[idx], ctx[idx]), hc)
        e2e["gru_prefix"].append(correction(base_float, old, basis))
        e2e["gru_state_load"].append(correction(q[idx], fx[idx] @ w, basis))
        for variant in ablations:
            z_delta = forecast_features[variant][idx] @ np.asarray(local_models[variant]["weight"])
            e2e[f"gru_{variant}"].append(correction(q[idx], z_delta, basis))
        y = sup["truth_q_basis_relative_eq"][:, 1:] - np.log(q[trained] / eq[trained]) @ basis
        adapt = fit_local(fx[trained], y, fit, selection)
        saved["gru_refits"][str(seed)] = adapt
        e2e["gru_state_load_refit"].append(correction(q[idx], fx[idx] @ adapt["weight"], basis))
        print(f"L{held} seed {seed}: frozen GRU and corrections scored", flush=True)

    flat = np.column_stack([hist.flatten(1).numpy(), context_zero[:, -1].numpy()]).astype(np.float64)
    ridge, ridge_info = fit_ridge(flat, data["curr_standardized"], fit, selection)
    q, z = physical_forecast(model, ridge(flat[idx]), layout[idx], p[idx], interval[idx])
    e2e["ridge_native"] = [q]
    e2e["ridge_state_load"] = [correction(q, local_features(z, p[idx])[chosen] @ w, basis)]
    def score(rows):
        return metrics(rows, true_q, data["ids"][idx], data["group"][idx], data["ao_weights"])

    oracle_results = {k: score(v) for k, v in oracle.items()}
    e2e_results = {k: score(v) for k, v in e2e.items()}
    check_archive(e2e_results, oracle_results, held, archive)
    e2e_results.update(archived_assimilation(held, data["ids"][idx]))
    return dict(oracle=oracle_results, e2e=e2e_results, fitted=saved, ridge=ridge_info,
                frozen_checkpoint_hashes=checkpoint_hashes, supervision_sha256=sha(sup_path),
                evaluation_cases=data["ids"][idx].tolist())


def frozen_gru_inputs(data, art, cp, ctx):
    lay = data["layout"]
    t = np.broadcast_to(np.linspace(-8, 0, 17), (len(lay), 17))
    dt = np.broadcast_to(np.r_[0., np.full(16, .5)], t.shape)
    x = np.concatenate([data["obs"], (data["boron"]-art["eq_boron"][lay, None])[..., None],
                        data["power"][..., None], t[..., None], dt[..., None]], axis=-1)
    c = ctx.copy()
    c[:, :24] = 0
    return torch.as_tensor((x - cp["history_mean"]) / cp["history_scale"], dtype=torch.float32), torch.from_numpy(c)


def check_archive(e2e, oracle, held, archive):
    pilot = json.loads((RESEARCH / "sequence_encoder_pilot" / "results.json").read_text(encoding="utf-8"))["folds"][str(held)]
    expect_q = pilot["true_hourly_state_diagnostic"]["future_percent"][2]
    assert abs(oracle["native"]["metrics"]["power_l2_percent"] - expect_q) < 1e-8
    expect_ridge = pilot["models"]["ridge_same_rollout"][0]["evaluation"]["held"]["future_percent"][2]
    assert abs(e2e["ridge_native"]["metrics"]["power_l2_percent"] - expect_ridge) < 1e-8
    ref = archive["folds"][str(held)]["scores"]
    for seed, item, base in zip(SEEDS, e2e["gru_prefix"]["metrics"]["runs"], e2e["gru_native"]["metrics"]["runs"]):
        for tag, model in (("mlp", item), ("base", base)):
            prior = ref[f"gru_physics_{seed}_{tag}"]["held"]
            assert abs(model["power_l2_percent"] - prior["future_percent"][2]) < 3e-5
            assert abs(model["ao_mae_pp"] - prior["ao_mae_pp"]) < 3e-5


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "results.json")
    options = parser.parse_args()
    torch.set_num_threads(1)
    path = options.output.resolve()
    if path.exists():
        raise FileExistsError(path)
    checkpoints = HERE / "fit"
    checkpoints.mkdir(exist_ok=True)
    result = dict(source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  seeds=SEEDS, external_test_used=False, folds={})
    for held in (0, 1):
        result["folds"][str(held)] = run_fold(held, checkpoints)
        temp = path.with_suffix(".partial.json")
        temp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(f"L{held} complete", flush=True)
    temp.replace(path)


if __name__ == "__main__":
    main()
