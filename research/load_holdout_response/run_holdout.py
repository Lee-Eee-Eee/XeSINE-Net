"""Select the Xe/load correction across layouts, seal forecasts, then score."""
import argparse
import itertools
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parent
sys.path.insert(0, str(RESEARCH / "power_response_pilot"))
from run_response import (INPUT as DEV, Encoder, NativePhysics138, SEEDS, correction,
                          encoder_inputs, fit_ridge, frozen_gru_inputs, load, local_features,
                          locked_file, metrics, physical_forecast, predict_prefix, prefix_inputs, sha)
import numpy as np
import torch

MAIN_METRICS = ("power_l2_percent", "peak_error_percent", "max_node_error_percent")
VARIANTS = ("additive_xe", "mixed_xe")
PENALTIES = (.01, 1., 100.)
STRENGTHS = (.5, 1.)
SEAL = HERE / "selection.json"
PREDICTION_SEAL = HERE / "prediction_manifest.json"
ARTIFACTS = ("artifacts.npz", "response.npz", "future_supervision.npz", "data.npz")


def save_json(path, result):
    if path.exists():
        raise FileExistsError(path)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def folder(held):
    return HERE / "input" / f"L{held}"


def source_hashes(held):
    paths = [DEV / f"L{held}" / name for name in ARTIFACTS]
    paths += [p for p in sorted((RESEARCH / "power_response_pilot" / "input" / f"L{held}" / "frozen").glob("*.pt"))]
    paths += [RESEARCH / "power_response_pilot" / "run_response.py", RESEARCH / "sensor_physics137" / "model138.py",
              RESEARCH / "sensor_physics137" / "model137.py", folder(held) / "selection_power.npz"]
    return {p.relative_to(RESEARCH).as_posix(): sha(p) for p in paths}


def checkpoint_pairs(held):
    manifest = json.loads((RESEARCH / "closeout144" / "frozen_manifest144.json").read_text(encoding="utf-8"))
    hashes = {Path(p).name: value for p, value in manifest["source_sha256"].items()}
    frozen = RESEARCH / "power_response_pilot" / "input" / f"L{held}" / "frozen"
    for seed in SEEDS:
        tag = f"L{held}_gru_physics_{seed}"
        encoder, enc_hash = locked_file(frozen, tag+"_noplan_budget1200.pt", hashes)
        head, _ = locked_file(frozen, tag+"_head.pt", hashes)
        assert enc_hash == head["encoder_checkpoint_sha256"]
        yield encoder, head


def dev_data(held):
    path = DEV / f"L{held}"
    a, response, s, data = [load(path / name) for name in ARTIFACTS]
    assert np.array_equal(s["ids"], data["ids"][:80])
    assert np.array_equal(s["end_power"], data["future_power"][:80])
    assert not np.any(s["layout"] == held)
    model = NativePhysics138(a, response)
    return a, model, s, data


def feature_fit(x, y, penalty):
    scale = np.maximum(np.sqrt(np.mean(x**2, axis=(0, 1))), 1e-8)
    x = (x / scale).reshape(-1, x.shape[-1])
    y = y.reshape(-1, y.shape[-1])
    coef = np.linalg.solve(x.T @ x + penalty * np.eye(x.shape[1]), x.T @ y)
    return coef / scale[:, None]


@torch.no_grad()
def gru_predictions(held, data, a, model):
    p, ip, lay = (data[k] for k in ("future_power", "future_interval_power", "layout"))
    context = np.column_stack([p, ip, a["context"][lay]])
    native, prefix, states = [], [], []
    for cp, head in checkpoint_pairs(held):
        ctx = ((context - cp["context_mean"]) / cp["context_scale"]).astype(np.float32)
        x, c = frozen_gru_inputs(data, a, cp, ctx)
        net = Encoder(7, "gru", 12)
        net.load_state_dict(cp["weights"])
        initial = net.eval()(x, c).numpy()
        q, state = physical_forecast(model, initial, lay, p, ip)
        old = predict_prefix(prefix_inputs(initial, ctx), head)
        native.append(q)
        prefix.append(correction(q.astype(np.float32), old, a["basis_q"]))
        states.append(local_features(state, p))
    return np.asarray(native), np.asarray(prefix), states


def subset(data, idx):
    keys = ("obs", "boron", "power", "future_power", "future_interval_power", "layout", "ids", "group")
    return {key: data[key][idx] for key in keys}


def score(pred, q, data, ao):
    return metrics(pred, q, data["ids"], data["group"], ao)["metrics"]


def select_fold(held):
    a, model, sup, data = dev_data(held)
    fit, val = sup["fit"], sup["selection"]
    val_labels = load(folder(held) / "selection_power.npz")
    val_data = subset(data, val)
    for k in ("ids", "group", "layout"):
        assert np.array_equal(val_labels[k], val_data[k])
    assert val_labels["q"].shape == (16, 12, 4553)
    assert not set(sup["group"][fit]) & set(sup["group"][val])
    native, prefix, states = gru_predictions(held, val_data, a, model)
    true = local_features(sup["true_coeff_standardized"][:, 1:], sup["end_power"])
    y = sup["target_basis_residual_fixed"]
    criterion = []
    comparisons = []
    for source, target in itertools.permutations(sorted(set(sup["layout"])), 2):
        fit_index = fit[sup["layout"][fit] == source]
        mask = val_data["layout"] == target
        assert len(fit_index) == 32 and sum(mask) == 8
        labels = val_labels["q"][mask].astype(np.float64)
        inner = subset(val_data, mask)
        old_metrics = score(prefix[:, mask], labels, inner, data["ao_weights"])
        comparisons.append((fit_index, mask, labels, inner, old_metrics))

    for variant, penalty, strength in itertools.product(VARIANTS, PENALTIES, STRENGTHS):
        inner_results = []
        for train, mask, labels, inner, old in comparisons:
            w = feature_fit(true[variant][train], y[train], penalty) * strength
            forecast = [correction(n[mask], features[variant][mask] @ w, a["basis_q"])
                        for n, features in zip(native, states)]
            obtained = score(forecast, labels, inner, data["ao_weights"])
            inner_results.append(dict(train_layout=int(sup["layout"][train[0]]),
                                      validation_layout=int(inner["layout"][0]),
                                      train_groups=sorted(set(sup["group"][train])),
                                      validation_groups=sorted(set(inner["group"])),
                                      metrics={k: obtained[k] for k in MAIN_METRICS},
                                      old={k: old[k] for k in MAIN_METRICS}))
        ratios = [r["metrics"][k]/r["old"][k] for r in inner_results for k in MAIN_METRICS]
        criterion.append(dict(variant=variant, penalty=penalty, strength=strength, folds=inner_results,
                              worst_ratio=max(ratios), mean_ratio=float(np.mean(ratios))))
    best = min(criterion, key=lambda x: (x["worst_ratio"], x["mean_ratio"]))
    final = np.r_[fit, val]
    weights = feature_fit(true[best["variant"]][final], y[final], best["penalty"]) * best["strength"]
    return dict(chosen=best, weights=weights.tolist(), candidates=criterion,
                fit_layouts=sorted(map(int, set(sup["layout"]))), source_sha256=source_hashes(held))


def verify_selection():
    selection = json.loads(SEAL.read_text(encoding="utf-8"))
    assert selection["source_sha256"] == sha(Path(__file__))
    for held in (0, 1):
        assert selection["folds"][str(held)]["source_sha256"] == source_hashes(held)
    return selection


def predict_fold(held, seal):
    a, model, s, dev = dev_data(held)
    data = load(folder(held) / "outer_inputs.npz")
    expected_groups = {"G05", "G07", "G11", "G13", "G14", "G15", "G17", "G21"}
    assert not set(data["group"]) & set(dev["group"])
    assert set(data["group"]) == expected_groups and set(data["layout"]) == {held}
    assert len(set(data["ids"])) == 16 and "q" not in data
    native, prefix, states = gru_predictions(held, data, a, model)
    variant, w = seal["chosen"]["variant"], np.asarray(seal["weights"])
    corrected = [correction(q, f[variant] @ w, a["basis_q"]) for q, f in zip(native, states)]

    x, c, _, (fit, val, _) = encoder_inputs(dev, a, held)
    train = np.column_stack([x.flatten(1).numpy(), c[:, -1].numpy()]).astype(np.float64)
    ridge, record = fit_ridge(train, dev["curr_standardized"], fit, val)
    train_hist = normalized_history(dev, a, fit)
    raw_hist = normalized_history(data, a, None)
    history = ((raw_hist - train_hist[0]) / train_hist[1]).astype(np.float32)
    geom = a["context"][dev["layout"][fit]]
    ctx = ((a["context"][data["layout"]] - geom.mean()) / max(geom.std(), 1e-7)).astype(np.float32)
    design = np.column_stack([history.reshape(len(history), -1), ctx]).astype(np.float64)
    p, ip, lay = (data[key] for key in ("future_power", "future_interval_power", "layout"))
    ridge_q, ridge_state = physical_forecast(model, ridge(design), lay, p, ip)
    ridge_corrected = correction(ridge_q, local_features(ridge_state, p)[variant] @ w, a["basis_q"])
    result = dict(gru_native=native, gru_prefix=prefix, gru_xe_load=corrected,
                  ridge_native=ridge_q[None], ridge_xe_load=ridge_corrected[None])
    file = HERE / f"predictions_L{held}.npz"
    assert not file.exists()
    np.savez_compressed(file, ids=data["ids"], group=data["group"], layout=lay,
                        **{k: np.asarray(v).astype(np.float32) for k, v in result.items()})
    return dict(predictions_sha256=sha(file), input_sha256=sha(folder(held) / "outer_inputs.npz"),
                ids=data["ids"].tolist(), ridge=record)


def normalized_history(data, a, fit):
    """Rebuild the raw history or its training-only scaling for same-flow Ridge."""
    t = np.broadcast_to(np.linspace(-8, 0, 17), (len(data["layout"]), 17))
    dt = np.broadcast_to(np.r_[0., np.full(16, .5)], t.shape)
    x = np.concatenate([data["obs"], (data["boron"] - a["eq_boron"][data["layout"], None])[..., None],
                        data["power"][..., None], t[..., None], dt[..., None]], axis=-1)
    return x if fit is None else (x[fit].mean((0, 1)), np.maximum(x[fit].std((0, 1)), 1e-7))


def score_fold(held, seal, pred_seal):
    source = HERE / f"predictions_L{held}.npz"
    assert sha(source) == pred_seal["predictions_sha256"]
    pred = load(source)
    labels = load(folder(held) / "outer_power.npz")
    assert all(np.array_equal(pred[k], labels[k]) for k in ("ids", "group", "layout"))
    assert len(labels["q"]) == 16 and labels["q"].shape[1:] == (12, 4553)
    ao = load(DEV / f"L{held}" / "data.npz")["ao_weights"]
    methods = {k: metrics(v, labels["q"].astype(np.float64), pred["ids"], pred["group"], ao)
               for k, v in pred.items() if k not in ("ids", "group", "layout")}
    archive_path = folder(held) / "outer_assimilation.json"
    archive = json.loads(archive_path.read_text(encoding="utf-8"))
    for key in ("four_d_var", "four_d_var_linear", "four_d_var_prefix"):
        assert set(archive[key]["metrics"]["per_case"]) == set(pred["ids"])
        methods[key] = archive[key]
    original = json.loads((RESEARCH / "closeout144" / "external_result144.json").read_text(encoding="utf-8"))
    scores = original["folds"][str(held)]["metrics"]
    for key, tag in (("gru_prefix", "mlp"), ("gru_native", "base")):
        for seed, actual in zip(SEEDS, methods[key]["metrics"]["runs"]):
            expected = scores[f"gru_physics_{seed}_{tag}"]["held"]
            assert abs(actual["power_l2_percent"] - expected["future_percent"][2]) < 3e-5
            assert abs(actual["ao_mae_pp"] - expected["ao_mae_pp"]) < 3e-5
    new = methods["gru_xe_load"]["metrics"]
    old = methods["gru_prefix"]["metrics"]
    paired = {g: {key: current[key] - old["per_group"][g][key] for key in MAIN_METRICS}
              for g, current in new["per_group"].items()}
    return dict(selection=seal["chosen"], methods=methods, paired_new_minus_old=paired,
                reference_sha256=sha(folder(held) / "outer_power.npz"), assimilation_sha256=sha(archive_path))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("select", "predict", "score"))
    stage = parser.parse_args().stage
    torch.set_num_threads(1)
    if stage == "select":
        assert not SEAL.exists() and not PREDICTION_SEAL.exists()
        assert all(not (folder(h) / "outer_power.npz").exists() for h in (0, 1))
        chosen = {}
        for held in (0, 1):
            selected = select_fold(held)
            chosen[str(held)] = selected
            print(f"L{held} selected {selected['chosen']['variant']} with max error ratio {selected['chosen']['worst_ratio']:.6f}", flush=True)
        save_json(SEAL, dict(source_sha256=sha(Path(__file__)), outer_truth_read=False,
                             rule="min max ratio to prefix across three metrics and two inner layout directions",
                             folds=chosen))
        return
    sel = verify_selection()
    if stage == "predict":
        assert all(not (folder(h) / "outer_power.npz").exists() for h in (0, 1))
        predictions = {str(h): predict_fold(h, sel["folds"][str(h)]) for h in (0, 1)}
        save_json(PREDICTION_SEAL, dict(selection_sha256=sha(SEAL), folds=predictions, outer_truth_read=False))
        return
    pred = json.loads(PREDICTION_SEAL.read_text(encoding="utf-8"))
    assert sha(SEAL) == pred["selection_sha256"]
    scores = {str(h): score_fold(h, sel["folds"][str(h)], pred["folds"][str(h)]) for h in (0, 1)}
    save_json(HERE / "results.json", dict(folds=scores, prediction_manifest_sha256=sha(PREDICTION_SEAL)))


if __name__ == "__main__":
    main()
