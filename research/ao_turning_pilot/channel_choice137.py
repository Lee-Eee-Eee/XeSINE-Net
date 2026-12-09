"""Choose a third virtual channel on inner validation, then score the locked layouts."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
R = HERE.parent
FIXED = R / "fixed_observation"
sys.path.insert(0, str(FIXED))
from datasets import PUBLIC_FIELDS, input_features, take
from baseline_experiment import _design
from run import CASES, case_data, fit_ridge, forecast, write_json
from model138 import NativePhysics138
from spatial_error136 import mean_squares, COMPONENTS

SEQUENCE = R / "sequence_encoder_pilot/input"
BASE = (2, 15)
CONTROLS = {"zero": (), "two": BASE, "current": BASE + (21,), "exact_copy": BASE + (15,)}
VAL_CODES = tuple(k for k in range(24) if k not in BASE)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def packed(path):
    with np.load(path, allow_pickle=False) as data:
        return {k: data[k] for k in data.files}


def selection_fields(ids, cache, host):
    """Use only the original 12 native hourly fields for the inner selection IDs."""
    if not cache.is_file():
        command = """
import hashlib, io, json, sys
from pathlib import Path
import numpy as np
ids = REQUEST
root = Path('/home/researcher/rep900_database95_physical_r3')
manifest = root/'manifest.json'
spec = {r['id']:r for r in json.loads(manifest.read_bytes())['cases']}
xe, digests = [], []
for cid in ids:
    path = root/'exports'/cid/'trajectory.npz'
    raw = path.read_bytes()
    digests.append(hashlib.sha256(raw).hexdigest())
    with np.load(io.BytesIO(raw),allow_pickle=False) as f:
        times = f['time_h']
        chosen = [np.flatnonzero(np.isclose(times,t,rtol=0,atol=1e-8))[-1] for t in float(spec[cid]['anchor_h'])+np.arange(1,13)]
        xe.append(f['ix'][chosen,1])
out = io.BytesIO()
np.savez_compressed(out, ids=ids, xe=np.stack(xe), trajectory_sha256=digests,
                    manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest())
sys.stdout.buffer.write(out.getvalue())
"""
        command = command.replace("REQUEST", repr(ids))
        binary = subprocess.run(["ssh", "-T", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", host, "python3 -"],
                                input=command.encode(), capture_output=True, check=True).stdout
        with tempfile.NamedTemporaryFile(dir=cache.parent, delete=False, suffix=".npz") as spool:
            spool.write(binary)
            partial = Path(spool.name)
        try:
            partial.replace(cache)
        finally:
            partial.unlink(missing_ok=True)
    data = packed(cache)
    np.testing.assert_array_equal(data["ids"], ids)
    assert data["xe"].shape == (len(ids), 12, 4553)
    assert np.isfinite(data["xe"]).all() and np.min(data["xe"]) > 0
    return data


def get_history(sensors, art, geometry, ids):
    history = take(sensors, ids, (*PUBLIC_FIELDS, "history_abs_region_power"))
    local = history.pop("history_abs_region_power")
    history["all_obs"] = local / (art["eq_q"][history["layout"]] @ geometry.T)[:, None] - 1
    return history


def features(train, data, art, channels):
    def reserved(row):
        slots = np.zeros((*row["all_obs"].shape[:2], 6))
        if channels:
            slots[..., :len(channels)] = row["all_obs"][..., list(channels)]
        return dict(row, obs=slots)
    # All unused input slots are zero before and after normalization.
    history, context = input_features(reserved(train), reserved(data), art, 6)
    return _design(history, context)


def rel(pred, truth):
    return 100 * np.linalg.norm(pred - truth, axis=-1) / np.linalg.norm(truth, axis=-1)


def select(held, dev, sensors, geometry, cache):
    fold = SEQUENCE / f"L{held}"
    art = packed(fold / "artifacts.npz")
    model = NativePhysics138(art, packed(fold / "response.npz")).eval()
    fi, vi = dev["fit"], dev["selection"]
    idx = np.r_[fi, vi]
    np.testing.assert_array_equal(idx, np.arange(80))
    train = get_history(sensors, art, geometry, dev["ids"][idx])
    for key in PUBLIC_FIELDS:
        np.testing.assert_array_equal(train[key], dev[key][idx])
    train.update(fit=fi, selection=vi)
    assert set(train["group"][fi]).isdisjoint(train["group"][vi]) and held not in train["layout"]
    val = {key: value[vi] for key, value in train.items() if key not in ("fit", "selection")}
    selection_xe = take(cache, val["ids"], ("xe",))["xe"]
    with np.load(fold / "future_supervision.npz", allow_pickle=False) as sup:
        np.testing.assert_array_equal(val["ids"], sup["ids"][vi])
        projected = np.log(selection_xe.astype(float) / art["eq_ix"][val["layout"], None, 1]) @ art["basis_ix"][1]
        np.testing.assert_allclose(projected, sup["true_coeff"][vi, 1:, 6:12], rtol=1e-5, atol=1e-5)
    scores, estimators = {}, {}
    variants = dict(CONTROLS)
    variants.update({f"c{ch}": BASE + (ch,) for ch in VAL_CODES if ch != 21})
    for name, channels in variants.items():
        inputs = features(train, train, art, channels)
        predict, fit = fit_ridge(inputs, dev["curr_standardized"][idx], fi, vi)
        _, future = forecast(model, val, coeff=predict(inputs[vi]))
        error = rel(future[:, :, 1], selection_xe)
        scores[name] = dict(channels=channels, alpha=fit["alpha"], initial_coordinate_selection_mse=fit["selection_mse"],
                            inner_future_xe_pct=float(error.mean()),
                            inner_group_xe_pct={str(g):float(error[val["group"] == g].mean()) for g in set(val["group"])})
        estimators[name] = (predict, channels)
    order = sorted(VAL_CODES, key=lambda c: (scores["current" if c == 21 else f"c{c}"]["inner_future_xe_pct"], c))
    winner = order[0]
    best = "current" if winner == 21 else f"c{winner}"
    test_estimators = {name: estimators[name] for name in CONTROLS}
    test_estimators["selected"] = estimators[best]
    record = dict(held=held, fit_ids=train["ids"][fi].tolist(), selection_ids=val["ids"].tolist(),
                  candidates=scores, selected=winner, inner_order=order)
    return art, model, train, test_estimators, record


def cohort_inputs(held, sensors, art, geometry, name):
    if name == "archive":
        outer = packed(R / "load_holdout_response/input" / f"L{held}" / "outer_inputs.npz")
        inp = get_history(sensors, art, geometry, outer["ids"])
        for key in PUBLIC_FIELDS:
            np.testing.assert_array_equal(inp[key], outer[key])
        return inp, None
    items = [(cid, case_data(cid, hour, art, geometry)) for cid, hour in CASES.items() if cid.endswith(f"_L{held}")]
    data = {k: np.stack([r[0][k] for _, r in items]) for k in items[0][1][0]}
    data["all_obs"] = data.pop("obs")
    data["ids"] = np.asarray([cid for cid, _ in items])
    data["group"] = np.asarray([cid.split("_")[0] for cid, _ in items])
    return data, (np.stack([r[1][:, :] for _, r in items]), np.stack([r[2] for _, r in items]))


def score_rows(held, fold, sensors, geometry):
    art, model, train, estimators, _ = fold
    old = json.loads((FIXED / f"baseline_ridge_L{held}.json").read_bytes())
    out = []
    for cohort in ("archive", "variable"):
        data, truth = cohort_inputs(held, sensors, art, geometry, cohort)
        assert set(data["group"]).isdisjoint(train["group"]) and np.all(data["layout"] == held)
        preds = {}
        for name, (predict, channels) in estimators.items():
            estimated = predict(features(train, data, art, channels))
            if name in ("zero", "current"):
                old_budget = old["budgets"]["0" if name == "zero" else "3"]["cohort"][cohort]
                np.testing.assert_array_equal(old_budget["ids"], data["ids"])
                np.testing.assert_allclose(estimated, old_budget["standardized_current_coeff"], rtol=5e-6, atol=2e-7)
            initial, future = forecast(model, data, coeff=estimated)
            preds[name] = (initial, future[:, :, 1])
        if truth is None:
            with np.load(FIXED / "input/outer_truth.npz", allow_pickle=False) as f:
                ix = take(f, data["ids"], ("ix",))["ix"]
            truth = ix[:, 0], ix[:, 1:]
        xe = truth[1][:, :, 1].astype(float)
        rows = [dict(case=str(cid), group=str(g), layout=held, cohort=cohort, scores={})
                for cid, g in zip(data["ids"], data["group"])]
        for name, (initial, future_xe) in preds.items():
            errors = rel(future_xe, xe)
            initial_err = rel(initial, truth[0])
            shape = (len(rows), 12, 29, 157)
            parts = mean_squares(future_xe.reshape(shape), xe.reshape(shape))
            for i, row in enumerate(rows):
                row["scores"][name] = dict(initial_xe_pct=float(initial_err[i, 1]), initial_i_pct=float(initial_err[i, 0]),
                                           future_xe_pct=float(errors[i].mean()), hourly_xe_pct=list(errors[i]),
                                           log_mse=dict(zip(COMPONENTS, parts[i].tolist())))
        out.extend(rows)
    return out


def summarize(rows):
    out = {}
    for cohort in ("archive", "variable"):
        cases = [r for r in rows if r["cohort"] == cohort]
        groups = sorted({r["group"] for r in cases})
        methods = {}
        for name in cases[0]["scores"]:
            result = {k:float(np.mean([r["scores"][name][k] for r in cases])) for k in ("initial_i_pct", "initial_xe_pct", "future_xe_pct")}
            result["group_future_xe_pct"] = {g: float(np.mean([r["scores"][name]["future_xe_pct"] for r in cases if r["group"] == g])) for g in groups}
            result["rms_log_pct"] = {k:float(np.sqrt(np.mean([r["scores"][name]["log_mse"][k] for r in cases]))) for k in COMPONENTS}
            result["group_within_rms_log_pct"] = {g:float(np.sqrt(np.mean([r["scores"][name]["log_mse"]["within_layer"] for r in cases if r["group"] == g]))) for g in groups}
            methods[name] = result
        out[cohort] = methods
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection-cache", type=Path, default=Path(tempfile.gettempdir()) / "xesine_val_xe137.npz")
    parser.add_argument("--host", default="grid")
    args = parser.parse_args()
    torch.set_num_threads(1)
    dev = [packed(SEQUENCE / f"L{k}" / "training_data.npz") for k in (0, 1)]
    ids = sorted({str(cid) for fold in dev for cid in fold["ids"][fold["selection"]]})
    cache = selection_fields(ids, args.selection_cache, args.host)
    sensors = packed(FIXED / "input/observations.npz")
    geom_file = R / "sensor_geometry136/geometry136.npz"
    geometry = packed(geom_file)["response_matrix"]
    folds = [select(k, dev[k], sensors, geometry, cache) for k in (0, 1)]
    # No test scores, test choices or evaluation-dependent branch enters select().
    rows = [r for k in (0, 1) for r in score_rows(k, folds[k], sensors, geometry)]
    geom = json.loads((R / "sensor_geometry136/provenance136.json").read_bytes())["channels"]
    summary = summarize(rows)
    files = [Path(__file__), FIXED / "datasets.py", FIXED / "baseline_experiment.py", FIXED / "input/observations.npz",
             FIXED / "input/outer_truth.npz", R / "sequence_encoder_pilot/run_pilot.py", R / "variable_window/run.py",
             R / "sensor_physics137/model137.py", R / "sensor_physics137/model138.py", HERE / "spatial_error136.py",
             geom_file, R / "sensor_geometry136/provenance136.json"]
    for k in (0, 1):
        files.extend(SEQUENCE / f"L{k}" / f for f in ("training_data.npz", "artifacts.npz", "response.npz", "future_supervision.npz"))
        files.extend([R / "load_holdout_response/input" / f"L{k}" / "outer_inputs.npz", FIXED / f"baseline_ridge_L{k}.json"])
    for cid in CASES:
        files.extend(R / "variable_window/input" / cid / f for f in ("trajectory.npz", cid.split("_")[0]+".json", "audit.json"))
    report = dict(protocol="Fit 12 current I/X coefficients on 64 inner fit rows. Each layout's regularization penalty is selected by inner 16-row standardized current-coordinate MSE using the frozen Ridge grid. Rank the 22 third-channel locations by native physical rollout Xe relative L2 at hours 1..12 on those same 16 selection rows; lower channel ID breaks exact ties. Lock both folds before outer scoring.",
                  channels=[{k:c[k] for k in ("id","assembly","layers")} for c in geom],folds=[f[-1] for f in folds],
                  inner_manifest_sha256=str(cache["manifest_sha256"]), inner_cache_sha256=digest(args.selection_cache),
                  inner_trajectories_sha256=dict(zip(cache["ids"].tolist(),cache["trajectory_sha256"].tolist())),
                  metrics="Relative L2 percent per hour then equal mean over 12 hours. RMS log errors from 100 log(pred/ref) and its orthogonal layer-mean/within-layer split. Matched cases of equal multiplicity per family in each cohort.",
                  summary=summary, cases=rows, sha256={p.relative_to(R.parent).as_posix():digest(p) for p in files})
    write_json(HERE / "channel_choice137.json", report)
    print("Selected channels", [f[-1]["selected"] for f in folds])
    print({c:{n:round(v["future_xe_pct"], 5) for n,v in methods.items()} for c,methods in summary.items()})


if __name__ == "__main__":
    main()
