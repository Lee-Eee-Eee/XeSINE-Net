"""REP900 variable-future pilot with frozen encoder and frozen physical rollout."""
import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import argparse
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch

from heads import fit_matched_heads, predict_frozen_prefix, predict_heads

HERE = Path(__file__).resolve().parent
R = HERE.parent
sys.path[:0] = [str(R / name) for name in ("load_holdout_response", "rep900_training99")]
from build_data99 import indexes, interval_mean, schedule_at
from run_holdout import (Encoder, SEEDS, checkpoint_pairs, dev_data, encoder_inputs,
                         fit_ridge, frozen_gru_inputs, load, metrics, normalized_history, sha)

CASES = {"N00_L0": 16., "N01_L1": 17., "N04_L0": 17., "N05_L1": 16.}
SENSORS = {0: [2, 15, 21], 1: [15, 20, 21]}
OP_KEYS = ("obs", "boron", "power", "layout", "future_power", "future_interval_power")


def write_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def context(data, art):
    return np.column_stack([data["future_power"], data["future_interval_power"], art["context"][data["layout"]]])


def physical_context(data, art, normalized):
    ctx = normalized.copy()
    ctx[:, :24] = context(data, art)[:, :24] - 1.
    return ctx


@torch.no_grad()
def initial(cp, data, art):
    ctx = ((context(data, art) - cp["context_mean"]) / cp["context_scale"]).astype(np.float32)
    x, c = frozen_gru_inputs(data, art, cp, ctx)
    net = Encoder(7, "gru", 12)
    net.load_state_dict(cp["weights"])
    return net.eval()(x, c).numpy(), ctx


@torch.no_grad()
def forecast(model, data, coeff=None, ix=None):
    result = np.empty((len(data["layout"]), 12, 3, model.eq_q.shape[-1]))
    initial_fields = np.empty((len(data["layout"]), 2, model.eq_q.shape[-1]))
    for layout in np.unique(data["layout"]):
        idx = data["layout"] == layout
        loc = torch.tensor(layout, dtype=torch.long)
        inventory = (torch.as_tensor(ix[idx], dtype=torch.float64) if ix is not None
                     else model.inventory(torch.as_tensor(coeff[idx], dtype=torch.float64) * model.coef_scale, loc))
        p, ip = [torch.as_tensor(data[k][idx], dtype=torch.float64) for k in OP_KEYS[-2:]]
        initial_fields[idx] = inventory.numpy()
        result[idx] = model.forecast(inventory, p, ip, loc).numpy()
    return initial_fields, result


def fit(held, physical_units=False):
    art, model, sup, dev = dev_data(held)
    sel = load(R / "load_holdout_response" / "input" / f"L{held}" / "selection_power.npz")
    fit_idx, val_idx = dev["fit"], dev["selection"]
    assert np.array_equal(dev["ids"][val_idx], sel["ids"])
    assert np.array_equal(np.r_[fit_idx, val_idx], np.arange(len(sup["ids"])))
    data = {k: dev[k][:len(sup["ids"])] for k in OP_KEYS}
    out = HERE / "results" / f"L{held}"
    out.mkdir(parents=True, exist_ok=True)
    basis = art["basis_q"]
    records = {}
    for seed, (cp, _) in zip(SEEDS, checkpoint_pairs(held), strict=True):
        coeff, ctx = initial(cp, data, art)
        _, fields = forecast(model, data, coeff=coeff)
        qp = fields[:, :, 2]
        target = sup["truth_q_basis_relative_eq"][:, 1:] - np.log(qp / art["eq_q"][data["layout"], None]) @ basis
        kwargs = {}
        if physical_units:
            ctx = physical_context(data, art, ctx)
            kwargs = {"fixed_plan_scale": .20, "modes": ("prefix",)}
        fitted = fit_matched_heads(coeff, ctx, qp, sel["q"], basis, fit_idx, val_idx, sup["ids"], sup["group"], seed,
                                   target_projection=target, **kwargs)
        ckpt = out / (f"head_physical_units_{seed}.pt" if physical_units else f"heads_{seed}.pt")
        torch.save(fitted, ckpt)
        records[str(seed)] = {name: {"epoch": rec["epoch"], "selection_power_percent": rec["selection_power_percent"]}
                              for name, rec in fitted.items()}
        records[str(seed)]["archive_sha256"] = sha(ckpt)
        print(held, seed, records[str(seed)], flush=True)
    p, ip = data["future_power"], data["future_interval_power"]
    write_json(out / ("fit_physical_units.json" if physical_units else "fit.json"),
               dict(seeds=records, fit_cases=len(fit_idx), validation_cases=len(val_idx),
                                     train_nonflat_hour_end_count=int(np.count_nonzero(abs(p[fit_idx]-1.) > 1e-6)),
                                     train_nonflat_interval_count=int(np.count_nonzero(abs(ip[fit_idx]-1.) > 1e-6)),
                                     validation_nonflat_interval_count=int(np.count_nonzero(abs(ip[val_idx]-1.) > 1e-6))))


def case_data(cid, t0, art, sm):
    path = HERE / "input" / cid
    trajectory, profile = path / "trajectory.npz", path / (cid.split("_")[0] + ".json")
    raw, plan = load(trajectory), json.loads(profile.read_text(encoding="utf-8"))
    audit = json.loads((path / "audit.json").read_text(encoding="utf-8"))
    raw_hash, profile_hash = sha(trajectory), sha(profile)
    assert audit["status"] == "passed" and audit["id"] == cid
    assert audit["trajectory"]["sha256"] == raw_hash and audit["case"]["profile_sha256"] == profile_hash
    assert float(audit["case"]["anchor_h"]) == t0
    t_obs, t_future = t0 + np.linspace(-8., 0., 17), t0 + np.arange(1., 13.)
    ids = indexes(raw["time_h"], np.r_[t_obs, t_future])
    h, f = ids[:17], ids[17:]
    layout = int(cid.split("_")[1][1])
    rated = 2750.  # REP900 nominal power used by the audited R3 export.
    actual = raw["power_mw"][ids] / rated
    np.testing.assert_allclose(actual, [schedule_at(plan, t) for t in np.r_[t_obs, t_future]], atol=2e-6, rtol=0.)
    ip = np.array([interval_mean(plan, t-1, t) for t in t_future])
    q = raw["power"][ids].astype(np.float64)
    q *= q.shape[-1] / q.sum(-1, keepdims=True)
    obs = (q[:17] @ sm.T) / (art["eq_q"][layout] @ sm.T) - 1.
    future_steps = (raw["time_h"] >= t0-1e-8) & (raw["time_h"] <= t0+12.+1e-8)
    psteps = raw["power_mw"][future_steps] / rated
    assert np.min(psteps) >= .8-2e-6 and np.max(psteps) <= 1.+2e-6 and np.ptp(psteps) > .01
    inputs = dict(obs=obs, boron=raw["cb_ppm"][h], power=actual[:17], layout=layout,
                  future_power=actual[17:], future_interval_power=ip)
    receipt = dict(id=cid, anchor_h=t0, minimum=float(psteps.min()), maximum=float(psteps.max()),
                   end_power=actual[17:].tolist(), interval_power=ip.tolist(), trajectory_sha256=raw_hash,
                   native_time_h=(raw["time_h"][future_steps]-t0).tolist(), native_load=psteps.tolist(),
                   past_load=actual[:17].tolist(), profile_sha256=profile_hash, audit_sha256=sha(path / "audit.json"))
    return inputs, raw["ix"][h[-1]], raw["ix"][f], q[17:], receipt


@torch.no_grad()
def rate_interventions(held, model, rows, xref, truth_ix):
    """Feed archived DONJON rates without resetting the predicted inventories."""
    from model137 import step
    from rate_diagnostic import frozen_rollout_grid

    exact_plan, reference_rates, provenance = [], [], []
    loc = torch.tensor(held, dtype=torch.long)
    tensor = lambda x: torch.as_tensor(x, dtype=torch.float64)
    for i, row in enumerate(rows):
        meta = row[4]
        path = HERE / "input" / meta["id"] / "rates.npz"
        if not path.exists():
            return {}, []
        a = load(path)
        t0 = meta["anchor_h"]
        tt = t0 + np.arange(1., 13.)
        assert str(a["case_id"]) == meta["id"]
        assert np.isclose(a["start_h"][0], t0) and np.isclose(a["end_h"][-1], tt[-1])
        target = indexes(a["end_h"], tt)
        np.testing.assert_allclose(a["initial_ix"][0], xref[i], rtol=2e-6, atol=0)
        np.testing.assert_allclose(a["end_ix"][target], truth_ix[i], rtol=2e-6, atol=0)
        state = tensor(xref[i])
        stack = []
        for j, h in enumerate(a["end_h"] - a["start_h"]):
            state = step(state, tensor(a["corrector_source"][j]), tensor(a["corrector_capture"][j]), tensor(a["lam"]), h*3600.)
            stack.append(state.numpy())
        reference_rates.append(np.array(stack)[target])
        state = tensor(xref[i])
        times, stack = [], []
        for t, h, u in frozen_rollout_grid(a["start_h"], a["end_h"], a["interval_power_fraction"]):
            p = tensor(u)
            state = model.advance(state, p, p, loc, h)
            times.append(t)
            stack.append(state.numpy())
        exact_plan.append(np.array(stack)[indexes(np.array(times), tt)])
        provenance.append(dict(id=meta["id"], rate_sha256=sha(path), native_steps=len(a["end_h"]),
                               plan_aligned_steps=len(times)))
    return {"true_initial_exact_plan": np.array(exact_plan), "true_initial_rates": np.array(reference_rates)}, provenance


def power_by_phase(pred, truth, ao, data):
    active = (data["future_power"] < 1.-2e-6) | (data["future_interval_power"] < 1.-2e-6)
    peak = truth.max(axis=-1)
    err = pred - truth
    values = dict(field=100*np.linalg.norm(err, axis=-1)/np.linalg.norm(truth, axis=-1),
                  peak=100*np.abs(pred.max(-1)-peak)/peak,
                  node=100*np.max(np.abs(err), axis=-1)/peak,
                  ao=100*np.abs((pred @ ao)/pred.sum(-1) - (truth @ ao)/truth.sum(-1)))
    return {phase: dict(hours=int(mask.sum()), **{k: float(v[:, mask].mean()) for k, v in values.items()})
            for phase, mask in (("below_full", active), ("back_at_full", ~active)) if np.any(mask)}


def score(held, skip_assim):
    art, model, _, dev = dev_data(held)
    geom = load(R / "sensor_geometry136" / "geometry136.npz")
    sm, ao = geom["response_matrix"][SENSORS[held]], geom["ao_weights"]
    cases = [(cid, t0) for cid, t0 in CASES.items() if cid.endswith(f"_L{held}")]
    rows = [case_data(cid, t0, art, sm) for cid, t0 in cases]
    ids = np.array([row[4]["id"] for row in rows])
    groups = np.array([cid.split("_")[0] for cid in ids])
    assert not set(ids) & set(dev["ids"]) and not set(groups) & set(dev["group"])
    data = {k: np.stack([row[0][k] for row in rows]) for k in OP_KEYS}
    xref, truth_ix, truth_q = (np.stack([row[i] for row in rows]) for i in (1, 2, 3))
    out = HERE / "results" / f"L{held}"
    fit_record = json.loads((out / "fit.json").read_text(encoding="utf-8"))
    physical_fit = out / "fit_physical_units.json"
    physical_record = json.loads(physical_fit.read_text(encoding="utf-8")) if physical_fit.is_file() else None
    power = {k: [] for k in ("gru_physics", "old_prefix", "prefix", "no_plan")}
    inventories = {"gru_physics": []}
    starts = {"gru_physics": []}
    times = {"gru_physics": []}
    for seed, (cp, old) in zip(SEEDS, checkpoint_pairs(held), strict=True):
        start = perf_counter()
        coeff, ctx = initial(cp, data, art)
        ix, fields = forecast(model, data, coeff=coeff)
        times["gru_physics"].append((perf_counter() - start) / len(ids))
        checkpoint = out / f"heads_{seed}.pt"
        assert sha(checkpoint) == fit_record["seeds"][str(seed)]["archive_sha256"]
        fitted = torch.load(checkpoint, map_location="cpu", weights_only=False)
        q = fields[:, :, 2]
        basis = art["basis_q"]
        for key, array in predict_heads(coeff, ctx, q, basis, fitted).items():
            power[key].append(array)
        if physical_record:
            path = out / f"head_physical_units_{seed}.pt"
            assert sha(path) == physical_record["seeds"][str(seed)]["archive_sha256"]
            matched = torch.load(path, map_location="cpu", weights_only=False)
            qfixed = predict_heads(coeff, physical_context(data, art, ctx), q, basis, matched)["prefix"]
            power.setdefault("prefix_physical_units", []).append(qfixed)
        power["old_prefix"].append(predict_frozen_prefix(coeff, ctx, q, basis, old))
        power["gru_physics"].append(q)
        inventories["gru_physics"].append(fields[:, :, :2])
        starts["gru_physics"].append(ix)

    x_train, c_train, _, (fit_idx, sel, _) = encoder_inputs(dev, art, held)
    train = np.column_stack([x_train.flatten(1).numpy(), c_train[:, -1].numpy()]).astype(np.float64)
    ridge, ridge_record = fit_ridge(train, dev["curr_standardized"], fit_idx, sel)
    center, spread = normalized_history(dev, art, fit_idx)
    hist = ((normalized_history(data, art, None) - center) / spread).astype(np.float32)
    geom_fit = art["context"][dev["layout"][fit_idx]]
    ctx = ((art["context"][data["layout"]] - geom_fit.mean()) / max(geom_fit.std(), 1e-7)).astype(np.float32)
    begin = perf_counter()
    ix, fields = forecast(model, data, coeff=ridge(np.column_stack([hist.reshape(len(ids), -1), ctx])))
    times["ridge_physics"] = [(perf_counter() - begin) / len(ids)]
    power["ridge_physics"], inventories["ridge_physics"], starts["ridge_physics"] = [fields[:, :, 2]], [fields[:, :, :2]], [ix]
    ix, fields = forecast(model, data, ix=xref)
    power["true_initial"], inventories["true_initial"], starts["true_initial"] = [fields[:, :, 2]], [fields[:, :, :2]], [ix]
    with torch.no_grad():
        loc = torch.tensor(held, dtype=torch.long)
        q, _, _, _ = model.closure(torch.as_tensor(truth_ix, dtype=torch.float64),
                                    torch.as_tensor(data["future_power"], dtype=torch.float64), loc)
        power["true_hourly_inventory"] = [q.numpy()]
    diagnosis, rate_manifest = rate_interventions(held, model, rows, xref, truth_ix)
    for name, fields in diagnosis.items():
        starts[name], inventories[name] = [xref], [fields]
        with torch.no_grad():
            q, _, _, _ = model.closure(torch.as_tensor(fields, dtype=torch.float64),
                                        torch.as_tensor(data["future_power"], dtype=torch.float64), loc)
        power[name] = [q.numpy()]
    assimilation = None
    if not skip_assim:
        from assimilation import assimilate, load_frozen_prior
        assim_data = dict(data, context=context(data, art), ids=ids)
        prior, guess, hashes = load_frozen_prior(held)
        assimilation = assimilate(assim_data, model, art, sm, prior, guess, {0: 1., 1: .01}[held])
        assert all(row["success"] for row in assimilation["records"])
        begin = perf_counter()
        ix, fields = forecast(model, data, ix=assimilation["current_ix"])
        future_seconds = (perf_counter() - begin) / len(ids)
        times["4dvar_physics"] = [row["total_seconds"] + future_seconds for row in assimilation["records"]]
        power["4dvar_physics"], inventories["4dvar_physics"], starts["4dvar_physics"] = [fields[:, :, 2]], [fields[:, :, :2]], [ix]

    pscore = {key: metrics(np.array(pred), truth_q, ids, groups, ao)["metrics"] for key, pred in power.items()}
    by_phase = {key: power_by_phase(np.array(pred), truth_q, ao, data) for key, pred in power.items()}
    iso = {}
    for key, pred in inventories.items():
        relative = 100. * np.linalg.norm(np.array(pred) - truth_ix, axis=-1) / np.linalg.norm(truth_ix, axis=-1)
        rel0 = 100. * np.linalg.norm(np.array(starts[key]) - xref, axis=-1) / np.linalg.norm(xref, axis=-1)
        iso[key] = dict(mean=relative.mean((0, 1, 2)).tolist(), initial=rel0.mean((0, 1)).tolist(),
                        hourly=relative.mean((0, 1)).tolist(), per_case=relative.mean((0, 2)).tolist())
    suffix = "_partial" if skip_assim else ""
    np.savez_compressed(out / f"predictions{suffix}.npz", ids=ids, truth_q=truth_q, truth_ix=truth_ix, truth_initial=xref,
                        **{f"q_{k}": np.array(v, dtype=np.float32) for k, v in power.items()},
                        **{f"ix_{k}": np.array(v, dtype=np.float64) for k, v in inventories.items()})
    write_json(out / f"score{suffix}.json", dict(cases=[r[4] for r in rows], q=pscore, power_by_phase=by_phase,
                                               ix=iso, seconds_per_case=times,
                                               ridge_fit=ridge_record, assimilation=assimilation["records"] if assimilation else None,
                                               assimilation_source_hashes=hashes if assimilation else None,
                                               rate_diagnostic=rate_manifest))
    print(held, {k: v["power_l2_percent"] for k, v in pscore.items()}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("fit", "score"))
    parser.add_argument("--layout", type=int, nargs="+", default=[0, 1], choices=(0, 1))
    parser.add_argument("--skip-assim", action="store_true")
    parser.add_argument("--physical-units", action="store_true", help="fit a same-architecture head using fixed load units")
    args = parser.parse_args()
    torch.set_num_threads(1)
    for held in args.layout:
        if args.action == "fit":
            fit(held, args.physical_units)
        else:
            score(held, args.skip_assim)
