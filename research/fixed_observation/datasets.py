"""Build fixed-observation cohorts from the audited REP900 trajectory pack."""
import os
import sys
from pathlib import Path

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parent
sys.path.insert(0, str(RESEARCH / "variable_window"))
from run import CASES, OP_KEYS, case_data, dev_data, load, sha
import numpy as np
import torch

CHANNELS = (2, 15, 21, 0, 17, 23)
BUDGETS = (0, 3, 6)
PUBLIC_FIELDS = ("ids", "group", "layout", "boron", "power", "future_power", "future_interval_power")
ORIGINAL_CHANNELS = {0: (2, 15, 21), 1: (15, 20, 21)}


def take(pack, ids, keys):
    indexes = {cid: idx for idx, cid in enumerate(pack["ids"].tolist())}
    assert len(indexes) == len(pack["ids"])
    rows = np.asarray([indexes[cid] for cid in ids])
    return {key: pack[key][rows] for key in keys}


def common_inputs(source, ids, pack, art, sm, held):
    inputs = take(pack, ids, (*PUBLIC_FIELDS, "history_abs_region_power"))
    for key in PUBLIC_FIELDS:
        np.testing.assert_array_equal(inputs[key], source[key])
    all_rel = inputs.pop("history_abs_region_power") / (art["eq_q"][inputs["layout"]] @ sm.T)[:, None] - 1.
    np.testing.assert_allclose(all_rel[..., ORIGINAL_CHANNELS[held]], source["obs"], rtol=0, atol=3e-6)
    inputs["obs"] = all_rel[..., CHANNELS]
    return inputs


def load_fold(held, *, include_truth=True):
    art, model, _, dev = dev_data(held)
    archive = load(HERE / "input" / "observations.npz")
    outer = load(RESEARCH / "load_holdout_response" / "input" / f"L{held}" / "outer_inputs.npz")
    geometry = load(RESEARCH / "sensor_geometry136" / "geometry136.npz")
    all_sm = geometry["response_matrix"]
    sm, ao = all_sm[list(CHANNELS)], geometry["ao_weights"]
    fit, sel = dev["fit"], dev["selection"]
    fit_sel = np.r_[fit, sel]
    assert np.array_equal(fit_sel, np.arange(80))
    source = {key: dev[key][fit_sel] for key in (*PUBLIC_FIELDS, "obs")}
    train = common_inputs(source, source["ids"], archive, art, all_sm, held)
    train.update(fit=fit, selection=sel, target=dev["curr_standardized"][fit_sel])
    old = common_inputs(outer, outer["ids"], archive, art, all_sm, held)
    assert set(train["group"][fit]).isdisjoint(train["group"][sel])
    assert set(train["group"]).isdisjoint(old["group"]) and set(old["layout"]) == {held}
    assert set(old["group"]) == {"G05", "G07", "G11", "G13", "G14", "G15", "G17", "G21"}
    assert set(train["layout"]) == {0, 1, 2} - {held}

    variable_cases = [(cid, t0) for cid, t0 in CASES.items() if cid.endswith(f"_L{held}")]
    rows = [case_data(cid, t0, art, sm) for cid, t0 in variable_cases]
    variable = {key: np.stack([row[0][key] for row in rows]) for key in OP_KEYS}
    variable["ids"] = np.array([cid for cid, _ in variable_cases])
    variable["group"] = np.array([cid.split("_")[0] for cid, _ in variable_cases])
    assert not set(variable["group"]) & (set(train["group"]) | set(old["group"]))

    cohorts = {"archive": old, "variable": variable}
    if not include_truth:
        return art, model, train, cohorts, None, sm, ao

    saved = load(HERE / "input" / "outer_truth.npz")
    label_pack = take(saved, old["ids"], ("ids", "layout", "group", "ix", "q"))
    for key in ("ids", "layout", "group"):
        np.testing.assert_array_equal(label_pack[key], old[key])
    archive_truth = dict(initial=label_pack["ix"][:, 0], ix=label_pack["ix"][:, 1:], q=label_pack["q"][:, 1:])
    target = load(RESEARCH / "load_holdout_response" / "input" / f"L{held}" / "outer_power.npz")
    np.testing.assert_array_equal(old["ids"], target["ids"])
    np.testing.assert_allclose(archive_truth["q"], target["q"], atol=2e-6, rtol=0)
    variable_truth = dict(zip(("initial", "ix", "q"), (np.stack([r[i] for r in rows]) for i in (1, 2, 3))))
    return art, model, train, cohorts, dict(archive=archive_truth, variable=variable_truth), sm, ao


def input_features(train, data, art, budget):
    if budget not in BUDGETS:
        raise ValueError("Budget must be 0, 3 or 6")

    def raw(d):
        t = np.broadcast_to(np.linspace(-8., 0., 17), (len(d["layout"]), 17))
        dt = np.broadcast_to(np.r_[0., np.full(16, .5)], t.shape)
        b = d["boron"] - art["eq_boron"][d["layout"], None]
        return np.concatenate([d["obs"], np.stack([b, d["power"], t, dt], axis=-1)], axis=-1)

    examples = raw(train)[train["fit"]]
    location, scale = examples.mean((0, 1)), np.maximum(examples.std((0, 1)), 1e-7)
    x = ((raw(data) - location) / scale).astype(np.float32)
    x[..., budget:6] = 0.
    geom = art["context"][train["layout"][train["fit"]]]
    context = np.zeros((len(x), 25), dtype=np.float32)
    context[:, -1] = (art["context"][data["layout"]] - geom.mean()) / max(geom.std(), 1e-7)
    return torch.from_numpy(x), torch.from_numpy(context)


def sources():
    names = (HERE / "input" / f"{stem}.npz" for stem in ("observations", "outer_truth"))
    return {name.name: sha(name) for name in names}
