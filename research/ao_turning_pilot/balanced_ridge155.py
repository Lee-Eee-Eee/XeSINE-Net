"""Fit a fixed-scan ridge observer with supervision of individual and paired futures."""
import argparse
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve
import torch

import paired_linear154 as base


HERE = base.HERE
GRID = (0., .25, .5, .75, 1.)
PARAMS = HERE / "balanced_ridge155.npz"
FIT = HERE / "balanced_ridge_fit155.json"
SELECTION = HERE / "balanced_ridge_selection155.json"
RESULT = HERE / "balanced_ridge155.json"


def save(path, contents):
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(contents, indent=2, allow_nan=False) + "\n", encoding="utf8")
    tmp.replace(path)


def key(held, alpha):
    if held not in (0, 1) or alpha not in GRID:
        raise ValueError("Expected held fold 0 or 1 and an alpha on the registered grid")
    return f"L{held}_a{int(100 * alpha):03d}"


@lru_cache(maxsize=10)
def weights(held, alpha):
    with np.load(PARAMS, allow_pickle=False) as f:
        return f[key(held, alpha)]


def estimate(held, history, alpha):
    bank = base.build(held)
    x, available = bank.design(history, None)
    if not available.all():
        raise ValueError("The calibrated fixed-scan model requires all registered readings")
    return np.r_[x - bank.model.mean_x, 1.] @ weights(held, alpha)


def future_system(transform, jac, residual, zero, issue_scale, paired):
    """Quadratic and linear terms of one normalized future objective in whitened coordinates."""
    rows, states, fields = jac.shape
    rank = transform.shape[1]
    if paired:
        terms = [[(i, 1), (i+1, -1)] for i in range(0, rows, 2)]
        zero = zero[::2] - zero[1::2]
    else:
        terms = [[(i, 1)] for i in range(rows)]
    future_scale = np.mean(zero**2)
    factor = issue_scale / (len(terms) * fields * future_scale)
    hessian = np.zeros((rank*states, rank*states))
    rhs = np.zeros((rank, states))
    for term in terms:
        e = sum(sign * residual[i] for i, sign in term)
        for i, sign_i in term:
            wi = transform[i] * sign_i
            rhs -= factor * np.outer(wi, jac[i] @ e)
            for j, sign_j in term:
                block = np.outer(wi, transform[j] * sign_j)
                hessian += factor * np.kron(block, jac[i] @ jac[j].T)
    return hessian, rhs.ravel(), float(future_scale)


def fit():
    manifest = base.read("training_pairs154.json")
    arrays, fits = {}, {}
    with np.load(base.DATA, allow_pickle=False) as flux, np.load(base.OPERATOR, allow_pickle=False) as op, \
            np.load(HERE/"flux_ridge150.npz", allow_pickle=False) as release, \
            np.load(base.PARAMS, allow_pickle=False) as parity:
        for held in (0, 1):
            prefix = f"L{held}_"
            data, _, _, ratio, target, _ = base.training_inputs(held, flux)
            scan = base.build(held)
            w = np.vstack((scan.calibration["weights"], scan.calibration["offset"]))
            x = base.designs(data, ratio, scan.calibration, release["native_indices"])
            design = np.column_stack((x - scan.model.mean_x, np.ones(len(x))))
            fit_ids = data["fit"]
            gram = np.zeros((len(w), len(w)))
            gram[:-1, :-1] = scan.model.gram
            gram[-1, -1] = len(fit_ids)
            pairs = manifest["folds"][f"L{held}"]["fit"]["pairs"]
            names = [pair[k] for pair in pairs for k in ("a", "b")]
            assert len(names) == len(set(names)) == 52 and set(names) <= set(data["ids"][fit_ids])
            rows = [data["ids"].tolist().index(n) for n in names]
            op_rows = [op[prefix+"ids"].tolist().index(n) for n in names]
            map_idx = op[prefix+"row_operator"][op_rows]
            jac = op[prefix+"jac"][map_idx].astype(float)
            zero = op[prefix+"offset"][map_idx].astype(float) - op[prefix+"target"][op_rows].astype(float)
            x = design[rows]
            z = x @ w
            residual = zero + np.einsum("ij,ijk->ik", z, jac)
            inverse = cho_solve(cho_factor(gram, lower=True), x.T)
            kernel = x @ inverse
            eig, vec = np.linalg.eigh((kernel + kernel.T) / 2)
            keep = eig > eig.max() * 1e-12
            transform = vec[:, keep] * np.sqrt(eig[keep])
            back = inverse @ (vec[:, keep] / np.sqrt(eig[keep]))
            np.testing.assert_allclose(x @ back, transform, atol=2e-8, rtol=1e-8)
            scale = len(fit_ids) * z.shape[1] * np.mean(target[fit_ids]**2)
            hi, ri, es = future_system(transform, jac, residual, zero, scale, False)
            hp, rp, ep = future_system(transform, jac, residual, zero, scale, True)
            checks = {}
            for alpha in GRID:
                normal = np.eye(len(ri)) + (1-alpha)*hi + alpha*hp
                rhs = (1-alpha)*ri + alpha*rp
                solution = solve(normal, rhs, assume_a="pos")
                np.testing.assert_allclose(normal @ solution, rhs, atol=2e-8, rtol=1e-8)
                total = w + back @ solution.reshape(-1, z.shape[1])
                arrays[key(held, alpha)] = total
                if alpha in (0., 1.):
                    name = "individual" if alpha == 0 else "paired"
                    previous = parity[prefix+name]
                    err = np.max(np.abs(total-previous))
                    np.testing.assert_allclose(total, previous, atol=1e-8, rtol=5e-8)
                    checks[name] = float(err)
            fits[f"L{held}"] = dict(fit_pairs=len(pairs), fit_cases=len(fit_ids),
                                     endpoint_max_abs_weight_difference=checks,
                                     issue_energy_sum=float(scale),
                                     single_aux_scale=es, pair_aux_scale=ep)
    base.atompack(PARAMS, **arrays)
    weights.cache_clear()
    sources = [Path(__file__), HERE/"training_pairs154.json", base.DATA, base.PARAMS, base.OPERATOR,
               HERE/"paired_linear154.py", HERE/"scan_moments153.npz", HERE/"flux_ridge150.npz", PARAMS]
    save(FIT, dict(protocol="Unchanged release initial-state expected ridge objective plus (1-alpha)*"
                   "normalized single-future MSE + alpha*normalized paired-future MSE, using exactly "
                   "the 154 fit members, label normalization and clean registered sensor inputs.",
                   folds=fits, source_sha256={p.name:base.digest(p) for p in sources}))
    print("Fitted and verified both endpoint models.", flush=True)


def select():
    from select_balanced155 import HOURLY_CACHE, selection_data, score_states, choose

    folds = {}
    with np.load(base.DATA, allow_pickle=False) as flux:
        for held in (0, 1):
            sel = selection_data(held)
            data = base.training_inputs(held, flux)[0]
            ids = list(sel.ids)
            lookup = {n: i for i, n in enumerate(data["ids"].tolist())}
            rows = np.array([lookup[n] for n in ids])
            assert set(rows) == set(data["selection"])
            bank = base.build(held)
            scan = bank.calibration
            obs = np.asarray(sel.measured, dtype=float)
            assert obs.shape == (16, 17, 16, 3)
            mask = scan["mask"]
            assert np.isfinite(obs[:, mask]).all()
            local = ((obs - scan["local_mean"]) / scan["local_sd"])[:, mask].reshape(len(rows), -1)
            common = np.zeros((len(rows), 17, 10), dtype=np.float32)
            common[:, :, 6:] = data["common"][rows].numpy()
            x = np.column_stack((local, common.reshape(len(rows), -1), data["context"][rows].numpy()))
            x = np.column_stack((x-bank.model.mean_x, np.ones(len(rows))))
            scores = {alpha:score_states(sel, x @ weights(held, alpha)) for alpha in GRID}
            chosen = choose(scores)
            folds[f"L{held}"] = dict(selected_alpha=chosen, selection_ids=ids, scores=scores,
                                     feasible={a:all(scores[a][k] <= scores[0.][k] for k in
                                                     ("abs_xe12_pct", "common_pct")) for a in GRID})
    src = [Path(__file__), FIT, PARAMS, HERE/"select_balanced155.py", HERE/"selection_rule155.json",
           HERE/"training_pairs154.json", HERE/"training_pair_fields154.npz"]
    save(SELECTION, dict(protocol="Freeze each fold using only the 16 selection windows (8 pairs). Same "
                         "registered noisy observations, native endpoint scoring and eligibility rule as GRU.",
                         folds=folds, source_sha256={p.name:base.digest(p) for p in src},
                         optional_hourly_diagnostic_sha256=base.digest(HOURLY_CACHE) if HOURLY_CACHE.is_file() else None))
    print("Frozen ridge mixture selection", {k:v["selected_alpha"] for k,v in folds.items()}, flush=True)


@torch.inference_mode()
def evaluate():
    receipt = json.loads(SELECTION.read_bytes())
    assert receipt["source_sha256"][PARAMS.name] == base.digest(PARAMS)
    archived = {r["case"]:r for r in base.read("archive_window141.json")["cases"]}
    old = base.read("paired_linear154.json")
    seven = [(p["a"],p["b"]) for p in old["seven_pairs"]]
    pair_ids = {n for p in seven for n in p}
    with np.load(base.DATA, allow_pickle=False) as f:
        ids, thermal, hashes = f["ids"].tolist(), f["region_flux"], f["raw_sha256"]
    with np.load(HERE/"flux_ridge150.npz", allow_pickle=False) as reg:
        sites, coords = reg["native_indices"], reg["coordinates"]
    windows, pair_fields = [], {}
    for previous in old["cases"]:
        cid = previous["case"]
        row, i = archived[cid], ids.index(cid)
        assert str(hashes[i]) == row["provenance"]["trajectory_sha256"]
        with np.load(base.checked_path(cid)) as archive:
            np.testing.assert_array_equal(coords, archive["assemblies"])
            req = base.request_for(row, archive, np.arange(13))
            truth = archive["reference"]
        req = base.flux_request(req, base.matched_noise(cid, thermal[i], sites, sites))
        held = row["layout"]
        alpha = receipt["folds"][f"L{held}"]["selected_alpha"]
        phys = base.physical_model(held)
        norm2 = float(phys.eq_ix[held,1].square().sum())
        move = truth[1:,1] - truth[:1,1]
        window = dict(case=cid, group=row["group"], layout=held, selected_alpha=alpha,
                      signal=base.xe_components(move, norm2).mean(axis=0).tolist(), methods={})
        if cid in pair_ids:
            pair_fields[cid] = {"truth":truth[:,1]}
        for name, mix in (("individual", 0.), ("selected", alpha)):
            z = estimate(held, req["history"], mix)
            state = phys.inventory(torch.from_numpy(z)*phys.coef_scale, torch.tensor(held))
            pred = base.physical_from_start(req, state)
            e = base.errors(pred, truth)
            components = base.xe_components(pred[1:,1]-pred[:1,1]-move, norm2).mean(axis=0)
            metrics = dict(issue_I_Xe=e[0,:2].tolist(), future_I_Xe_q=e[1:].mean(axis=0).tolist(),
                           h12_Xe=float(e[-1,1]), components=components.tolist())
            window["methods"][name] = metrics
            if name == "individual":
                for k in ("issue_I_Xe", "future_I_Xe_q", "components"):
                    np.testing.assert_allclose(metrics[k], previous["methods"][name][k], rtol=1e-6, atol=1e-8)
            if cid in pair_ids:
                pair_fields[cid][name] = pred[:,1]
        windows.append(window)
    pairs = []
    parts = {m:[] for m in ("individual", "selected", "truth")}
    levels = {m:[] for m in parts}
    for i, (a,b) in enumerate(seven):
        def inc(cid, name):
            return base.decompose(pair_fields[cid][name])["within_layer_evolution"][-1]
        held = archived[a]["layout"]
        eq_rms = base.physical_model(held).eq_ix[held,1].square().mean().sqrt().item()
        for m in parts:
            left, right = inc(a,m), inc(b,m)
            parts[m].append(np.array([(left+right)/2, (left-right)/2])/eq_rms)
            levels[m].extend([pair_fields[cid][m][-1]/eq_rms for cid in (a,b)])
        here = {m:float(100*np.linalg.norm(parts[m][-1][1]-parts["truth"][-1][1])
                                /np.linalg.norm(parts["truth"][-1][1])) for m in ("individual", "selected")}
        np.testing.assert_allclose(here["individual"], old["seven_pairs"][i]["error_pct"]["individual"],
                                   rtol=1e-6, atol=1e-8)
        pairs.append(dict(a=a, b=b, error_pct=here))
    groups = sorted({w["group"] for w in windows})
    assert (len(windows), len(pairs), len(groups)) == (52,7,16)
    def group_mean(get):
        return np.mean([np.mean([get(w) for w in windows if w["group"]==g], axis=0) for g in groups], axis=0)
    den = group_mean(lambda w:w["signal"])
    result = {}
    reference = np.asarray(parts["truth"])
    for name in ("individual", "selected"):
        parts_error = np.asarray(parts[name]) - reference
        components = 100*np.sqrt(np.sum(parts_error**2,axis=(0,2)) / np.sum(reference**2,axis=(0,2)))
        target_level = np.asarray(levels["truth"])
        level_error = 100*np.linalg.norm(np.asarray(levels[name])-target_level) / np.linalg.norm(target_level)
        result[name] = dict(future_I_Xe_q=group_mean(lambda w:w["methods"][name]["future_I_Xe_q"]).tolist(),
                            h12_Xe=float(group_mean(lambda w:w["methods"][name]["h12_Xe"])),
                            issue_I_Xe=group_mean(lambda w:w["methods"][name]["issue_I_Xe"]).tolist(),
                            spatial_change_core_axial_within_pct=(100*np.sqrt(group_mean(
                                lambda w:w["methods"][name]["components"])/den)).tolist(),
                            median_seven=float(np.median([p["error_pct"][name] for p in pairs])),
                            pooled_common_contrast_pct=components.tolist(),
                            pooled_seven=dict(abs_xe12_pct=float(level_error), common_pct=float(components[0]),
                                              contrast_pct=float(components[1])))
    sources = [Path(__file__), PARAMS, FIT, SELECTION, HERE/"paired_linear154.json", HERE/"flux_data150.npz",
               HERE/"paired_linear154.py", HERE/"archive_window141.json", HERE/"select_balanced155.py"]
    group_delta = [np.mean([w["methods"]["selected"]["future_I_Xe_q"][1]
                            - w["methods"]["individual"]["future_I_Xe_q"][1]
                            for w in windows if w["group"] == group]) for group in groups]
    draws = np.random.default_rng(155).integers(len(groups), size=(20000, len(groups)))
    limits = np.percentile(np.asarray(group_delta)[draws].mean(axis=1), [2.5,97.5]).tolist()
    group_audit = dict(selected_minus_individual_pp=dict(zip(groups,group_delta)),
                       bootstrap_95pct_mean_change_pp=limits, resamples=20000, seed=155)
    save(RESULT, dict(protocol="Two independently frozen ridge mixture weights, one per fold; same native "
                      "nonlinear physics and held-out 52-window/7-pair replay as 154. Same per-case observations "
                      "as 154. Pooled common/difference errors use half-sum/half-difference normalized by "
                      "their separate native energies and by the layout equilibrium Xe RMS before pooling.",
                      folds={k:v["selected_alpha"] for k,v in receipt["folds"].items()},
                      group_equal=result, group_comparison=group_audit, seven_pairs=pairs, cases=windows,
                      source_sha256={p.name:base.digest(p) for p in sources}))
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit","select","evaluate","all"), default="all", nargs="?")
    step = parser.parse_args().stage
    torch.set_num_threads(1)
    if step in ("fit","all"):
        fit()
    if step in ("select","all"):
        select()
    if step in ("evaluate","all"):
        evaluate()
