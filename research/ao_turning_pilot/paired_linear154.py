"""Give the fixed thermal-flux Ridge the same future labels as the paired GRU.

The registered initial-state fit is quadratic, and the training-only forecast
map is affine. Their joint optimum can be solved exactly in the row space of
the training cases used for the auxiliary loss. Evaluation uses native physics.
"""
import json
from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve
import torch

from acceptance147 import errors, read, request_for
from channel_choice137 import digest
from contrast144 import checked_path, decompose
from fit_flux150 import DATA, training_inputs
from flux_scores150 import HERE, flux_request, matched_noise
from flux_skill152 import xe_components
from masked_observer153 import build
from network_start141 import atompack
from persistence148 import physical_from_start
from runtime147 import physical_model


OPERATOR = HERE / "paired_operator154.npz"
PARAMS = HERE / "paired_linear154.npz"
METHODS = ("issue", "individual", "paired")


def designs(data, ratio, scan, sites):
    obs = ratio[:, :, sites, :]
    local = ((obs - scan["local_mean"]) / scan["local_sd"])[:, scan["mask"]].reshape(len(obs), -1)
    common = np.zeros((len(obs), 17, 10), dtype=np.float32)
    common[:, :, 6:] = data["common"].numpy()
    return np.column_stack((local, common.reshape(len(obs), -1), data["context"].numpy()))


def auxiliary_adjustment(gram, paired_x, base_z, case_maps, case_offset, target, mode, initial_energy):
    """Minimize the exact base-loss increase plus one normalized future-field loss."""
    # The last coordinate represents the unpenalized intercept. In centered coordinates
    # its Hessian is n_fit, so it can move under an additional future-field target.
    cholesky = cho_factor(gram, lower=True)
    inverse_rows = cho_solve(cholesky, paired_x.T)
    kernel = paired_x @ inverse_rows
    eig, vec = np.linalg.eigh((kernel + kernel.T) / 2)
    keep = eig > eig.max() * 1e-12
    transform = vec[:, keep] * np.sqrt(eig[keep])
    back = inverse_rows @ (vec[:, keep] / np.sqrt(eig[keep]))
    np.testing.assert_allclose(paired_x @ back, transform, atol=2e-8, rtol=1e-8)
    nfit = int(gram[-1, -1])
    nrows, nstate = base_z.shape
    nf = target.shape[1]
    rank = transform.shape[1]
    base_residual = case_offset + np.einsum("ij,ijk->ik", base_z, case_maps) - target
    at_zero = case_offset - target
    if mode == "paired":
        at_zero = at_zero[::2] - at_zero[1::2]
        terms = [[(i, 1), (i+1, -1)] for i in range(0, nrows, 2)]
    else:
        terms = [[(i, 1)] for i in range(nrows)]
    aux_scale = np.mean(at_zero**2)
    assert aux_scale > 0 and initial_energy > 0
    multiplier = (nfit * nstate * initial_energy) / (len(terms) * nf * aux_scale)
    normal = np.eye(rank*nstate)
    rhs = np.zeros((rank, nstate))
    for term in terms:
        residual = sum(s * base_residual[i] for i,s in term)
        for i, sign_i in term:
            ci = sign_i * transform[i]
            rhs -= multiplier * np.outer(ci, case_maps[i] @ residual)
            for j, sign_j in term:
                block = np.outer(ci, sign_j * transform[j])
                normal += multiplier * np.kron(block, case_maps[i] @ case_maps[j].T)
    solution = solve(normal, rhs.ravel(), assume_a="pos").reshape(rank, nstate)
    delta = back @ solution
    updated = base_residual + np.einsum("ij,ijk->ik", paired_x @ delta, case_maps)
    def loss(res):
        return np.mean([np.mean(sum(s*res[i] for i,s in term)**2) for term in terms]) / aux_scale
    old, new = loss(base_residual), loss(updated)
    penalty = np.sum(solution**2)/(nfit*nstate*initial_energy)
    assert new + penalty <= old + 1e-9
    return delta, dict(fit_pairs=nrows//2, training_row_rank=rank, issue_scale=float(initial_energy),
                       future_scale=float(aux_scale), aux_before=float(old), aux_after=float(new),
                       normalized_issue_objective_increase=float(penalty))


def compile_parameters():
    arrays, fits = {}, {}
    manifest = read("training_pairs154.json")
    with np.load(DATA, allow_pickle=False) as f, np.load(OPERATOR, allow_pickle=False) as op, \
            np.load(HERE/"flux_ridge150.npz", allow_pickle=False) as release:
        for held in (0, 1):
            key = f"L{held}_"
            data, _, _, ratio, target, _ = training_inputs(held, f)
            fit = data["fit"]
            scan = build(held)
            x = designs(data, ratio, scan.calibration, release["native_indices"])
            w = np.vstack((scan.calibration["weights"], scan.calibration["offset"]))
            complete = np.column_stack((x - scan.model.mean_x, np.ones(len(x))))
            gram = np.zeros((w.shape[0], w.shape[0]))
            gram[:-1,:-1] = scan.model.gram
            gram[-1,-1] = len(fit)
            pairs = manifest["folds"][f"L{held}"]["fit"]["pairs"]
            names = [p[k] for p in pairs for k in ("a","b")]
            assert set(names) <= set(data["ids"][fit]) and len(names) == len(set(names))
            rows = [data["ids"].tolist().index(n) for n in names]
            operator_rows = [op[key+"ids"].tolist().index(n) for n in names]
            map_idx = op[key+"row_operator"][operator_rows]
            maps = op[key+"jac"][map_idx].astype(float)
            offset = op[key+"offset"][map_idx].astype(float)
            truth = op[key+"target"][operator_rows].astype(float)
            paired_x = complete[rows]
            z = paired_x @ w
            arrays[key+"issue"] = w
            fits[str(held)] = {}
            for mode in METHODS[1:]:
                delta, fit_info = auxiliary_adjustment(gram, paired_x, z, maps, offset, truth, mode,
                                                      np.mean(target[fit]**2))
                arrays[key+mode] = w + delta
                fits[str(held)][mode] = fit_info
    atompack(PARAMS, **arrays)
    return fits


def estimate(held, history, params, method):
    bank = build(held)
    x, available = bank.design(history, None)
    if not available.all():
        raise ValueError("This paired-fit comparison requires the full registered scan")
    return np.r_[x-bank.model.mean_x, 1.] @ params[f"L{held}_{method}"]


@torch.inference_mode()
def evaluate():
    archived = {r["case"]:r for r in read("archive_window141.json")["cases"]}
    old = {r["case"]:r for r in read("flux_scores150.json")["cases"]}
    seven = read("match_public144.json")["group_disjoint_strict_pairs"]
    needed = {p[k] for p in seven for k in ("a","b")}
    with np.load(DATA, allow_pickle=False) as f:
        ids, thermal, hashes = f["ids"].tolist(), f["region_flux"], f["raw_sha256"]
    with np.load(HERE/"flux_ridge150.npz") as reg:
        sites, coords = reg["native_indices"], reg["coordinates"]
    windows, pair_fields = [], {}
    with np.load(PARAMS, allow_pickle=False) as params:
        for cid, reference_score in old.items():
            row, i = archived[cid], ids.index(cid)
            assert str(hashes[i]) == row["provenance"]["trajectory_sha256"]
            with np.load(checked_path(cid)) as archive:
                np.testing.assert_array_equal(archive["assemblies"], coords)
                request = request_for(row, archive, np.arange(13))
                truth = archive["reference"]
            request = flux_request(request, matched_noise(cid, thermal[i], sites, sites))
            held = row["layout"]
            phys = physical_model(held)
            norm2 = float(phys.eq_ix[held, 1].square().sum())
            evolution = truth[1:,1] - truth[:1,1]
            status = dict(case=cid, group=row["group"], methods={},
                          signal=xe_components(evolution, norm2).mean(axis=0).tolist())
            if cid in needed:
                pair_fields[cid] = {"truth":truth[:,1]}
            for name in METHODS:
                z = estimate(held, request["history"], params, name)
                state = phys.inventory(torch.from_numpy(z)*phys.coef_scale, torch.tensor(held))
                pred = physical_from_start(request, state)
                err = errors(pred, truth)
                if name == "issue":
                    np.testing.assert_allclose(err[1:,1].mean(),
                                               reference_score["hourly"]["flux_ridge_physical"]["Xe_pct"],
                                               rtol=0, atol=1e-9)
                components = xe_components(pred[1:,1] - pred[:1,1] - evolution, norm2).mean(axis=0)
                status["methods"][name] = dict(issue_I_Xe=err[0,:2].tolist(), future_I_Xe_q=err[1:].mean(axis=0).tolist(),
                                               components=components.tolist())
                if cid in needed:
                    pair_fields[cid][name] = pred[:,1]
            windows.append(status)
    pairs = []
    for p in seven:
        a,b = pair_fields[p["a"]],pair_fields[p["b"]]
        moves = {k:decompose(a[k]-b[k])["within_layer_evolution"][-1] for k in a}
        t = moves.pop("truth")
        pairs.append(dict(a=p["a"], b=p["b"], error_pct={k:float(100*np.linalg.norm(v-t)/np.linalg.norm(t))
                                                        for k,v in moves.items()}))
    groups = sorted({r["group"] for r in windows})
    def group_mean(get):
        return np.mean([np.mean([get(r) for r in windows if r["group"]==g],axis=0) for g in groups],axis=0)
    result = {}
    den = group_mean(lambda r:r["signal"])
    for name in METHODS:
        result[name] = dict(future_I_Xe_q=group_mean(lambda r:r["methods"][name]["future_I_Xe_q"]).tolist(),
                            issue_I_Xe=group_mean(lambda r:r["methods"][name]["issue_I_Xe"]).tolist(),
                            spatial_change_core_axial_within_pct=(100*np.sqrt(group_mean(
                                lambda r:r["methods"][name]["components"])/den)).tolist(),
                            median_seven=float(np.median([v["error_pct"][name] for v in pairs])))
    assert len(windows)==52 and len(groups)==16 and len(pairs)==7
    np.testing.assert_allclose(result["issue"]["median_seven"],17.755516860058073,rtol=0,atol=1e-7)
    return result, pairs, windows


def main():
    torch.set_num_threads(1)
    fits = compile_parameters()
    results, pairs, windows = evaluate()
    sources = [Path(__file__), OPERATOR, PARAMS, HERE/"scan_moments153.npz", HERE/"flux_ridge150.npz",
               HERE/"training_pairs154.json", HERE/"flux_scores150.json", HERE/"match_public144.json"]
    report = dict(protocol="Exact minimum of the release-150 noise-regularized coefficient objective "
                  "plus an affine forecast auxiliary. Each objective is divided by its zero-state "
                  "fit-only scale and gets equal weight. The extra term is evaluated on clean "
                  "registered fit histories. Both augmented arms use the same labels/rows and alpha. "
                  "Only global fit-pair energy normalizes the extra term; no test denominator is used.",
                  fits=fits, group_equal=results, seven_pairs=pairs, cases=windows,
                  source_sha256={p.name:digest(p) for p in sources})
    path = HERE / "paired_linear154.json"
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf8")
    tmp.replace(path)
    print(json.dumps(results))


if __name__ == "__main__":
    main()
