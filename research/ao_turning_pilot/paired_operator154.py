"""Fit/selection-only local linearizations for the 12-hour within-layer Xe increment."""
import json
import numpy as np
import torch

from physical_gru153 import HERE, SEQUENCE, digest, physical_model
from forecast147 import LoadPlan


PAIRS = HERE / "training_pairs154.json"
LABELS = HERE / "training_pair_fields154.npz"
OPERATOR = HERE / "paired_operator154.npz"
EPSILON = .001


def within(values):
    cube = values.reshape(*values.shape[:-1], 29, 157)
    return (cube - cube.mean(axis=-1, keepdims=True)).reshape(values.shape)


def evolve(model, layout, plan, z):
    z = torch.as_tensor(z, dtype=torch.float64)
    state = model.inventory(z * model.coef_scale, layout)
    start = state[:, 1].clone()
    clock = plan.clock(12.)
    for a, b in zip(clock[:-1], clock[1:]):
        load = state.new_tensor(plan.interval(a, b))
        state = model.advance(state, load, load, layout, float(b-a))
    scale = model.eq_ix[layout, 1].square().mean().sqrt()
    return within(((state[:, 1] - start) / scale).numpy())


@torch.inference_mode()
def compile_operator():
    torch.set_num_threads(2)
    selection = json.loads(PAIRS.read_bytes())
    arrays, diagnostics = {}, {}
    with np.load(LABELS, allow_pickle=False) as labels:
        lab = {cid: i for i, cid in enumerate(labels["ids"].tolist())}
        raw = labels["xe_12h"].astype(float) - labels["xe_0"].astype(float)
    for held in (0, 1):
        fold = selection["folds"][f"L{held}"]
        model = physical_model(held)
        with np.load(SEQUENCE/f"L{held}"/"training_data.npz") as train:
            fit = train["fit"]
            fit_ids = train["ids"][fit].tolist()
            assert set(fit_ids) == set(fold["fit"]["split_ids"])
            ids = sorted({pair[k] for split in ("fit","selection") for pair in fold[split]["pairs"] for k in ("a","b")})
            assert set(ids) <= set(fit_ids + train["ids"][train["selection"]].tolist())
            all_target = dict(zip(train["ids"][:80].tolist(),train["curr_standardized"][:80]))
        basis_for = {}
        concrete = {}
        target, jacobians, offsets, indexes = [], [], [], []
        for cid in ids:
            window = selection["windows"][cid]
            layout = window["layout"]
            assert layout != held
            group = (layout, tuple(tuple(t) for t in window["future_steps"]))
            if group not in basis_for:
                center = np.mean([all_target[k] for k in fit_ids if selection["windows"][k]["layout"] == layout],axis=0)
                center = np.asarray(center, dtype=np.float64)
                plan = LoadPlan(dict(segments=window["future_steps"],terminal_load_fraction=window["future_ends"][-1]),
                                window["issue_load"])
                delta = EPSILON*np.eye(12)
                moved = evolve(model, layout, plan, np.vstack((center, center+delta, center-delta)))
                jac = (moved[1:13] - moved[13:])/(2*EPSILON)
                basis_for[group] = len(offsets)
                jacobians.append(jac)
                offsets.append(moved[0]-center@jac)
                concrete[group] = plan
            indexes.append(basis_for[group])
            eq_rms = model.eq_ix[layout,1].square().mean().sqrt().item()
            target.append(within(raw[lab[cid]] / eq_rms))
        exact = {}
        id_idx = {cid:i for i,cid in enumerate(ids)}
        for group, plan in concrete.items():
            subset = [cid for cid, key in zip(ids,indexes) if key == basis_for[group]]
            values = evolve(model, group[0], plan, np.stack([all_target[cid] for cid in subset]))
            exact.update(zip(subset,values))
        lin = {cid: offsets[k] + np.asarray(all_target[cid]) @ jacobians[k] for cid,k in zip(ids,indexes)}
        by_split = {}
        for split in ("fit","selection"):
            linearization, exact_error, signals = [], [], []
            for pair in fold[split]["pairs"]:
                a,b = pair["a"],pair["b"]
                linear = lin[a]-lin[b]
                native = exact[a]-exact[b]
                actual = target[id_idx[a]]-target[id_idx[b]]
                linearization.append(np.sum((linear-native)**2))
                exact_error.append(np.sum((native-actual)**2))
                signals.append(np.sum(actual**2))
            by_split[split] = dict(pairs=len(signals),
                linear_minus_nonlinear_pct_of_true_signal=100*np.sqrt(np.sum(linearization)/np.sum(signals)),
                native_solver_error_at_projected_true_start_pct=100*np.sqrt(np.sum(exact_error)/np.sum(signals)))
        diagnostics[f"L{held}"] = by_split
        block = dict(ids=np.asarray(ids), row_operator=np.asarray(indexes), target=np.stack(target),
                     offset=np.stack(offsets), jac=np.stack(jacobians))
        arrays.update({f"L{held}_{key}":val for key,val in block.items()})
    temp = OPERATOR.with_suffix(".partial")
    with temp.open("wb") as f:
        np.savez_compressed(f, **arrays)
    temp.replace(OPERATOR)
    result = dict(protocol="F(z) is the signed 12h Xe increment with each native layer mean removed, divided by "
                "the loading equilibrium Xe RMS. One affine tangent for each training loading and exact plan; "
                "center is the mean standardized state of the 64 fit rows restricted to that loading. "
                "Only matched members within fit/selection; selection labels never supply a fit center. "
                "Approximation checks evaluate at a trajectory's archived projected true starting state.",
                epsilon=EPSILON, validation=diagnostics,
                sha256={p.name:digest(p) for p in (PAIRS,LABELS,OPERATOR,HERE/"paired_operator154.py")})
    dest=HERE/"paired_operator154.json"
    dest.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n",encoding="utf8")
    print(json.dumps(diagnostics), flush=True)


if __name__ == "__main__":
    compile_operator()
