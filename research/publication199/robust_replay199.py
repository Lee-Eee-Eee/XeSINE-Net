"""Matched-covariance robust fits and frozen neural interventions."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import os
from pathlib import Path
import sys
from time import perf_counter

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

HERE = Path(__file__).resolve().parent
V197 = HERE.parent / "publication197"
sys.path.insert(0, str(V197))

import numpy as np
import torch

from corr_assimilation197 import atomic_json, load_model, read, SEEDS, signature
from evaluate197 import (_condition_metrics, _frozen_h4, _preload_physics, _receipt,
                         CACHE, CONDITIONS, HUBER, METRICS, OLD, data196)
from corr_models197 import prepare_case
from woodbury197 import HUBER_THRESHOLD, woodbury_posterior


NEURAL = "XeSINE-Corr"
FIT_METHODS = ("Huber-converged", "Student-t3", "Huber-with-neural-bias")
TOL = 1e-9


def weights(u, nu):
    if nu is None:
        return HUBER_THRESHOLD / np.maximum(np.abs(u), HUBER_THRESHOLD)
    return (nu + 1) / (nu + u * u)


def robust_fit(jac, U, residual, sqrt_d, nu=None, first=None):
    """MAP on physical rows with profiled Gaussian common modes; rho is per reading."""
    x = np.column_stack((jac, U)) / sqrt_d[:, None]
    y = residual / sqrt_d
    identity = np.eye(x.shape[1])

    def loss(beta):
        u = y - x @ beta
        if nu is None:
            a = np.abs(u)
            cut = HUBER_THRESHOLD
            rho = np.where(a <= cut, .5 * u * u, cut * (a - .5 * cut))
        else:
            rho = .5 * (nu + 1) * np.log1p(u * u / nu)
        return .5 * (beta @ beta) + 2 * rho.sum()

    precision = 2 * np.ones_like(y)
    state = np.linalg.solve(identity + x.T @ (precision[:, None] * x), x.T @ (precision * y))
    if first is not None:
        state = first.copy()
    previous = loss(state)
    for i in range(1, 10001):
        precision = 2 * weights(y - x @ state, nu)
        updated = np.linalg.solve(identity + x.T @ (precision[:, None] * x), x.T @ (precision * y))
        current = loss(updated)
        if current > previous + 1e-9 * max(abs(previous), 1):
            raise ArithmeticError("Robust objective increased")
        residual_new = y - x @ updated
        gradient = updated - x.T @ (2 * weights(residual_new, nu) * residual_new)
        step = np.linalg.norm(updated - state, np.inf) / max(1., np.linalg.norm(state, np.inf))
        stationarity = np.linalg.norm(gradient, np.inf) / max(1., np.linalg.norm(updated, np.inf))
        if step <= TOL and stationarity <= 10 * TOL:
            return updated, dict(iterations=i, stationarity=float(stationarity),
                                 step=float(step), objective=float(current))
        state, previous = updated, current
    raise ArithmeticError(f"Robust fit exceeded iteration budget: {nu=}, {step=}, {stationarity=}")


def continue197(jac, residual, sqrt_d, valid, U, initial):
    """Continue the published four-update rule without introducing a different loss."""
    state = initial.clone()
    jac_t = jac.transpose(-2, -1)
    scale = .5 * sqrt_d.square()
    done = torch.zeros_like(valid[:, 0])
    result = state.clone()
    counts = torch.zeros(len(valid), dtype=torch.int64)
    steps = torch.zeros(len(valid), dtype=torch.float64)
    for i in range(1, 2001):
        u = (residual - (state.unsqueeze(-2) @ jac_t).squeeze(-2)) / sqrt_d
        q = valid * (HUBER_THRESHOLD / u.abs().clamp_min(HUBER_THRESHOLD))
        updated = woodbury_posterior(jac, residual, q / scale, U)
        step = (updated - state).abs().amax(-1) / state.abs().amax(-1).clamp_min(1.)
        settled = (step <= TOL) & ~done
        result[settled], counts[settled], steps[settled] = updated[settled], i, step[settled]
        done |= settled
        if done.all():
            break
        state = torch.where(done[:, None], result, updated)
    if not done.all():
        raise ArithmeticError(f"Legacy reweighting did not converge at views {(~done).nonzero().flatten().tolist()}")
    return result.numpy(), [dict(additional_iterations=int(n), step=float(s))
                            for n, s in zip(counts, steps, strict=True)]


def score_starts(starts, context, physics):
    truth, fc, q_ref, coords, vols = context
    scores, residuals = [], []
    reference_change = q_ref[1] - q_ref[0]
    amplitude = 100 * np.linalg.norm(reference_change) / np.linalg.norm(q_ref[0])
    for batch in np.array_split(starts, (len(starts) + 15) // 16):
        fields, _ = physics.forecast(torch.as_tensor(batch, dtype=torch.float64),
                                     fc.layout, fc.plan, fc.clock, fc.hours)
        q = fc.readout(fields.numpy())
        residual = (q[:, 1] - q[:, 0]) - reference_change
        residuals.extend(residual)
        for initial, numerator in zip(batch, 100 * np.linalg.norm(residual, axis=-1), strict=True):
            iodine = OLD.projected_iodine(np.log(initial / truth), vols, len(coords[1]) - 1)
            xr = OLD.legacy.signal_axes(truth, coords[1], coords[2])[1]
            xp = OLD.legacy.signal_axes(initial, coords[1], coords[2])[1]
            metrics = (np.sqrt((vols * iodine**2).sum() / vols.sum()), abs(xp - xr),
                       numerator / np.linalg.norm(reference_change), numerator / np.linalg.norm(q_ref[0]))
            scores.append(dict(zip(METRICS, map(float, metrics), strict=True)))
    return scores, np.array(residuals), float(amplitude)


def verify_scores(expected, observed):
    a, b = (np.array([d[k] for k in METRICS]) for d in (expected, observed))
    np.testing.assert_allclose(a, b, rtol=0., atol=1e-8)
    return float(np.max(np.abs(a - b)))


@torch.inference_mode()
def replay(filename, checkpoint, archived, fingerprint, physics):
    with np.load(filename, allow_pickle=False) as arrays:
        name = str(arrays["case"])
        assert str(arrays["fingerprint"]) == fingerprint
        assert filename.stem.split("__", 1)[1] == name
        views = arrays["conditions"].tolist()
        assert views == list(data196.EVAL_VIEWS)
        original = archived[name]
        rows = prepare_case(arrays)
        context = data196.score_context(arrays, h4=_frozen_h4())
        J, r, s, V, U, z0, q0 = [rows[key] for key in ("jac", "r_c", "sqrt_d", "valid", "U", "z0", "q0")]

        members, biases, precision_only, bias_only = [], [], [], []
        for model in checkpoint:
            full, precision, b = model(rows)
            members.append(full)
            biases.append(b)
            precision_only.append(woodbury_posterior(J, r, precision, U))
            bias_only.append(woodbury_posterior(J, r - b, q0 / (.5 * s.square()), U))
        bias = torch.stack(biases).mean(0).numpy()
        old_fixed, legacy_trace = continue197(J, r, s, V, U, z0)
        updates = {HUBER: z0.numpy(), NEURAL: torch.stack(members).mean(0).numpy(),
                   "Precision-only": torch.stack(precision_only).mean(0).numpy(),
                   "Bias-only": torch.stack(bias_only).mean(0).numpy(),
                   "Huber-rule-converged": old_fixed}
        updates.update({key: [] for key in FIT_METHODS})
        certificates = {}
        for i, view in enumerate(views):
            keep = V[i].numpy()
            inputs = J[i].numpy()[keep], U[i].numpy()[keep], r[i].numpy()[keep], s[i].numpy()[keep]
            hub, hub_info = robust_fit(*inputs)
            t_fit, t_info = robust_fit(*inputs, nu=3)
            t_check, t_check_info = robust_fit(*inputs, nu=3, first=hub)
            t_distance = float(np.max(np.abs(t_fit - t_check)))
            if t_check_info["objective"] < t_info["objective"]:
                t_fit, t_info = t_check, t_check_info
            xb, fact, yc, sig = inputs
            hybrid, hybrid_info = robust_fit(xb, fact, yc - bias[i, keep], sig)
            fit = dict(zip(FIT_METHODS, (hub, t_fit, hybrid), strict=True))
            for key, state in fit.items():
                updates[key].append(state[:12])
            certificates[view] = dict(zip(FIT_METHODS, (hub_info, t_info, hybrid_info), strict=True))
            certificates[view]["Student_t3_start_difference_max_abs"] = t_distance
            certificates[view]["Huber-rule-converged"] = legacy_trace[i]
        starts, tags = [arrays["truth"]], [("True issue", views[0])]
        for arm, delta in updates.items():
            fields = arrays["prior_issue"] * np.exp(np.einsum("vm,min->vin", delta, arrays["B_a"]))
            starts.extend(fields)
            tags.extend((arm, view) for view in views)
        scores, vectors, amp = score_starts(np.stack(starts), context, physics)
        parity = verify_scores(original["true_issue"], scores[0])
        issue_norm = float(vectors[0] @ vectors[0])
        by_model = {arm: {} for arm in updates}
        terms = {arm: {} for arm in updates}
        for (arm, view), score, vec in zip(tags[1:], scores[1:], vectors[1:], strict=True):
            by_model[arm][view] = score
            if arm in (NEURAL, HUBER):
                parity = max(parity, verify_scores(original["models"][arm]["ensemble"][view], score))
            change = vec - vectors[0]
            extra_sq = float(change @ change)
            cross_term = float(2 * change @ vectors[0])
            power_sq = float(vec @ vec)
            np.testing.assert_allclose(issue_norm + extra_sq + cross_term, power_sq, rtol=0., atol=1e-12)
            terms[arm][view] = dict(net_squared_norm=power_sq, true_issue_squared_norm=issue_norm,
                                    initial_effect_squared_norm=extra_sq, interference=cross_term)
        for arm in by_model:
            _condition_metrics(by_model[arm])
        diagnostics = {arm: dict(zip(views, np.linalg.norm(delta, axis=-1).tolist()))
                       for arm, delta in updates.items()}
        coef = {arm: np.asarray(delta).tolist() for arm, delta in updates.items()}
        return name, dict(group=original["group"], layout=original["layout"], amplitude_pct=amp,
                          parity_max_abs=parity, models=by_model, true_issue=scores[0],
                          convergence=certificates, residual_decomposition=terms, update_norm=diagnostics,
                          coefficient_updates=coef)


def paired(samples):
    d = np.array(samples)
    rng = np.random.default_rng(19931)
    draw = rng.integers(len(d), size=(10000, len(d)))
    interval = np.quantile(np.median(d[draw], axis=1), [.025, .975])
    return dict(wins=int((d > 0).sum()), losses=int((d < 0).sum()), ties=int((d == 0).sum()),
                median=float(np.median(d)), bootstrap_descriptive95=interval.tolist(), by_group=d.tolist())


def summarize(cases):
    samples = list(cases.values())
    groups = np.array([row["group"] for row in samples])
    group_order = sorted(set(groups))
    amplitude = np.array([row["amplitude_pct"] for row in samples])
    output = {}
    for cond in CONDITIONS:
        result = {}
        for metric in METRICS:
            scores = {arm: np.array([row["models"][arm][cond][metric] for row in samples])
                      for arm in samples[0]["models"]}
            a = {arm: dict(median=float(np.median(v)), mean=float(np.mean(v)),
                           p90=float(np.quantile(v, .9))) for arm, v in scores.items()}
            contrast = {}
            for key in scores:
                if key != NEURAL:
                    diff = scores[key] - scores[NEURAL]
                    contrast[key] = paired([diff[groups == group].mean() for group in group_order])
            result[metric] = dict(absolute=a, net_vs=contrast)
        output[cond] = result
    pulse = {}
    for arm in samples[0]["models"]:
        pulse[arm] = {}
        for metric in ("q24_pct", "q24_over_return_pct"):
            grid = np.array([[row["models"][arm][cond][metric] for cond in CONDITIONS] for row in samples])
            pulse[arm][metric] = dict(average_condition_p90=float(np.quantile(grid, .9, axis=0).mean()),
                                      average_condition_mean=float(grid.mean()),
                                      strong_pooled_median=float(np.median(grid[amplitude >= .5])))
    return dict(conditions=output, group_order=group_order, amplitude_screen_count=int((amplitude >= .5).sum()),
                pooled= pulse)


def write_table171(summary):
    labels = {
        HUBER: "Huber, four updates",
        "Huber-rule-converged": "Huber, continued rule",
        "Huber-converged": "Huber, joint objective",
        "Student-t3": r"Student-$t_3$, joint objective",
        NEURAL: NEURAL,
        "Bias-only": "Frozen bias only",
        "Precision-only": "Frozen precision only",
    }
    rows = []
    for method, label in labels.items():
        scores = summary["pooled"][method]
        change, stable = scores["q24_pct"], scores["q24_over_return_pct"]
        rows.append(f"{label} & {change['average_condition_p90']:.2f} & "
                    f"{stable['average_condition_mean']:.4f} & "
                    f"{stable['average_condition_p90']:.4f} & "
                    f"{stable['strong_pooled_median']:.4f}" + r" \\")
    target = HERE / "paper" / "table_robust171.tex"
    target.write_text("% Generated by robust_replay199.py\n" + "\n".join(rows) + "\n\\bottomrule\n",
                      encoding="utf-8")

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--cohorts", nargs="+", choices=("171", "184"), default=("171", "184"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    lock_path = V197 / "screen_dev197.lock.json"
    lock = read(lock_path)
    identity = signature()
    checkpoint = [load_model(NEURAL, lock["winner"], seed, identity) for seed in SEEDS]
    physics = _preload_physics()
    for cohort in args.cohorts:
        start = perf_counter()
        archive_path = V197 / f"results197_{cohort}.json"
        archive = read(archive_path)
        assert sha256(lock_path.read_bytes()).hexdigest() == archive["lock_sha256"]
        roster, fingerprint = _receipt(cohort)
        assert fingerprint == archive["cache_fingerprint"]

        def score(file):
            name, result = replay(CACHE / file, checkpoint, archive["cases"], fingerprint, physics)
            print(f"{cohort}/{name} verified", flush=True)
            return name, result

        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            cases = dict(pool.map(score, roster))
        provenance = dict(cohort=cohort, archive_sha256=sha256(archive_path.read_bytes()).hexdigest(),
                          cache_fingerprint=fingerprint, lock=archive["lock_sha256"], tolerance=TOL,
                          methods=list(next(iter(cases.values()))["models"]),
                          maximum_score_parity_error=max(r["parity_max_abs"] for r in cases.values()))
        target = HERE / f"robust_replay199_{cohort}.json"
        summary = summarize(cases)
        if cohort == "171":
            write_table171(summary)
        atomic_json(target, dict(provenance=provenance, cases=cases, summary=summary,
                                 seconds=perf_counter() - start))
        print(f"{target.name} saved in {perf_counter()-start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
