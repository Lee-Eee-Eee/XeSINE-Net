"""Ridge and physical 4D-Var under nested fixed observation budgets."""

import argparse
import json
import os
from pathlib import Path
import sys
from time import perf_counter

os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
import numpy as np
from scipy.optimize import least_squares
import torch

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parent
sys.path.insert(0, str(RESEARCH / "variable_window"))
from assimilation import load_frozen_prior
from run import context, fit_ridge, forecast, metrics, write_json

BUDGETS = (0, 3, 6)
VARIABLE_CASE = {0: "N00_L0", 1: "N01_L1"}


def score_fields(data, truth, predicted_current, predicted_future, ao):
    """Use the verified metrics of the variable-window comparison."""
    qscore = metrics(predicted_future[None, ..., 2, :], truth["q"], data["ids"], data["group"], ao)["metrics"]
    cur = 100. * np.linalg.norm(predicted_current - truth["initial"], axis=-1) / np.linalg.norm(truth["initial"], axis=-1)
    fut = 100. * np.linalg.norm(predicted_future[..., :2, :] - truth["ix"], axis=-1) / np.linalg.norm(truth["ix"], axis=-1)
    qscore.update(
        initial_ix_percent=cur.mean(0).tolist(), future_ix_percent=fut.mean((0, 1)).tolist(),
        by_case_ix_percent={
            str(case): {"initial": cur[i].tolist(), "future": fut[i].mean(0).tolist()}
            for i, case in enumerate(data["ids"])
        },
    )
    return qscore


def _design(history, context_tensor):
    # Fixed six public local slots for both models. Omitted slots are zero
    # after scaling and contribute nothing to the fit at any budget.
    return np.column_stack([history.flatten(1).numpy(), context_tensor[:, -1].numpy()]).astype(np.float64)


def ridge_budget(train, cohorts, art, model, budget, input_features):
    x, c = input_features(train, train, art, budget)
    predict, fit = fit_ridge(_design(x, c), train["target"], train["fit"], train["selection"])
    forecasts, reports = {}, {}
    for name, data in cohorts.items():
        x, c = input_features(train, data, art, budget)
        started = perf_counter()
        estimated = predict(_design(x, c))
        current, future = forecast(model, data, coeff=estimated)
        seconds_per_case = (perf_counter() - started) / len(estimated)
        forecasts[name] = (current, future)
        reports[name] = dict(
            ids=[str(v) for v in data["ids"]], seconds_per_case=seconds_per_case,
            standardized_current_coeff=estimated.tolist(),
        )
    return dict(fit=fit, cohort=reports), forecasts


def subset_case(data, case_id):
    rows = np.flatnonzero(data["ids"] == case_id)
    if len(rows) != 1:
        raise ValueError(f"expected one exact preregistered variable case {case_id}")
    return rows


def _tensor(array):
    return torch.as_tensor(array, dtype=torch.float64)


def locked_assim_prior(held, data, art):
    prior, _, hashes = load_frozen_prior(held)
    # The old public prior was fitted only to fit rows in the formal data.
    # It conditions on historical/plan power and known layout context.
    # It does not use observed boron, local observations or test targets.
    base = np.column_stack([np.stack([data["boron"], data["power"]], axis=-1).reshape(len(data["ids"]), -1),
                            context(data, art)])
    cols = prior["columns"]
    expected = np.r_[np.arange(1, 34, 2), np.arange(34, 59)]
    if not np.array_equal(cols, expected):
        raise ValueError("public prior feature manifest drift")
    mean = (base[:, cols] - prior["mean"]) / prior["scale"] @ prior["weight"] + prior["intercept"]
    chol = np.linalg.cholesky(prior["covariance"])
    archive = json.loads((RESEARCH / "closeout144" / "external_assim_result144.json").read_text(encoding="utf8"))
    betas = {float(record["beta"]) for record in archive["folds"][str(held)]["optimizer_records"]}
    if len(betas) != 1:
        raise ValueError("expected a single frozen beta per fold")
    return mean, chol, betas.pop(), hashes["prior"]


def assimilate_case(model, data, full_response, mean, chol, beta, budget):
    """Exact native physical-history objective, with matching starts for all budgets."""
    if len(data["ids"]) != 1 or full_response.shape != (6, model.eq_q.shape[-1]):
        raise ValueError("expected one case and a fixed six-channel response")
    lay = torch.as_tensor(data["layout"], dtype=torch.long)
    power, boron = _tensor(data["power"]), _tensor(data["boron"][0])
    y = _tensor(data["obs"][0, :, :budget])
    response = _tensor(full_response[:budget])
    reference = model.eq_q[lay[0]] @ response.T
    mu, lower = _tensor(mean[0]), _tensor(chol)
    sqrt_beta = np.sqrt(beta)

    def residual(z):
        c0 = (mu + lower @ z)[None] * model.coef_scale
        _, q, b = model.history(c0, power, lay)
        spatial = (q[0] @ response.T / reference - 1. - y).reshape(-1) / .005
        return torch.cat([spatial, b[0] - boron, sqrt_beta * z])

    def objective(z):
        with torch.no_grad():
            values = residual(_tensor(z)).numpy()
        if not np.isfinite(values).all():
            raise FloatingPointError("nonfinite 4D-Var residual")
        return values

    def jacobian(z):
        return torch.autograd.functional.jacobian(
            residual, _tensor(z), vectorize=True, strategy="forward-mode"
        ).numpy()

    starts = [("conditional_prior", np.zeros_like(mean[0])),
              ("equilibrium", np.linalg.solve(chol, -mean[0]))]
    candidates, records = [], []
    for name, start in starts:
        begin = perf_counter()
        result = least_squares(objective, np.clip(start, -30., 30.), jac=jacobian, bounds=(-30., 30.),
                               method="trf", max_nfev=200, gtol=1e-5, ftol=1e-9, xtol=1e-10)
        candidates.append(result)
        records.append(dict(
            start=name, objective=float(2. * result.cost), nfev=int(result.nfev), njev=int(result.njev),
            status=int(result.status), success=bool(result.success), seconds=perf_counter()-begin,
            optimality=float(result.optimality), bound_count=int((np.abs(result.x) >= 29.999).sum()),
        ))
    best = int(np.argmin([p.cost for p in candidates]))
    with torch.no_grad():
        c0 = (mu + lower @ _tensor(candidates[best].x))[None] * model.coef_scale
        history, _, _ = model.history(c0, power, lay)
    current = history[:, -1].numpy()
    if not np.isfinite(current).all() or not (current > 0.).all():
        raise FloatingPointError("4D-Var returned invalid inventory")
    current, future = forecast(model, data, ix=current)
    record = dict(best=best, solves=records, success=records[best]["success"])
    return current, future, record


def assimilation_experiment(held, cohorts, truths, art, model, sm, ao):
    case_id = VARIABLE_CASE[held]
    indices = subset_case(cohorts["variable"], case_id)
    case = {name: val[indices] for name, val in cohorts["variable"].items()}
    mean, chol, beta, prior_sha = locked_assim_prior(held, case, art)
    inputs = dict(case=case_id, beta=beta, prior_sha256=prior_sha, power_history_prior=True,
                  future_plan_prior=True, boron_likelihood_only=True,
                  sensor_sigma_relative_to_equilibrium=.005, boron_sigma_ppm=1.,
                  starts=("conditional_prior", "equilibrium"), optimizer="same TRF tolerances as 144")
    reports = {}
    out = HERE / f"baseline_4dvar_L{held}.json"
    for budget in BUDGETS:
        begin = perf_counter()
        cur, future, rec = assimilate_case(model, case, sm, mean, chol, beta, budget)
        wall = perf_counter() - begin
        truth = {name: val[indices] for name, val in truths["variable"].items()}
        reports[budget] = dict(**rec, seconds_per_case=wall, scores=score_fields(case, truth, cur, future, ao))
        write_json(out, dict(inputs=inputs, budgets=reports))
        print(f"L{held} 4D-Var {case_id} {budget} sensors, field "
              f"{reports[budget]['scores']['power_l2_percent']:.5f}%, success={rec['success']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layout", nargs="+", type=int, choices=(0, 1), default=(0, 1))
    parser.add_argument("--method", choices=("ridge", "4dvar", "all"), default="all")
    args = parser.parse_args()
    from datasets import input_features, load_fold

    torch.set_num_threads(1)
    for held in args.layout:
        art, model, train, cohorts, _, sm, ao = load_fold(held, include_truth=False)
        truths = None
        if args.method in ("ridge", "all"):
            reports, forecasts = {}, {}
            for budget in BUDGETS:
                reports[budget], forecasts[budget] = ridge_budget(train, cohorts, art, model, budget, input_features)
            _, _, _, _, truths, _, _ = load_fold(held)
            for budget in BUDGETS:
                for name, (current, future) in forecasts[budget].items():
                    reports[budget]["cohort"][name]["scores"] = score_fields(
                        cohorts[name], truths[name], current, future, ao
                    )
                summary = {name: round(item["scores"]["power_l2_percent"], 6)
                           for name, item in reports[budget]["cohort"].items()}
                print(f"L{held} Ridge {budget} sensors, field % {summary}", flush=True)
            write_json(HERE / f"baseline_ridge_L{held}.json", dict(
                fit_ids=[str(v) for v in train["ids"][train["fit"]]],
                selection_ids=[str(v) for v in train["ids"][train["selection"]]],
                budgets=reports,
            ))
        if args.method in ("4dvar", "all"):
            if truths is None:
                _, _, _, _, truths, _, _ = load_fold(held)
            assimilation_experiment(held, cohorts, truths, art, model, sm, ao)


if __name__ == "__main__":
    main()
