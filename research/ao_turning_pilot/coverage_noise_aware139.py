"""Compare measurement-error-aware and clean Ridge across predeclared nested readout layouts."""
import argparse
from pathlib import Path

from coverage139 import (
    CACHE, CONFIGS, DRAW_COUNT, HERE, WHITE, digest, fit_ridge, fold_data, forecast,
    local_scale, prepare_design, prepare_sources, write_json,
)
from observation_stress138 import evaluate
from expected_ridge139 import dual_expected_ridge
from run_pilot import ALPHAS
import numpy as np
import torch

SIGMA2 = sum(sigma**2 for sigma in WHITE.values()) / 3
SCENARIOS = ("clean", "white_025", "white_1", "empirical_plus", "empirical_minus", "outage")
METHODS = ("clean_ridge", "noise_aware")


def fit_fold(fold, order):
    art, _, train, _, _, dev = fold
    fit, validation = train["fit"], train["selection"]
    assert len(fit) == 64 and len(validation) == 16
    indices = np.r_[fit, validation]
    np.testing.assert_array_equal(indices, np.arange(len(train["ids"])))
    y = dev["curr_standardized"][indices]
    models, info = {}, {}
    for name, (n, depths) in CONFIGS.items():
        layout = order[:n]
        x = prepare_design(train, train, art, layout, depths)
        old, old_info = fit_ridge(x, y, fit, validation)
        if n:
            _, scale = local_scale(train, layout, depths)
            local = train["levels"][:, :, layout, :][..., list(depths)]
            variances = SIGMA2 * np.square(local / scale).reshape(len(local), -1)
            fit_diag = np.zeros(x.shape[1])
            val_diag = np.zeros_like(fit_diag)
            fit_diag[:variances.shape[1]] = variances[fit].sum(0)
            val_diag[:variances.shape[1]] = variances[validation].mean(0)
            aware, aware_info = dual_expected_ridge(x, y, fit, validation, fit_diag, val_diag, ALPHAS)
        else:
            aware, aware_info = old, {"alpha":old_info["alpha"], "reason":"No local inputs."}
        models[name] = old, aware
        info[name] = {"clean_ridge": {k:v for k,v in old_info.items() if k != "training_seconds"},
                      "noise_aware": aware_info}
    return models, info


def trials(held, fold, models, order):
    art, physics, train, cohorts, truths, _ = fold
    rows = []
    for cohort, data in cohorts.items():
        truth = truths[cohort]
        for config, (n, depths) in CONFIGS.items():
            zero = None
            for scenario in SCENARIOS:
                for draw in range(DRAW_COUNT if scenario in WHITE else 1):
                    if not n and zero is not None:
                        results = zero
                    else:
                        design = prepare_design(train, data, art, order[:n], depths, scenario, draw)
                        results = {}
                        for method, predictor in zip(METHODS,models[config],strict=True):
                            with np.errstate(over="raise", invalid="raise"):
                                initial, future = forecast(physics, data, coeff=predictor(design))
                                if not np.isfinite(future).all() or not np.isfinite(initial).all() or future.min() <= 0:
                                    raise ValueError((held, cohort, config, scenario, draw, method))
                                metrics = evaluate(initial, future, truth)
                                assert np.isfinite(metrics).all()
                            results[method] = metrics
                        if not n:
                            zero = results
                    for i, (case, group) in enumerate(zip(data["ids"],data["group"],strict=True)):
                        rows.append(dict(held=held,cohort=cohort,config=config,scenario=scenario,draw=draw,
                                         case=str(case),group=str(group),
                                         scores={k:v[i].tolist() for k,v in results.items()}))
            print(held, cohort, config, flush=True)
    return rows


def summarize(rows):
    summary = {}
    for cohort in ("archive","variable"):
        summary[cohort] = {}
        for config in CONFIGS:
            summary[cohort][config] = {}
            for scenario in SCENARIOS:
                selected = [r for r in rows if (r["cohort"],r["config"],r["scenario"]) == (cohort,config,scenario)]
                groups = sorted({r["group"] for r in selected})
                record = {}
                for method in METHODS:
                    bygroup = {g:np.mean([r["scores"][method] for r in selected if r["group"] == g], axis=0) for g in groups}
                    means = np.mean(list(bygroup.values()), axis=0)
                    errors = np.array([r["scores"][method][0] for r in selected])
                    worst = selected[int(np.argmax(errors))]
                    record[method] = dict(future_xe_pct=float(means[0]),initial_xe_pct=float(means[1]),
                                          peak_abs_pct=float(means[2]),layer_match_pct=float(100*means[3]),
                                          within_log_rms_pct=float(np.sqrt(means[4])),
                                          p90_pct=float(np.quantile(errors,.9)),max_pct=float(errors.max()),
                                          worst_case=worst["case"],worst_draw=worst["draw"],
                                          group_means_pct={g:float(v[0]) for g,v in bygroup.items()})
                record["groups_improved"] = sum(record["noise_aware"]["group_means_pct"][g] <
                                                record["clean_ridge"]["group_means_pct"][g] for g in groups)
                record["n_cases"] = len(set(r["case"] for r in selected))
                record["n_groups"] = len(groups)
                record["n_case_draws"] = len(selected)
                summary[cohort][config][scenario] = record
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache",type=Path,default=CACHE)
    parser.add_argument("--host",default="grid")
    args = parser.parse_args()
    torch.set_num_threads(1)
    signals, geometry, order, cachepack = prepare_sources(args.cache,args.host)
    folds = [fold_data(k,signals,geometry,cachepack) for k in (0,1)]
    fitted = [fit_fold(f,order) for f in folds]
    rows = [row for k in (0,1) for row in trials(k,folds[k],fitted[k][0],order)]
    summary = summarize(rows)
    out = dict(protocol="Fixed nested spatial geometry. Equal training and inner-selection mixture of clean and 0.25%, 1% independent multiplicative errors per virtual local readout and time, exact expected loss. No distribution assumed for public plan/history. Held-out tests include 4 paired draws per independent error level and single deterministic empirical signed axial-gain or 2h first-assembly hold-last challenges. Same measured inputs for both methods; same reference truth and future schedules. Both folds fitted and frozen before scoring. Group-weighted aggregate. Max and p90 are descriptive case/draw statistics.",
               configs=CONFIGS, h_indexed_fit={str(k):fitted[k][1] for k in (0,1)}, scenarios=SCENARIOS,
               archived_ids=cachepack["ids"].tolist(), archived_trajectory_sha256=cachepack["raw_sha256"].tolist(),
               manifest_sha256=cachepack["manifest_sha256"].item(),
               code_sha256={name:digest(HERE/name) for name in ("coverage_noise_aware139.py","coverage139.py",
                   "expected_ridge139.py","observation_stress138.py","channel_choice137.py")},
               score_columns=["future_xe_pct","initial_xe_pct","peak_abs_pct","strict_layer_match_fraction",
                              "within_layer_squared_log_pct"],summary=summary,rows=rows)
    write_json(HERE/"coverage_noise_aware139.json",out)


if __name__ == "__main__":
    main()

