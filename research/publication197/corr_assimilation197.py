"""Train, lock on development cases, and then evaluate the correlated observers."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from threading import Lock
from time import perf_counter

sys.dont_write_bytecode = True
for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
import torch

from corr_models197 import new_model, prepare_case, stack_cases
from woodbury197 import corr_robust_start, decompose_covariance, run_tests, woodbury_posterior

HERE = Path(__file__).resolve().parent
CACHE = HERE.parent / "publication196/cache196"
MODELS = HERE / "models197"
LOCK_PATH = HERE / "screen_dev197.lock.json"
SEEDS = (18801, 18802, 18803)
EPOCHS = 70
FAMILIES = ("XeSINE-Corr", "PointwiseMLP-Corr", "DeepSet-Corr")
CONFIGS = {f"Corr-{name}-s{scale}": {"gate": gate, "scale": float(scale)}
           for name, gate in (("Diag", False), ("Gate", True)) for scale in (2, 3)}
CONDITIONS = ("nominal_window", "synthetic_distortion", "upper_band_outage",
              "distributed_paths", "southern_cluster", "noisy_missing")
EXPECTED_VIEWS = ("nominal_window", *(f"training_mixed_{i}" for i in range(1, 6)),
                  *(f"noisy_missing_{i}" for i in range(3)))
INIT = Lock()


def read(path):
    return json.loads(path.read_bytes())


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def atomic_json(path, value):
    partial = path.with_suffix(path.suffix + ".tmp")
    partial.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    partial.replace(path)


def signature():
    sources = ("corr_assimilation197.py", "corr_models197.py", "woodbury197.py", "evaluate197.py")
    return {"code": {name: sha256(HERE / name) for name in sources},
            "frozen_cache_fingerprint": read(CACHE / "train.json")["fingerprint"],
            "train_roster_sha256": sha256(CACHE / "train.json"),
            "development_roster_sha256": sha256(CACHE / "dev.json")}


def training_data(workers):
    listing = read(CACHE / "train.json")
    files = listing["files"]
    assert len(files) == len(set(files)) == 44 and all(p.startswith("train__") for p in files)

    def load(file):
        with np.load(CACHE / file, allow_pickle=False) as data:
            assert str(data["fingerprint"]) == listing["fingerprint"]
            assert tuple(data["conditions"]) == EXPECTED_VIEWS
            return prepare_case(data)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return stack_cases(list(pool.map(load, files)))


def model_path(family, config, seed):
    return MODELS / f"{family}__{config}__{seed}.pt"


def load_model(family, config, seed, ident):
    path = model_path(family, config, seed)
    receipt = read(path.with_suffix(".json"))
    if receipt["fingerprint"] != ident or receipt["checkpoint_sha256"] != sha256(path):
        raise ValueError(f"Stale checkpoint {path.name}")
    with INIT:
        model = new_model(family, **CONFIGS[config])
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.eval()


def train(job, rows, ident):
    family, config, seed = job
    path = model_path(*job)
    if path.exists() and path.with_suffix(".json").exists():
        return load_model(*job, ident)
    start = perf_counter()
    with INIT:
        torch.manual_seed(seed)
        model = new_model(family, **CONFIGS[config])
    with torch.no_grad():
        delta = model(rows, np.arange(len(EXPECTED_VIEWS)), gate_strength=0.)[0]
        target = rows["z0"][:len(EXPECTED_VIEWS)].to(delta)
        initial_delta_error = float((delta-target).abs().max())
    if initial_delta_error > (1e-12 if delta.dtype == torch.float64 else 1e-5):
        raise AssertionError(f"{job} disagrees with Correlated-Huber at initialization: {initial_delta_error}")
    opt = torch.optim.AdamW(model.parameters(), lr=.0008, weight_decay=.03)
    rng = np.random.default_rng(seed)
    labels = {key: rows[key].float() for key in ("gram", "projection", "constant", "ax_jac", "ax_target")}
    norm = labels["constant"].mean().clamp_min(1e-12)
    ax_norm = labels["ax_target"].square().mean(0).clamp_min(1e-8)
    losses = []
    n_views = len(EXPECTED_VIEWS)
    n_cases = 44
    for epoch in range(EPOCHS):
        selected = rng.integers(0, n_views, n_cases) + np.arange(n_cases)*n_views
        epoch_loss = []
        for step, ids in enumerate(np.array_split(rng.permutation(selected), 4)):
            gate_strength = step / 3 if epoch == 0 else 1.
            z, _, bias = model(rows, ids, gate_strength=gate_strength)
            z, bias = z.float(), bias.float()
            gram_z = (labels["gram"][ids] @ z.unsqueeze(-1)).squeeze(-1)
            predicted_axial = (labels["ax_jac"][ids] @ z.unsqueeze(-1)).squeeze(-1)
            field = (z*(gram_z-2*labels["projection"][ids])).sum(-1)+labels["constant"][ids]
            axial = (predicted_axial-labels["ax_target"][ids]).square()/ax_norm
            loss = .5*field.mean()/norm + .5*axial.mean() + .025*z.square().mean() + .02*bias.square().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            epoch_loss.append(float(loss.detach()))
        losses.append(float(np.mean(epoch_loss)))
    temporary = path.with_suffix(".pt.tmp")
    torch.save(model.state_dict(), temporary)
    temporary.replace(path)
    receipt = {"family": family, "config": config, "seed": seed, "epochs": EPOCHS,
               "updates": 4*EPOCHS, "parameter_count": sum(p.numel() for p in model.parameters()),
               "seconds": perf_counter()-start, "initial_delta_max_abs": initial_delta_error,
               "loss_by_epoch": losses, "fingerprint": ident, "checkpoint_sha256": sha256(path)}
    atomic_json(path.with_suffix(".json"), receipt)
    print(f"Fitted {family} {config} seed {seed} in {receipt['seconds']:.1f}s", flush=True)
    return model.eval()


def checked_lock(ident):
    lock = read(LOCK_PATH)
    if lock["fingerprint"] != ident or lock["winner"] not in CONFIGS:
        raise ValueError("Development lock disagrees with the current inputs")
    return lock


def screen(ident, workers, rows):
    from evaluate197 import score_candidates

    with ThreadPoolExecutor(max_workers=workers) as pool:
        models = dict(zip(CONFIGS, pool.map(lambda key: train((FAMILIES[0], key, SEEDS[0]), rows, ident),
                                            CONFIGS), strict=True))
    metrics = score_candidates(models, threads=workers)
    absolute = metrics["absolute"]

    def score(name, metric):
        return float(np.mean([np.log(max(absolute[name][c][metric]["median"], 1e-12) /
                                    max(absolute["Correlated-Huber"][c][metric]["median"], 1e-12))
                              for c in CONDITIONS]))

    ranking = sorted((score(name, "q24_pct"), score(name, "q24_over_return_pct"), name)
                     for name in CONFIGS)
    lock = {"schema": "publication197-development-lock-v1", "fingerprint": ident,
            "winner": ranking[0][2], "configuration": CONFIGS[ranking[0][2]],
            "cohort": "dev", "train_histories": 44, "seed": SEEDS[0], "epochs": EPOCHS,
            "conditions": CONDITIONS, "train_views": EXPECTED_VIEWS,
            "selection": "Minimum six-condition mean log ratio of trajectory median q24_pct to "
                         "Correlated-Huber. Tie-break q24_over_return_pct by same rule, then name.",
            "ranking": [{"candidate": name, "q24_log_ratio": q, "return_log_ratio": ret,
                         "configuration": CONFIGS[name]} for q, ret, name in ranking],
            "screen_metrics": metrics}
    atomic_json(LOCK_PATH, lock)
    print(f"Development locked {lock['winner']}", flush=True)
    return lock


def test_stage(ident):
    path = HERE / "unit_tests197.json"
    if path.exists():
        old = read(path)
        if old["fingerprint"] == ident:
            return old["results"]
    train_list = read(CACHE / "train.json")["files"]
    dev_list = read(CACHE / "dev.json")["files"]
    results = run_tests([CACHE / name for name in (*train_list, *dev_list)])
    atomic_json(path, {"fingerprint": ident, "results": results})
    print(f"Woodbury tests passed {results}", flush=True)
    return results


def run(args):
    from evaluate197 import evaluate, merge

    ident = signature()
    if args.evaluate:
        lock = checked_lock(ident)
        networks = {family: {seed: load_model(family, lock["winner"], seed, ident)
                             for seed in SEEDS} for family in FAMILIES}
        evaluate(args.evaluate, networks, lock, threads=args.score_workers)
        return
    test_stage(ident)
    if args.test:
        return
    MODELS.mkdir(exist_ok=True)
    rows = training_data(args.workers)
    lock = checked_lock(ident) if LOCK_PATH.exists() else screen(ident, args.workers, rows)
    if args.screen:
        return
    jobs = [(family, lock["winner"], seed) for family in FAMILIES for seed in SEEDS]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(lambda job: train(job, rows, ident), jobs))
    del rows
    children = []
    try:
        for cohort in ("dev", "184", "171"):
            with (HERE / f"score_{cohort}197.log").open("w", encoding="utf-8") as log:
                child = subprocess.Popen(
                    [sys.executable, "-B", "-X", "utf8", "-u", __file__,
                     "--evaluate", cohort, "--score-workers", str(args.score_workers)],
                    cwd=HERE, stdout=log, stderr=subprocess.STDOUT,
                )
                children.append((cohort, child))
        failed = [cohort for cohort, child in children if child.wait()]
        if failed:
            raise RuntimeError(f"Scoring failed for {failed}; inspect score logs")
    finally:
        for _, child in children:
            if child.poll() is None:
                child.terminate()
    merge(lock)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--test", action="store_true", help="Run tests on train/dev caches only.")
    mode.add_argument("--screen", action="store_true", help="Stop after locking on dev.")
    mode.add_argument("--evaluate", choices=("dev", "184", "171"), help="Score one cohort with the existing lock.")
    cli.add_argument("--workers", type=int, default=4)
    cli.add_argument("--score-workers", type=int, default=3)
    args = cli.parse_args()
    if min(args.workers,args.score_workers)<1:
        cli.error("Worker counts must be positive.")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    run(args)
