"""Frozen continuation scoring, developer-only selection evidence, and paired summaries."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import sys
from time import perf_counter

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
STAGE196 = HERE.parent / "publication196"
sys.path.insert(0, str(STAGE196))

import transfer_experiments196 as stage196
import data196
import numpy as np
import torch

from corr_models197 import prepare_case

OLD = stage196.old
CACHE = stage196.CACHE
SEEDS = OLD.SEEDS
METRICS = OLD.METRICS
BASELINES = ("diagonal_R", "residual_R", "XeSINE", "XeSINE-white")
HUBER = "Correlated-Huber"
NEW = ("XeSINE-Corr", "PointwiseMLP-Corr", "DeepSet-Corr")
METHODS = (*BASELINES, HUBER, *NEW)
COMPARED = (HUBER, "residual_R", "XeSINE", "XeSINE-white", *NEW[1:])
COHORTS = ("dev", "184", "171")
COUNTS = {"dev": (12, 12), "184": (16, 8), "171": (16, 16)}
VIEWS = data196.EVAL_VIEWS
CONDITIONS = (*VIEWS[:-3], "noisy_missing")


def _receipt(cohort):
    if cohort not in COHORTS:
        raise ValueError(f"Unregistered evaluation cohort: {cohort}")
    roster = OLD.read_json(CACHE / f"{cohort}.json")
    train = OLD.read_json(CACHE / "READY_train.json")
    if roster["fingerprint"] != train["fingerprint"]:
        raise ValueError("Frozen evaluation cache differs from the training cache provenance")
    files = roster["files"]
    if len(files) != COUNTS[cohort][0] or len(set(files)) != len(files):
        raise ValueError("Frozen evaluation roster has the wrong number of unique cases")
    if any(not name.startswith(cohort + "__") or Path(name).name != name for name in files):
        raise ValueError("Case escapes its registered cohort")
    return files, roster["fingerprint"]


def _condition_metrics(by_view):
    draws = [by_view[name] for name in data196.EXTRA]
    by_view["noisy_missing"] = {key: float(np.mean([draw[key] for draw in draws]))
                                for key in METRICS}
    return by_view


@lru_cache(maxsize=1)
def _frozen_h4():
    """Load the H4 artifact attested by the build receipt and Stage 196 cache."""
    phase = data196.phase195
    path = phase.H4_PATH
    receipt = OLD.read_json(path)
    receipt = phase.existing_record(path, OLD.canonical_digest(receipt["sources"]))
    manifest = OLD.read_json(CACHE / "manifest.json")
    if (receipt is None or receipt["fit_count"] != 44 or receipt["parity_count"] != 12
            or receipt["npz_sha256"] != manifest["sources"]["h4"]
            or OLD.canonical_digest(manifest["sources"]) != manifest["fingerprint"]
            or manifest["fingerprint"] != OLD.read_json(CACHE / "READY_train.json")["fingerprint"]):
        raise ValueError("Frozen H4 does not match the verified cache lineage")
    models = {}
    with np.load(path.with_suffix(".npz"), allow_pickle=False) as saved:
        for layout in (0, 1):
            prefix = f"L{layout}__"
            arrays = {key.removeprefix(prefix): saved[key] for key in saved.files if key.startswith(prefix)}
            weights = arrays.pop("weights")
            for array in (*arrays.values(), weights):
                array.setflags(write=False)

            def predict(states, loads, w, coefficients=arrays):
                return phase.h4_predict(states, loads, w, coefficients)

            models[layout] = dict(pred_h4=predict, w_h4=weights)
    return models


@torch.inference_mode()
def _score_one(path, fingerprint, networks, archived=None):
    with np.load(path, allow_pickle=False) as arrays:
        if str(arrays["fingerprint"]) != fingerprint:
            raise ValueError(f"Frozen cache lineage differs for {path.name}")
        name = str(arrays["case"])
        if path.stem.split("__", 1)[1] != name:
            raise ValueError(f"Case identity differs for {path.name}")
        if tuple(arrays["conditions"].tolist()) != VIEWS:
            raise ValueError(f"Unregistered observation views for {name}")
        context = data196.score_context(arrays, h4=_frozen_h4())
        rows = prepare_case(arrays)
        seed_deltas = {HUBER: {"ensemble": rows["z0"].double().numpy()}}
        for arm, members in networks.items():
            deltas = {member: net(rows)[0].double().numpy() for member, net in members.items()}
            if "ensemble" not in deltas:
                deltas["ensemble"] = np.mean(list(deltas.values()), axis=0)
            seed_deltas[arm] = deltas
        basis, origin = arrays["B_a"], arrays["prior_issue"]
        starts, tags = [], []
        for arm, members in seed_deltas.items():
            for member, deltas in members.items():
                if deltas.shape != (len(VIEWS), 12) or not np.isfinite(deltas).all():
                    raise ValueError(f"Invalid twelve-mode prediction: {name}/{arm}/{member}")
                fields = origin * np.exp(np.einsum("vm,min->vin", deltas, basis))
                if not np.isfinite(fields).all() or np.any(fields <= 0.):
                    raise ArithmeticError(f"Invalid positive issue field: {name}/{arm}/{member}")
                starts.extend(fields)
                tags.extend((arm, member, view) for view in VIEWS)
        scores = stage196.score_many(np.stack(starts), context)
        by_model = {}
        for (arm, member, view), score in zip(tags, scores, strict=True):
            by_model.setdefault(arm, {}).setdefault(member, {})[view] = score
        for members in by_model.values():
            for by_view in members.values():
                _condition_metrics(by_view)
        case = dict(group=str(arrays["group"]), layout=int(arrays["layout"]),
                    conditions=VIEWS, models=by_model)
        if archived is not None:
            baseline = archived[name]
            if (case["group"], case["layout"], VIEWS) != (
                    baseline["group"], baseline["layout"], tuple(baseline["conditions"])):
                raise ValueError(f"Frozen baseline and case disagree for {name}")
            by_model.update({arm: baseline["models"][arm] for arm in BASELINES})
            case["true_issue"] = baseline["true_issue"]
        return name, case


def _require_groups(cases, cohort):
    groups = {}
    for case in cases.values():
        groups.setdefault(case["group"], []).append(case["layout"])
    actual = len(cases), len(groups)
    if actual != COUNTS[cohort]:
        raise ValueError(f"Unexpected trajectories/groups for {cohort}: {actual}")
    if cohort == "184" and any(sorted(layouts) != [0, 1] for layouts in groups.values()):
        raise ValueError("Every archived history must have its paired L0/L1 layout")
    return actual


def _absolute(cases, methods, member="ensemble"):
    def stats(values):
        x = np.asarray(values, dtype=np.float64)
        if not np.isfinite(x).all():
            raise ValueError("Nonfinite scores in cohort summary")
        return dict(median=float(np.median(x)), mean=float(x.mean()), p90=float(np.quantile(x, .90)))

    def by_metric(method, view):
        rows = [case["models"][method][member if member in case["models"][method]
                                       else "ensemble"][view] for case in cases.values()]
        return {metric: stats([scores[metric] for scores in rows]) for metric in METRICS}

    return {method: {view: by_metric(method, view) for view in CONDITIONS} for method in methods}


def _preload_physics():
    # Resolve modules and immutable assets before concurrent case propagation.
    sys.path.insert(0, str(HERE.parent / "tracker191"))
    import physics191
    _frozen_h4()
    for layout in (0, 1):
        physics191.frozen_operators(layout, torch.device("cpu"))
    return physics191


def score_candidates(models, threads=3):
    """Score the fixed candidate set on development cache only."""
    _preload_physics()
    roster, fingerprint = _receipt("dev")
    nets = {arm: {"ensemble": net.eval()} for arm, net in models.items()}
    start = perf_counter()

    def one(name):
        case, result = _score_one(CACHE / name, fingerprint, nets)
        print(f"Screened dev/{case}", flush=True)
        return case, result

    with ThreadPoolExecutor(max_workers=threads) as executor:
        cases = dict(executor.map(one, roster))
    trajectories, groups = _require_groups(cases, "dev")
    return dict(cohort="dev", trajectories=trajectories, groups=groups, conditions=CONDITIONS,
                absolute=_absolute(cases, (HUBER, *models)), cases=cases,
                seconds=perf_counter()-start)


def _summarize(cases):
    def stats_for(member):
        def select(row, arm):
            options = row["models"][arm]
            return options.get(member, options["ensemble"])

        return dict(absolute=_absolute(cases, METHODS, member),
                    paired={
                        f"XeSINE-Corr_vs_{baseline}": {
                            view: {metric: OLD.paired_contrast(
                                cases, view, lambda row: select(row, baseline),
                                lambda row: select(row, "XeSINE-Corr"), metric)
                                   for metric in METRICS}
                            for view in CONDITIONS}
                        for baseline in COMPARED})
    assert OLD.BOOTSTRAP_DRAWS == 10_000
    return {member: stats_for(member) for member in ("ensemble", *map(str, SEEDS))}


def _checkpoint_identity(models):
    digest = sha256()
    for arm, members in sorted(models.items()):
        for member, model in sorted(members.items()):
            digest.update(f"{arm}/{member}\0".encode())
            for key, value in model.state_dict().items():
                digest.update(key.encode())
                digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def evaluate(cohort, models, lock, threads=1):
    """Score one locked cohort, with an atomic per-case restart cache."""
    if set(models) != set(NEW) or any({int(s) for s in v} != set(SEEDS) for v in models.values()):
        raise ValueError("Final evaluation requires three frozen seeds per correlated observer")
    lock_path = HERE / "screen_dev197.lock.json"
    if OLD.canonical_digest(OLD.read_json(lock_path)) != OLD.canonical_digest(lock):
        raise ValueError("Final evaluation requires the immutable developer selection")
    _preload_physics()
    roster, fingerprint = _receipt(cohort)
    previous_path = STAGE196 / f"results_{cohort}.json"
    previous = OLD.read_json(previous_path)
    archived = previous["cases"]
    if {Path(p).stem.split("__", 1)[1] for p in roster} != set(archived):
        raise ValueError("Frozen Stage 196 baseline roster differs")
    lock_hash = OLD.hash_file(lock_path)
    previous_hash = OLD.hash_file(previous_path)
    models_hash = _checkpoint_identity(models)
    identity = OLD.canonical_digest(
        [OLD.hash_file(Path(__file__)), OLD.hash_file(HERE / "corr_models197.py"),
         lock_hash, previous_hash, models_hash, fingerprint])
    nets = {arm: {str(seed): net.eval() for seed, net in members.items()}
            for arm, members in models.items()}
    cache = HERE / "scored197" / cohort
    cache.mkdir(parents=True, exist_ok=True)
    start = perf_counter()

    def one(filename):
        target = cache / Path(filename).with_suffix(".json").name
        if target.is_file():
            saved = OLD.read_json(target)
            if saved["identity"] == identity:
                return saved["case"], saved["metrics"]
        name, case = _score_one(CACHE / filename, fingerprint, nets, archived)
        OLD.replay194.save_json(target, dict(identity=identity, case=name, metrics=case))
        print(f"Scored {cohort}/{name}", flush=True)
        return name, case

    with ThreadPoolExecutor(max_workers=threads) as executor:
        cases = dict(executor.map(one, roster))
    trajectories, groups = _require_groups(cases, cohort)
    result = dict(cohort=cohort, identity=identity, lock_sha256=lock_hash,
                  model_state_sha256=models_hash, baseline_sha256=previous_hash,
                  cache_fingerprint=fingerprint, trajectories=trajectories, groups=groups,
                  conditions=CONDITIONS, cases=cases, summary=_summarize(cases),
                  seconds=perf_counter()-start)
    OLD.replay194.save_json(HERE / f"results197_{cohort}.json", result)
    return result


def merge(lock):
    lock_path = HERE / "screen_dev197.lock.json"
    lock_hash = OLD.hash_file(lock_path)
    cohorts = {name: OLD.read_json(HERE / f"results197_{name}.json") for name in COHORTS}
    for cohort, result in cohorts.items():
        if result["lock_sha256"] != lock_hash or tuple(result["conditions"]) != CONDITIONS:
            raise ValueError(f"Stale or incomplete evaluation: {cohort}")
        _require_groups(result["cases"], cohort)
    if len({result["model_state_sha256"] for result in cohorts.values()}) != 1:
        raise ValueError("Evaluations used different checkpoints")
    result = dict(lock=lock, lock_sha256=lock_hash, seeds=SEEDS, methods=METHODS,
                  metrics=METRICS, conditions=CONDITIONS, bootstrap_draws=OLD.BOOTSTRAP_DRAWS,
                  pairing="Baseline minus XeSINE-Corr; mean within history group, then median "
                          "and percentile interval from paired history-group resampling.",
                  ensemble="Mean of three twelve-mode log-state increments before fixed dynamics/H4.",
                  noisy_missing="Average of three frozen matched draws within each trajectory.",
                  absolute="Trajectory-level median, mean and 90th percentile.",
                  cohorts={name: {key: row[key] for key in
                                  ("trajectories", "groups", "summary", "seconds")}
                           for name, row in cohorts.items()})
    OLD.replay194.save_json(HERE / "summary197.json", result)
    return result
