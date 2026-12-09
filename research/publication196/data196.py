"""Stage 196 frozen-physics observation views and history-level covariance folds.

Every simulated fault is applied before fitting the robust masked EIM start.
The measurement vector uses the same additive log perturbation. Scheduled but
unavailable measurements remain explicitly masked. Reference arrays appear only
in training labels and endpoint scoring. All outputs reside in publication196.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from functools import lru_cache
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
CACHE = HERE / "cache196"
S195 = HERE.parent / "publication195"
sys.path.insert(0, str(S195))
import sensitivity_training195 as phase195
import numpy as np
from observability_sensitivity195 import NOISE_SHRINKAGE, NOISE_VARIANCE_FLOOR

legacy = phase195.legacy
replay = phase195.replay194
NOISE_BASE = S195 / "phase_a" / "scan_residual_covariance"
EXTRA = tuple(f"noisy_missing_{i}" for i in range(3))
EVAL_VIEWS = ("nominal_window", "synthetic_distortion", "upper_band_outage",
              "distributed_paths", "southern_cluster", *EXTRA)
TRAIN_VIEWS = ("nominal_window", *(f"training_mixed_{i}" for i in range(1, 6)), *EXTRA)


def rng_for(case, condition):
    key = hashlib.sha256(f"19601|{case}|{condition}".encode()).digest()
    return np.random.default_rng(int.from_bytes(key[:8], "big"))


def views(case, cohort, row, original_rng):
    mask = np.ones(276, dtype=bool)
    zero = np.zeros(276)
    if cohort == "train":
        ordinary = [legacy.corrupt(row, original_rng, i > 0) for i in range(6)]
        names = TRAIN_VIEWS
    else:
        ordinary = [(zero, mask), legacy.corrupt(row, original_rng, True),
                    (zero, row["band"] != 2)]
        ordinary.extend((zero, ~np.isin(row["site"], legacy.PATH_MASKS[k]))
                        for k in ("distributed_paths", "southern_cluster"))
        names = EVAL_VIEWS
    for k in EXTRA:
        rng = rng_for(case, k)
        offset = rng.normal(0., row["sigma"], 276)
        valid = rng.random(276) >= .33
        ordinary.append((offset, valid))
    return names, ordinary


def calibrated_covariance(arrays, receipt, layout, example, train_groups, cohort):
    prefix = f"L{layout}__"
    residual = arrays[prefix + "residuals"]
    names = receipt["layouts"][f"L{layout}"]["training_histories"]
    if len(names) != len(residual) or len(names) != 22:
        raise ValueError("Residual archive and train roster disagree")
    groups = [train_groups[name] for name in names]
    if cohort == "train":
        keep = np.array([group != example.group for group in groups])
        if np.count_nonzero(~keep) != 1:
            raise ValueError("Training example not removed from its covariance fit")
    else:
        keep = np.ones(len(names), bool)
    sample = residual[keep]
    cov = np.cov(sample, rowvar=False, ddof=1)
    d = np.maximum(cov.diagonal(), NOISE_VARIANCE_FLOOR)
    raw = (1 - NOISE_SHRINKAGE) * cov + NOISE_SHRINKAGE * np.diag(d)
    if cohort != "train":
        np.testing.assert_allclose(raw, arrays[prefix + "R"], rtol=1e-12, atol=1e-14)
    return dict(R=raw, diagonal_R=d, mean=sample.mean(axis=0),
                R_fit_cases=np.array(names)[keep])


def inference_anchor(example, system, prior, perturbation, volumes):
    physical, public_log, jac = system
    origin = prior(example, *perturbation, robust=True)
    flat = jac.reshape(12, -1)
    weighted = flat * np.tile(volumes / 2., 2)
    gram = weighted @ flat.T
    delta = (np.log(origin) - public_log).reshape(-1)
    center = np.linalg.solve(gram + 1e-8 * np.eye(12), weighted @ delta)
    scale = np.sqrt(legacy.PRIOR_PRECISION)
    row = dict(physical, jac=physical["jac"] / scale,
               residual=physical["residual"] - physical["jac"] @ center)
    return row, origin, jac / scale


def make_case(cohort, ex, system, prior, coords, volumes, calibrated, cov_receipt, train_groups,
              original_rng, clock, truth, q_ref, fingerprint):
    name, layout = ex.name, ex.request["layout"]
    p = CACHE / f"{cohort}__{name}.npz"
    names, perturb = views(name, cohort, system[0], original_rng)
    # Advance the original Stage 188 RNG also when resuming cached histories.
    if p.exists():
        with np.load(p, allow_pickle=False) as f:
            if str(f["fingerprint"]) == fingerprint:
                return
    inputs, origins = [], []
    for view in perturb:
        if cohort == "train":
            row, _, start, basis = legacy.anchored(ex, system, prior, view)
        else:
            row, start, basis = inference_anchor(ex, system, prior, view, volumes)
        inputs.append(row)
        origins.append(start)
    fields = phase195.ROW_FIELDS if cohort == "train" else ("jac", "residual", "position", "sigma")
    data = {k: np.stack([row[k] for row in inputs]) for k in fields}
    frame, site, band = (system[0][k] for k in ("frame", "site", "band"))
    tokens = np.column_stack((frame, site, band))
    np.testing.assert_array_equal(tokens, calibrated[f"L{layout}__tokens"])
    flux = ex.flux[ex.mask]
    idx = np.column_stack(np.nonzero(ex.mask.reshape(17, 16, 3)))
    np.testing.assert_array_equal(tokens, idx)
    offset, valid = (np.stack(x) for x in zip(*perturb, strict=True))
    load = np.array(ex.request["history"]["load_fraction"])
    data.update(calibrated_covariance(calibrated, cov_receipt, layout, ex, train_groups, cohort))
    data.update(case=name, group=ex.group, cohort=cohort, layout=layout,
                conditions=np.array(names), observed_offset=offset, valid=valid,
                prior_issue=np.stack(origins), B_a=basis, frame=frame, site=site, band=band,
                load=load[frame], log_flux=np.where(valid, flux + offset, 0.),
                clock=clock, plan=json.dumps(ex.request["plan"]), issue_load=load[-1],
                truth=truth, q_ref=q_ref, positions=coords[0], edges=coords[1],
                transverse=coords[2], volumes=volumes, fingerprint=fingerprint)
    replay.atomic_write(p, lambda f: np.savez(f, **data))
    print(f"Cached {cohort}/{name} ({len(names)} views)", flush=True)


@lru_cache(maxsize=1)
def frozen_h4():
    return phase195.load_frozen_h4()[0]


def score_context(arrays, h4=None):
    layout = int(arrays["layout"])
    plan = legacy.LoadPlan(json.loads(str(arrays["plan"])), float(arrays["issue_load"]))
    forecast = phase195.EndpointForecast(arrays["clock"], plan, layout,
                                         (frozen_h4() if h4 is None else h4)[layout])
    coords = tuple(arrays[k] for k in ("positions", "edges", "transverse"))
    return arrays["truth"], forecast, arrays["q_ref"], coords, arrays["volumes"]


def build():
    t0 = perf_counter()
    CACHE.mkdir(parents=True, exist_ok=True)
    h4, h4_record = phase195.load_frozen_h4()
    cov_receipt = phase195.read_json(NOISE_BASE.with_suffix(".json"))
    cov_hash = phase195.hash_file(NOISE_BASE.with_suffix(".npz"))
    if cov_hash != cov_receipt["npz_sha256"]:
        raise ValueError("Training covariance checksum mismatch")
    with np.load(NOISE_BASE.with_suffix(".npz"), allow_pickle=False) as ar:
        calibrated = dict(ar)
    train, dev, models, coords, volumes = phase195.read_development()
    groups = {ex.name: ex.group for ex in train}
    group_set = set(groups.values()) | {e.group for e in dev}
    prior = legacy.base.fit_subspace(train)
    legacy_receipt, _ = replay.checked_archive()
    archives = {name: phase195.hash_file(phase195.HOLDOUT / f"{name}171.zip")
                for name in ("observations", "references")}
    inputs = dict(code=phase195.hash_file(Path(__file__)), h4=h4_record["npz_sha256"],
                  covariance_sha256=cov_hash, archives184=legacy_receipt["source_sha256"],
                  archives171=archives, training=list(groups.items()),
                  dev=[(e.name, e.group) for e in dev], noise_sd="per-token frozen calibrated sigma",
                  additional_missing_probability=.33, extra_draws=len(EXTRA))
    fingerprint = phase195.canonical_digest(inputs)
    def cache(cohort, ex, system, source, rng, clock, truth, q_ref):
        make_case(cohort, ex, system, source, coords, volumes, calibrated, cov_receipt, groups,
                  rng, clock, truth, q_ref, fingerprint)

    for cohort, examples, seed in (("train", train, 18825), ("dev", dev, 18824)):
        rng = np.random.default_rng(seed)
        for ex in examples:
            lay, case = ex.request["layout"], ex.archived
            if cohort == "train":
                system = legacy.tangent(ex, models[lay], coords, volumes)
                source = legacy.base.fit_subspace([e for e in train if e.group != ex.group])
            else:
                system = legacy.base.physical_tangent(ex.request, models[lay], coords[0])
                source = prior
            _, at = phase195.readout.scored_endpoints(case.clock, case.return_h)
            q_ref = phase195.normalized_reference(case.fields[at, 2])
            cache(cohort, ex, system, source, rng, case.clock, ex.truth, q_ref)
        replay.save_json(CACHE / f"{cohort}.json", dict(fingerprint=fingerprint,
                         files=[f"{cohort}__{e.name}.npz" for e in examples]))
        if cohort == "train":
            replay.save_json(CACHE / "READY_train.json", dict(fingerprint=fingerprint,
                             cases=[e.name for e in examples]))

    for cohort in ("184", "171"):
        rng = np.random.default_rng(18824)
        if cohort == "184":
            roster, all_rows = legacy.roster()
            replay.verify_archives(roster, all_rows)
            obs_path, ref_path = legacy.base.OBSERVATIONS, legacy.base.REFERENCES
            reader = phase195.read_184_case
        else:
            roster = phase195.holdout171_roster()
            obs_path, ref_path = [phase195.HOLDOUT / f"{s}171.zip" for s in ("observations", "references")]
            reader = phase195.read_holdout171_case
        if group_set & {r["group"] for r in roster.values()}:
            raise ValueError("Evaluation overlaps development history")
        with ZipFile(obs_path) as obs, ZipFile(ref_path) as ref:
            receipts = phase195.collections_171(obs, ref, roster) if cohort == "171" else None
            for name, r in roster.items():
                req, clock, truth, q_ref, hours = reader(name, r, obs, ref, receipts)
                np.testing.assert_array_equal(phase195.plan_for(req).starts[-1]+np.array([0., 24.]), hours)
                prefix = legacy.base.raw_prefix(req)
                ex = legacy.base.Example(name, r["group"], req, *prefix, None, None)
                system = legacy.base.physical_tangent(req, models[req["layout"]], coords[0])
                cache(cohort, ex, system, prior, rng, clock, truth, q_ref)
        replay.save_json(CACHE / f"{cohort}.json", dict(fingerprint=fingerprint,
                         files=[f"{cohort}__{name}.npz" for name in roster]))
    replay.save_json(CACHE / "manifest.json", dict(fingerprint=fingerprint, sources=inputs,
                     train_views=TRAIN_VIEWS, evaluation_views=EVAL_VIEWS,
                     elapsed_s=perf_counter()-t0))
    replay.save_json(CACHE / "READY_eval.json", dict(fingerprint=fingerprint, dev=12, archive184=16, holdout171=16))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    replay.set_threads(args.threads)
    build()
