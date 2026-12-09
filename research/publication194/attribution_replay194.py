"""Receipt-checked Stage 194 observer replay and initial-state attribution."""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
import json
import math
import os
from pathlib import Path
import platform
import sys
import tempfile
from inspect import getsourcefile
from time import perf_counter
from uuid import uuid4
from zipfile import ZipFile

# Imports below follow the legacy module graph without writing to frozen folders.
sys.dont_write_bytecode = True

import numpy as np
import torch

temp_root = os.environ.get('TEMP') or os.environ.get('TMP')
if temp_root and (Path(temp_root) / 'xesine_paired_fields144').is_dir():
    tempfile.tempdir = temp_root

import ablation_baselines194 as legacy

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE / "ablation_baselines194.json"
READOUT_ARCHIVE = HERE / "power_readout194.json"
CACHE = HERE / "attribution_replay194_cache"
TARGETS = ("archived_scan", "upper_band_outage")
CLASSES = {"pointwise_mlp": legacy.PointwiseLikelihoodMLP, "deepset_pool": legacy.DeepSetPoolLikelihood}
METHODS = ("anchored_attention", *CLASSES)
TOLERANCE = 1e-5


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def atomic_write(path, write):
    temp = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        with temp.open("xb") as stream:
            write(stream)
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def save_json(path, data):
    atomic_write(path, lambda stream: stream.write(
        (json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode()
    ))


def compare_record(actual, expected, path, delta):
    """Reject structural, discrete and floating-point parity failures."""
    if isinstance(expected, dict):
        if not isinstance(actual, dict) or actual.keys() != expected.keys():
            raise ValueError(f"{path}: fields differ; expected {list(expected)}, got {list(actual)}")
        for key, value in expected.items():
            compare_record(actual[key], value, f"{path}/{key}", delta)
    elif isinstance(expected, list):
        if not isinstance(actual, list) or len(actual) != len(expected):
            raise ValueError(f"{path}: sequence length or type differs")
        for index, value in enumerate(expected):
            compare_record(actual[index], value, f"{path}/{index}", delta)
    elif isinstance(expected, float):
        if not isinstance(actual, (float, int, np.floating)) or isinstance(actual, bool) or not math.isfinite(actual):
            raise ValueError(f"{path}: expected finite float, got {actual!r}")
        difference = abs(actual - expected)
        if difference >= TOLERANCE:
            raise ValueError(f"{path}: H0 parity failed ({actual:.15g} vs {expected:.15g}, delta={difference:.6g})")
        delta[0] = max(delta[0], difference)
    elif type(actual) is not type(expected) or actual != expected:
        raise ValueError(f"{path}: H0 discrete parity failed ({actual!r} vs {expected!r})")


def checked_archive():
    archived = read_json(ARCHIVE)
    paths = {
        "script": Path(legacy.__file__),
        "observations184": legacy.base.OBSERVATIONS,
        "references184": legacy.base.REFERENCES,
        "anchored188": legacy.base.WEIGHT_PATH,
        "weights164": legacy.WEIGHTS[0],
    }
    hashes = {key: legacy.digest(path) for key, path in paths.items()}
    if hashes != archived["source_sha256"]:
        changed = [key for key, value in hashes.items() if archived["source_sha256"].get(key) != value]
        raise ValueError(f"Frozen Stage 194 source checksums differ: {changed}")
    if archived["conditions"] != list(legacy.ALL_CONDITIONS) or archived["seeds"] != list(legacy.SEEDS):
        raise ValueError("Frozen Stage 194 conditions or ensemble seeds differ")
    return archived, hashes


def prepare_training():
    train = legacy.base.source_examples("train_development")
    legacy.base.qualify_training(train)
    models = legacy.assimilation.load_models()
    _, xy, edges = legacy.geometry()
    sites, _ = legacy.assimilation.registered()
    positions = xy[sites] / np.abs(xy).max()
    transverse = legacy.transverse_geometry()[0]
    volumes = legacy.physical_basis()[1].numpy()
    return train, models, (positions, edges, transverse), volumes


def training_views(train, models, coordinates, volumes):
    systems = [legacy.tangent(ex, models[ex.request["layout"]], coordinates, volumes) for ex in train]
    rng = np.random.default_rng(18825)
    views = []
    for example, system in zip(train, systems, strict=True):
        lodo = legacy.base.fit_subspace([other for other in train if other.group != example.group])
        for index in range(legacy.VIEWS):
            noise = legacy.corrupt(system[0], rng, index > 0)
            row, _, _, _ = legacy.anchored(example, system, lodo, noise)
            views.append((row, noise))
    if len(views) != 44 * 6:
        raise ValueError("Expected exactly 44 base histories with six views each")
    return views


def set_threads(threads):
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)


def cached_ensembles(cache, train_context):
    views = None
    result = {"anchored_attention": legacy.base.weight_models()}
    for name, cls in CLASSES.items():
        result[name] = []
        for seed in legacy.SEEDS:
            path = cache / f"{name}_{seed}.pt"
            if path.exists():
                model = cls()
                model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
                model.eval()
                print(f"Restored {name}, seed {seed}", flush=True)
            else:
                if views is None:
                    started = perf_counter()
                    views = training_views(*train_context)
                    print(f"Prepared 264 training views in {perf_counter() - started:.2f} s", flush=True)
                started = perf_counter()
                model = legacy.fit_assimilator(cls, views, seed)
                atomic_write(path, lambda stream: torch.save(model.state_dict(), stream))
                print(f"Fitted {name}, seed {seed} in {perf_counter() - started:.2f} s", flush=True)
            result[name].append(model)
    return result


def case_inputs(name, row, obs_zip, ref_zip):
    raw_obs, receipt = legacy.member(obs_zip, name, "observation")
    request = legacy.make_request(row, raw_obs)
    raw_ref, _ = legacy.member(ref_zip, name, "trajectory")
    with np.load(BytesIO(raw_ref), allow_pickle=False) as data:
        reference = {key: data[key] for key in ("time_h", "ix", "power")}
    clock = np.asarray(receipt["future_time_h"], dtype=float)
    plan = legacy.LoadPlan(request["plan"], float(request["history"]["load_fraction"][-1]))
    return request, reference, clock, plan


def legacy_head(layout):
    return legacy.base.TailClosure(layout, legacy.base.load_legacy(legacy.WEIGHTS[0], layout)["ridge"])


@torch.no_grad()
def replay_h0(row, request, reference, clock, plan, system, conditions, ensembles, prior, edges, transverse, volumes):
    layout = request["layout"]
    local, mask, public, ridge = legacy.base.raw_prefix(request)
    example = legacy.base.Example(row["case"], row["group"], request, local, mask, public, ridge, None, None)
    ret_h = float(plan.starts[-1])
    probes = ret_h + np.array([0.0, 24.0])
    at = np.searchsorted(clock, probes)
    np.testing.assert_array_equal(clock[at], probes)
    eq = legacy.signal_axes(legacy.physical_model(layout).eq_ix[layout, 1:2].numpy(), edges, transverse)[0]
    actual_initial = reference["ix"][reference["time_h"] == 0.0][0]
    head = legacy_head(layout)
    flat = system[2].reshape(12, -1)
    div = np.sqrt(legacy.PRIOR_PRECISION)
    basis = flat / div
    gram = (flat * (np.tile(volumes, 2) * 0.5)) @ flat.T
    scores, arrays = {}, {"basis": basis}
    for condition, perturb in conditions.items():
        offset, valid = perturb
        origin = prior(example, offset, valid, robust=True)
        mismatch = np.log(origin) - system[1]
        center_rhs = np.einsum("min,in,n->m", system[2], mismatch, volumes / 2.0)
        center = np.linalg.solve(gram + 1e-8 * np.eye(12), center_rhs)
        anchored_row = dict(system[0], residual=system[0]["residual"] - system[0]["jac"] @ center,
                            jac=system[0]["jac"] / div)
        inputs = legacy.tensors([anchored_row], [perturb])
        initial, powers, axes = [], [], []
        for name in METHODS:
            z = torch.stack([model(*inputs)[0] for model in ensembles[name]]).mean(0)[0].numpy()
            start = origin * np.exp(z @ basis).reshape(origin.shape)
            fields = legacy.replay(clock, start, layout, plan, head)
            initial.append(start)
            powers.append(fields[at, 2])
            axes.append(legacy.signal_axes(fields[:, 1], edges, transverse) - eq)
            if condition in TARGETS:
                prefix = f"{condition}__{name}"
                arrays[f"{prefix}__initial"] = start
                arrays[f"{prefix}__inventory_endpoints"] = fields[at, :2]
                arrays[f"{prefix}__power_endpoints"] = fields[at, 2]
        # Keep the native score routine and all recorded discrete/cycle fields.
        package = dict(methods=np.asarray(METHODS), time_h=clock, return_h=ret_h, power_sample_h=probes,
                       qe=np.stack(powers), xe_axial_pp=np.stack(axes), qe_refined=np.empty((0,)),
                       xe_axial_refined_pp=np.empty((0,)), eim_status="qualified",
                       nearest_training_plan_rms_pct_rated=0.0, initial=np.stack(initial),
                       observation_valid=valid)
        scored = legacy.score_case(package, reference, row)
        records = {}
        for name, start in zip(METHODS, initial, strict=True):
            native = scored["methods"][name]["native"].copy()
            native["q24_pct"] = native["q24_redistribution_pct"]
            axial = np.abs(legacy.signal_axes(start, edges, transverse)
                           - legacy.signal_axes(actual_initial, edges, transverse))
            records[name] = dict(native, iodine_issue_axial_error_pp=float(axial[0]),
                                 xenon_issue_axial_error_pp=float(axial[1]),
                                 **legacy.base.field_scores(start, actual_initial, volumes))
        scores[condition] = dict(group=scored["group"], layout=scored["layout"], rated_at_h=scored["rated_at_h"],
                                 valid_readings=int(valid.sum()), methods=records)
    return scores, arrays


def validate_case(scores, frozen, case):
    maximum = [0.0]
    for condition in legacy.ALL_CONDITIONS:
        expected = frozen["results"][condition]["cases"][case]
        expected = dict(expected, methods={name: expected["methods"][name] for name in METHODS})
        compare_record(scores[condition], expected, f"{condition}/{case}", maximum)
    return maximum[0]


def cache_h0(cache, primary, frozen, train_context, ensembles, workers):
    train, models, (positions, edges, transverse), volumes = train_context
    rng = np.random.default_rng(18824)
    prior = legacy.base.fit_subspace(train)
    maxima = {}

    def process(case, row, request, reference, clock, plan, system, conditions):
        scores, arrays = replay_h0(row, request, reference, clock, plan, system, conditions, ensembles,
                                   prior, edges, transverse, volumes)
        maximum = validate_case(scores, frozen, case)
        array_path = cache / f"{case}_h0.npz"
        atomic_write(array_path, lambda stream: np.savez_compressed(stream, **arrays))
        save_json(cache / f"{case}_h0.json", dict(scores=scores, arrays_sha256=legacy.digest(array_path)))
        print(f"H0 parity {case} passed in five conditions (max diff {maximum:.3g})", flush=True)
        return maximum

    with (ZipFile(legacy.base.OBSERVATIONS) as obs_zip,
          ZipFile(legacy.base.REFERENCES) as ref_zip,
          ThreadPoolExecutor(max_workers=workers) as pool):
        pending = {}
        for case, row in primary.items():
            # Advance the original evaluation RNG even for a cached case.
            raw, _ = legacy.member(obs_zip, case, "observation")
            request = legacy.make_request(row, raw)
            system = legacy.base.physical_tangent(request, models[request["layout"]], positions)
            ordinary = legacy.corrupt(system[0], rng, False)
            distorted = legacy.corrupt(system[0], rng, True)
            conditions = {
                "archived_scan": ordinary,
                "synthetic_distortion": distorted,
                "upper_band_outage": (ordinary[0], system[0]["band"] != 2),
            }
            for condition in ("distributed_paths", "southern_cluster"):
                conditions[condition] = (np.zeros(276, dtype=np.float64),
                                         ~np.isin(system[0]["site"], legacy.PATH_MASKS[condition]))
            record_path = cache / f"{case}_h0.json"
            array_path = cache / f"{case}_h0.npz"
            if record_path.exists() and array_path.exists():
                record = read_json(record_path)
                if record["arrays_sha256"] != legacy.digest(array_path):
                    raise ValueError(f"{case}: cached H0 field checksum differs")
                maxima[case] = validate_case(record["scores"], frozen, case)
                continue
            if len(pending) >= workers:
                old = next(iter(pending))
                maxima[old] = pending.pop(old).result()
            request, reference, clock, plan = case_inputs(case, row, obs_zip, ref_zip)
            pending[case] = pool.submit(process, case, row, request, reference, clock, plan, system, conditions)
        for case, future in pending.items():
            maxima[case] = future.result()
    return maxima


def cache_attribution(cache, primary, train_context):
    from attribution_replay194_core import analyze_case, fit_h4

    _, _, (_, edges, transverse), volumes = train_context
    fitted = fit_h4()
    result, arrays = {}, {}
    with (ZipFile(legacy.base.OBSERVATIONS) as obs_zip, ZipFile(legacy.base.REFERENCES) as ref_zip):
        for case, row in primary.items():
            record = cache / f"{case}_attribution.json"
            path = cache / f"{case}_attribution.npz"
            if record.exists() and path.exists():
                data = read_json(record)
                if data["arrays_sha256"] != legacy.digest(path):
                    raise ValueError(f"{case}: cached attribution field checksum differs")
                result[case] = data["case"]
            else:
                request, reference, clock, plan = case_inputs(case, row, obs_zip, ref_zip)
                layout = request["layout"]
                with np.load(cache / f"{case}_h0.npz", allow_pickle=False) as data:
                    basis = data["basis"]
                    conditions = {
                        condition: {method: {key: data[f"{condition}__{method}__{key}"]
                                             for key in ("initial", "inventory_endpoints", "power_endpoints")}
                                    for method in METHODS}
                        for condition in TARGETS
                    }
                row_results, residuals = analyze_case(case, row, reference, clock, plan, legacy_head(layout),
                                                      edges, transverse, volumes, basis, conditions, fitted[layout])
                atomic_write(path, lambda stream: np.savez_compressed(stream, **residuals))
                save_json(record, dict(case=row_results, arrays_sha256=legacy.digest(path)))
                result[case] = row_results
                print(f"Finished signed six-block attribution for {case}", flush=True)
            arrays[case] = dict(path=path.relative_to(HERE).as_posix(), sha256=legacy.digest(path))
    return result, arrays


def provenance(hashes, threads):
    files = (Path(__file__), HERE / "attribution_replay194_core.py", HERE / "power_readout194.py",
             ARCHIVE, READOUT_ARCHIVE,
             Path(legacy.base.__file__), legacy.base.LOCK,
             *(Path(getsourcefile(func)) for func in (legacy.tangent, legacy.tensors, legacy.replay,
                                                       legacy.score_case, legacy.base.fit_subspace)))
    result = dict(frozen_sources=hashes, script_and_record_sha256={p.name: legacy.digest(p) for p in files},
                  python=platform.python_version(), numpy=np.__version__, pytorch=str(torch.__version__),
                  torch_threads=threads, interop_threads=1, train_seed=18825, evaluation_seed=18824,
                  fit_seeds=list(legacy.SEEDS), epochs=legacy.EPOCHS)
    return result


def verify_archives(primary, all_rows):
    with (ZipFile(legacy.base.OBSERVATIONS) as obs_zip, ZipFile(legacy.base.REFERENCES) as ref_zip):
        legacy.collection(obs_zip, "observations", primary, legacy.base.LOCK)
        legacy.collection(ref_zip, "references", all_rows, legacy.base.LOCK)


def main():
    parser = ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--dry-run", action="store_true", help="Validate the source receipts and roster only.")
    modes.add_argument("--benchmark-epochs", type=int, metavar="N", help="Time 1–5 MLP epochs for one seed.")
    parser.add_argument("--threads", type=int, default=4, help="PyTorch intra-op threads; original ablation used 4.")
    parser.add_argument("--workers", type=int, default=1, help="Concurrent H0 case jobs; model fitting is sequential.")
    parser.add_argument("--out", type=Path, default=HERE / "attribution_replay194.json")
    args = parser.parse_args()
    if args.threads < 1 or args.workers < 1:
        parser.error("Thread and worker counts must be positive")
    if args.benchmark_epochs is not None and not 1 <= args.benchmark_epochs <= 5:
        parser.error("--benchmark-epochs must be in 1–5")
    output = args.out.resolve()
    if output.parent != HERE or output.suffix != ".json" or output.exists():
        parser.error("Choose a fresh .json output path directly under publication194")
    if args.threads * args.workers > (os.cpu_count() or 1):
        parser.error("workers × threads exceeds the local logical CPU count")
    started = perf_counter()
    set_threads(args.threads)
    frozen, hashes = checked_archive()
    primary, all_rows = legacy.roster()
    verify_archives(primary, all_rows)
    if args.dry_run:
        print(f"Verified original source receipts and {len(primary)} primary cases in {perf_counter()-started:.2f} s",
              flush=True)
        return
    train_context = prepare_training()
    if args.benchmark_epochs is not None:
        views = training_views(*train_context)
        preparation = perf_counter() - started
        legacy.EPOCHS = args.benchmark_epochs
        tick = perf_counter()
        legacy.fit_assimilator(legacy.PointwiseLikelihoodMLP, views, legacy.SEEDS[0])
        seconds = perf_counter() - tick
        print(json.dumps(dict(mode="single_seed_benchmark", model="PointwiseMLP", seed=legacy.SEEDS[0],
                              epochs=args.benchmark_epochs, threads=args.threads, preparation_s=preparation,
                              fit_s=seconds, mean_s_per_epoch=seconds / args.benchmark_epochs)), flush=True)
        return

    from attribution_replay194_core import summarize

    sources = provenance(hashes, args.threads)
    fingerprint = sha256(json.dumps(sources, sort_keys=True).encode()).hexdigest()[:20]
    cache = CACHE / fingerprint
    if not cache.resolve().is_relative_to(HERE) or cache.is_symlink():
        parser.error("Replay cache must stay inside publication194")
    cache.mkdir(parents=True, exist_ok=True)
    print(f"Stage 194 resume cache: {cache}", flush=True)
    ensembles = cached_ensembles(cache, train_context)
    maxima = cache_h0(cache, primary, frozen, train_context, ensembles, args.workers)
    print(f"Passed all-case H0 parity gate; maximum absolute error {max(maxima.values()):.6g}", flush=True)
    cases, signed = cache_attribution(cache, primary, train_context)
    summary = summarize(cases)
    save_json(output, dict(provenance=sources, h0_parity=dict(abs_tol=TOLERANCE, conditions=list(legacy.ALL_CONDITIONS),
                                                           methods=list(METHODS), max_by_case=maxima),
                           summary=summary, cases=cases, signed_residual_archives=signed,
                           wall_time_s=perf_counter() - started))
    print(f"Saved {output}", flush=True)


if __name__ == "__main__":
    main()

