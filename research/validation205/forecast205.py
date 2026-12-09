"""Prepare and run the three frozen methods from issue observations only."""
from argparse import ArgumentParser
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile, ZIP_DEFLATED
import os
import sys

sys.dont_write_bytecode = True
for env in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[env] = "1"

from plan205 import HERE, R, METHODS, freeze_file, read
from archive205 import SPLIT, OBS, PRED, RECEIPT, LOCK, bind, transport, digest

sys.path.insert(0, str(R / "publication203"))
import replay203 as archival
from corr_assimilation197 import MODELS, model_path
from observability_sensitivity195 import EndpointForecast
from subspace188 import _Layout, _fit_layout
from eim183 import Subspace

np = archival.np
torch = archival.torch
st = archival.st
data = archival.data196
phase = data.phase195
original = archival.original
BACKEND = HERE / "coefficients205.npz"
WINNER = R / "publication197/screen_dev197.lock.json"
HOURS = np.arange(73.)
RATE_NAMES = {METHODS[0]: "fixed_gate", METHODS[2]: "mlp"}


def backend():
    """Materialize the original analytical bases, using the archived fit set alone."""
    archival.recover_training_paths()
    train, _, coords, volume = phase.replay194.prepare_training()
    source = st.fit_frozen()
    fields = dict(positions=coords[0], edges=coords[1], transverse=coords[2], volumes=volume)
    expected = read(R/"upgrade183/eim183.json")["training_groups"]
    assert {case.name: case.group for case in train} == expected
    for layout in (0, 1):
        prefix = f"L{layout}__"
        examples = [case for case in train if case.request["layout"] == layout]
        assert len(examples) == 22
        prior = _fit_layout(examples, volume)
        for key in ("scheduled", "scales", "modes_at_readings", "mean_log_field", "field_modes"):
            fields[prefix+"prior_"+key] = getattr(prior, key)
        for index, center in enumerate(prior.centers):
            fields[prefix+f"prior_center{index}"] = center
        s = source.models[layout]
        for key in ("scales", "measurements", "mean", "deviations", "modes"):
            fields[prefix+"st_"+key] = getattr(s, key)
        for index, center in enumerate(s.centers):
            fields[prefix+f"st_center{index}"] = center
        fields[prefix+"st_train_ids"] = np.asarray(source.case_ids[layout])
        fields[prefix+"st_train_plans"] = source.training_plan[layout]
    partial = BACKEND.with_suffix(".npz.part")
    with partial.open("xb") as stream:
        np.savez(stream, **fields)
    partial.rename(BACKEND)


def recover():
    with np.load(BACKEND, allow_pickle=False) as file:
        cols = ("positions", "edges", "transverse", "volumes")
        coords = tuple(file[name] for name in cols[:3])
        volume = file[cols[-1]]
        priors, models, ids, plans = {}, {}, {}, {}
        for layout in (0, 1):
            prefix = f"L{layout}__"
            p = lambda k: file[prefix+"prior_"+k]
            priors[layout] = _Layout(p("scheduled"), tuple(p(f"center{i}") for i in range(3)), p("scales"),
                                    p("modes_at_readings"), p("mean_log_field"), p("field_modes"))
            s = lambda k: file[prefix+"st_"+k]
            model = Subspace.__new__(Subspace)
            model.centers = [s(f"center{i}") for i in range(4)]
            for key in ("scales", "measurements", "mean", "deviations", "modes"):
                setattr(model, key, s(key))
            models[layout] = model
            ids[layout], plans[layout] = s("train_ids").tolist(), s("train_plans")
    return coords, volume, priors, st.FrozenEIM(models, ids, plans)


def frozen_assets(config):
    nets = [model_path(archival.NEURAL, config, seed) for seed in archival.SEEDS]
    return [
        BACKEND, WINNER, *nets, *(p.with_suffix(".json") for p in nets), *original.FROZEN,
        data.NOISE_BASE.with_suffix(".json"), data.NOISE_BASE.with_suffix(".npz"),
        phase.H4_PATH, phase.H4_PATH.with_suffix(".npz"), data.legacy.assimilation.CALIBRATION,
        Path(archival.__file__), Path(st.__file__), R/"upgrade183/eim183.json",
        R/"publication200/replay200.py", Path(data.__file__), Path(__file__),
        HERE/"archive205.py", R/"publication196/cache196/train.json",
        R/"publication196/cache196/dev.json", *[Path(m.__file__) for m in (original, data.legacy.base)],
    ]


class Frozen:
    def __init__(self, config):
        self.coords, self.volume, self.prior, self.st_basis = recover()
        self.tangent = data.legacy.assimilation.load_models()
        ident = archival.signature()
        self.checkpoints = [archival.load_model(archival.NEURAL, config, seed, ident)
                            for seed in archival.SEEDS]
        self.ops, self.h4 = archival._preload_physics(), archival._frozen_h4()
        self.heads = original.assemble_heads(*original.WEIGHTS)
        receipt = read(data.NOISE_BASE.with_suffix(".json"))
        assert digest(data.NOISE_BASE.with_suffix(".npz")) == receipt["npz_sha256"]
        with np.load(data.NOISE_BASE.with_suffix(".npz"), allow_pickle=False) as f:
            self.noise = dict(f)
        self.noise_receipt = receipt
        self.fit_groups = read(R/"upgrade183/eim183.json")["training_groups"]

    @torch.inference_mode()
    def initial(self, row, request):
        layout = request["layout"]
        prefix = data.legacy.base.raw_prefix(request)
        ex = data.legacy.base.Example(row["case"], row["group"], request, *prefix, None, None)
        jacobian = data.legacy.base.physical_tangent(request, self.tangent[layout], self.coords[0])
        names = ("frame", "site", "band")
        np.testing.assert_array_equal(np.column_stack([jacobian[0][k] for k in names]),
                                      self.noise[f"L{layout}__tokens"])
        offset, valid = np.zeros(276), np.ones(276, bool)

        def prior(example, delta, observed, robust):
            return self.prior[layout].estimate(example, delta, observed, robust)

        basis, origin, directions = data.inference_anchor(ex, jacobian, prior, (offset, valid), self.volume)
        measure = data.calibrated_covariance(self.noise, self.noise_receipt, layout, ex, self.fit_groups, "205")
        measure.update({k: basis[k][None] for k in ("jac", "residual", "position", "sigma")})
        measure.update(valid=valid[None], observed_offset=offset[None])
        inputs = archival.prepare_case(measure)
        modal = torch.stack([net(inputs)[0] for net in self.checkpoints]).mean(0).numpy()[0]
        fields = origin * np.exp(np.einsum("m,min->in", modal, directions))
        if not np.isfinite(fields).all() or (fields <= 0.).any():
            raise ArithmeticError("Nonphysical inferred inventory")
        return fields, origin, modal

    def propagate(self, start, request, native, returned, rate):
        layout = request["layout"]
        bounds = returned + np.array([0., 24., 48.])
        plan = data.legacy.LoadPlan(request["plan"], float(request["history"]["load_fraction"][-1]))
        assert plan.starts[-1] == returned and plan.terminal == 1.
        fc = EndpointForecast(native, plan, layout, self.h4[layout])
        context = SimpleNamespace(layout=layout, plan=plan, hours=bounds)
        physical, _ = self.ops.frozen_operators(layout, torch.device("cpu"))
        correction = self.heads[layout][f"tail_{rate}164"].correction
        fields, endpoints, _ = archival.propagate(start[None], context, native, physical, correction)
        cols = np.searchsorted(native, HOURS)
        np.testing.assert_array_equal(native[cols], HOURS)
        return dict(xe=fields[0, cols], q=fc.readout(endpoints)[0], initial=start)

    def predict(self, row, request, native):
        status, outputs, start = {}, {}, None
        try:
            start, _, _ = self.initial(row, request)
        except (ArithmeticError, np.linalg.LinAlgError) as err:
            for method in RATE_NAMES:
                status[method] = f"Observation inference failed: {err}"
        for method, rate in RATE_NAMES.items():
            if start is None:
                continue
            try:
                outputs[method] = self.propagate(start, request, native,
                                                 row["last_load_change_h_after_issue"], rate)
                status[method] = "ok"
            except (ArithmeticError, np.linalg.LinAlgError) as err:
                status[method] = str(err)
        try:
            fields = st.predict(self.st_basis, request, HOURS)
            cols = int(row["last_load_change_h_after_issue"]) + np.array([0, 24, 48])
            outputs[METHODS[1]] = dict(xe=fields[:, 1], q=fields[cols, 2], initial=fields[0, :2])
            status[METHODS[1]] = "ok"
        except (ArithmeticError, np.linalg.LinAlgError) as err:
            status[METHODS[1]] = str(err)
        return status, outputs


def parity(frozen):
    """Two old observation bundles exercise both loadings before the new observations."""
    roster = archival.source_roster("184")[0]
    older = read(R/"publication203/replay203_184.json")["cases"]
    controls = read(R/"publication199/robust_replay199_184.json")["cases"]
    proof = {}
    with ZipFile(R/"diagnostics184/observations184.zip") as archive:
        old = archive.namelist()
        for name in ("X184A_L0", "X184E_L1"):
            row = roster[name]
            request = original.make_request(row, archive.read(f"{name}/observation.npz"))
            audit = original.json_member(archive, f"{name}/audit.json")
            native = np.asarray(audit["future_time_h"])
            init, base, modal = frozen.initial(row, request)
            with np.load(data.CACHE/f"184__{name}.npz", allow_pickle=False) as previous:
                time = previous["clock"]
                np.testing.assert_array_equal(time, native)
                i = previous["conditions"].tolist().index("nominal_window")
                np.testing.assert_allclose(base, previous["prior_issue"][i], rtol=1e-10, atol=1e-9)
                expected = np.asarray(controls[name]["coefficient_updates"][archival.NEURAL])[i]
                np.testing.assert_allclose(modal, expected, rtol=0., atol=2e-6)
            status, predictions = frozen.predict(row, request, native)
            assert set(predictions) == set(METHODS) and set(status.values()) == {"ok"}
            assert np.array_equal(predictions[METHODS[0]]["initial"], predictions[METHODS[2]]["initial"])
            proof[name] = dict(update_max_abs=float(np.max(np.abs(modal-expected))), method_status=status)
    return proof


def configure():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)


def freeze():
    if LOCK.exists():
        bind()
        print("195/197/164/183 frozen model and inference assets verified.", flush=True)
        return
    configure()
    if not BACKEND.exists():
        backend()
    config = read(WINNER)["winner"]
    frozen = Frozen(config)
    proof = parity(frozen)
    split = read(SPLIT)
    assets = {p.relative_to(R).as_posix(): digest(p) for p in sorted(set(frozen_assets(config)))}
    freeze_file(LOCK, dict(stage=205, split_sha256=digest(SPLIT), methods=METHODS,
                           case_ids=sorted(row["case"] for row in split["cases"]),
                           model_config=config, seeds=archival.SEEDS, assets_sha256=assets,
                           historical_conversion_parity=proof, native_integration_time=True,
                           scores_grid="integer hours from issue"))
    print("Frozen coefficients, checkpoints, and two historical observation-only parity cases.", flush=True)


def forecast():
    configure()
    members, lock_id = bind()
    if RECEIPT.exists():
        from archive205 import prediction_binding
        prediction_binding()
        print("All predicted payloads already sealed.", flush=True)
        return
    if PRED.exists():
        raise FileExistsError("Unreceipted predictions archive; keep for inspection before resuming")
    _, verifier = transport(digest(SPLIT))
    observations = verifier["verify_bundle"](OBS, "observations", lock_id, members)
    frozen = Frozen(read(LOCK)["model_config"])
    predictions = {}
    partial = PRED.with_suffix(".zip.part")
    try:
        with ZipFile(OBS) as source, ZipFile(partial, "x", compression=ZIP_DEFLATED) as target:
            for name, (_, row) in sorted(members.items()):
                raw = source.read(f"{name}/observation.npz")
                request = original.make_request(row, raw)
                native = np.array(observations["cases"][name]["future_time_h"])
                status, outputs = frozen.predict(row, request, native)
                payloads = {}
                for method, fields in outputs.items():
                    slot = f"{name}/{method}.npz"
                    bytes_out = BytesIO()
                    np.savez(bytes_out, **fields)
                    content = bytes_out.getvalue()
                    target.writestr(slot, content)
                    payloads[slot] = sha256(content).hexdigest()
                support = st.plan_support(frozen.st_basis, request["layout"], request["plan"])
                predictions[name] = dict(status=status, payloads=payloads, plan_support=support)
                print(f"{name}: {status}", flush=True)
        partial.rename(PRED)
    except BaseException:
        partial.unlink(missing_ok=True)
        raise
    freeze_file(RECEIPT, dict(phase="forecasts_frozen", protocol_sha256=lock_id, methods=METHODS,
                              observations_sha256=digest(OBS), prediction_sha256=digest(PRED),
                              cases=predictions))
    print("All three methods recorded for 64 cases. Forecasts sealed before reference access.", flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("freeze", "forecast"))
    args = parser.parse_args()
    {"freeze": freeze, "forecast": forecast}[args.phase]()
