"""Diagnose and test out-of-sample inventory-to-power readout mappings (Stage 194).

Why does the calibrated equilibrium tangent readout (`c = encode(ix)/coef_scale -> native_jacobian`)
leave 13.74% median 24 h power redistribution error on true reference endpoint inventories,
whereas projecting reference power onto the exact same 12 `native_jacobian` directions gives 1.74%?

Strictly using ONLY the 44 fitting histories (`train_development`) to fit readout coordinate maps
into the frozen 12-direction `native_jacobian` span (validated on the 12 `validation` histories,
zero access to the 16 archived test trajectories during fitting or hyperparameter selection), we test:
  H0 (`equilibrium_tangent`): Existing frozen `encode(ix)/coef_scale` (zero fitted readout params).
  H1 (`affine_12mode`): Ridge-calibrated 12->12 affine map from the same 12 polynomial `(I, Xe)` modes.
  H2 (`quadratic_12mode`): Ridge-calibrated quadratic map from `[c_12, dp, quadratic_terms]` -> 12 coords.
  H3 (`pod3d_to_12mode`): Rank-24 3D nodal `(I, Xe)` POD features -> 12 `native_jacobian` coordinates,
     testing whether higher spatial modes of `(I, Xe)` drive the effective coefficients of the 12 power modes.
  H4 (`pod3d_full_q`): Direct 3D `(I, Xe)` POD -> 3D log-power linear response (testing beyond the 12-mode span).

Then we evaluate both:
  (A) Counterfactual readout accuracy on true reference endpoint inventories `(t_ret, t_ret + 24 h)`;
  (B) Operational end-to-end 24 h power redistribution accuracy when coupled to frozen `XeSINE-Net`
      forecasts across all 5 scan conditions (`nominal`, `mixed_faults`, `upper_band_outage`,
      `distributed_paths`, `southern_cluster`)!
"""

from __future__ import annotations

from argparse import ArgumentParser
from io import BytesIO
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parent
sys.path[:0] = [
    str(RESEARCH / "closeout192"),
    str(RESEARCH / "tracker191"),
    str(RESEARCH / "final189"),
    str(RESEARCH / "neural_assimilation188"),
    str(RESEARCH / "upgrade183"),
    str(RESEARCH / "diagnostics184"),
]

import replay189 as base
from contrast144 import PACKS, read as read_pilot
from dynamics192 import decomposition, load_reference, paired_by_group, powers_from_reference, relative_power_metrics
from eim183 import Case, archived_case, frozen_rows, load_received, normalize_power
from observer164 import observation_request
from observer188 import physical_basis
from physics191 import forecast as diff_forecast
from readout192 import project_snapshot_power
from unseen184 import LoadPlan, collection, digest, geometry, make_request, member, physical_model, roster, write

H0 = "H0_equilibrium_tangent"
HEADS = {
    "H0": H0,
    "H1": "H1_affine_12mode",
    "H2": "H2_quadratic_12mode",
    "H3": "H3_pod24_to_12mode",
    "H4": "H4_pod24_full_q",
}
ORACLE = "oracle_12mode_projection"
ALPHAS = (1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0)
PAIR_WEIGHT = 3.0
CONDITIONS = {
    "nominal": (189, "archived_scan"),
    "mixed_faults": (189, "synthetic_distortion"),
    "upper_band_outage": (189, "upper_band_outage"),
    "distributed_paths": (190, "distributed_paths"),
    "southern_cluster": (190, "southern_cluster"),
}


def recover_constant_prefixes(names):
    """Read only the missing, hash-verified development prefixes from GRID."""
    archive = {row["case"]: row for row in read_pilot("archive_window141.json")["cases"]}
    expected = {
        name: (archive[name]["provenance"]["trajectory_sha256"], archive[name]["issue_native_clock_h"])
        for name in names
    }
    script = "expected = " + repr(expected) + """
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np

root = Path("/home/researcher/rep900_database95_physical_r3/exports")
output = BytesIO()
with ZipFile(output, "w") as bundle:
    for name, (checksum, issue) in expected.items():
        source = (root / name / "trajectory.npz").read_bytes()
        if sha256(source).hexdigest() != checksum:
            raise ValueError(f"Original development archive checksum differs: {name}")
        with np.load(BytesIO(source), allow_pickle=False) as raw:
            hours = np.arange(13, dtype=float)
            clock = raw["time_h"] - issue
            at = [np.flatnonzero(np.isclose(clock, hour, rtol=0., atol=1e-8))[-1] for hour in hours]
            shape = raw["power"][at].astype(float)
            np.testing.assert_allclose(raw["power_mw"][at], 2750., rtol=0., atol=1e-6)
            payload = BytesIO()
            np.savez_compressed(payload, hours=hours, ix=raw["ix"][at], q=shape)
            bundle.writestr(name + ".npz", payload.getvalue())
sys.stdout.buffer.write(output.getvalue())
"""
    query = subprocess.run(
        ["ssh", "-T", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", "grid", "python3 -"],
        input=script.encode(), capture_output=True, timeout=90, check=True,
    )
    result = {}
    with ZipFile(BytesIO(query.stdout)) as bundle:
        for name, (checksum, issue) in expected.items():
            with np.load(BytesIO(bundle.read(name + ".npz")), allow_pickle=False) as rec:
                result[name] = (rec["hours"], normalize_power(rec["ix"], rec["q"]), checksum, issue)
    return result


def development_cases(role):
    rows = frozen_rows(role)
    missing = tuple(name for name in ("F042_L0", "F055_L1")
                    if name in rows and not (PACKS / f"{name}.npz").is_file())
    recovered = recover_constant_prefixes(missing) if missing else {}
    root = RESEARCH / "modular164" / "received"
    result, sources = [], {}
    with np.load(RESEARCH / "ao_turning_pilot" / "flux_data150.npz", allow_pickle=False) as archive:
        flux_data = {key: archive[key] for key in ("ids", "raw_sha256", "region_flux", "time_h", "load_fraction")}
    for name, row in rows.items():
        if name in recovered:
            hours, fields, checksum, issue = recovered[name]
            directory = RESEARCH / "long_constant158" / "received" / name
            receipt = base.read(directory / "receipt.json")
            path = directory / "tail" / "trajectory.npz"
            audit_path = path.with_name("audit.json")
            audit = base.read(audit_path)
            if (receipt["status"] != "passed" or audit["status"] != "passed"
                    or receipt["archive_sha256"] != checksum or receipt["issue_h"] != issue
                    or receipt["audit_sha256"] != digest(audit_path)
                    or audit["native_trajectory_sha256"] != digest(path)):
                raise ValueError(f"Constant-load continuation receipt differs: {name}")
            with np.load(path, allow_pickle=False) as tail:
                np.testing.assert_array_equal(tail["power_mw"], 2750.)
                tail_clock = tail["time_h"] - issue
                tail_fields = normalize_power(tail["ix"], tail["power"])
            np.testing.assert_equal(tail_clock[0], hours[-1])
            np.testing.assert_allclose(tail_fields[0], fields[-1], rtol=2e-6, atol=0.)
            clock = np.r_[hours[:-1], tail_clock]
            assert clock[0] == 0. and clock[-1] == 72. and (np.diff(clock) > 0.).all()
            request = dict(plan=dict(segments=[[0., 72., 1.]], terminal_load_fraction=1.),
                           history=dict(load_fraction=[1.]))
            result.append(Case(name, row["group"], int(row["layout"][-1]), 0., request, clock,
                               np.concatenate((fields[:-1], tail_fields))))
            sources[name] = dict(prefix="targeted GRID read of original pre-existing trajectory",
                                 archive_sha256=checksum, continuation_sha256=audit["native_trajectory_sha256"])
        elif row.get("already_examined_at_72h"):
            result.append(archived_case(row, flux_data))
        else:
            case = load_received(name, row, root, full=True)
            request = observation_request(row, root / name, [0.])
            use = case.time_h >= 0.
            fields = np.concatenate((case.fields["ix"].numpy(), case.fields["q"].numpy()[:, None]), axis=1)
            result.append(Case(name, row["group"], case.layout, row["last_load_change_h_after_issue"],
                               request, case.time_h[use], fields[use]))
    return result, sources


def optimal_jacobian_coords(q_snap, model, layout, volume, loads):
    """Return optimal 12 native_jacobian coordinates [T, 12] for reference normalized power snapshots [T, 4553]."""
    basis = model.native_jacobian[layout, :, : q_snap.shape[-1]].numpy().T  # [4553, 12]
    ref_shape = model.native_base_q[layout].numpy()
    load_terms = model.native_load_coefficients[layout, :, : q_snap.shape[-1]].numpy()
    delta = np.asarray(loads, dtype=np.float64) - 1.0
    offsets = np.column_stack((delta, delta**2)) @ load_terms  # [T, 4553]
    design = np.column_stack((basis, np.ones(len(basis))))  # [4553, 13]
    log_targets = (np.log(np.clip(q_snap, 1e-12, None) / ref_shape) - offsets).T  # [4553, T]
    measure = np.sqrt(volume[:, None])
    coef = np.linalg.lstsq(design * measure, log_targets * measure, rcond=None)[0]  # [13, T]
    return coef[:-1].T  # [T, 12]


def reconstruct_from_coords(coords, model, layout, loads):
    basis = model.native_jacobian[layout, :, :4553].numpy()  # [12, 4553]
    ref_shape = model.native_base_q[layout].numpy()
    load_terms = model.native_load_coefficients[layout, :, :4553].numpy()
    delta = np.asarray(loads, dtype=np.float64) - 1.0
    offsets = np.column_stack((delta, delta**2)) @ load_terms
    raw = coords @ basis + offsets
    q = ref_shape * np.exp(np.clip(raw, -3.0, 3.0))
    return q / q.mean(axis=-1, keepdims=True)


def raw_12modes(ix_snap, model, layout):
    with torch.inference_mode():
        t_ix = torch.as_tensor(ix_snap, dtype=torch.float64)
        c = (model.encode(t_ix, layout) / model.coef_scale).numpy()
    return c  # [T, 12]


def quad_features(c, loads):
    dp = (np.asarray(loads, dtype=np.float64) - 1.0)[:, None]
    z = np.hstack((c, dp))
    iu = np.triu_indices(z.shape[1])
    quad = z[:, iu[0]] * z[:, iu[1]]
    return np.hstack((np.ones((len(c), 1)), z, quad))


def scored_endpoints(clock, return_h):
    hours = float(return_h) + np.array([0.0, 24.0])
    at = np.searchsorted(clock, hours)
    np.testing.assert_array_equal(clock[at], hours)
    return hours, at


def collect_training_snapshots(cases, volume):
    """Extract exact rated-return and +2h snapshots on each training clock."""
    by_lay = {0: [], 1: []}
    for c in cases:
        lay = c.layout
        model = physical_model(lay)
        plan = LoadPlan(c.request["plan"], float(c.request["history"]["load_fraction"][-1]))
        ret_h = float(c.return_h)
        scored_endpoints(c.clock, ret_h)
        delta = (c.clock - ret_h) / 2.
        mask_t = (delta >= 0.) & np.isclose(delta, np.round(delta), rtol=0., atol=1e-9)
        idx = np.flatnonzero(mask_t)
        hours = c.clock[idx]
        loads = [plan.endpoint(float(h)) for h in hours]
        np.testing.assert_array_equal(loads, 1.)
        ix = c.fields[idx, :2]  # [T, 2, 4553]
        q = c.fields[idx, 2]    # [T, 4553]
        q = q / q.mean(axis=-1, keepdims=True)
        c_raw = raw_12modes(ix, model, lay)
        c_opt = optimal_jacobian_coords(q, model, lay, volume, loads)
        by_lay[lay].append(dict(name=c.name, group=c.group, hours=hours, loads=loads, ix=ix, q=q, c_raw=c_raw, c_opt=c_opt))
    return by_lay


def fit_ridge_map(X, Y, alpha, snapshot_count):
    """Regularize each feature in units of its training-snapshot standard deviation."""
    scale = X[:snapshot_count].std(axis=0)
    scale[scale < 1e-12] = 1.
    normalized = X / scale
    gram = normalized.T @ normalized
    reg = alpha * snapshot_count * np.eye(X.shape[1])
    reg[0, 0] = 0.0
    return np.linalg.solve(gram + reg, normalized.T @ Y) / scale[:, None]


def fit_readout_suite(train_cases, val_cases, volume, thickness):
    train_lay = collect_training_snapshots(train_cases, volume)

    fitted = {}
    for lay in (0, 1):
        model = physical_model(lay)
        eq_ix = model.eq_ix[lay].numpy()
        ref_q = model.native_base_q[lay].numpy()

        ix_all = np.concatenate([r["ix"] for r in train_lay[lay]], axis=0)
        q_all = np.concatenate([r["q"] for r in train_lay[lay]], axis=0)
        c_raw_all = np.concatenate([r["c_raw"] for r in train_lay[lay]], axis=0)
        c_opt_all = np.concatenate([r["c_opt"] for r in train_lay[lay]], axis=0)
        loads_all = np.concatenate([r["loads"] for r in train_lay[lay]], axis=0)
        n_snap = len(ix_all)

        # Also extract pair-difference rows (t_ret + 24h minus t_ret) so redistribution accuracy is well-conditioned
        diff_raw, diff_quad, diff_opt, diff_ix, diff_logq = [], [], [], [], []
        for r in train_lay[lay]:
            _, pair = scored_endpoints(r["hours"], r["hours"][0])
            c_raw = r["c_raw"][pair]
            diff_raw.append(c_raw[1] - c_raw[0])
            diff_quad.append(np.diff(quad_features(c_raw, np.asarray(r["loads"])[pair]), axis=0)[0])
            c_opt = r["c_opt"][pair]
            diff_opt.append(c_opt[1] - c_opt[0])
            log_ix = np.log(r["ix"][pair] / eq_ix)
            diff_ix.append(log_ix[1] - log_ix[0])
            lq = np.log(r["q"][pair] / ref_q)
            lq -= lq.mean(axis=-1, keepdims=True)
            diff_logq.append(lq[1] - lq[0])

        # Build 3D POD basis of log(ix / eq_ix) on training snapshots (rank 24)
        log_ix_all = np.log(ix_all / eq_ix)  # [N, 2, 4553]
        mean_lix = log_ix_all.mean(axis=0)
        dev_lix = ((log_ix_all - mean_lix) * np.sqrt(volume)).reshape(len(log_ix_all), -1)
        _, _, vt = np.linalg.svd(dev_lix, full_matrices=False)
        pod_modes = vt[:24]  # [24, 2*4553]

        def encode_pod(ix_arr, eq_ix=eq_ix, mean_lix=mean_lix, pod_modes=pod_modes):
            lix = np.log(ix_arr / eq_ix)
            flat = ((lix - mean_lix) * np.sqrt(volume)).reshape(len(ix_arr), -1)
            return flat @ pod_modes.T

        pod_all = encode_pod(ix_all)

        # Tune ridge penalty strictly on the 12 validation cases!
        val_lay = [c for c in val_cases if c.layout == lay]
        val_inputs = {}
        for vc in val_lay:
            plan = LoadPlan(vc.request["plan"], float(vc.request["history"]["load_fraction"][-1]))
            probes, at = scored_endpoints(vc.clock, vc.return_h)
            q_ref = vc.fields[at, 2]
            q_ref = q_ref / q_ref.mean(axis=-1, keepdims=True)
            loads = [plan.endpoint(float(h)) for h in probes]
            np.testing.assert_array_equal(loads, 1.)
            val_inputs[vc.name] = (vc.fields[at, :2], loads, q_ref)

        def eval_val(predict_fn):
            return {
                case: relative_power_metrics(predict_fn(ix, loads), q_ref, thickness)["q24_pct"]
                for case, (ix, loads, q_ref) in val_inputs.items()
            }

        tuning = {}

        def tune(name, features, targets, predict_fn):
            scores, weights = {}, {}
            for alpha in ALPHAS:
                w = fit_ridge_map(features, targets, alpha, n_snap)
                errors = eval_val(lambda ix, loads: predict_fn(ix, loads, w))
                scores[alpha] = dict(median=float(np.median(list(errors.values()))), cases=errors)
                weights[alpha] = w
            alpha = min(ALPHAS, key=lambda a: scores[a]["median"])
            tuning[name] = dict(alpha=alpha, candidates=scores)
            return scores[alpha]["median"], (weights[alpha], alpha)

        # H1: Affine 12->12 (augment with weighted pair-differences)
        X1_snap = np.hstack((np.ones((len(c_raw_all), 1)), c_raw_all))
        X1_diff = np.hstack((np.zeros((len(diff_raw), 1)), np.asarray(diff_raw))) * PAIR_WEIGHT
        X1 = np.vstack((X1_snap, X1_diff))
        Y1 = np.vstack((c_opt_all, np.asarray(diff_opt) * PAIR_WEIGHT))

        def pred_h1(ix, loads, w):
            x = np.hstack((np.ones((len(ix), 1)), raw_12modes(ix, model, lay)))
            return reconstruct_from_coords(x @ w, model, lay, loads)

        best_h1, w_h1 = tune("H1", X1, Y1, pred_h1)

        # H2: Quadratic 12-mode -> 12
        X2 = np.vstack((quad_features(c_raw_all, loads_all), np.asarray(diff_quad) * PAIR_WEIGHT))

        def pred_h2(ix, loads, w):
            x = quad_features(raw_12modes(ix, model, lay), loads)
            return reconstruct_from_coords(x @ w, model, lay, loads)

        best_h2, w_h2 = tune("H2", X2, Y1, pred_h2)

        # H3: Rank-24 3D POD of (I, Xe) -> 12 native_jacobian coords
        pod_diff = [((d * np.sqrt(volume)).reshape(-1)) @ pod_modes.T for d in diff_ix]
        X3 = np.vstack((
            np.hstack((np.ones((len(pod_all), 1)), pod_all)),
            np.hstack((np.zeros((len(pod_diff), 1)), np.asarray(pod_diff))) * PAIR_WEIGHT,
        ))

        def pred_h3(ix, loads, w):
            x = np.hstack((np.ones((len(ix), 1)), encode_pod(ix)))
            return reconstruct_from_coords(x @ w, model, lay, loads)

        best_h3, w_h3 = tune("H3", X3, Y1, pred_h3)

        # H4: Rank-24 3D POD of (I, Xe) -> Full 3D log-power POD (rank 20)
        lq_all = np.log(np.clip(q_all, 1e-12, None) / ref_q)
        lq_all -= lq_all.mean(axis=-1, keepdims=True)
        mean_lq = lq_all.mean(axis=0)
        dev_lq = (lq_all - mean_lq) * np.sqrt(volume)
        _, _, vt_q = np.linalg.svd(dev_lq, full_matrices=False)
        q_modes = vt_q[:20]  # [20, 4553]
        Yq_snap = dev_lq @ q_modes.T
        Yq_diff = [(dq * np.sqrt(volume)) @ q_modes.T for dq in diff_logq]
        Yq = np.vstack((Yq_snap, np.asarray(Yq_diff) * PAIR_WEIGHT))

        def pred_h4(ix, lds, w, ep=encode_pod, qm=q_modes, mlq=mean_lq, rq=ref_q):
            np.testing.assert_array_equal(lds, 1.)
            feat = np.hstack((np.ones((len(ix), 1)), ep(ix)))
            pred_dev = (feat @ w) @ qm / np.sqrt(volume)
            raw_q = rq * np.exp(np.clip(mlq + pred_dev, -3.0, 3.0))
            return raw_q / raw_q.mean(axis=-1, keepdims=True)

        best_h4, w_h4 = tune("H4", X3, Yq, pred_h4)
        h0_errors = eval_val(lambda ix, lds: reconstruct_from_coords(raw_12modes(ix, model, lay), model, lay, lds))
        h0_val = float(np.median(list(h0_errors.values())))
        tuning["H0"] = dict(cases=h0_errors, median=h0_val)
        print(
            f"Layout {lay} validation q24_pct medians: H0_orig={h0_val:.2f}%, "
            f"H1_aff12={best_h1:.2f}%, H2_quad12={best_h2:.2f}%, H3_pod24_to_12={best_h3:.2f}%, H4_pod24_fullq={best_h4:.2f}%",
            flush=True,
        )
        fitted[lay] = dict(
            model=model,
            encode_pod=encode_pod,
            w_h1=w_h1[0], alpha_h1=w_h1[1],
            w_h2=w_h2[0], alpha_h2=w_h2[1],
            w_h3=w_h3[0], alpha_h3=w_h3[1],
            w_h4=w_h4[0], alpha_h4=w_h4[1],
            pred_h4=pred_h4,
            tuning=tuning,
            training_snapshots=n_snap,
            val_medians=dict(H0=h0_val, H1=best_h1, H2=best_h2, H3=best_h3, H4=best_h4),
        )
    return fitted


def apply_readouts(ix_pair, loads, lay, fitted_lay):
    m = fitted_lay["model"]
    c_raw = raw_12modes(ix_pair, m, lay)
    ep = fitted_lay["encode_pod"](ix_pair)
    x1 = np.hstack((np.ones((len(ix_pair), 1)), c_raw))
    x2 = quad_features(c_raw, loads)
    x3 = np.hstack((np.ones((len(ix_pair), 1)), ep))
    return {
        HEADS["H0"]: reconstruct_from_coords(c_raw, m, lay, loads),
        HEADS["H1"]: reconstruct_from_coords(x1 @ fitted_lay["w_h1"], m, lay, loads),
        HEADS["H2"]: reconstruct_from_coords(x2 @ fitted_lay["w_h2"], m, lay, loads),
        HEADS["H3"]: reconstruct_from_coords(x3 @ fitted_lay["w_h3"], m, lay, loads),
        HEADS["H4"]: fitted_lay["pred_h4"](ix_pair, loads, fitted_lay["w_h4"]),
    }


def motion_diagnostics(mapped, projection, reference, layers):
    """Separate coordinate-map discrepancy and residual of the 12-direction fit."""
    scale = 100. / np.linalg.norm(np.diff(reference, axis=0)[0])
    mapping = np.diff(mapped - projection, axis=0)[0] * scale
    residual = np.diff(projection - reference, axis=0)[0] * scale
    terms = dict(
        mapping_to_projection_norm_pct=float(np.linalg.norm(mapping)),
        projection_residual_norm_pct=float(np.linalg.norm(residual)),
        mapping_residual_cosine=float((mapping @ residual) / np.linalg.norm(mapping) / np.linalg.norm(residual)),
    )
    for name, error in (("mapping", mapping), ("projection_residual", residual)):
        field = error.reshape(layers, -1)
        axial = field.mean(axis=1, keepdims=True)
        terms[f"{name}_axial_mean_norm_pct"] = float(np.linalg.norm(axial) * np.sqrt(field.shape[1]))
        terms[f"{name}_within_layer_norm_pct"] = float(np.linalg.norm(field - axial))
    return terms


def frozen_prediction_source(stage, primary):
    directory = RESEARCH / ("tracker191" if stage == 191 else "final189")
    archive = directory / f"predictions{stage}.zip"
    receipt_path = archive.with_suffix(".json")
    receipt = base.read(receipt_path)
    receipt_keys = ("attention_checkpoint_sha256", "rate_closure_sha256") if stage == 191 else (
        "weights_sha256", "rates_sha256",
    )
    expected = {
        "predictions_sha256": digest(archive),
        "observations_sha256": digest(base.OBSERVATIONS),
        "lock184_sha256": digest(base.LOCK),
        receipt_keys[0]: digest(base.WEIGHT_PATH),
        receipt_keys[1]: digest(base.WEIGHTS[0]),
        "case_ids": list(primary),
    }
    if any(receipt[key] != value for key, value in expected.items()):
        raise ValueError(f"Frozen Stage {stage} prediction receipt differs")
    return archive, receipt_path


def frozen_start(archive, condition, case, methods, clock, probes):
    with np.load(BytesIO(archive.read(f"{condition}/{case}.npz")), allow_pickle=False) as record:
        np.testing.assert_array_equal(record["time_h"], clock)
        np.testing.assert_array_equal(record["power_sample_h"], probes)
        labels = record["methods"].tolist()
        at = [labels.index(key) for key in methods]
        return record["initial"][at], record["qe"][at]


def h0_parity(mapped, reference):
    np.testing.assert_allclose(mapped, reference, rtol=1e-9, atol=1e-10)
    return float(np.max(np.abs(mapped - reference)))


def summarize_medians(cases):
    return {
        method: {
            metric: float(np.median([case["methods"][method][metric] for case in cases.values()]))
            for metric in values
        }
        for method, values in next(iter(cases.values()))["methods"].items()
    }


def summarize_operational(cases):
    by_method = summarize_medians(cases)
    paired = {
        method: paired_by_group(cases, H0, method, "q24_pct")
        for method in (*HEADS.values(), "validation_selected") if method != H0
    }
    against_subspace = {
        method: paired_by_group(
            {case: dict(group=row["group"], methods=dict(attention=row["methods"][method],
                                                        subspace=row["robust_subspace_methods"][method]))
             for case, row in cases.items()}, "subspace", "attention", "q24_pct",
        )
        for method in (*HEADS.values(), "validation_selected")
    }
    return dict(
        medians={method: values["q24_pct"] for method, values in by_method.items()},
        all_metric_medians=by_method,
        paired_against_H0=paired,
        attention_against_subspace_same_head=against_subspace,
        max_h0_frozen_power_abs=float(max(row["max_h0_frozen_power_abs"] for row in cases.values())),
        attribution={method: {
            metric: float(np.median([row["error_attribution"][method][metric] for row in cases.values()]))
            for metric in next(iter(cases.values()))["error_attribution"][method]
        } for method in HEADS.values()},
    )


@torch.inference_mode()
def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE / "power_readout194.json")
    args = parser.parse_args()
    if args.out.exists() or args.out.resolve().parent != HERE:
        parser.error(f"Choose a fresh output path under {HERE}")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)

    volume = physical_basis()[1].numpy()
    thickness = np.diff(geometry()[2])
    train_cases, recovered = development_cases("train_development")
    val_cases, _ = development_cases("validation")
    if (len(train_cases), len(val_cases)) != (44, 12):
        raise ValueError("Expected the frozen 44/12 development split")
    fitted = fit_readout_suite(train_cases, val_cases, volume, thickness)
    selected = {
        lay: HEADS[min(("H1", "H2", "H3", "H4"), key=entry["val_medians"].__getitem__)]
        for lay, entry in fitted.items()
    }
    print("Readout selected per layout before opening archive:", selected, flush=True)

    # No part of fitting or selection above accesses these sealed-fit holdout trajectories.
    primary, ref_roster = roster()
    role_groups = [{case.group for case in cases} for cases in (train_cases, val_cases)]
    role_groups.append({row["group"] for row in primary.values()})
    if any(role_groups[i] & role_groups[j] for j in range(3) for i in range(j)):
        raise ValueError("Overlapping history groups across fit, validation and archive")
    stages = {stage: frozen_prediction_source(stage, primary) for stage in (189, 190, 191)}
    true_cases, op_cases = {}, {cond: {} for cond in CONDITIONS}
    b_recovery = {}

    with (
        ZipFile(base.OBSERVATIONS) as obs_zip,
        ZipFile(base.REFERENCES) as ref_zip,
        ZipFile(stages[189][0]) as replay189,
        ZipFile(stages[190][0]) as replay190,
        ZipFile(stages[191][0]) as replay191,
    ):
        predictions = {189: replay189, 190: replay190}
        collection(obs_zip, "observations", primary, base.LOCK)
        collection(ref_zip, "references", ref_roster, base.LOCK)
        for case, row in primary.items():
            raw, audit = member(obs_zip, case, "observation")
            request = make_request(row, raw)
            lay = request["layout"]
            plan = LoadPlan(request["plan"], float(request["history"]["load_fraction"][-1]))
            clock = np.asarray(audit["future_time_h"], dtype=np.float64)
            probes, at = scored_endpoints(clock, plan.starts[-1])
            loads = [plan.endpoint(float(h)) for h in probes]
            ix_ref, q_all = load_reference(ref_zip, case, clock)
            q_ref = q_all[at]
            truth_heads = apply_readouts(ix_ref[at], loads, lay, fitted[lay])
            h0_truth_parity = h0_parity(truth_heads[H0], powers_from_reference(ix_ref[at], probes, lay, plan))
            projected, n_modes, n_clipped = project_snapshot_power(q_ref, fitted[lay]["model"], lay, volume, loads)
            truth_heads[ORACLE] = projected
            true_cases[case] = dict(
                group=row["group"], layout=row["layout"], power_hours=probes.tolist(),
                projection_dimensions=n_modes, projection_clipped_cells=n_clipped,
                h0_frozen_closure_max_abs=h0_truth_parity,
                methods={key: relative_power_metrics(pred, q_ref, thickness) for key, pred in truth_heads.items()},
                basis_diagnostics=motion_diagnostics(truth_heads[H0], projected, q_ref, len(thickness)),
            )

            starts, archived = [], {}
            for cond, (stage, original) in CONDITIONS.items():
                initial, archived[cond] = frozen_start(predictions[stage], original, case,
                                                        ("robust_subspace", "anchored_attention"), clock, probes)
                starts.extend(initial)
            if case == "X184B_L0":
                elapsed, elapsed_power = frozen_start(replay191, "intermittent_recovery", case, ("elapsed",),
                                                       clock, probes)
                starts.extend(elapsed)
            starts.append(ix_ref[0])

            inv, q_frozen = diff_forecast(torch.as_tensor(np.stack(starts), dtype=torch.float64),
                                          lay, plan, clock, probes)
            inv, q_frozen = inv.numpy(), q_frozen.numpy()
            all_heads = [apply_readouts(ix, loads, lay, fitted[lay]) for ix in inv]
            oracle_start_heads = all_heads[-1]

            for index, cond in enumerate(CONDITIONS):
                sub_idx = 2 * index
                xe_idx = sub_idx + 1
                sub_heads, xe_heads = all_heads[sub_idx], all_heads[xe_idx]
                parity = max(h0_parity(np.stack([sub_heads[H0], xe_heads[H0]]), archived[cond]),
                             h0_parity(np.stack([sub_heads[H0], xe_heads[H0]]), q_frozen[sub_idx:xe_idx + 1]))
                metrics = {}
                for name, heads in (("subspace", sub_heads), ("attention", xe_heads)):
                    metrics[name] = {key: relative_power_metrics(pred, q_ref, thickness)
                                     for key, pred in heads.items()}
                    metrics[name]["validation_selected"] = metrics[name][selected[lay]]
                op_cases[cond][case] = dict(
                    group=row["group"], layout=row["layout"], power_hours=probes.tolist(),
                    methods=metrics["attention"], robust_subspace_methods=metrics["subspace"],
                    max_h0_frozen_power_abs=parity,
                    error_attribution={head: decomposition(xe_heads[head], oracle_start_heads[head],
                                                         truth_heads[head], q_ref)
                                       for head in xe_heads},
                )

            if case == "X184B_L0":
                elapsed_heads = all_heads[-2]
                parity = h0_parity(elapsed_heads[H0], elapsed_power[0])
                b_recovery = dict(
                    case=case, scan="intermittent_recovery", observer="Stage 191 elapsed tracker",
                    h0_frozen_power_max_abs=parity,
                    by_head={head: dict(
                        observed_issue_q24_pct=relative_power_metrics(elapsed_heads[head], q_ref, thickness)["q24_pct"],
                        oracle_issue_q24_pct=relative_power_metrics(oracle_start_heads[head], q_ref, thickness)["q24_pct"],
                        oracle_endpoints_q24_pct=true_cases[case]["methods"][head]["q24_pct"],
                        error_attribution=decomposition(elapsed_heads[head], oracle_start_heads[head],
                                                        truth_heads[head], q_ref),
                    ) for head in elapsed_heads},
                )
                # Recompute the original Stage 192 attribution against its frozen reported values.
                old = base.read(RESEARCH / "closeout192" / "dynamics192.json")["results"]["intermittent_recovery"]
                score = old["cases"][case]["methods"]
                b = b_recovery["by_head"][H0]
                np.testing.assert_allclose(
                    [b["observed_issue_q24_pct"], b["oracle_issue_q24_pct"], b["oracle_endpoints_q24_pct"]],
                    [score[key]["q24_pct"] for key in ("elapsed", "oracle_issue_dual", "oracle_readout")],
                    rtol=1e-9, atol=1e-9,
                )
            print(f"{case}: archived endpoints and {len(CONDITIONS)} scan replays complete", flush=True)

    true_medians = summarize_medians(true_cases)
    true_paired = {key: paired_by_group(true_cases, H0, key, "q24_pct") for key in true_medians if key != H0}
    basis_medians = {
        key: float(np.median([case["basis_diagnostics"][key] for case in true_cases.values()]))
        for key in next(iter(true_cases.values()))["basis_diagnostics"]
    }
    original = base.read(RESEARCH / "closeout192" / "readout192.json")["medians"]
    np.testing.assert_allclose(
        [true_medians[key]["q24_pct"] for key in (H0, ORACLE)],
        [original[key]["q24_pct"] for key in ("true_inventories_current_readout",
                                               "true_power_native_response_projection")],
        rtol=1e-9, atol=1e-9,
    )
    print("\nTrue endpoints: q24_pct median and wins against H0", flush=True)
    for head, values in true_medians.items():
        wins = f"{true_paired[head]['wins']}/8" if head in true_paired else "reference"
        print(f"  {head:<30} {values['q24_pct']:8.3f}%   {wins}", flush=True)

    op_summary = {cond: summarize_operational(cases) for cond, cases in op_cases.items()}
    print("\nOperational: q24_pct median (wins against H0)", flush=True)
    for cond, entry in op_summary.items():
        parts = []
        for alias, head in {**HEADS, "selected": "validation_selected"}.items():
            ties = "" if head == H0 else f" ({entry['paired_against_H0'][head]['wins']}/8)"
            parts.append(f"{alias} {entry['medians'][head]:.3f}%{ties}")
        print(f"  {cond}: " + " | ".join(parts), flush=True)

    source_files = (
        Path(__file__), base.OBSERVATIONS, base.REFERENCES, base.LOCK, base.WEIGHT_PATH, base.WEIGHTS[0],
        RESEARCH / "tracker191" / "physics191.py", RESEARCH / "closeout192" / "readout192.py",
        RESEARCH / "closeout192" / "readout192.json", RESEARCH / "closeout192" / "dynamics192.json",
        RESEARCH / "sensor_physics137" / "model138.py",
        *(RESEARCH / f"xenon_split{stage}" / f"xenon_split{stage}.json" for stage in (161, 162)),
        *(path for pair in stages.values() for path in pair),
    )
    write(args.out, dict(
        scope="Retrospective evaluation on 16 archived trajectories, unseen by calibration fit and selection.",
        split=dict(
            fit_count=len(train_cases), validation_count=len(val_cases), test_count=len(primary),
            test_group_count=len(role_groups[-1]),
            fit_cases=[dict(case=c.name, group=c.group, layout=c.layout) for c in train_cases],
            validation_cases=[dict(case=c.name, group=c.group, layout=c.layout) for c in val_cases],
            training_snapshots_by_layout={str(k): item["training_snapshots"] for k, item in fitted.items()},
            recovered_development_prefixes=recovered,
        ),
        protocol=dict(
            horizon="rated return and +24 h, both at prescribed rated load",
            q24_pct="100 * L2 error in native nodal power-shape change / L2 reference change",
            paired="H0 minus alternative, averaged over both layouts within each of 8 history groups",
            bootstrap="Stage 192 paired bootstrap of the median of 8 group gains; 10000 replicates; seed 19201",
            training="layout-specific ridge on rated-return snapshots every 2 h and one 24 h difference per trajectory",
            pair_row_multiplier=PAIR_WEIGHT,
            penalty_candidates=ALPHAS,
            training_only_input_pod_rank=24, training_only_power_pod_rank=20,
            h2_terms="all pairwise products of 12 inventory modes; prescribed rated-load terms are constant",
            selection="minimum layout-specific validation q24_pct median among calibrated heads and ridge penalties",
            operational="receipt-verified frozen Stage 189/190 observation starts, unchanged Stage 191 propagation",
            scans={cond: dict(source_stage=stage, source_recipe=recipe)
                   for cond, (stage, recipe) in CONDITIONS.items()},
            attribution="same start, evolution and readout swaps as Stage 192; terms add in native change-vector space",
        ),
        heads=HEADS,
        validation_medians_by_layout={str(k): item["val_medians"] for k, item in fitted.items()},
        validation_tuning_by_layout={str(k): item["tuning"] for k, item in fitted.items()},
        validation_selected_readout={str(k): v for k, v in selected.items()},
        true_endpoint_medians=true_medians,
        true_endpoint_paired_against_H0=true_paired,
        true_endpoint_cases=true_cases,
        true_endpoint_basis_diagnostic_medians=basis_medians,
        operational_replay_summary=op_summary,
        operational_replay_cases=op_cases,
        B_L0_stage192_recovery=b_recovery,
        source_checksums={path.relative_to(RESEARCH).as_posix(): digest(path) for path in source_files},
    ))
    print(f"Saved {args.out}", flush=True)


if __name__ == "__main__":
    main()
