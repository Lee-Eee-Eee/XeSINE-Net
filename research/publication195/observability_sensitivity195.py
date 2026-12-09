"""Stage 195: local scan observability and frozen-physics power sensitivity.

All writes go in publication195. Run --smoke for one archived case, or run
without flags for the 12-history validation calibration and 16 archived cases.
A completed case is reused only when its input fingerprint and NPZ hash match.
"""
from __future__ import annotations

from argparse import ArgumentParser
from hashlib import file_digest, sha256
from inspect import getsourcefile, unwrap
import json
import os
from pathlib import Path
import sys
from time import perf_counter
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
STAGE194 = HERE.parent / "publication194"
sys.dont_write_bytecode = True
sys.path.insert(0, str(STAGE194))
# The 12-mode solves and tall matrices use small BLAS kernels.
for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(variable, "1")

import numpy as np
from scipy.linalg import solve_triangular
import torch

import attribution_replay194 as replay194
from attribution_replay194_core import BLOCKS, fit_h4, spatial_blocks
from power_readout194 import scored_endpoints

legacy = replay194.legacy
METHODS = replay194.METHODS
CONFIGS = ("last_frame", "nominal_window", "upper_band_outage", "equal_count_dispersed")
PRECISIONS = ("residual_R", "diagonal_R", "stage194_identity", "huber", *METHODS)
POWER_CONFIGS = ("nominal_window", "upper_band_outage")
ARCHIVE_NAMES = dict(nominal_window="archived_scan", upper_band_outage="upper_band_outage")
IODINE_3D = BLOCKS.index("iodine_within_layer_3d")
FD_STEPS = (0.02, 0.01)
DISPERSED_SEED = 19501
NOISE_SHRINKAGE = 0.5
NOISE_VARIANCE_FLOOR = 1e-6  # Squared units of the Stage 194 standardized log flux.
IDENTITY = np.eye(12)


def hash_file(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def canonical_digest(record):
    return sha256(json.dumps(record, sort_keys=True).encode()).hexdigest()


def read_json(path):
    return json.loads(path.read_bytes())


def save_npz(path, arrays):
    replay194.atomic_write(path, lambda stream: np.savez_compressed(stream, **arrays))


def layout_id(example):
    return int(example.request["layout"])


def token_geometry(row):
    return np.stack([row[key] for key in ("frame", "site", "band")], axis=1)


def log_field_basis(jac):
    return np.asarray(jac, dtype=np.float64) / np.sqrt(legacy.PRIOR_PRECISION)


def field_error_energy(error, volumes, layers):
    blocks = spatial_blocks(error, volumes, layers)
    return np.einsum("bin,n,bin->b", blocks, volumes / 2., blocks)


def fit_noise(train, models, positions, volumes):
    """Estimate effective scan residual covariance, separately for each loading.

    At known training issue truth, project the public-to-truth log-field
    difference onto the frozen tangent. Remove its linear scan response.
    Residual scatter therefore includes detector noise and model discrepancy
    remaining after the truth projection. Estimate covariance across historical
    runs (not across scan tokens) with fixed diagonal shrinkage.
    """
    residuals, sizes, tokens = {0: [], 1: []}, {0: [], 1: []}, {}
    scale = np.sqrt(np.tile(volumes / 2., 2))
    for example in train:
        layout = layout_id(example)
        row, public_log, jac = legacy.base.physical_tangent(example.request, models[layout], positions)
        geometry = token_geometry(row)
        if layout in tokens:
            np.testing.assert_array_equal(geometry, tokens[layout])
        tokens[layout] = geometry
        basis = jac.reshape(12, -1)
        error = np.log(example.truth).ravel() - public_log.ravel()
        coords = np.linalg.lstsq(basis.T * scale[:, None], error * scale, rcond=None)[0]
        residuals[layout].append(row["residual"] - row["jac"] @ coords)
        sizes[layout].append(float(np.linalg.norm((error - coords @ basis) * scale)))
    result, arrays = {}, {}
    for layout in (0, 1):
        residual = np.stack(residuals[layout])
        cov = np.cov(residual, rowvar=False, ddof=1)
        diagonal = np.maximum(cov.diagonal(), NOISE_VARIANCE_FLOOR)
        d = np.diag(diagonal)
        regularized = (1. - NOISE_SHRINKAGE) * cov + NOISE_SHRINKAGE * d
        np.linalg.cholesky(regularized)
        corr = cov / np.sqrt(diagonal[:, None] * diagonal[None, :])
        frame, site, band = tokens[layout].T
        lag = frame[None, :] - frame[:, None]
        same_site = site[:, None] == site[None, :]
        same_band = band[:, None] == band[None, :]
        lag_summary = []
        for lag_frames in np.unique(lag[lag > 0]):
            values = corr[same_site & (lag == lag_frames)]
            if len(values):
                same = corr[same_site & same_band & (lag == lag_frames)]
                lag_summary.append(dict(lag_h=float(lag_frames / 2), n_pairs=len(values),
                                        empirical_median=float(np.median(values)),
                                        same_band_n_pairs=len(same),
                                        same_band_median=float(np.median(same)) if len(same) else None))
        key = f"L{layout}"
        result[key] = dict(training_histories=[e.name for e in train if layout_id(e) == layout],
                           same_path_cross_frame_correlations=lag_summary,
                           median_projected_truth_remainder_log_l2=float(np.median(sizes[layout])),
                           median_standardized_residual_sd=float(np.median(np.sqrt(diagonal))))
        for name, value in (
            ("R", regularized), ("diagonal_R", d), ("mean", residual.mean(axis=0)),
            ("empirical_covariance", cov), ("residuals", residual), ("tokens", tokens[layout])
        ):
            arrays[f"{key}__{name}"] = value
    return result, arrays


def scan_masks(row):
    frame, site, band = token_geometry(row).T
    nominal = np.ones(len(frame), dtype=bool)
    upper = band != 2
    dispersed = np.zeros_like(nominal)
    rng = np.random.default_rng(DISPERSED_SEED)
    # Keep roughly 2/3 of each band's readings, balanced across all 16 paths.
    for level, target in enumerate((62, 61, 61)):
        order = rng.permutation(np.unique(site))
        cells = [rng.permutation(np.flatnonzero((site == path) & (band == level))) for path in order]
        candidates = [int(rows[k]) for k in range(max(map(len, cells))) for rows in cells if k < len(rows)]
        dispersed[candidates[:target]] = True
    masks = dict(last_frame=frame == frame.max(), nominal_window=nominal,
                 upper_band_outage=upper, equal_count_dispersed=dispersed)
    if (len(frame) != 276 or frame.max() != 16 or not 0 < masks["last_frame"].sum() <= 48
            or upper.sum() != 184 or dispersed.sum() != 184):
        raise ValueError("Scan geometry does not match the registered 17-frame study")
    if len(np.unique(site[dispersed])) != 16 or dispersed.sum() != upper.sum():
        raise ValueError("The dispersed control must retain all paths and match the outage count")
    return masks


def load_ensembles(cache):
    models = {"anchored_attention": legacy.base.weight_models()}
    for method, cls in replay194.CLASSES.items():
        models[method] = []
        for seed in legacy.SEEDS:
            path = cache / f"{method}_{seed}.pt"
            network = cls()
            network.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
            models[method].append(network.eval())
    return models


def covariance(whitened_j):
    return np.linalg.solve(IDENTITY + whitened_j.T @ whitened_j, IDENTITY)


def singular_values(whitened_j):
    values = np.linalg.svd(whitened_j, compute_uv=False)
    return np.pad(values, (0, 12 - len(values)))


@torch.inference_mode()
def scan_statistics(example, system, prior, volumes, noise, ensembles, blocks, layers):
    row, public_log, field_jac = system
    layout = layout_id(example)
    prefix = f"L{layout}__"
    np.testing.assert_array_equal(token_geometry(row), noise[prefix + "tokens"])
    jac = log_field_basis(row["jac"])
    basis = log_field_basis(field_jac)
    grams = np.einsum("bmin,n,bkin->bmk", blocks, volumes / 2., blocks)
    prior_energy = np.trace(grams, axis1=1, axis2=2)
    if np.any(prior_energy <= 0.):
        raise ValueError("All six physical blocks must have nonzero prior variance")
    arrays = dict(J_a=jac, B_a=basis, projected_B_a=blocks, block_gram=grams,
                  scan_tokens=token_geometry(row), scan_sigma=row["sigma"], scan_position_features=row["position"],
                  public_log_issue=public_log)
    output = {}
    flat = field_jac.reshape(12, -1)
    metric = np.tile(volumes / 2., 2)
    gram = (flat * metric) @ flat.T
    for name, valid in scan_masks(row).items():
        offset = np.zeros(len(valid))
        origin = prior(example, offset, valid, robust=True)
        displacement = np.log(origin).ravel() - public_log.ravel()
        recentre = np.linalg.solve(gram + 1e-8 * IDENTITY, (flat * metric) @ displacement)
        anchored = dict(row, residual=row["residual"] - row["jac"] @ recentre, jac=jac)
        inputs = legacy.tensors([anchored], [(offset, valid)])
        huber_delta, huber_w, _ = (v[0].numpy() for v in inputs[-1])
        j_valid = jac[valid]
        local_indices = np.ix_(valid, valid)
        chol = np.linalg.cholesky(noise[prefix + "R"][local_indices])
        white_j = solve_triangular(chol, j_valid, lower=True)
        innovation = anchored["residual"][valid] - noise[prefix + "mean"][valid]
        whitened = dict(
            residual_R=white_j,
            diagonal_R=j_valid / np.sqrt(noise[prefix + "diagonal_R"].diagonal()[valid, None]),
            stage194_identity=j_valid,
            huber=j_valid * np.sqrt(huber_w[valid, None]),
        )
        deltas = dict(residual_R=covariance(white_j) @ white_j.T
                      @ solve_triangular(chol, innovation, lower=True),
                      diagonal_R=covariance(whitened["diagonal_R"]) @ whitened["diagonal_R"].T
                      @ (innovation / np.sqrt(noise[prefix + "diagonal_R"].diagonal()[valid])),
                      stage194_identity=covariance(j_valid) @ j_valid.T @ anchored["residual"][valid],
                      huber=huber_delta)
        arrays[f"{name}__valid"] = valid
        arrays[f"{name}__J_a_valid"] = j_valid
        arrays[f"{name}__R_cholesky"] = chol
        arrays[f"{name}__R_inverse_sqrt_J_a"] = white_j
        arrays[f"{name}__prior_issue"] = origin
        arrays[f"{name}__huber_W_diagonal"] = huber_w
        for method, members in ensembles.items():
            delta, precision, bias = (np.stack(part) for part in zip(
                *(tuple(v[0].numpy() for v in member(*inputs)) for member in members), strict=True))
            np.testing.assert_array_equal(precision[:, ~valid], 0.)
            deltas[method] = delta.mean(axis=0)
            whitened[method] = j_valid * np.sqrt(precision[:, valid].mean(axis=0)[:, None])
            arrays[f"{name}__{method}__member_W_diagonal"] = precision
            arrays[f"{name}__{method}__member_bias"] = bias
            arrays[f"{name}__{method}__member_C"] = np.stack([
                covariance(j_valid * np.sqrt(w[valid, None])) for w in precision])
        condition = dict(n_readings=int(valid.sum()), band_counts=np.bincount(row["band"][valid], minlength=3).tolist(),
                         models={})
        for method in PRECISIONS:
            c = covariance(whitened[method])
            spectrum = singular_values(whitened[method])
            energy = np.einsum("bmn,nm->b", grams, c)
            rho = energy / prior_energy
            np.testing.assert_allclose(np.linalg.eigvalsh(c)[::-1],
                                       np.sort(1. / (1. + spectrum**2))[::-1],
                                       atol=2e-11, rtol=2e-9)
            if not np.all((rho > 0.) & (rho <= 1. + 1e-12)):
                raise ArithmeticError("Invalid remaining prior variance ratio")
            start = origin * np.exp(np.einsum("m,min->in", deltas[method], basis))
            key = f"{name}__{method}"
            arrays[f"{key}__C"] = c
            arrays[f"{key}__spectrum"] = spectrum
            arrays[f"{key}__estimated_issue"] = start
            condition["models"][method] = dict(singular_values=spectrum.tolist(),
                                                prior_block_energy=prior_energy.tolist(),
                                                posterior_block_energy=energy.tolist(), rho=rho.tolist(),
                                                squared_block_error=field_error_energy(
                                                    np.log(start / example.truth), volumes,
                                                    layers).tolist())
        output[name] = condition
    return output, arrays


class EndpointForecast:
    def __init__(self, clock, plan, layout, h4):
        self.hours, self.at = scored_endpoints(clock, plan.starts[-1])
        self.clock = clock[:self.at[-1] + 1]
        self.plan = plan
        self.layout = layout
        self.head = replay194.legacy_head(layout)
        self.h4 = h4
        np.testing.assert_array_equal([plan.endpoint(float(hour)) for hour in self.hours], 1.)

    def inventories(self, log_issue):
        return legacy.replay(self.clock, np.exp(log_issue), self.layout, self.plan, self.head)[self.at, :2]

    def readout(self, endpoints):
        # H4 is pointwise in its two rated-load endpoint inputs.
        original_shape = endpoints.shape
        states = endpoints.reshape(-1, *original_shape[-2:])
        q = self.h4["pred_h4"](states, np.ones(len(states)), self.h4["w_h4"])
        return q.reshape(*original_shape[:-2], q.shape[-1])

    def change(self, endpoint_fields):
        q = self.readout(endpoint_fields)
        return q[..., 1, :] - q[..., 0, :]


def differences(forecast, log_truth, blocks, step):
    """Differentiate F and the log endpoint inventory, on each projected column."""
    directions = blocks.reshape(-1, *log_truth.shape)
    pairs = np.stack([
        [forecast.inventories(log_truth + sign * step * direction) for sign in (1., -1.)]
        for direction in directions
    ])
    change = forecast.change(pairs)
    derivative = (change[:, 0] - change[:, 1]) / (2. * step)
    endpoint_tangent = (np.log(pairs[:, 0]) - np.log(pairs[:, 1])) / (2. * step)
    return (derivative.reshape(len(BLOCKS), 12, -1),
            endpoint_tangent.reshape(len(BLOCKS), 12, *endpoint_tangent.shape[1:]))


def chain_readout(forecast, centre, endpoint_tangents, step):
    """Freeze the endpoint H4 derivative and apply it to the two output isotopes."""
    tangents = endpoint_tangents.reshape(-1, *centre.shape)
    chain = []
    for isotope in (0, 1):
        delta = np.zeros_like(tangents)
        delta[:, :, isotope] = tangents[:, :, isotope]
        change = forecast.change(centre * np.exp(step * delta)) - forecast.change(
            centre * np.exp(-step * delta))
        chain.append(change.reshape(len(BLOCKS), 12, -1) / (2. * step))
    return np.stack(chain)


def relative_difference(left, right):
    return float(np.linalg.norm(left - right) / max(np.linalg.norm(right), 1e-14))


def directional_checks(derivative, coarse, chain):
    block = {}
    for index, name in enumerate(BLOCKS):
        fine = derivative[index]
        rough = coarse[index]
        relative = relative_difference(rough, fine)
        chain_relative = relative_difference(chain[:, index].sum(axis=0), fine)
        norms = np.linalg.norm(fine, axis=1) * np.linalg.norm(rough, axis=1)
        meaningful = norms > max(norms.max() * 1e-10, 1e-30)
        cosine = np.einsum("mn,mn->m", fine, rough)[meaningful] / norms[meaningful]
        if relative > 0.02 or chain_relative > 0.02 or (len(cosine) and cosine.min() < 0.95):
            raise ArithmeticError(f"{name}: directional finite-difference/chain check failed")
        block[name] = dict(coarse_to_fine_relative_l2=relative, chain_to_direct_relative_l2=chain_relative,
                           minimum_meaningful_column_cosine=float(cosine.min()) if len(cosine) else None)
    return block


def risk_record(k, c, chain, denominator):
    # Entry (b,c) is one covariance term; unordered pairs contribute twice.
    cross = np.einsum("bmn,mp,cpn->bc", k, c, k, optimize=True) / denominator**2
    chain_cov = np.einsum("abmn,mp,dbpn->adb", chain, c, chain, optimize=True) / denominator**2
    independent = cross.diagonal()
    total = float(cross.sum())
    np.testing.assert_allclose(total, np.einsum("mn,mp,pn->", k.sum(axis=0), c, k.sum(axis=0),
                                               optimize=True) / denominator**2, atol=1e-12, rtol=1e-10)
    return dict(independent_block_risk=independent.tolist(), cross_covariance=cross.tolist(),
                summed_off_diagonal=float(total - independent.sum()), total_risk=total,
                chain_isotope_by_isotope_by_block=chain_cov.tolist())



def weak_directions(example, model, system, forecast, blocks, scan_arrays):
    """Compare a unit prior perturbation in the weakest and iodine-rich directions."""
    row, public_log, _ = system
    history = legacy.base.registered_history(forecast.layout, example.request["history"])[0]
    load = np.asarray(history["load_fraction"])
    boron = np.asarray(history["boron_ppm"])
    features = legacy.assimilation.public_features(
        load[None], boron[None], np.array([forecast.layout]),
        model.physics.context.numpy(), model.physics.eq_boron.numpy())
    public_prior = model.public(features)[0]
    iodine_gram = scan_arrays["block_gram"][IODINE_3D]
    direction_scale = model.p["prior_chol"].T / np.sqrt(legacy.PRIOR_PRECISION)
    public_centre = forecast.change(forecast.inventories(public_log))
    results, arrays = {}, {}
    for condition in CONFIGS:
        valid = scan_arrays[f"{condition}__valid"]
        chol = scan_arrays[f"{condition}__R_cholesky"]
        j = scan_arrays[f"{condition}__R_inverse_sqrt_J_a"]
        _, _, vectors = np.linalg.svd(j, full_matrices=len(j) < 12)
        fisher = j.T @ j
        # Maximize 3D iodine field energy / scan information in the 12-mode tangent.
        ridge = max(np.linalg.norm(fisher, ord=2), 1.) * 1e-10
        lower = np.linalg.cholesky(fisher + ridge * IDENTITY)
        inv_lower = solve_triangular(lower, IDENTITY, lower=True)
        _, eigvectors = np.linalg.eigh(inv_lower @ iodine_gram @ inv_lower.T)
        iodine_direction = inv_lower.T @ eigvectors[:, -1]
        options = dict(weakest_singular=vectors[-1], iodine_weighted=iodine_direction)
        results[condition] = {}
        for name, vector in options.items():
            vector = vector / np.linalg.norm(vector)
            direction = np.einsum("m,min->in", vector, blocks[IODINE_3D])
            peak = np.unravel_index(np.argmax(np.abs(direction)), direction.shape)
            if direction[peak] < 0.:
                vector = -vector
                direction = -direction
            displacement = vector @ direction_scale
            scans, histories = model.history(np.stack(
                (public_prior, public_prior + displacement, public_prior - displacement)),
                load, forecast.layout)
            scan_delta = (scans[1:] - scans[0]) / row["sigma"]
            standardized = solve_triangular(chol, scan_delta[:, valid].T, lower=True)
            changes = np.stack([forecast.change(forecast.inventories(np.log(ix))) for ix in histories])
            np.testing.assert_allclose(changes[0], public_centre, rtol=0., atol=1e-11)
            field = direction[0].reshape(-1, 157)
            half_difference = (changes[1] - changes[2]) / 2.
            scan_snr = float(np.linalg.norm((standardized[:, 0] - standardized[:, 1]) / 2.))
            iodine_norm = float(np.sqrt(max(vector @ iodine_gram @ vector, 0.)))
            key = f"{condition}__{name}"
            arrays[f"{key}__prior_direction"] = vector
            arrays[f"{key}__iodine_3d_layer_field"] = field
            arrays[f"{key}__iodine_3d_slice"] = field[peak[1] // 157]
            arrays[f"{key}__nonlinear_scan_delta_standardized"] = scan_delta
            arrays[f"{key}__nonlinear_power_change_delta"] = changes[1:] - changes[0]
            results[condition][name] = dict(
                amplitude_prior_sd=1., fisher_regularization=float(ridge),
                peak_layer=int(peak[1] // 157), iodine_3d_weighted_log_l2=iodine_norm,
                linear_scan_mahalanobis=float(np.linalg.norm(j @ vector)),
                nonlinear_scan_mahalanobis_half_difference=scan_snr,
                nonlinear_scan_mahalanobis_max_one_sided=float(np.linalg.norm(standardized, axis=0).max()),
                nonlinear_scan_mahalanobis_per_iodine_log_l2=scan_snr / iodine_norm if iodine_norm else None,
                nonlinear_power_node_rms_pp=float(100. * np.sqrt(np.mean(half_difference**2))),
                nonlinear_power_max_one_sided_node_rms_pp=float(
                    100. * np.sqrt(np.mean((changes[1:] - changes[0])**2, axis=1)).max()))
    return results, arrays


def signed_agreement(predicted, exact):
    product_norm = np.linalg.norm(predicted) * np.linalg.norm(exact)
    return float(predicted @ exact / product_norm) if product_norm > 0. else None


def audit_replacements(forecast, truth, q_ref, derivative, arrays, archive_path, archived, volumes, layers):
    """Compare the tangent prediction with the six measured finite interventions."""
    truth_log = np.log(truth)
    basis = arrays["B_a"].reshape(12, -1)
    metric_sqrt = np.sqrt(np.tile(volumes / 2., 2))
    denominator = np.linalg.norm(q_ref)
    results = {}
    with np.load(archive_path, allow_pickle=False) as vectors:
        for condition in POWER_CONFIGS:
            methods = archived["conditions"][ARCHIVE_NAMES[condition]]
            results[condition] = {}
            for method in METHODS:
                issue = arrays[f"{condition}__{method}__estimated_issue"]
                error = np.log(issue) - truth_log
                blocks = spatial_blocks(error, volumes, layers)
                coeff = np.linalg.lstsq(basis.T * metric_sqrt[:, None],
                                        error.ravel() * metric_sqrt, rcond=None)[0]
                translated = -np.einsum("m,bmn->bn", coeff, derivative)
                base_record = methods[method]["estimated_issue"]["H4"]
                residual = vectors[base_record["signed_q24_residual_npz_key"]]
                arrays[f"{condition}__{method}__archived_H4_residual"] = residual
                checked = {}
                # Reuse the exact Stage 194 signed interventions for all methods.
                # Recompute every attention intervention, to check readout/clock parity.
                if method == "anchored_attention":
                    current = forecast.change(forecast.inventories(np.log(issue))) - q_ref
                    np.testing.assert_allclose(current, residual, rtol=0., atol=1e-9)
                exact_deltas = []
                for index, block in enumerate(BLOCKS):
                    target = methods[method]["block_substitutions"][block]["by_head"]["H4"]
                    corrected = vectors[target["signed_q24_residual_npz_key"]]
                    archived_gain = target["gain_over_estimated_issue_pp"]["q24_pct"]
                    finite = corrected - residual
                    exact_deltas.append(finite)
                    if method == "anchored_attention":
                        actual = forecast.change(forecast.inventories(np.log(issue) - blocks[index])) - q_ref
                        np.testing.assert_allclose(actual, corrected, rtol=0., atol=1e-9)
                    norm = np.linalg.norm(residual)
                    finite_gain = 100. * (norm - np.linalg.norm(corrected)) / denominator
                    predicted_gain = 100. * (norm - np.linalg.norm(residual + translated[index])) / denominator
                    np.testing.assert_allclose(finite_gain, archived_gain, atol=1e-5, rtol=0.)
                    checked[block] = dict(
                        projected_local_gain_pp=float(predicted_gain),
                        finite_replacement_gain_pp=float(finite_gain),
                        gain_sign_agrees=bool(np.sign(predicted_gain) == np.sign(finite_gain)),
                        response_cosine=signed_agreement(translated[index], finite),
                        baseline_residual_dot_finite_change=float(residual @ finite / denominator**2),
                        finite_change_norm_squared=float(finite @ finite / denominator**2))
                fit = (coeff @ basis).reshape(error.shape)
                observed_blocks = (blocks * np.sqrt(volumes / 2.)).reshape(len(BLOCKS), -1)
                out_of_tangent = spatial_blocks(error - fit, volumes, layers)
                block_remainder = np.sum(out_of_tangent**2 * (volumes / 2.), axis=(1, 2))
                d = np.stack(exact_deltas)
                arrays[f"{condition}__{method}__finite_block_power_deltas"] = d
                arrays[f"{condition}__{method}__linear_block_power_deltas"] = translated
                results[condition][method] = dict(
                    blocks=checked, block_outside_tangent_energy=block_remainder.tolist(),
                    observed_block_energy=np.sum(observed_blocks**2, axis=1).tolist(),
                    finite_block_power_cross_products=(d @ d.T / denominator**2).tolist(),
                    independent_nonlinear_replacement_parity_checked=method == "anchored_attention")
    return results


def checked_case_files(case, signed, cache):
    signed_path = STAGE194 / signed["path"]
    if signed_path.parent != cache or hash_file(signed_path) != signed["sha256"]:
        raise ValueError(f"{case}: Stage 194 signed residual archive checksum mismatch")
    h0_path = cache / f"{case}_h0.npz"
    h0_hash = read_json(h0_path.with_suffix(".json"))["arrays_sha256"]
    if hash_file(h0_path) != h0_hash:
        raise ValueError(f"{case}: Stage 194 H0 field archive checksum mismatch")
    return signed_path, h0_path, h0_hash


@torch.inference_mode()
def analyze_case(name, row, obs_zip, ref_zip, context, prior, noise, ensembles, h4,
                 archived, signed_path, h0_path):
    started = perf_counter()
    _, models, (positions, edges, _), volumes = context
    request, reference, clock, plan = replay194.case_inputs(name, row, obs_zip, ref_zip)
    layout = request["layout"]
    model = models[layout]
    native = reference["time_h"] >= 0.
    np.testing.assert_array_equal(reference["time_h"][native], clock)
    truth = np.asarray(reference["ix"][native][0], dtype=np.float64)
    flux, mask, public, ridge = legacy.base.raw_prefix(request)
    example = legacy.base.Example(name, row["group"], request, flux, mask, public, ridge, truth, None)
    system = legacy.base.physical_tangent(request, model, positions)
    basis = log_field_basis(system[2])
    layers = len(edges) - 1
    blocks = np.stack([spatial_blocks(direction, volumes, layers) for direction in basis], axis=1)
    scan, arrays = scan_statistics(example, system, prior, volumes, noise, ensembles, blocks, layers)
    with np.load(h0_path, allow_pickle=False) as h0:
        np.testing.assert_allclose(arrays["B_a"].reshape(12, -1), h0["basis"], atol=1e-12, rtol=1e-10)
        for condition in POWER_CONFIGS:
            for method in METHODS:
                np.testing.assert_allclose(arrays[f"{condition}__{method}__estimated_issue"],
                                           h0[f"{ARCHIVE_NAMES[condition]}__{method}__initial"],
                                           rtol=1e-9, atol=0.)
    timing = dict(scans_s=perf_counter() - started)

    begin = perf_counter()
    forecast = EndpointForecast(clock, plan, layout, h4[layout])
    np.testing.assert_array_equal(forecast.hours, archived["power_sample_h"])
    q_pair = reference["power"][native][forecast.at]
    q_pair = np.asarray(q_pair / q_pair.mean(axis=-1, keepdims=True), dtype=np.float64)
    q_ref = q_pair[1] - q_pair[0]
    denominator = float(np.linalg.norm(q_ref))
    if denominator <= 0.:
        raise ValueError(f"{name}: constant reference power change")
    truth_log = np.log(truth)
    centre = forecast.inventories(truth_log)
    coarse, _ = differences(forecast, truth_log, blocks, FD_STEPS[0])
    fine, endpoint = differences(forecast, truth_log, blocks, FD_STEPS[1])
    chain = chain_readout(forecast, centre, endpoint, FD_STEPS[1])
    checks = directional_checks(fine, coarse, chain)
    # Directly check the sum of block sensitivities on all 12 unprojected columns.
    whole = np.stack([
        (forecast.change(forecast.inventories(truth_log + FD_STEPS[1] * v))
         - forecast.change(forecast.inventories(truth_log - FD_STEPS[1] * v))) / (2 * FD_STEPS[1])
        for v in basis
    ])
    whole_relative = relative_difference(fine.sum(axis=0), whole)
    if whole_relative > 0.02:
        raise ArithmeticError(f"{name}: sensitivity sum differs from full basis derivative")
    for condition in POWER_CONFIGS:
        for precision in PRECISIONS:
            c = arrays[f"{condition}__{precision}__C"]
            scan[condition]["models"][precision]["power_risk"] = risk_record(fine, c, chain, denominator)
    arrays.update(K_projected_B_a=fine, K_projected_B_a_coarse=coarse,
                  K_B_a=whole, propagated_log_endpoint_tangent=endpoint,
                  K_projected_B_a_chain=chain, truth_issue=truth, reference_endpoint_power=q_pair,
                  propagation_truth_issue_endpoint_inventory=centre, volume_fraction=volumes,
                  z_edges_cm=edges, fuel_xy=legacy.geometry()[1],
                  scan_site_core_index=legacy.assimilation.registered()[0])
    timing["endpoint_differences_s"] = perf_counter() - begin
    print(f"{name}: endpoint differences and isotope chain checks passed ({timing['endpoint_differences_s']:.2f} s)",
          flush=True)

    begin = perf_counter()
    weak, weak_arrays = weak_directions(example, model, system, forecast, blocks, arrays)
    arrays.update(weak_arrays)
    replacements = audit_replacements(
        forecast, truth, q_ref, fine, arrays, signed_path, archived, volumes, layers)
    timing["nonlinear_diagnostics_s"] = perf_counter() - begin
    timing["total_s"] = perf_counter() - started
    record = dict(case=name, group=row["group"], layout=layout, endpoint_hours=forecast.hours.tolist(),
                  reference_power_change_l2=denominator, scans=scan, difference_checks=checks,
                  summed_blocks_to_direct_K_B_a_relative_l2=whole_relative, weak_directions=weak,
                  finite_replacements=replacements, timing=timing)
    return record, arrays


@torch.inference_mode()
def validate_calibration(examples, context, prior, noise, ensembles):
    _, models, (positions, edges, _), volumes = context
    records, arrays = {}, {}
    for example in examples:
        system = legacy.base.physical_tangent(example.request, models[layout_id(example)], positions)
        basis = log_field_basis(system[2])
        blocks = np.stack([spatial_blocks(v, volumes, len(edges) - 1) for v in basis], axis=1)
        scans, saved = scan_statistics(example, system, prior, volumes, noise, ensembles, blocks, len(edges) - 1)
        records[example.name] = dict(group=example.group, layout=layout_id(example), scans=scans)
        for key, item in saved.items():
            if key.endswith("__C") or key.endswith("__estimated_issue"):
                arrays[f"{example.name}__{key}"] = item
    metrics = {}
    for name in CONFIGS:
        metrics[name] = {}
        for method in PRECISIONS:
            prediction = np.array([r["scans"][name]["models"][method]["posterior_block_energy"]
                                   for r in records.values()])
            observed = np.array([r["scans"][name]["models"][method]["squared_block_error"]
                                 for r in records.values()])
            predicted_mean, observed_mean = prediction.mean(axis=0), observed.mean(axis=0)
            no_variation = (prediction.std(axis=0) == 0.) | (observed.std(axis=0) == 0.)
            correlations = [
                float(np.corrcoef(predicted, measured)[0, 1]) if not constant else None
                for predicted, measured, constant in zip(prediction.T, observed.T, no_variation, strict=True)
            ]
            metrics[name][method] = dict(mean_predicted_variance=predicted_mean.tolist(),
                                         mean_squared_error=observed_mean.tolist(),
                                         mse_over_variance=(observed_mean / predicted_mean).tolist(),
                                         per_block_pearson_r=correlations)
    return dict(n_histories=len(examples), cases=records, summary=metrics), arrays



def cohort_summary(cases):
    by_group = {}
    for name, row in cases.items():
        by_group.setdefault(row["group"], []).append(name)
    groups = dict(sorted(by_group.items()))
    summary = dict(group_members=groups, conditions={})
    for condition in CONFIGS:
        result = {}
        for method in PRECISIONS:
            entries = {
                group: [cases[name]["scans"][condition]["models"][method] for name in names]
                for group, names in groups.items()
            }
            rho = {group: np.mean([row["rho"] for row in rows], axis=0).tolist()
                   for group, rows in entries.items()}
            result[method] = dict(rho_by_group=rho, rho_group_median=np.median(list(rho.values()), axis=0).tolist())
            if condition in POWER_CONFIGS:
                risk = {group: np.mean([row["power_risk"]["independent_block_risk"] for row in rows], axis=0).tolist()
                        for group, rows in entries.items()}
                result[method]["independent_block_risk_by_group"] = risk
                result[method]["independent_block_risk_group_median"] = np.median(list(risk.values()), axis=0).tolist()
        summary["conditions"][condition] = result
    summary["weakest_iodine_example"] = {}
    for condition in CONFIGS:
        valid = {name: case["weak_directions"][condition]["iodine_weighted"] for name, case in cases.items()}
        case_id = min(valid, key=lambda name: valid[name]["nonlinear_scan_mahalanobis_per_iodine_log_l2"])
        summary["weakest_iodine_example"][condition] = dict(
            case=case_id, array_key=f"{condition}__iodine_weighted__iodine_3d_slice", metrics=valid[case_id])
    return summary


def existing_record(path, fingerprint):
    array_path = path.with_suffix(".npz")
    if path.exists() and array_path.exists():
        record = read_json(path)
        if record["fingerprint"] == fingerprint and record["npz_sha256"] == hash_file(array_path):
            return record
        raise ValueError(f"{path}: input fingerprint or output checksum differs. Use a fresh --output directory.")
    return None


def archive_result(path, record, arrays, fingerprint):
    array_path = path.with_suffix(".npz")
    save_npz(array_path, arrays)
    record.update(fingerprint=fingerprint, npz_sha256=hash_file(array_path), npz=array_path.name)
    replay194.save_json(path, record)
    return record


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="Analyze one archived case, default X184A_L0.")
    parser.add_argument("--case", help="Select a specific archived case with --smoke.")
    parser.add_argument("--output", type=Path, help="New or resumable output directory inside publication195.")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.case and not args.smoke:
        parser.error("--case requires --smoke")
    if not 1 <= args.threads <= (os.cpu_count() or 1):
        parser.error("--threads must fit the local logical CPU count")
    start = perf_counter()
    replay194.set_threads(args.threads)
    primary, all_rows = legacy.roster()
    selected = args.case or "X184A_L0"
    if args.smoke and selected not in primary:
        parser.error(f"Unknown primary archived case: {selected}")
    cases_to_run = {selected: primary[selected]} if args.smoke else primary
    default = HERE / "phase_a_smoke" / selected if args.smoke else HERE / "phase_a"
    out = (args.output or default).resolve()
    if HERE not in out.parents:
        parser.error("Output directory must be inside publication195")
    out.mkdir(parents=True, exist_ok=True)

    attribution_path = STAGE194 / "attribution_replay194.json"
    archive = read_json(attribution_path)
    signed = archive["signed_residual_archives"]
    cache = (STAGE194 / signed[selected]["path"]).parent
    _, frozen_hashes = replay194.checked_archive()
    replay194.verify_archives(primary, all_rows)
    inputs = [
        Path(__file__), attribution_path, replay194.READOUT_ARCHIVE, legacy.assimilation.CALIBRATION,
        *(Path(getsourcefile(unwrap(func))) for func in (
            legacy.replay, legacy.base.physical_tangent, fit_h4, legacy.geometry, legacy.base.fit_subspace,
        )),
        *(cache / f"{method}_{seed}.pt" for method in replay194.CLASSES for seed in legacy.SEEDS),
    ]
    provenance = dict(archive_hashes=frozen_hashes, input_sha256={
        path.relative_to(HERE.parent).as_posix(): hash_file(path) for path in inputs},
        seed=DISPERSED_SEED, finite_difference_steps=list(FD_STEPS), torch_threads=args.threads,
        numpy=np.__version__, torch=str(torch.__version__), block_order=list(BLOCKS),
        observer_weight_definition="R uses standardized log-flux scatter. Neural local curvature uses "
        "the equal-seed mean of each learned diagonal W. Per-seed W and C are also saved. Predictions "
        "average the member updates, as in Stage 194.",
        covariance_definition="Layout-specific truth-projected training residual scatter, shrunk halfway "
        "towards its diagonal. Includes residual forward-model discrepancy. Diagonal R and Stage 194 "
        "unit standardized variance are controls.",
        chain_and_risk_definition="K_projected_B_a[block, mode, power_node] differentiates rated-return "
        "plus 24h minus rated-return at true issue. Chain array indexes endpoint isotope (I, Xe) first. "
        "Power cross-covariance is symmetric; off-diagonal entries count both ordered terms in total.",
        local_replacement_comparison="Project the measured initial log error onto the full tangent, "
        "then split each projected correction. Compare against the finite full-block substitution.",
        weak_direction_definition="For each case and configuration evaluate the weakest right singular "
        "vector and the unit-prior direction maximizing layer-residual iodine energy per regularized "
        "Fisher information. Nonlinear scan and power perturbations share the public-history replay "
        "centre. The cohort slice minimizes nonlinear scan distance per iodine block log-field norm.")
    digest = canonical_digest(provenance)

    context = replay194.prepare_training()
    train, models, (positions, _, _), volumes = context
    volumes = volumes / volumes.sum()
    context = train, models, context[2], volumes
    prior = legacy.base.fit_subspace(train)
    ensembles = load_ensembles(cache)
    noise_path = out / "scan_residual_covariance.json"
    noise_record = existing_record(noise_path, digest)
    if noise_record is None:
        tick = perf_counter()
        stats, noise = fit_noise(train, models, positions, volumes)
        archive_result(noise_path, dict(layouts=stats, shrinkage=NOISE_SHRINKAGE,
                                        variance_floor=NOISE_VARIANCE_FLOOR,
                                        elapsed_s=perf_counter() - tick), noise, digest)
    else:
        with np.load(noise_path.with_suffix(".npz"), allow_pickle=False) as file:
            noise = dict(file)
    print(f"Prepared 44-history scan covariance and frozen observers in {perf_counter() - start:.2f} s", flush=True)

    calibration = None
    if not args.smoke:
        path = out / "development_calibration.json"
        calibration = existing_record(path, digest)
        if calibration is None:
            validation = legacy.base.source_examples("validation")
            if len(validation) != 12 or len({row.group for row in validation}) != 12:
                raise ValueError("Expected the 12 distinct development validation groups")
            if {e.group for e in train} & {e.group for e in validation}:
                raise ValueError("Training and validation history groups overlap")
            calibration, arrays = validate_calibration(validation, context, prior, noise, ensembles)
            calibration = archive_result(path, calibration, arrays, digest)
        print(f"Development calibration ready on {calibration['n_histories']} histories", flush=True)

    records = {}
    h4 = None
    with ZipFile(legacy.base.OBSERVATIONS) as obs_zip, ZipFile(legacy.base.REFERENCES) as ref_zip:
        for name, row in cases_to_run.items():
            path = out / f"{name}.json"
            signed_path, h0_path, h0_hash = checked_case_files(name, signed[name], cache)
            case_digest = canonical_digest([digest, name, signed[name]["sha256"], h0_hash])
            record = existing_record(path, case_digest)
            if record is None:
                if h4 is None:
                    h4 = fit_h4()
                print(f"Running both finite-difference steps for {name}", flush=True)
                record, arrays = analyze_case(name, row, obs_zip, ref_zip, context, prior, noise, ensembles,
                                              h4, archive["cases"][name], signed_path, h0_path)
                record = archive_result(path, record, arrays, case_digest)
            records[name] = record
            print(f"{name} ready ({record['timing']['total_s']:.2f} s case computation)", flush=True)
    summary = cohort_summary(records)
    report = dict(provenance=provenance, mode="smoke" if args.smoke else "full",
                  n_cases=len(records), n_groups=len(summary["group_members"]),
                  noise_file=noise_path.name,
                  calibration_file="development_calibration.json" if calibration else None,
                  cases={name: dict(json=f"{name}.json", npz=row["npz"], npz_sha256=row["npz_sha256"])
                         for name, row in records.items()},
                  p184g_case_files=[f"{name}.json" for name, row in records.items() if row["group"] == "P184G"],
                  summary=summary, wall_time_s=perf_counter() - start)
    replay194.save_json(out / "observability_sensitivity195.json", report)
    print(f"Verified and saved {len(records)} case(s) in {report['wall_time_s']:.2f} s in {out.relative_to(HERE)!a}", flush=True)


if __name__ == "__main__":
    main()

