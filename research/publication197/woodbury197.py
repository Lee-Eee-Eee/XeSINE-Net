"""Exact diagonal-plus-low-rank likelihood and checks on frozen scan inputs."""

from pathlib import Path

import numpy as np
import torch
from scipy.linalg import solve_triangular


RANK = 21
RECONSTRUCTION_TOL = 1e-11
SOLVE_TOL = 1e-12
HUBER_THRESHOLD = 1.5


def decompose_covariance(R, d):
    """Factor the empirical component of the 50%-shrunk Stage 196 covariance."""
    R = np.asarray(R, dtype=np.float64)
    d = np.asarray(d, dtype=np.float64)
    if R.shape != (276, 276) or d.shape != (276,) or np.any(d <= 0):
        raise ValueError("Expected 276 registered readings and positive diagonal variances")
    low_rank = R - .5 * np.diag(d)
    eigenvalues, eigenvectors = np.linalg.eigh(low_rank)
    # Centering the 22 histories bounds the rank by 21 (20 in training folds).
    tolerance = np.finfo(np.float64).eps * R.shape[0] * np.max(np.abs(eigenvalues))
    chosen = np.flatnonzero(eigenvalues > tolerance)
    if len(chosen) > RANK or eigenvalues[0] < -RECONSTRUCTION_TOL:
        raise ValueError("The empirical covariance violates its PSD/rank bound")
    U = np.zeros((len(d), RANK), dtype=np.float64)
    U[:, :len(chosen)] = eigenvectors[:, chosen] * np.sqrt(eigenvalues[chosen])
    error = np.max(np.abs(U @ U.T - low_rank))
    if not error <= RECONSTRUCTION_TOL:
        raise ValueError(f"Covariance factor reconstruction error {error:.3e}")
    return U


def woodbury_posterior(jac, value, inv_diag, U, float64_solve=True):
    """Solve the 12-mode posterior; zero inverse variance excludes a reading."""
    output_dtype = jac.dtype
    dtype = torch.float64 if float64_solve else output_dtype
    jac, value, inv_diag, U = (a.to(dtype=dtype) for a in (jac, value, inv_diag, U))
    observation = torch.cat((jac, value.unsqueeze(-1)), dim=-1)
    observation = observation.masked_fill(~(inv_diag > 0).unsqueeze(-1), 0)
    weight = inv_diag.unsqueeze(-1)
    UT = U.transpose(-2, -1)
    C = torch.eye(U.size(-1), dtype=dtype, device=jac.device) + UT @ (weight * U)
    L = torch.linalg.cholesky(C)
    S = weight * observation
    Q = torch.linalg.solve_triangular(L, UT @ S, upper=False)
    gram = observation.transpose(-2, -1) @ S - Q.transpose(-2, -1) @ Q
    n = jac.size(-1)
    information = gram[..., :n, :n]
    information = torch.eye(n, dtype=dtype, device=jac.device) + .5 * (
        information + information.transpose(-2, -1)
    )
    rhs = gram[..., :n, n:]
    delta = torch.cholesky_solve(rhs, torch.linalg.cholesky(information)).squeeze(-1)
    return delta.to(output_dtype)


def corr_robust_start(jac, value, d, valid, U):
    """Initialize with GLS and reweight four times in physical reading space."""
    valid = valid.to(dtype=jac.dtype)
    noise_scale = d.sqrt()
    Dinv = valid / (.5 * d)
    delta = woodbury_posterior(jac, value, Dinv, U)
    for _ in range(4):
        u = (value - (jac @ delta.unsqueeze(-1)).squeeze(-1)) / noise_scale
        u = u.masked_fill(valid == 0, 0)
        q = valid * (HUBER_THRESHOLD / u.abs().clamp_min(HUBER_THRESHOLD))
        delta = woodbury_posterior(jac, value, q / (.5 * d), U)
    return delta, q, u


def _dense(jac, value, valid, R):
    """Stage 196's residual_R reference using the actual visible principal block."""
    chol = np.linalg.cholesky(R[np.ix_(valid, valid)])
    whitened = solve_triangular(chol, np.column_stack((jac[valid], value[valid])), lower=True)
    white_jac, white_value = whitened[:, :-1], whitened[:, -1]
    return np.linalg.solve(np.eye(jac.shape[-1]) + white_jac.T @ white_jac, white_jac.T @ white_value)


def run_tests(paths):
    """Verify dense equivalence, row marginalization and gradients before training."""
    paths = [Path(path) for path in paths]
    if not paths or any(not path.name.startswith(("train__", "dev__")) for path in paths):
        raise ValueError("Numerical preflight may read only training and development caches")
    rng = np.random.default_rng(19701)
    summary = dict(paths=[p.name for p in paths], comparisons=0, reconstruction_max_abs=0.,
                   dense_max_abs=0., deleted_max_abs=0., finite_gradients=True,
                   solve_dtype="float64", float32_solve_tested=False)
    for path in paths:
        with np.load(path, allow_pickle=False) as a:
            R, d = a["R"], a["diagonal_R"]
            U = decompose_covariance(R, d)
            error = np.max(np.abs(.5 * np.diag(d) + U @ U.T - R))
            summary["reconstruction_max_abs"] = max(summary["reconstruction_max_abs"], float(error))
            jacs, masks = a["jac"], a["valid"].astype(bool)
            residuals = a["residual"] + a["observed_offset"] / a["sigma"] - a["mean"]
        j_t = torch.from_numpy(jacs)
        d_t = torch.from_numpy(d)
        U_t = torch.from_numpy(U)
        value_t = torch.from_numpy(np.where(masks, residuals, 0.))
        deleted = masks.copy()
        impulses = value_t.clone()
        for i, valid in enumerate(masks):
            row = rng.choice(np.flatnonzero(valid))
            deleted[i, row] = False
            impulses[i, row] = 1e12
        inv = torch.from_numpy(masks) / (.5 * d_t)
        drop_inv = torch.from_numpy(deleted) / (.5 * d_t)
        delta = woodbury_posterior(j_t, value_t, inv, U_t)
        drop_delta = woodbury_posterior(j_t, impulses, drop_inv, U_t)
        dense = np.stack([_dense(j, r, v, R) for j, r, v in zip(jacs, residuals, masks, strict=True)])
        reduced = np.stack([_dense(j, r, v, R) for j, r, v in zip(jacs, residuals, deleted, strict=True)])
        summary["dense_max_abs"] = max(summary["dense_max_abs"], float(np.max(np.abs(delta.numpy()-dense))))
        summary["deleted_max_abs"] = max(summary["deleted_max_abs"], float(np.max(np.abs(drop_delta.numpy()-reduced))))
        summary["comparisons"] += len(masks)

        # Exercise all input gradients, including a learned correction to valid inverse variance.
        valid_t = torch.from_numpy(masks[:2])
        X, r, precision, factor = (tensor.clone().requires_grad_()
                                   for tensor in (j_t[:2], value_t[:2], inv[:2], U_t))
        value = woodbury_posterior(X, r, precision * valid_t, factor)
        gradients = torch.autograd.grad(value.square().mean(), (X, r, precision, factor))
        if not all(t.isfinite().all() for t in (value, *gradients)):
            raise ArithmeticError("Non-finite Woodbury value or gradient")

        # In model use, coefficient precision matters more than converting the token net to double.
        mixed = woodbury_posterior(j_t.float(), value_t, inv, U_t)
        mixed_error = float(np.max(np.abs(mixed.double().numpy() - dense)))
        summary["mixed_precision_max_abs"] = max(summary.get("mixed_precision_max_abs", 0.), mixed_error)
    if not max(summary["dense_max_abs"], summary["deleted_max_abs"]) <= SOLVE_TOL:
        raise ArithmeticError(f"Woodbury preflight exceeds {SOLVE_TOL:g}: {summary}")
    if not summary["mixed_precision_max_abs"] <= 1e-5:
        raise ArithmeticError(f"Mixed-precision preflight exceeds 1e-5: {summary}")
    return summary
