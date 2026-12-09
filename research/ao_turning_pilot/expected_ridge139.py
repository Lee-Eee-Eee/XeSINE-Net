"""Ridge with diagonal measurement-error covariance, scalable to many readouts."""
import numpy as np


def dual_expected_ridge(x, y, fit, val, fit_noise_diag, val_noise_diag, alphas):
    """Fit the expected squared loss. Diagonal inputs are summed on fit and averaged on val."""
    center_x, center_y = x[fit].mean(0), y[fit].mean(0)
    centered = x[fit] - center_x
    target = y[fit] - center_y
    assert fit_noise_diag.shape == val_noise_diag.shape == (x.shape[1],)
    assert np.all(fit_noise_diag >= 0) and np.all(val_noise_diag >= 0)
    best = None
    for alpha in alphas:
        scale = np.sqrt(fit_noise_diag + alpha)
        # Feature whitening turns the diagonal penalty into identity. Economy SVD
        # uses at most n_fit singular vectors, even when there are thousands of features.
        u, s, vt = np.linalg.svd(centered / scale, full_matrices=False)
        weights = (vt.T @ ((s / (s**2 + 1))[:, None] * (u.T @ target))) / scale[:, None]
        residual = (x[val]-center_x) @ weights + center_y - y[val]
        loss = float(np.mean(residual**2) + np.mean(val_noise_diag @ (weights**2)))
        if best is None or loss < best[0]:
            best = loss, float(alpha), weights
    loss, alpha, weights = best
    return lambda design: (design-center_x) @ weights + center_y, dict(alpha=alpha, validation_expected_mse=loss)
