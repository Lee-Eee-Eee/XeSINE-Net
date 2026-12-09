"""An observed-column Ridge update for the registered XeSINE-Net thermal-flux scan.

Run this file once to compile training moments. At inference, build(layout) needs
only those moments and the frozen flux calibration. No training cases are read.
"""
from functools import lru_cache
from pathlib import Path
import json

import numpy as np

HERE = Path(__file__).resolve().parent
BANK = HERE / "scan_moments153.npz"


class ObservedRidge:
    """Apply one fitted linear estimator to any subset of its registered features."""

    def __init__(self, gram, cross, mean_x, mean_target):
        self.gram = gram
        self.cross = cross
        self.mean_x = mean_x
        self.mean_target = mean_target

    @classmethod
    def fit(cls, x, y, penalty):
        """Fit using training rows; penalty is the summed noise variance plus positive Ridge penalty."""
        x, y, penalty = (np.asarray(v, dtype=float) for v in (x, y, penalty))
        if x.ndim != 2 or y.ndim != 2 or not len(x) or len(y) != len(x):
            raise ValueError("Expected matching feature and target matrices")
        if penalty.shape != (x.shape[1],) or np.any(penalty <= 0):
            raise ValueError("Each feature needs a positive diagonal penalty")
        if not all(np.isfinite(v).all() for v in (x, y, penalty)):
            raise ValueError("The training matrices and penalties must be finite")
        mean_x, mean_y = x.mean(axis=0), y.mean(axis=0)
        deviations = x - mean_x
        gram = deviations.T @ deviations
        gram.flat[::gram.shape[0] + 1] += penalty
        return cls(gram, deviations.T @ (y - mean_y), mean_x, mean_y)

    @lru_cache(maxsize=32)
    def weights(self, columns):
        indices = np.asarray(columns, dtype=int)
        return np.linalg.solve(self.gram[np.ix_(indices, indices)], self.cross[indices])

    def predict(self, values, available):
        values, available = np.asarray(values, dtype=float), np.asarray(available)
        if values.shape != self.mean_x.shape or available.dtype.kind != "b" or available.shape != values.shape:
            raise ValueError("Supply a feature vector and its Boolean availability mask")
        if not np.isfinite(values[available]).all():
            raise ValueError("Visible features must be finite")
        columns = tuple(np.flatnonzero(available))
        if not columns:
            return self.mean_target.copy()
        return (values[available] - self.mean_x[available]) @ self.weights(columns) + self.mean_target


class ScanObserver:
    def __init__(self, model, calibration):
        self.model = model
        self.calibration = calibration

    def design(self, history, valid):
        from forecast150 import FLUX_KEY
        from observer142 import HEIGHTS
        from runtime147 import public_history

        scan = self.calibration
        names = list(history["assemblies"])
        bands = list(history.get("height_bands", HEIGHTS))
        ordered_names = scan["coordinates"].tolist()
        if len(names) != len(ordered_names) or set(names) != set(ordered_names):
            raise ValueError("Supply the registered site names; mark unused sites as missing")
        if len(bands) != len(HEIGHTS) or set(bands) != set(HEIGHTS):
            raise ValueError("Supply the registered height bands; mark unused bands as missing")
        if history.get("scan_phase", 0) != 0:
            raise ValueError("These moments were fitted for the phase-zero scan")
        _, boron, load = public_history(history)
        raw = np.asarray(history[FLUX_KEY], dtype=float)
        if raw.shape != (17, 16, 3):
            raise ValueError("Expected 17 scan frames, 16 registered sites and 3 bands")
        available = ~np.isnan(raw)
        for mask in (history.get("valid_mask"), valid):
            if mask is not None:
                mask = np.asarray(mask)
                if mask.dtype.kind != "b" or mask.shape != raw.shape:
                    raise ValueError("The validity mask must be a boolean array matching the scan")
                available &= mask
        if not np.isfinite(raw[available]).all() or (raw[available] <= 0).any():
            raise ValueError("Valid thermal flux observations must be finite and positive")
        site_order = [names.index(name) for name in ordered_names]
        band_order = [bands.index(band) for band in HEIGHTS]
        raw = np.where(available, raw, 0.)[:, site_order, :][:, :, band_order]
        available = available[:, site_order, :][:, :, band_order]
        if np.any(available[~scan["mask"]]):
            raise ValueError("An observed site lies outside the calibrated scan schedule")
        ratios = raw / load[:, None, None] / scan["eq_region"]
        local = ((ratios - scan["local_mean"]) / scan["local_sd"])[scan["mask"]].ravel()
        # Keep the same column order and precision as the release-150 estimator.
        common = np.column_stack((boron - scan["eq_boron"], load, np.linspace(-8., 0., 17),
                                  np.r_[0., np.full(16, .5)]))
        frame = np.zeros((17, 10), dtype=np.float32)
        frame[:, 6:] = (common - scan["common_mean"]) / scan["common_sd"]
        values = np.r_[local, frame.ravel(), scan["context"]]
        features_present = np.r_[available[scan["mask"]].ravel(), np.ones(frame.size + 1, dtype=bool)]
        return values, features_present

    def predict(self, history, valid=None):
        values, available = self.design(history, valid)
        return self.model.predict(values, available)

    def predict_filled(self, history, valid=None):
        values, available = self.design(history, valid)
        centered = np.where(available, values - self.calibration["center"], 0.)
        return centered @ self.calibration["weights"] + self.calibration["offset"]


@lru_cache(maxsize=2)
def build(held):
    from forecast150 import fixed_parameters

    if held not in (0, 1):
        raise ValueError("A calibrated layout (0 or 1) is required")
    with np.load(BANK, allow_pickle=False) as bank:
        model = ObservedRidge(*(bank[f"L{held}_{key}"] for key in ("gram", "cross", "mean", "target")))
    return ScanObserver(model, fixed_parameters(held))


def compile_bank():
    from coverage_noise_aware139 import SIGMA2
    from fit_flux150 import DATA, training_inputs
    from forecast150 import fixed_parameters
    from network_start141 import atompack

    fit_log = json.loads((HERE / "flux_fit150.json").read_bytes())
    arrays = {}
    with np.load(DATA, allow_pickle=False) as flux, np.load(HERE / "flux_ridge150.npz") as released:
        sites = released["native_indices"]
        for layout in (0, 1):
            scan = fixed_parameters(layout)
            data, _, _, ratio, targets, _ = training_inputs(layout, flux)
            fit = data["fit"]
            registered = fit_log["folds"][f"L{layout}"]
            assert data["ids"][fit].tolist() == registered["gru"]["fit_ids"]
            measured = ratio[fit][:, :, sites, :]
            design = ((measured - scan["local_mean"]) / scan["local_sd"])[:, scan["mask"]].reshape(len(fit), -1)
            amplitudes = (measured / scan["local_sd"])[:, scan["mask"]].reshape(len(fit), -1)
            common = np.zeros((len(fit), 17, 10), dtype=np.float32)
            common[:, :, 6:] = data["common"][fit].numpy()
            x = np.column_stack((design, common.reshape(len(fit), -1), data["context"][fit].numpy()))
            y = targets[fit]
            penalty = np.full(x.shape[1], registered["ridge"]["alpha"])
            penalty[:amplitudes.shape[1]] += SIGMA2 * (amplitudes**2).sum(axis=0)
            model = ObservedRidge.fit(x, y, penalty)
            deviations = x - model.mean_x
            centered_y = y - model.mean_target
            moments = dict(gram=model.gram, cross=model.cross, mean=model.mean_x, target=model.mean_target,
                           target_scatter=centered_y.T @ centered_y, nfit=np.int64(len(y)))
            arrays.update({f"L{layout}_{key}": value for key, value in moments.items()})
            np.testing.assert_allclose(model.mean_x, scan["center"], atol=1e-12, rtol=0)
            # Compare the full-mask mapping with the actual SVD fit on the fit rows.
            np.testing.assert_allclose(deviations @ model.weights(tuple(range(x.shape[1]))) + model.mean_target,
                                       deviations @ scan["weights"] + scan["offset"], atol=2e-8, rtol=1e-8)
    atompack(BANK, **arrays)
    build.cache_clear()


if __name__ == "__main__":
    compile_bank()
    print(BANK.name)
