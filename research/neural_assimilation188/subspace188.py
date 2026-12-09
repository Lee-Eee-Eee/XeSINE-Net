"""Masked prefix-to-issue empirical interpolation with optional robust flux weights."""

from dataclasses import dataclass

import numpy as np


RANK = 20
RELATIVE_RIDGE = .01
ROBUST_UPDATES = 4
HUBER_LOG_FLUX = .0075


def _blocks(example):
    return example.flux[example.mask], example.public[:, 0], example.public[:, 1]


@dataclass(frozen=True)
class _Layout:
    scheduled: np.ndarray
    centers: tuple
    scales: np.ndarray
    modes_at_readings: np.ndarray
    mean_log_field: np.ndarray
    field_modes: np.ndarray

    def estimate(self, example, delta, observed, robust):
        if not np.array_equal(example.mask, self.scheduled):
            raise ValueError(f"Unexpected scan coordinates for {example.name}")
        n_flux = int(self.scheduled.sum())
        delta, observed = np.asarray(delta), np.asarray(observed)
        if (delta.shape != (n_flux,) or observed.shape != delta.shape or observed.dtype.kind != "b"
                or not np.isfinite(delta[observed]).all()):
            raise ValueError("Expected one log-reading perturbation and one mask flag per scheduled reading")

        flux, load, boron = _blocks(example)
        blocks = (np.where(observed, flux + delta, self.centers[0]), load, boron)
        readings = np.concatenate([(values - mean) / scale for values, mean, scale in
                                   zip(blocks, self.centers, self.scales, strict=True)])
        valid = np.concatenate((observed, np.ones(len(load) + len(boron), dtype=bool)))
        design = self.modes_at_readings[valid]
        readings = readings[valid]
        gram = design.T @ design
        rank = design.shape[1]
        ridge = max(RELATIVE_RIDGE * np.trace(gram) / rank, 1e-12) * np.eye(rank)
        coefficients = np.linalg.solve(gram + ridge, design.T @ readings)

        if robust:
            n_observed = int(observed.sum())
            weights = np.ones(len(readings))
            for _ in range(ROBUST_UPDATES):
                residual = (readings[:n_observed] - design[:n_observed] @ coefficients) * self.scales[0]
                weights[:n_observed] = HUBER_LOG_FLUX / np.maximum(HUBER_LOG_FLUX, np.abs(residual))
                weighted = design.T * weights
                coefficients = np.linalg.solve(weighted @ design + ridge, weighted @ readings)

        field = np.exp(self.mean_log_field + np.tensordot(coefficients, self.field_modes, axes=1))
        if not np.isfinite(field).all() or np.any(field <= 0.):
            raise ArithmeticError(f"Invalid positive-field reconstruction for {example.name}")
        return field


def _fit_layout(examples, volumes):
    scheduled = examples[0].mask
    if scheduled.sum() != 276 or any(not np.array_equal(example.mask, scheduled) for example in examples):
        raise ValueError("Training prefixes must share the canonical scheduled coordinates")
    blocks = tuple(np.stack(block) for block in zip(*map(_blocks, examples), strict=True))
    centers = tuple(block.mean(axis=0) for block in blocks)
    centered = tuple(block - mean for block, mean in zip(blocks, centers, strict=True))
    scales = np.array([max(np.sqrt(np.mean(np.sum(block**2, axis=1))), 1e-8) for block in centered])
    measurements = np.column_stack([block / scale for block, scale in zip(centered, scales, strict=True)])

    log_fields = np.log(np.stack([example.truth for example in examples]))
    mean = log_fields.mean(axis=0)
    deviations = log_fields - mean
    relative = deviations * np.sqrt(volumes)
    gram = np.zeros((len(examples), len(examples)))
    for isotope in relative.transpose(1, 0, 2):
        block = isotope @ isotope.T
        if np.trace(block) > 0.:
            gram += block / np.trace(block)
    rank = min(RANK, len(examples) - 1)
    history_modes = np.linalg.eigh(gram)[1][:, -rank:][:, ::-1]
    field_modes = np.tensordot(history_modes.T, deviations, axes=1)
    return _Layout(scheduled.copy(), centers, scales, measurements.T @ history_modes, mean, field_modes)


def fit(training):
    """Fit by loading on training prefixes and return an issue-inventory estimator."""
    from observer185 import physical_basis

    volumes = physical_basis()[1].numpy()
    models = {}
    for layout in sorted({example.request["layout"] for example in training}):
        examples = [example for example in training if example.request["layout"] == layout]
        if len(examples) < 2:
            raise ValueError(f"Loading {layout} needs at least two training histories")
        models[layout] = _fit_layout(examples, volumes)

    def estimate(example, scheduled_log_delta, scheduled_valid, *, robust=False):
        return models[example.request["layout"]].estimate(example, scheduled_log_delta, scheduled_valid, robust)

    return estimate
