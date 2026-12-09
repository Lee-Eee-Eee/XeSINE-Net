"""Deterministic disturbances for previously simulated virtual flux scans.

The path describes the registered measurement route, not a plant's probe or
drive assignment. Outages apply to complete visits (all axial bands), while
the persistent gain deviation is shared between bands on a path. The nominal
measurement already contains 0.25% simulated noise. Added faults and their
durations are stress choices, not measured plant rates or calibration data.
"""

import numpy as np


RECIPES = ("nominal", "train", "path_and_late_gap", "intermittent_recovery")
NOMINAL_SIGMA = .0025
PATHS = 16
FRAMES = 17
BANDS = 3
SITE_MASKS = (np.array([0, 1, 2, 3]), np.array([4, 9, 10, 11]))


def scheduled_rows(row):
    """Check the canonical frame/site/band mapping used by the sparse scans."""
    frame, site, band = (np.asarray(row[key]) for key in ("frame", "site", "band"))
    if not all(value.shape == (276,) and value.dtype.kind in "iu" for value in (frame, site, band)):
        raise ValueError("Expected 276 integer scan coordinates")
    if (np.any((frame < 0) | (frame >= FRAMES)) or np.any((site < 0) | (site >= PATHS))
            or np.any((band < 0) | (band >= BANDS))):
        raise ValueError("Scan coordinate outside the registered geometry")
    triple = np.ravel_multi_index((frame, site, band), (FRAMES, PATHS, BANDS))
    if len(np.unique(triple)) != len(triple):
        raise ValueError("A scheduled band cannot occur twice during the same path visit")
    _, visits = np.unique(frame * PATHS + site, return_counts=True)
    if np.any(visits != BANDS):
        raise ValueError("A scheduled path visit must provide three bands before fault injection")
    return frame, site


def acquisition(recipe, rng):
    """Return visit availability and a frame of shared interruption recovery, if any."""
    available = np.ones((FRAMES, PATHS), dtype=bool)
    recovery = None
    if recipe == "train":
        unavailable = rng.permutation(PATHS)[:int(rng.integers(0, 4))]
        available[:, unavailable] = False
        if rng.random() < .70:
            start = int(rng.integers(3, 13))
            span = int(rng.integers(1, 4))
            recovery = start + span
            available[start:recovery] = False
        if rng.random() < .5:
            late_paths = rng.choice(PATHS, size=3, replace=False)
            available[-int(rng.integers(1, 4)):, late_paths] = False
    elif recipe == "path_and_late_gap":
        unavailable = SITE_MASKS[int(rng.integers(len(SITE_MASKS)))]
        available[:, unavailable] = False
        # Two successive half-hour acquisition epochs are unavailable at the end,
        # with the first omitted epoch fixed from the observation cutoff.
        available[-2:] = False
    elif recipe == "intermittent_recovery":
        start = int(rng.integers(5, 9))
        recovery = start + int(rng.integers(4, 7))
        available[start:recovery] = False
        blocked = rng.choice(PATHS, size=3, replace=False)
        available[recovery:recovery + 2, blocked] = False
    return available, recovery


def path_residual(rng, recovery, recipe):
    """Generate the latent log gain bias and the added log-space readout jitter."""
    time_h = np.arange(FRAMES)[:, None] * .5
    initial = rng.uniform(-.004, .004, PATHS)
    timescale_h = rng.uniform(1.3, 5.5, PATHS)
    ramps = rng.permutation(PATHS)[:int(rng.integers(5, 10))]
    excursion = np.zeros(PATHS)
    excursion[ramps] = rng.uniform(.006, .018, len(ramps)) * rng.choice((-1., 1.), len(ramps))
    if recipe == "intermittent_recovery":
        # This evaluation law is held out: gain moves at two different ramp rates.
        midpoint = rng.uniform(2., 5., PATHS)
        progress = .65 * np.minimum(time_h / midpoint, 1.)
        progress += .35 * np.maximum(time_h - midpoint, 0.) / (8. - midpoint)
        wander = np.cumsum(rng.uniform(-.0006, .0006, (FRAMES, PATHS)), axis=0)
        bias = initial + excursion * progress + wander
    else:
        bias = initial + excursion * (-np.expm1(-time_h / timescale_h))
    jitter = np.broadcast_to(rng.uniform(.0004, .0025, PATHS), bias.shape).copy()
    if recovery is not None:
        affected = rng.choice(PATHS, size=4, replace=False)
        since_recovery_h = time_h[recovery:] - time_h[recovery]
        transient = rng.uniform(-.010, .010, len(affected))
        if recipe == "intermittent_recovery":
            bias[recovery:, affected] += transient
        else:
            relaxation = rng.uniform(.6, 2.2, len(affected))
            bias[recovery:, affected] += transient * np.exp(-since_recovery_h / relaxation)
        jitter[recovery:recovery + 3, affected] *= 1.8
    return bias, jitter


def faults(row, seed, recipe):
    """Return (log flux offset, available row, latent gain bias, relative noise scale).

    Offsets are added to the archived log flux. The latent bias does not include
    Gaussian readout jitter or isolated spikes. Relative scale is the conditional
    noise standard deviation including the archived nominal contribution, and
    is a generator label, not an inference input.
    """
    if recipe not in RECIPES:
        raise ValueError(f"Unknown scan disturbance {recipe!r}")
    frame, site = scheduled_rows(row)
    if recipe == "nominal":
        zeros = np.zeros(frame.size)
        return zeros, np.ones(frame.size, dtype=bool), zeros.copy(), np.ones(frame.size)

    rng = np.random.default_rng(seed)
    availability, recovery = acquisition(recipe, rng)
    bias, jitter = path_residual(rng, recovery, recipe)
    valid = availability[frame, site]
    latent = bias[frame, site]
    std = jitter[frame, site]
    offset = latent + rng.normal(0., std)
    spike = (rng.random(frame.size) < .025) & valid
    low, high = .018, .042
    offset[spike] += rng.uniform(low, high, spike.sum()) * rng.choice((-1., 1.), spike.sum())
    spike_variance = (low**2 + low * high + high**2) / 3.
    scale = np.sqrt(NOMINAL_SIGMA**2 + std**2 + spike * spike_variance) / NOMINAL_SIGMA
    return offset, valid, latent, scale
