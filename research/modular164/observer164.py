"""Build stage-155 flux requests from audited stage-164 observation-only exports."""

from functools import lru_cache
import hashlib
import io
import json
from pathlib import Path
import sys

import numpy as np

RESEARCH = Path(__file__).resolve().parents[1]
PILOT = RESEARCH / "ao_turning_pilot"
sys.path.insert(0, str(PILOT))

from flux_data150 import project
from forecast150 import FLUX_KEY, fixed_parameters
from location_transfer143 import matched_noise
from match_public144 import native_schedule, schedule_at


@lru_cache(maxsize=1)
def visible_cases():
    cases = {}
    for stage in (161, 162):
        name = f"xenon_split{stage}"
        split = json.loads((RESEARCH / name / f"{name}.json").read_bytes())
        cases.update({r["case"]: r for r in split["cases"] if r["role"] != "test"
                      and not r.get("already_examined_at_72h", False)})
    return cases


@lru_cache(maxsize=1)
def sensor_geometry():
    sensor = json.loads((PILOT / "sensor_layout148.json").read_bytes())
    with np.load(PILOT / "flux_ridge150.npz", allow_pickle=False) as archive:
        sites = archive["native_indices"]
    return sites, sensor["band_layers_1based"], sensor["band_weights"]


def observation_request(row, directory, query_h):
    """Return one request for either frozen observer, without opening forecast labels."""
    if row["role"] not in ("train_development", "validation"):
        raise ValueError("Only exposed training or validation observations may be read")
    case = row["case"]
    frozen = visible_cases().get(case)
    if frozen is None or frozen["role"] != row["role"]:
        raise ValueError(f"{case} is outside the frozen visible set")
    directory = Path(directory)
    if directory.name != case:
        raise ValueError(f"Observation directory does not match {case}")
    audit = json.loads((directory / "audit.json").read_bytes())
    raw = (directory / "observation.npz").read_bytes()
    if hashlib.sha256(raw).hexdigest() != audit["observation_sha256"]:
        raise ValueError(f"Observation fingerprint does not match the audit for {case}")
    with np.load(io.BytesIO(raw), allow_pickle=False) as archive:
        time, power, boron, flux = (archive[name] for name in ("time_h", "power_mw", "cb_ppm", "flux"))

    issue = frozen["issue_h"]
    profile = frozen["profile"]
    horizon = frozen["stop_h"] - issue
    np.testing.assert_array_equal(time, np.arange(-16, 1) / 2)
    np.testing.assert_array_equal(time + issue, frozen["observation_h"])
    assert flux.shape == (17, 4553, 2) and power.shape == boron.shape == (17,)
    assert np.isfinite(flux).all() and (flux > 0.).all()
    assert np.isfinite(boron).all() and (boron >= 0.).all() and horizon == 72.
    load = power / 2750.
    scheduled = np.array([schedule_at(profile, float(t)) for t in time + issue])
    np.testing.assert_allclose(load, scheduled, rtol=0., atol=1e-7)

    sites, bands, weights = sensor_geometry()
    layout = int(frozen["layout"][1:])
    calibration = fixed_parameters(layout)
    regional_flux = project(flux[..., 1], bands, weights)
    measured = matched_noise(case, regional_flux, sites, sites)
    expected_mask = np.broadcast_to(calibration["mask"][..., None], (17, 16, 3))
    np.testing.assert_array_equal(np.isfinite(measured), expected_mask)
    assert expected_mask.sum() == 276 and (measured[expected_mask] > 0.).all()

    plan = dict(segments=native_schedule(profile, issue, 0., horizon),
                terminal_load_fraction=schedule_at(profile, frozen["stop_h"]))
    history = {"time_h": time, "load_fraction": load, "boron_ppm": boron,
               "assemblies": calibration["coordinates"].tolist(), FLUX_KEY: measured}
    return dict(case_id=case, layout=layout, history=history, plan=plan, query_h=list(query_h))
