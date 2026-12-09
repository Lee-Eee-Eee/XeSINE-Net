"""Three-dimensional I/Xe/power prediction from sparse absolute thermal-group flux."""
from functools import lru_cache, partial
import json

import numpy as np

from forecast147 import forecast_with_observer, observation
from observer142 import SpatialGRU
from runtime147 import HERE, PUBLIC_SCALER, public_history, restore, spatial_inventory, verified


FLUX_KEY = "regional_thermal_flux_n_cm2_s"


@lru_cache(maxsize=1)
def fingerprints():
    return json.loads((HERE / "flux_fit150.json").read_bytes())["model_sha256"]


@lru_cache(maxsize=2)
def spatial_parameters(layout):
    fingerprints_by_name = fingerprints()
    filename = f"flux_gru150_L{layout}.pt"
    net = restore(SpatialGRU(), HERE / filename, fingerprints_by_name[filename])
    names = (("flux_spatial150.npz", fingerprints_by_name["flux_spatial150.npz"],
              ("eq_region", "local_mean", "local_sd")),
             ("network_scalers141.npz", PUBLIC_SCALER, ("mean", "scale", "geom_mean", "geom_scale")))
    scale = {}
    for name, fingerprint, keys in names:
        with np.load(verified(HERE / name, fingerprint), allow_pickle=False) as data:
            scale.update({k: data[f"L{layout}_{k}"] for k in keys})
    return net, scale


@lru_cache(maxsize=2)
def fixed_parameters(layout):
    name = "flux_ridge150.npz"
    prefix = f"L{layout}_"
    with np.load(verified(HERE / name, fingerprints()[name]), allow_pickle=False) as data:
        params = {k.removeprefix(prefix): data[k] for k in data.files if k.startswith(prefix)}
        params.update(mask=data["mask"], coordinates=data["coordinates"])
    return params


def observe_flux(request, fixed):
    history = request["history"]
    if "regional_power" in history:
        raise ValueError("Specify one local observable: absolute group-2 flux or relative power")
    load = public_history(history)[2]
    values = np.asarray(history[FLUX_KEY], dtype=float)
    if values.shape == (17, 0):
        values = values.reshape(17, 0, len(history.get("height_bands", ("lower", "middle", "upper"))))
    if values.ndim != 3 or values.shape[0] != 17:
        raise ValueError(f"{FLUX_KEY} must have dimensions (17, assemblies, height bands)")
    with_load_removed = dict(history, **{FLUX_KEY: values / load[:, None, None]})
    spatial = partial(spatial_inventory, calibration=spatial_parameters, reading_key=FLUX_KEY)
    return observation(dict(request, history=with_load_removed), fixed, reading_key=FLUX_KEY,
                       scan_parameters=fixed_parameters, spatial_state=spatial)


def forecast(request, **modes):
    """Return native fields. Supply absolute flux in neutrons/(cm² s), with null for absent readings."""
    stamps = fingerprints()
    spatial = [stamps[f"flux_gru150_L{layout}.pt"] for layout in (0, 1)]
    result = forecast_with_observer(request, observe=observe_flux, spatial_hashes=spatial,
                                    ridge_hash=stamps["flux_ridge150.npz"], **modes)
    result["local_observable"] = FLUX_KEY
    return result
