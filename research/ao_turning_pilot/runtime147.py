"""Frozen runtime components. Requires NumPy, PyTorch, vendored CfC and the calibrated model files."""
from functools import lru_cache
from hashlib import file_digest
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn

from observer142 import HEIGHTS, SpatialGRU, normalized_xy, ordered_readings

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "sensor_physics137"))
sys.path.insert(0, str(HERE.parent / "rep900_factorial113/vendor"))
from cfc_cell import CfCCell
from model138 import NativePhysics138

HIDDEN = 16
CFCS = ("789bb23a95639cf09d41a633be71d9964181f10faae1b442ebfff8198cb97749",
        "4c6c62dd0c3423f15ae0d525eccc4e5a3b24ad78a19348b538a5efb9ab256826")
FIXED_SEEDS = (14601, 14602)
FIXED_CFCS = ("f767a69aeb750274d783ce0810a57e4ac6bd985168289d4a122cf5ea9beba769",
              "38d8aaad58c0ddcc7167736b37a19d07dcd1064d60be7ea3b2979d846941aaff")
OBSERVERS = ("eec2df2dce424699419912da2148cc4a9b194ce341f8a3e560a09c8f2aa4a996",
             "aa5a676ece0d429e38fb8b1608bc8391f109ea5aa1541512f680e88716505488")
RIDGE = "a5d976c4dbd83e9f928abb2ae094e98336ae914d490360f1451bbd415ee7efa4"
LOCAL_SCALER = "b20adacc4642e31ba805025241d9ef6ea90792b52905525ee07d0658734e1f78"
PUBLIC_SCALER = "6b5c6a2dd7341488238c3f652bb10de2d05f613e3f61afcc47626d66bac202c9"
INVENTORY = ("9a39d3f628df6b229a7c98df68f8aafa93689ffca4194b44115456e99f4700f9",
             "58dc9347de76a541fdc69e11f2a50c3bf766d7dff8a278a28dbbaacda6418f4a")
RESPONSE = ("972b79335bdf30b986f76547beb6c999922a81da8b4926a51952d3a926f4e4d0",
            "a9323e4e1162719c1abab0ed87b6de962dc759e1688543d10f9a3892bcc9ca47")
GEOMETRY = "9425ccdf69a80a802e0cb845b34c0b65e52c19fe26f77f568538fdb2e547b73d"


@lru_cache(maxsize=16)
def verified(path, expected):
    with path.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"Frozen model file differs from registered version: {path.name}")
    return path


@lru_cache(maxsize=2)
def physical_model(layout):
    folder = HERE.parent / "sequence_encoder_pilot/input" / f"L{layout}"
    art = verified(folder / "artifacts.npz", INVENTORY[layout])
    response = verified(folder / "response.npz", RESPONSE[layout])
    with np.load(art, allow_pickle=False) as a, np.load(response, allow_pickle=False) as r:
        return NativePhysics138(a, r).eval()


@lru_cache(maxsize=1)
def geometry():
    path = verified(HERE.parent / "sensor_geometry136/geometry_mapping.json", GEOMETRY)
    definition = json.loads(path.read_bytes())
    cells = sorted(definition["assemblies"], key=lambda cell: cell["radial_channel_index_0"])
    return (np.array([cell["coordinate"] for cell in cells]),
            np.array([[cell["x_cm"], cell["y_cm"]] for cell in cells]),
            np.array(definition["geometry"]["active_z_edges_cm"]))


@lru_cache(maxsize=2)
def power_coefficients(layout):
    physics = physical_model(layout)
    count = physics.native_base_q.shape[-1]
    return (physics.native_base_q[layout], physics.native_jacobian[layout, :, :count].contiguous(),
            physics.native_load_coefficients[layout, :, :count].contiguous())


def relative_power(physics, inventory, layout, load):
    # The first response block is q. The other four blocks are reaction rates required only by dynamics.
    base, jacobian, load_coeff = power_coefficients(layout)
    c = physics.encode(inventory, layout) / physics.coef_scale
    dp = load - 1
    delta = torch.einsum("r,rn->n", c, jacobian) + dp * load_coeff[0] + dp**2 * load_coeff[1]
    q = base * torch.exp(delta.clamp(-3, 3))
    return q * (q.numel() / q.sum())


class FrozenCfC(nn.Module):
    """One time step of a trained correction on a free physical trajectory."""
    def __init__(self):
        super().__init__()
        self.register_buffer("center", torch.zeros(27))
        self.register_buffer("scale", torch.ones(27))
        self.register_buffer("residual_unit", torch.ones(()))
        self.cell = CfCCell(39, HIDDEN, backbone_units=22, backbone_layers=1)
        self.head = nn.Linear(HIDDEN, 12)

    def step(self, features, hidden, residual, elapsed):
        x = (features - self.center) / self.scale
        hidden, _ = self.cell(torch.cat((x, residual), dim=-1), hidden, elapsed)
        return hidden, residual + elapsed * self.head(hidden)


def restore(net, path, fingerprint):
    net.load_state_dict(torch.load(verified(path, fingerprint), map_location="cpu", weights_only=True))
    return net.eval()


@lru_cache(maxsize=4)
def selected_cfc(layout, fixed_scan=False):
    if fixed_scan:
        filename = f"fixed_cell147_cfc_{FIXED_SEEDS[layout]}_L{layout}.pt"
        return restore(FrozenCfC(), HERE / filename, FIXED_CFCS[layout])
    return restore(FrozenCfC(), HERE / f"rollout_cell146_cfc_14601_L{layout}.pt", CFCS[layout])


@lru_cache(maxsize=2)
def spatial_calibration(layout):
    observer = restore(SpatialGRU(), HERE / f"observer142_L{layout}.pt", OBSERVERS[layout])
    scale = {}
    for filename, fingerprint, keys in (
            ("observer142_scalers.npz", LOCAL_SCALER, ("eq_region", "local_mean", "local_sd")),
            ("network_scalers141.npz", PUBLIC_SCALER, ("mean", "scale", "geom_mean", "geom_scale"))):
        with np.load(verified(HERE / filename, fingerprint), allow_pickle=False) as data:
            scale.update({k:data[f"L{layout}_{k}"] for k in keys})
    return observer, scale


@lru_cache(maxsize=2)
def scan_calibration(layout):
    with np.load(verified(HERE / "scan_weights141.npz", RIDGE), allow_pickle=False) as data:
        prefix = f"L{layout}_"
        values = {key.removeprefix(prefix): data[key] for key in data.files if key.startswith(prefix)}
        values.update(mask=data["mask"], coordinates=data["coordinates"])
        return values


def public_history(history):
    time, boron, load = (np.asarray(history[k], dtype=float)
                         for k in ("time_h", "boron_ppm", "load_fraction"))
    if any(x.shape != (17,) or not np.isfinite(x).all() for x in (time, boron, load)):
        raise ValueError("Supply 17 finite timestamps, boron readings and load fractions")
    if not np.allclose(np.diff(time), .5, rtol=0, atol=1e-7) or np.any(boron < 0) or np.any(load <= 0):
        raise ValueError("Use consecutive half-hour readings, nonnegative boron and positive load")
    return time, boron, load


def spatial_inventory(layout, physics, history, public, *, calibration=spatial_calibration,
                      reading_key="regional_power"):
    time, boron, load = public
    bands = history.get("height_bands", HEIGHTS)
    sites, raw, visible = ordered_readings(history["assemblies"], bands, history[reading_key],
                                            history.get("valid_mask"))
    if not len(sites):
        sites = np.array([0])
        raw = np.zeros((17, 1, 3))
        visible = np.zeros_like(raw, dtype=bool)
    net, scale = calibration(layout)
    local = raw / scale["eq_region"][layout, sites]
    local = np.where(visible, (local - scale["local_mean"][sites]) / scale["local_sd"][sites], 0.)
    channels = np.column_stack((boron - physics.eq_boron[layout].item(), load,
                                time - time[-1], np.r_[0., np.diff(time)]))
    channels = (channels - scale["mean"][-4:]) / scale["scale"][-4:]
    context = (physics.context[layout].item() - scale["geom_mean"]) / scale["geom_scale"]
    z = net(torch.from_numpy(local[None].astype(np.float32)), torch.from_numpy(visible[None]),
            torch.from_numpy(normalized_xy()[sites]), torch.from_numpy(channels[None].astype(np.float32)),
            torch.tensor([[context]], dtype=torch.float32)).double()
    ix = physics.inventory(z * physics.coef_scale, torch.tensor(layout))
    return ix[0], visible.sum(axis=(1,2))


def scan_inventory(layout, physics, scan, regional, public):
    _, boron, load = public
    mask = scan["mask"]
    local = ((regional / scan["eq_region"] - scan["local_mean"]) / scan["local_sd"])[mask].ravel()
    channels = np.column_stack((boron - scan["eq_boron"], load, np.linspace(-8.,0.,17), np.r_[0.,np.full(16,.5)]))
    common = np.zeros((17,10), dtype=np.float32)
    common[:,6:] = (channels - scan["common_mean"]) / scan["common_sd"]
    x = np.r_[local, common.ravel(), scan["context"]][None]
    z = (x - scan["center"]) @ scan["weights"] + scan["offset"]
    return physics.inventory(torch.from_numpy(z) * physics.coef_scale, torch.tensor(layout))[0]
