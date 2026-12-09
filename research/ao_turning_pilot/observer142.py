"""A geometry-aware set encoder, temporal GRU and physical inventory decoder for REP900."""
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parent
HEIGHTS = ("lower", "middle", "upper")


class SpatialGRU(nn.Module):
    """Estimate twelve standardized I/X coordinates from partially observed spatial sets."""

    def __init__(self):
        super().__init__()
        self.local_encoder = nn.Sequential(nn.Linear(8, 16), nn.SiLU(), nn.Linear(16, 12))
        # Four spatial moments at each height, three counts, twelve learned features,
        # four public history channels and the scalar loading descriptor.
        self.history = nn.GRU(32, 32, batch_first=True)
        self.readout = nn.Linear(32, 12)

    def forward(self, local, visible, xy, common, context):
        safe = torch.where(visible, local, 0.)
        flags = visible.to(local.dtype)
        count = flags.sum(dim=2)
        x, y = xy.unbind(dim=-1)
        basis = torch.stack((torch.ones_like(x), x, y, x.square() + y.square()), dim=-1)
        moments = torch.einsum("btkd,kp->btdp", safe, basis) / count.clamp_min(1).unsqueeze(-1)
        positions = xy.expand(*local.shape[:3], 2)
        tokens = self.local_encoder(torch.cat((safe, flags, positions), dim=-1))
        observed = visible.any(dim=-1, keepdim=True)
        pooled = (tokens * observed).sum(dim=2) / observed.sum(dim=2).clamp_min(1)
        loading = context.reshape(-1, 1, 1).expand(-1, common.shape[1], 1)
        frames = torch.cat((moments.flatten(2), torch.log1p(count), pooled, common, loading), dim=-1)
        _, hidden = self.history(frames)
        return self.readout(hidden[-1])


@lru_cache(maxsize=1)
def assemblies_native():
    mapping = json.loads((RESEARCH / "sensor_geometry136/geometry_mapping.json").read_bytes())
    return sorted(mapping["assemblies"], key=lambda cell: cell["radial_channel_index_0"])


def normalized_xy():
    points = np.array([(cell["x_cm"], cell["y_cm"]) for cell in assemblies_native()])
    centered = points - (points.min(0) + points.max(0)) / 2
    return (centered / np.abs(centered).max()).astype(np.float32)


@lru_cache(maxsize=6)
def prepare_spatial(layout, objective="initial"):
    if type(layout) is not int or layout not in (0, 1):
        raise ValueError("spatial_gru has trained folds for L0 and L1")
    from field_forecast141 import load_frozen_model

    if objective not in ("initial", "control", "physics"):
        raise ValueError("Unknown spatial checkpoint. Choose initial, control or physics")
    label = "" if objective == "initial" else f"_{objective}"
    net = SpatialGRU().eval()
    weights = torch.load(HERE / f"observer142{label}_L{layout}.pt", map_location="cpu", weights_only=True)
    net.load_state_dict(weights)
    prefix = f"L{layout}_"
    with np.load(HERE / "observer142_scalers.npz", allow_pickle=False) as local:
        scale = {k: local[prefix + k] for k in ("eq_region", "local_mean", "local_sd")}
    with np.load(HERE / "network_scalers141.npz", allow_pickle=False) as public:
        scale.update({k: public[prefix + k] for k in ("mean", "scale", "geom_mean", "geom_scale")})
    return net, load_frozen_model(layout), scale


def ordered_readings(assemblies, height_bands, regional_power, valid_mask):
    names = [c["coordinate"] for c in assemblies_native()]
    for labels, allowed, kind in ((assemblies, names, "assembly"), (height_bands, HEIGHTS, "height band")):
        if isinstance(labels, str) or any(not isinstance(s, str) or s not in allowed for s in labels):
            raise ValueError(f"Unknown or malformed {kind} label")
        if len(labels) != len(set(labels)):
            raise ValueError(f"Duplicate {kind} label")
    if not len(height_bands):
        raise ValueError("Provide at least one declared height band")
    indices = np.array([names.index(s) for s in assemblies], dtype=int)
    order = np.argsort(indices)
    shape = (17, len(indices), len(height_bands))
    values = np.asarray(regional_power, dtype=np.float64)
    if not len(indices) and values.shape == (17, 0):
        values = values.reshape(shape)
    if values.shape != shape:
        raise ValueError(f"regional_power must match the timestamps, named assemblies and bands: {shape}")
    if valid_mask is None:
        valid = ~np.isnan(values)
    else:
        valid = np.asarray(valid_mask)
        if not len(indices) and valid.shape == (17, 0):
            valid = np.empty(shape, dtype=bool)
        if valid.shape != shape or valid.dtype.kind != "b":
            raise ValueError("valid_mask must contain booleans and have the same shape as regional_power")
    if not np.isfinite(values[valid]).all() or np.any(values[valid] <= 0):
        raise ValueError("Every local reading marked valid must be finite and positive")
    bands = [HEIGHTS.index(name) for name in height_bands]
    ordered = np.zeros((17, len(indices), 3), dtype=np.float64)
    observed = np.zeros_like(ordered, dtype=bool)
    ordered[:, :, bands] = np.where(valid, values, 0.)[:, order]
    observed[:, :, bands] = valid[:, order]
    return indices[order], ordered, observed


@torch.inference_mode()
def infer_spatial(*, layout, time_h, regional_power, boron_ppm, load_fraction, assemblies,
                  valid_mask=None, height_bands=HEIGHTS, objective="initial"):
    t, b, power = (np.asarray(x, dtype=float) for x in (time_h, boron_ppm, load_fraction))
    if any(x.shape != (17,) or not np.isfinite(x).all() for x in (t, b, power)):
        raise ValueError("Provide 17 finite timestamps, boron readings and total load fractions")
    dt = np.diff(t)
    if not np.allclose(dt, .5, rtol=0, atol=1e-7) or np.any(b < 0) or np.any(power <= 0):
        raise ValueError("Use consecutive half-hour timestamps, nonnegative boron and positive load")
    indices, values, valid = ordered_readings(assemblies, height_bands, regional_power, valid_mask)
    net, physics, scale = prepare_spatial(layout, objective)
    if not len(indices):
        # Represent an empty set with one fully masked slot, just as in training.
        indices = np.array([0])
        values = np.zeros((17, 1, 3))
        valid = np.zeros_like(values, dtype=bool)
    levels = values / scale["eq_region"][layout, indices]
    local = np.where(valid, (levels - scale["local_mean"][indices]) / scale["local_sd"][indices], 0.)
    common = np.column_stack((b - physics.eq_boron[layout].item(), power, t - t[-1], np.r_[0., dt]))
    common = (common - scale["mean"][-4:]) / scale["scale"][-4:]
    ctx = (physics.context[layout].item() - scale["geom_mean"]) / scale["geom_scale"]
    z = net(torch.from_numpy(local[None].astype(np.float32)), torch.from_numpy(valid[None]),
            torch.from_numpy(normalized_xy()[indices]), torch.from_numpy(common[None].astype(np.float32)),
            torch.tensor([[ctx]], dtype=torch.float32)).double()
    ix = physics.inventory(z * physics.coef_scale, torch.tensor(layout)).numpy()
    if not np.isfinite(ix).all() or np.any(ix <= 0):
        raise ValueError("Nonfinite or nonpositive estimated inventory")
    return dict(standardized_coeff=z.numpy(), initial_ix=ix,
                observed_values_per_frame=valid.sum(axis=(1, 2)))
