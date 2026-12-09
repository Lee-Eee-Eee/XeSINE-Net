"""Refit the two published observers on causal, load-normalized group-2 flux."""
import inspect
import json
from pathlib import Path

from channel_choice137 import FIXED, HERE, SEQUENCE, digest, take, write_json
from coverage139 import layout_order
from coverage_noise_aware139 import SIGMA2
from expected_ridge139 import dual_expected_ridge
from network_start141 import SCALERS, atompack
from observer142 import normalized_xy
from run_pilot import ALPHAS
from scan_start141 import MASK, fit_targets
from scan_timing139 import normalizer
from train_observer142 import SEED, as_float, train_fold
import numpy as np
import torch


DATA = HERE / "flux_data150.npz"
SPATIAL_SCALES = HERE / "flux_spatial150.npz"
RIDGE = HERE / "flux_ridge150.npz"
WEIGHTS = [HERE / f"flux_gru150_L{held}.pt" for held in (0, 1)]


def training_inputs(held, flux):
    path = SEQUENCE / f"L{held}" / "training_data.npz"
    with np.load(path, allow_pickle=False) as data:
        fit, selection = data["fit"], data["selection"]
        np.testing.assert_array_equal(np.r_[fit, selection], np.arange(80))
        ids = data["ids"][:80]
    receipt = FIXED / f"results/time_sampling/L{held}_fit.json"
    split = json.loads(receipt.read_bytes())
    assert ids[fit].tolist() == split["fit_ids"] and ids[selection].tolist() == split["selection_ids"]
    with np.load(FIXED / "input/observations.npz", allow_pickle=False) as obs:
        public = take(obs, ids, ("layout", "group", "history_time", "boron", "power"))
    layouts, groups = public["layout"], public["group"]
    assert held not in layouts and set(groups[fit]).isdisjoint(groups[selection])
    measurements = take(flux, ids, ("region_flux", "layout", "time_h", "load_fraction"))
    np.testing.assert_array_equal(measurements["layout"], layouts)
    time, load = public["history_time"].astype(float), public["power"].astype(float)
    native_time = measurements["time_h"]
    np.testing.assert_allclose(time - time[:, -1:], native_time - native_time[:, -1:], atol=1e-6, rtol=0)
    np.testing.assert_allclose(load, measurements["load_fraction"], atol=2e-6, rtol=0)
    equilibrium = flux["equilibrium_flux"]
    ratio = measurements["region_flux"].astype(float) / load[:, :, None, None] / equilibrium[layouts, None]
    assert ratio.shape == (80, 17, 157, 3) and np.isfinite(ratio).all() and ratio.min() > 0
    local_mean = ratio[fit].mean(axis=(0, 1))
    local_sd = np.maximum(ratio[fit].std(axis=(0, 1)), 1e-7)
    artpath = path.parent / "artifacts.npz"
    with np.load(artpath, allow_pickle=False) as art, np.load(SCALERS, allow_pickle=False) as norms:
        prefix = f"L{held}_"
        mu, sd = norms[prefix+"mean"][-4:], norms[prefix+"scale"][-4:]
        age = time - time[:, -1:]
        dt = np.diff(time, axis=1, prepend=time[:, :1])
        channels = np.stack((public["boron"] - art["eq_boron"][layouts, None], load, age, dt), axis=-1)
        common = as_float((channels - mu) / sd)
        contexts = (art["context"] - norms[prefix+"geom_mean"]) / norms[prefix+"geom_scale"]
        fixed_meta = dict(common_mean=mu, common_sd=sd, context=np.float32(contexts[held]),
                          eq_boron=art["eq_boron"][held])
    order = np.asarray(layout_order()[0], dtype=int)
    targets = fit_targets(path)
    training = dict(ratio=ratio[:, :, order], mean=local_mean[order], sd=local_sd[order],
                    common=common, xy=as_float(normalized_xy()[order]), context=as_float(contexts[layouts, None]),
                    target=as_float(targets), ids=ids, groups=groups, fit=fit, selection=selection)
    scales = dict(eq_region=equilibrium, local_mean=local_mean, local_sd=local_sd)
    return training, scales, [path, artpath, receipt], ratio, targets, fixed_meta


def fit_fixed(data, ratio, targets, scale, fixed_meta, held, sites):
    fit, selection = data["fit"], data["selection"]
    mu, sd = normalizer(dict(levels=ratio, fit=fit), sites, MASK)
    observed = ratio[:, :, sites, :]
    local = ((observed - mu) / sd)[:, MASK, :].reshape(len(ratio), -1)
    common = np.zeros((len(ratio), 17, 10), dtype=np.float32)
    common[:, :, 6:] = data["common"].numpy()
    x = np.column_stack((local, common.reshape(len(ratio), -1), data["context"].numpy()))
    amp = (observed / sd)[:, MASK, :].reshape(len(ratio), -1)
    variance = SIGMA2 * amp**2
    fd, vd = np.zeros(x.shape[1]), np.zeros(x.shape[1])
    fd[:local.shape[1]], vd[:local.shape[1]] = variance[fit].sum(0), variance[selection].mean(0)
    predictor, info = dual_expected_ridge(x, targets, fit, selection, fd, vd, ALPHAS)
    par = inspect.getclosurevars(predictor).nonlocals
    params = dict(weights=par["weights"], center=par["center_x"], offset=par["center_y"], local_mean=mu,
                  local_sd=sd, eq_region=scale["eq_region"][held, sites], **fixed_meta)
    return params, info


def main():
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    sites, cells = layout_order()
    sites = np.asarray(sites[:16], dtype=int)
    ridge = dict(native_indices=sites, coordinates=[cells[i]["coordinate"] for i in sites], mask=MASK)
    spatial, folds = {}, {}
    dependencies = {DATA, Path(__file__), HERE/"train_observer142.py", HERE/"observer142.py",
                    HERE/"expected_ridge139.py", HERE/"scan_timing139.py", SCALERS,
                    FIXED/"input/observations.npz"}
    with np.load(DATA, allow_pickle=False) as flux:
        for held in (0, 1):
            data, scale, sources, ratio, targets, meta = training_inputs(held, flux)
            params, linear_fit = fit_fixed(data, ratio, targets, scale, meta, held, sites)
            _, gru_fit, _ = train_fold(held, training=(data, scale, sources), weights=WEIGHTS[held])
            spatial.update({f"L{held}_{k}": v for k, v in scale.items()})
            ridge.update({f"L{held}_{k}": v for k, v in params.items()})
            folds[f"L{held}"] = dict(gru=gru_fit, ridge=linear_fit)
            dependencies.update(sources)
    atompack(SPATIAL_SCALES, **spatial)
    atompack(RIDGE, **ridge)
    write_json(HERE/"flux_fit150.json", dict(seed=SEED, folds=folds, input_key="regional_thermal_flux_n_cm2_s",
               transform="absolute assembly/band group-2 flux / observed load fraction / layout-specific full-power equilibrium band flux",
               physical_and_cfc="Unchanged propagation and correction weights from release 147",
               source_sha256={p.relative_to(HERE.parents[1]).as_posix():digest(p) for p in sorted(dependencies)},
               model_sha256={p.name:digest(p) for p in [*WEIGHTS, SPATIAL_SCALES, RIDGE]}))


if __name__ == "__main__":
    main()
