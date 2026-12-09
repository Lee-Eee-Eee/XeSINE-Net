"""Mode-guided cross-attention for robust assimilation of rotating flux scans."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parent
sys.path[:0] = [str(RESEARCH / name) for name in ("architecture185", "ao_turning_pilot")]

from observer185 import FLUX_KEY, registered_history, source_examples
import assimilation157 as assimilation
from evaluate171 import geometry, signal_axes, transverse_geometry
from forecast147 import observation
from forecast155 import selected_scan
from rate163 import physical_basis

SEEDS = (18801, 18802)
EPOCHS = 100
WIDTH = 24
IDENTITY = torch.eye(12)


@torch.inference_mode()
def physical_inputs(example, model, coordinates, volumes):
    layout = example.request["layout"]
    history, raw, names, bands, scan = registered_history(layout, example.request["history"])
    expected = scan["coordinates"].tolist()
    assert names == expected and tuple(bands) == ("lower", "middle", "upper")
    _, registered = assimilation.registered()
    np.testing.assert_array_equal(registered, expected)
    mask = np.isfinite(raw)
    load = np.asarray(history["load_fraction"])
    boron = np.asarray(history["boron_ppm"])
    factors = assimilation.public_features(load[None], boron[None], np.array([layout]),
                                          model.physics.context.numpy(), model.physics.eq_boron.numpy())
    prior = model.public(factors)[0]
    off = model.p["prior_chol"].T * assimilation.TANGENT_STEP
    readings, fields = model.history(np.vstack((prior, prior + off, prior - off)), load, layout)
    step = 2. * assimilation.TANGENT_STEP
    raw_log = assimilation.log_readings(raw, load, model.p["steady"][layout])
    sigma = model.p["sigma"]
    obs_delta = (raw_log - readings[0] - model.p["bias"]) / sigma
    jac = ((readings[1:13] - readings[13:]) / step / sigma).T

    xy, edges, transverse = coordinates
    def axial(state):
        return signal_axes(state.reshape(-1, state.shape[-1]), edges, transverse).reshape(-1, 2)

    ax = axial(fields)
    ax_jac = ((ax[1:13] - ax[13:]) / step).T
    ax_target = axial(example.truth)[0] - ax[0]
    log_fields = np.log(fields)
    f_jac = ((log_fields[1:13] - log_fields[13:]) / step).reshape(12, -1)
    f_target = np.log(example.truth / fields[0]).reshape(-1)
    metric = np.tile(volumes, 2) * .5
    gram = (f_jac * metric) @ f_jac.T
    projection = (f_jac * metric) @ f_target

    frame, site, band = np.nonzero(mask)
    position = np.column_stack((xy[site], band - 1., frame / 8. - 1., (load[frame] - .95) * 5.,
                                np.log(sigma / .01)))
    return dict(prior=prior, load=load, history=history, scan=scan, mask=mask, site=site, frame=frame, band=band,
                jac=jac, residual=obs_delta, position=position, sigma=sigma, gram=gram, projection=projection,
                constant=float(np.dot(f_target * metric, f_target)), ax_jac=ax_jac, ax_target=ax_target)


def corrupt(row, rng, stress):
    """Return log reading offsets and availability at the originally scheduled tokens."""
    offset = np.zeros(len(row["site"]))
    valid = np.ones_like(offset, dtype=bool)
    if not stress:
        return offset, valid
    site, frame = row["site"], row["frame"]
    failed, drifting = rng.permutation(16)[:5], rng.permutation(16)[:4]
    valid &= ~np.isin(site, failed[:3])
    valid &= ~(np.isin(site, failed[3:]) & (frame >= 8))
    site_bias = rng.normal(0., .004, 16)
    drift = np.zeros(16)
    drift[drifting] = rng.uniform(.012, .028, len(drifting)) * rng.choice((-1., 1.), len(drifting))
    offset += site_bias[site] + drift[site] * frame / 16.
    burst = (rng.random(len(offset)) < .035) & valid
    offset[burst] += rng.uniform(.025, .055, burst.sum()) * rng.choice((-1., 1.), burst.sum())
    return offset, valid


def posterior(jac, value, precision):
    jt = jac.transpose(-1, -2) * precision[:, None, :]
    information = jt @ jac + IDENTITY.to(jac)
    return torch.linalg.solve(information, jt @ value.unsqueeze(-1)).squeeze(-1)


def robust_start(jac, residual, valid):
    q = valid.to(jac)
    z = posterior(jac, residual, q)
    for _ in range(4):
        innovation = residual - (jac @ z.unsqueeze(-1)).squeeze(-1)
        q = valid * (1.5 / innovation.abs().clamp_min(1.5))
        z = posterior(jac, residual, q)
    return z, q, innovation


class Observer(nn.Module):
    """Read a masked scan through physical modes and update the observation likelihood."""
    def __init__(self):
        super().__init__()
        self.tokens = nn.Sequential(nn.Linear(22, WIDTH), nn.LayerNorm(WIDTH), nn.SiLU())
        self.mode = nn.Parameter(torch.randn(12, WIDTH) * .10)
        self.state = nn.Linear(1, WIDTH)
        self.encode = nn.MultiheadAttention(WIDTH, 3, batch_first=True)
        self.latent = nn.TransformerEncoderLayer(WIDTH, 3, 2 * WIDTH, dropout=0., batch_first=True,
                                                 activation="gelu", norm_first=True)
        self.decode = nn.MultiheadAttention(WIDTH, 3, batch_first=True)
        self.readout = nn.Sequential(nn.LayerNorm(2 * WIDTH), nn.Linear(2 * WIDTH, WIDTH),
                                     nn.SiLU(), nn.Linear(WIDTH, 2))
        nn.init.zeros_(self.readout[-1].weight)
        nn.init.zeros_(self.readout[-1].bias)

    def forward(self, jac, residual, position, valid, robust):
        z0, q0, innov = robust
        sample = torch.cat((position, torch.asinh(jac), torch.stack((
            torch.asinh(residual), torch.asinh(innov), q0, torch.asinh(residual.abs())), dim=-1)), dim=-1)
        tokens = self.tokens(sample.masked_fill(~valid[..., None], 0.))
        modes = self.mode + self.state(torch.asinh(z0).unsqueeze(-1))
        update = self.encode(modes, tokens, tokens, key_padding_mask=~valid, need_weights=False)[0]
        modes = self.latent(modes + update)
        context = self.decode(tokens, modes, modes, need_weights=False)[0]
        adjust = self.readout(torch.cat((tokens, context), dim=-1))
        precision = q0 * torch.exp(2. * adjust[..., 0].tanh())
        bias = 2.5 * adjust[..., 1].tanh()
        return posterior(jac, residual - bias, precision), precision, bias


def tensors(rows, perturbations):
    def array(key):
        return torch.tensor(np.asarray([row[key] for row in rows]), dtype=torch.float32)
    offsets, keep = zip(*perturbations, strict=True)
    valid = torch.as_tensor(np.asarray(keep), dtype=torch.bool)
    residual = array("residual") + torch.tensor(np.asarray(offsets), dtype=torch.float32) / array("sigma")
    residual = residual.masked_fill(~valid, 0.)
    jac = array("jac")
    robust = robust_start(jac, residual, valid)
    return (jac, residual, array("position"), valid, robust)


def fit(rows, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = Observer()
    optim = torch.optim.AdamW(net.parameters(), lr=.001, weight_decay=.02)
    ax_scale = torch.tensor(np.mean(np.square([r["ax_target"] for r in rows]), axis=0), dtype=torch.float32)
    field_scale = float(np.mean([r["constant"] for r in rows]))
    stats = []
    for _ in range(EPOCHS):
        current = []
        for indices in np.array_split(rng.permutation(len(rows)), 4):
            batch = [rows[i] for i in indices]
            args = tensors(batch, [corrupt(row, rng, rng.random() < .75) for row in batch])
            z, _, bias = net(*args)
            g, b, c, da, da_target = (torch.tensor(np.asarray([row[key] for row in batch]), dtype=z.dtype)
                                      for key in ("gram", "projection", "constant", "ax_jac", "ax_target"))
            field = ((z * ((g @ z.unsqueeze(-1)).squeeze(-1) - 2. * b)).sum(-1) + c).mean()
            axial_error = (da @ z.unsqueeze(-1)).squeeze(-1) - da_target
            loss = .5 * field / field_scale + .5 * (axial_error.square() / ax_scale).mean()
            loss = loss + .02 * bias.square().mean()
            optim.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.)
            optim.step()
            current.append(float(loss.detach()))
        stats.append(float(np.mean(current)))
        if len(stats) in (1, 25, 50, 75, EPOCHS):
            print(f"{seed} epoch {len(stats):3d}: {stats[-1]:.4f}", flush=True)
    return net.eval(), stats


def masked_ridge(example, row, offset, valid):
    history = row["history"]
    readings = np.asarray(history[FLUX_KEY]).copy()
    acceptable = readings[row["mask"]] * np.exp(offset)
    imputed = (row["load"][:, None, None] * row["scan"]["eq_region"] * row["scan"]["local_mean"])
    readings[row["mask"]] = np.where(valid, acceptable, imputed[row["mask"]])
    state, _, _ = observation(dict(layout=example.request["layout"], history=dict(
        history, **{FLUX_KEY: readings / row["load"][:, None, None]})), True,
        scan_parameters=selected_scan, reading_key=FLUX_KEY)
    return state.numpy()


@torch.inference_mode()
def predict(examples, rows, models, nets, subspace, stress):
    rng = np.random.default_rng(18824)
    perturbations = [corrupt(row, rng, stress) for row in rows]
    args = tensors(rows, perturbations)
    jac, residual, _, valid, robust = args
    updates = dict(fixed_gauss_newton=posterior(jac, residual, valid.to(jac)), fixed_huber=robust[0],
                   attention=torch.stack([net(*args)[0] for net in nets]).mean(0))
    cases = {}
    for idx, (ex, row, (offset, keep)) in enumerate(zip(examples, rows, perturbations, strict=True)):
        layout = ex.request["layout"]
        model = models[layout]
        states = np.stack([row["prior"] + model.p["prior_chol"] @ update[idx].numpy()
                           for update in updates.values()])
        _, issue = model.history(states, row["load"], layout)
        ridge = masked_ridge(ex, row, offset, keep)
        if not stress:
            np.testing.assert_allclose(ridge, ex.ridge, rtol=1e-12, atol=0.)
        cases[ex.name] = {"ridge": ridge, "masked_subspace": subspace(ex, offset, keep),
                          "robust_subspace": subspace(ex, offset, keep, robust=True),
                          **dict(zip(updates, issue, strict=True))}
    return cases


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    weights = args.out.with_suffix(".pt")
    if any(path.exists() for path in (args.out, weights)):
        parser.error("Choose a new result and weight path")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    from evaluate188 import evaluate
    from subspace188 import fit as fit_subspace

    train, dev = (source_examples(role) for role in ("train_development", "validation"))
    assert len(train) == 44 and len(dev) == 12
    assert len({ex.group for ex in train}) == 44 and len({ex.group for ex in dev}) == 12
    assert {ex.group for ex in train}.isdisjoint(ex.group for ex in dev)
    models = assimilation.load_models()
    _, xy, edges = geometry()
    sites, _ = assimilation.registered()
    coords = (xy[sites] / np.abs(xy).max(), edges, transverse_geometry()[0])
    volumes = physical_basis()[1].numpy()
    features = {}
    for phase, examples in (("train", train), ("dev", dev)):
        features[phase] = []
        for ex in examples:
            features[phase].append(physical_inputs(ex, models[ex.request["layout"]], coords, volumes))
        print(f"{phase}: {len(examples)} archived observation tangents", flush=True)
    subspace = fit_subspace(train)
    results = [fit(features["train"], seed) for seed in SEEDS]
    nets, loss = zip(*results, strict=True)
    with weights.open("xb") as stream:
        torch.save([net.state_dict() for net in nets], stream)
    output = {}
    for name, stressed in (("archived_scan", False), ("synthetic_distortion", True)):
        estimates = predict(dev, features["dev"], models, nets, subspace, stressed)
        output[name] = evaluate(estimates, examples=dev, include_reference=not stressed,
                                baselines=("ridge", "fixed_huber", "masked_subspace", "robust_subspace"))
        print(f"{name}: 72 h forecast scores complete", flush=True)
    report = dict(
        scope="Development comparison only. The frozen Stage 184 test is not read.",
        parameters=sum(p.numel() for p in nets[0].parameters()), seeds=SEEDS, epochs=EPOCHS, loss=loss,
        weights_sha256=sha256(weights.read_bytes()).hexdigest(),
        observation_calibration_sha256=sha256(assimilation.CALIBRATION.read_bytes()).hexdigest(),
        sources_sha256={path.name: sha256(path.read_bytes()).hexdigest() for path in HERE.glob("*.py")},
        groups={key: {ex.name: ex.group for ex in examples} for key, examples in (("fit", train), ("dev", dev))},
        cases=output,
    )
    with args.out.open("x", encoding="utf8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
