"""Fit a small positive two-rate correction on audited development histories only."""
import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parent
sys.path.insert(0, str(RESEARCH / "long_plans159"))
from closure_replay160 import (SAMPLE_STEP_H, axial_offset, constant_tail, digest,
                               event_stats, geometry, late_events, physical_model, step,
                               time_rmse, write_score)

RIDGE = 0.01


@dataclass
class RateCase:
    layout: int
    time_h: np.ndarray
    fields: dict
    source: dict


def load_cases():
    """Return only the 12 audited development IDs from the two frozen receipt sets."""
    cases = {}
    for name in ("long_constant158", "long_plans159"):
        root = RESEARCH / name
        collection = json.loads((root / "received" / "collection.json").read_bytes())
        assert collection["complete"] and not collection["failed"]
        for case in sorted(collection["completed"]):
            clock, fields, proof = constant_tail(root, case)
            assert case not in cases and len(clock) > 20
            cases[case] = RateCase(int(case[-1]), clock, fields, proof)
    assert len(cases) == 12
    return cases


def physical_basis():
    """Orthogonal spatial shapes from the assembly geometry, without fitted labels."""
    _, xy, edges = geometry()
    z = 2 * ((edges[:-1] + edges[1:]) / 2 - edges[0]) / (edges[-1] - edges[0]) - 1
    radius2 = np.sum((xy - xy.mean(0)) ** 2, axis=1)
    radius2 = radius2 / radius2.max()
    zz = np.repeat(z, len(xy))
    rr = np.tile(radius2, len(z))
    shape = np.column_stack((np.ones_like(zz), zz, zz**2, zz**3, rr, zz * rr))
    volumes = np.repeat(np.diff(edges), len(xy))
    volumes /= volumes.sum()
    orthogonal, change = np.linalg.qr(np.sqrt(volumes)[:, None] * shape)
    orthogonal *= np.sign(np.diag(change))
    basis = orthogonal / np.sqrt(volumes)[:, None]
    return torch.as_tensor(basis), torch.as_tensor(volumes)


def state_features(inventory, equilibrium, basis, volumes):
    log_state = torch.log(inventory / equilibrium)
    # The six moments per nuclide share the same predetermined spatial basis.
    return ((log_state * volumes) @ basis).flatten(start_dim=-2)


def sample_weights(time_h):
    widths = np.diff(time_h)
    weights = np.r_[widths[0], widths[:-1] + widths[1:], widths[-1]] / 2
    return weights / weights.sum()


@dataclass
class RateHead:
    layout: int
    basis: torch.Tensor
    volumes: torch.Tensor
    center: torch.Tensor
    scale: torch.Tensor
    coefficients: torch.Tensor
    bounds: torch.Tensor
    training_cases: tuple

    def predict(self, model, inventory):
        moments = state_features(inventory, model.eq_ix[self.layout], self.basis, self.volumes)
        centered = (moments - self.center) / self.scale
        features = torch.cat((torch.ones_like(centered[..., :1]), centered), dim=-1)
        modal = (features @ self.coefficients).reshape(*moments.shape[:-1], 2, self.basis.shape[1])
        correction = modal @ self.basis.T
        return torch.maximum(torch.minimum(correction, self.bounds), -self.bounds)

    def correct(self, model, inventory, source, capture, layout):
        """Adjust iodine production and xenon absorption; leave the other rates intact."""
        assert layout == self.layout
        factors = torch.exp(self.predict(model, inventory))
        return (torch.stack((source[..., 0, :] * factors[..., 0, :], source[..., 1, :]), dim=-2),
                torch.stack((capture[..., 0, :], capture[..., 1, :] * factors[..., 1, :]), dim=-2))


@torch.inference_mode()
def fit_rate_head(cases, held_id):
    """One state-only ridge fit, one layout, all remaining histories equally weighted."""
    layout = cases[held_id].layout
    model = physical_model(layout)
    training = tuple(case for case, data in cases.items() if case != held_id and data.layout == layout)
    basis, volumes = physical_basis()
    xs, ys, ws = [], [], []
    bounds = torch.zeros((2, 1), dtype=basis.dtype)
    nominal = torch.tensor(1., dtype=basis.dtype)
    for case in training:
        data = cases[case]
        xx = data.fields["ix"]
        _, source, capture, _ = model.closure(xx, nominal, layout)
        observed = torch.stack((data.fields["source"][:, 0], data.fields["capture"][:, 1]), dim=1)
        approximated = torch.stack((source[:, 0], capture[:, 1]), dim=1)
        log_ratio = torch.log(observed / approximated)
        assert torch.isfinite(log_ratio).all()
        bounds = torch.maximum(bounds, log_ratio.abs().amax(dim=(0, 2))[:, None])
        xs.append(state_features(xx, model.eq_ix[layout], basis, volumes).numpy())
        ys.append(((log_ratio * volumes) @ basis).flatten(start_dim=1).numpy())
        ws.append(sample_weights(data.time_h) / len(training))
    x, y, weights = np.concatenate(xs), np.concatenate(ys), np.concatenate(ws)
    center = np.average(x, axis=0, weights=weights)
    sigma = np.sqrt(np.average((x - center) ** 2, axis=0, weights=weights))
    # State modes with very little variation retain a one-microfraction scale.
    scale = np.maximum(sigma, 1e-6)
    design = np.column_stack((np.ones(len(x)), (x - center) / scale))
    penalty = RIDGE * np.eye(design.shape[1])
    penalty[0, 0] = 0.
    coefficients = np.linalg.solve(design.T @ (weights[:, None] * design) + penalty,
                                   design.T @ (weights[:, None] * y))
    return RateHead(layout, basis, volumes, torch.tensor(center), torch.tensor(scale),
                    torch.tensor(coefficients), bounds, training)


@torch.inference_mode()
def advance(model, inventory, layout, step_h, head=None):
    load = inventory.new_tensor(1.)
    decay = model.lam[layout]

    def rates(state):
        _, source, capture, _ = model.closure(state, load, layout)
        if head is None:
            return source, capture
        return head.correct(model, state, source, capture, layout)

    source, capture = rates(inventory)
    mid = step(inventory, source, capture, decay, 1800 * step_h)
    source, capture = rates(mid)
    return step(inventory, source, capture, decay, 3600 * step_h)


@torch.inference_mode()
def replay(model, layout, clock, initial, head=None):
    inventory = initial.clone()
    output = [inventory.numpy().copy()]
    for width in np.diff(clock):
        substeps = round(width / SAMPLE_STEP_H)
        assert substeps * SAMPLE_STEP_H == width
        for _ in range(substeps):
            inventory = advance(model, inventory, layout, SAMPLE_STEP_H, head)
        output.append(inventory.numpy().copy())
    trajectory = np.stack(output)
    assert np.isfinite(trajectory).all() and (trajectory > 0).all()
    return trajectory


def metrics(clock, ax, truth, reference_peak):
    late = clock >= 28.
    peaks = [e for e in late_events(clock, ax) if e["kind"] == "peak"]
    delayed = None
    if reference_peak and peaks:
        # Already archived reference contains at most one qualifying late peak per case.
        chosen = min(peaks, key=lambda p: abs(p["lead_h"] - reference_peak[0]["lead_h"]))
        delayed = chosen["lead_h"] - reference_peak[0]["lead_h"]
    return dict(tail_axial_rmse_pp=time_rmse(ax - truth, clock),
                axial_rmse_at_or_after_28h_pp=time_rmse((ax-truth)[late], clock[late]),
                cycles_on_tail=len(event_stats(clock, ax)["cycles"]),
                peak_at_or_after_32h=[p["lead_h"] for p in peaks], late_peak_delta_h=delayed,
                late_peak_error_within_one_hour=bool(delayed is not None and abs(delayed) <= 1.),
                missed_late_peak=bool(reference_peak and not peaks),
                extra_late_peaks=max(0, len(peaks)-len(reference_peak)),
                axial_departure_pp=ax.tolist())


def xenon_change_errors(clock, estimate, reference, edges):
    """Compare 3D changes, partitioned into layer means and within-layer variation."""
    thickness = np.diff(edges)
    weights = (sample_weights(clock)[:, None, None] * thickness[None, :, None]
               / thickness.sum())
    shape = (len(clock), len(thickness), -1)
    observed = (reference - reference[0]).reshape(shape)
    error = (estimate - estimate[0]).reshape(shape) - observed
    layer_reference = observed.mean(axis=-1, keepdims=True)
    layer_error = error.mean(axis=-1, keepdims=True)

    def relative_rms(delta, truth):
        denom = float(np.sum(weights * truth**2))
        assert denom > 0.0
        return float(100.0 * np.sqrt(np.sum(weights * delta**2) / denom))

    return dict(layer_mean_change_nrmse_pct=relative_rms(layer_error, layer_reference),
                within_layer_change_nrmse_pct=relative_rms(error - layer_error,
                                                           observed - layer_reference))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE / "rate163.json")
    args = parser.parse_args()
    torch.set_num_threads(1)
    cases = load_cases()
    edges = geometry()[2]
    rows = {}
    for case, record in cases.items():
        layout = record.layout
        clock = record.time_h
        observed = record.fields["ix"]
        model = physical_model(layout)
        head = fit_rate_head(cases, case)
        assert case not in head.training_cases
        eq = axial_offset(model.eq_ix[layout, 1:2].numpy(), edges).item()
        reference = axial_offset(observed[:, 1].numpy(), edges) - eq
        reference_peak = [e for e in late_events(clock, reference) if e["kind"] == "peak"]
        assert len(reference_peak) <= 1
        base = replay(model, layout, clock, observed[0])
        corrected = replay(model, layout, clock, observed[0], head)
        np.testing.assert_array_equal(base[0], corrected[0])
        np.testing.assert_array_equal(base[0], observed[0].numpy())
        baseline_direct = model.advance(observed[0], observed.new_tensor(1.), observed.new_tensor(1.),
                                        layout, SAMPLE_STEP_H)
        np.testing.assert_array_equal(baseline_direct.numpy(),
                                      advance(model, observed[0], layout, SAMPLE_STEP_H).numpy())
        results = {name: metrics(clock, axial_offset(arr[:, 1], edges) - eq, reference, reference_peak)
                   for name, arr in (("frozen", base), ("linear_rate_head", corrected))}
        for name, arr in (("frozen", base), ("linear_rate_head", corrected)):
            results[name].update(xenon_change_errors(clock, arr[:, 1], observed[:, 1].numpy(), edges))
        rows[case] = dict(layout=layout, training_cases=head.training_cases, reset_h=float(clock[0]),
                          clock_h=clock.tolist(), reference_axial_departure_pp=reference.tolist(),
                          reference_late_peak_h=[e["lead_h"] for e in reference_peak],
                          reference_tail_cycles=len(event_stats(clock, reference)["cycles"]),
                          source=record.source, results=results)
        print(case, [(k, round(v["tail_axial_rmse_pp"], 5), v["peak_at_or_after_32h"])
                     for k, v in results.items()], flush=True)

    summary = {}
    for name in ("frozen", "linear_rate_head"):
        values = [row["results"][name] for row in rows.values()]
        matched = [v["late_peak_delta_h"] for v in values if v["late_peak_delta_h"] is not None]
        summary[name] = dict(median_axial_rmse_pp=float(np.median([v["tail_axial_rmse_pp"] for v in values])),
                             peak_within_1h=sum(v["late_peak_error_within_one_hour"] for v in values),
                             median_matched_late_peak_absolute_error_h=float(np.median(np.abs(matched))) if matched else None,
                             missed_late_peak=sum(v["missed_late_peak"] for v in values),
                             extra_late_peaks=sum(v["extra_late_peaks"] for v in values),
                             improved_case_rmse_count=sum(v["tail_axial_rmse_pp"] < r["results"]["frozen"]["tail_axial_rmse_pp"]
                                                          for v, r in zip(values, rows.values(), strict=True)))
        for key in ("layer_mean_change_nrmse_pct", "within_layer_change_nrmse_pct"):
            summary[name][f"median_{key}"] = float(np.median([v[key] for v in values]))
            summary[name][f"improved_{key}_cases"] = sum(
                row["results"][name][key] < row["results"]["frozen"][key] for row in rows.values()
            )
    write_score(args.out, dict(
        scope="Audited development cases only. Exact matched tail checkpoints, +12 h (+28 h for S01), rated power thereafter.",
        training="Same-layout group leave-one-out. No other windows, frames or labels enter the held fit. Trapezoidal time weights normalized equally per training history. Unpenalized bias and fixed standardized ridge penalty.",
        inputs="Current I/Xe and frozen layout. No elapsed-time, archive labels or true-state inputs after the matched reset.",
        outputs="Positive corrections to iodine production and xenon capture at both midpoint substep calls, with observed training scale bounds.",
        ridge_penalty=RIDGE, integration_step_h=SAMPLE_STEP_H, script_sha256=digest(Path(__file__)),
        reference_late_peak_count=sum(bool(r["reference_late_peak_h"]) for r in rows.values()),
        summary=summary, cases=rows))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
