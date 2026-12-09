"""Replay archived reaction-rate discrepancies after the load has returned to nominal."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parent
sys.path.insert(0, str(RESEARCH / "ao_turning_pilot"))

from long_axis149 import axial_offset, half_means
from recovery_score158 import digest, event_stats, write_score
from runtime147 import INVENTORY, RESPONSE, geometry, physical_model
from model137 import step


METHODS = ("frozen", "native_source_discrepancy", "native_capture_discrepancy", "both_discrepancies",
           "iodine_source_and_xenon_capture")
SAMPLE_STEP_H = 0.25


def axial_derivative(inventory, change_per_hour, edges):
    lower, upper = half_means(inventory, edges)
    d_lower, d_upper = half_means(change_per_hour, edges)
    return 200 * (lower*d_upper - upper*d_lower) / (upper + lower)**2


def time_rmse(error, clock):
    return float(np.sqrt(np.trapezoid(error**2, clock) / (clock[-1] - clock[0])))


def late_events(clock, curve, start_h=32.):
    return [e for e in event_stats(clock, curve)["events"] if e["lead_h"] >= start_h]


def trajectory(model, layout, load, clock, inventory, source_depth, capture_depth):
    """Use recorded future discrepancies as a forcing while retaining modeled feedback."""
    branch = inventory[0].repeat(len(METHODS), 1, 1)
    correct_s = branch.new_tensor([[0, 0], [1, 1], [0, 0], [1, 1], [1, 0]])[:, :, None]
    correct_c = branch.new_tensor([[0, 0], [0, 0], [1, 1], [1, 1], [0, 1]])[:, :, None]
    decay = model.lam[layout]
    output = [branch.numpy().copy()]
    for i, width in enumerate(np.diff(clock)):
        sub_steps = round(width / SAMPLE_STEP_H)
        assert sub_steps * SAMPLE_STEP_H == width
        s_edge, c_edge = source_depth[i], capture_depth[i]
        s_delta, c_delta = source_depth[i+1] - s_edge, capture_depth[i+1] - c_edge

        def rates(state, fraction):
            _, source, capture, _ = model.closure(state, load, layout)
            return (source * torch.exp(correct_s * (s_edge + fraction*s_delta)),
                    capture * torch.exp(correct_c * (c_edge + fraction*c_delta)))

        for j in range(sub_steps):
            source, capture = rates(branch, j/sub_steps)
            midpoint = step(branch, source, capture, decay, 1800*SAMPLE_STEP_H)
            source, capture = rates(midpoint, (j+.5)/sub_steps)
            branch = step(branch, source, capture, decay, 3600*SAMPLE_STEP_H)
        output.append(branch.numpy().copy())
    return np.stack(output, axis=1)


def constant_tail(root, case):
    directory = root / "received" / case / "tail"
    status_path = directory / "status.json"
    audit_path = directory / "audit.json"
    data_path = directory / "trajectory.npz"
    status = json.loads(status_path.read_bytes())
    audit = json.loads(audit_path.read_bytes())
    assert status["status"] == "completed" and audit["status"] == "passed"
    proof = dict(native_trajectory_sha256=digest(data_path), tail_status_sha256=digest(status_path))
    assert all(audit[k] == v for k, v in proof.items())
    with np.load(data_path, allow_pickle=False) as data:
        clock = data["time_h"] - status["issue_h"]
        assert clock[-1] == 72. and np.all(data["power_mw"] == 2750.) and np.all(np.diff(clock) > 0.)
        fields = {k: torch.from_numpy(data[k]) for k in ("ix", "source", "capture", "lam")}
    return clock, fields, dict(tail_audit_sha256=digest(audit_path), **proof)


@torch.inference_mode()
def analyze(root, case):
    clock, fields, proof = constant_tail(root, case)
    layout = int(case[-1])
    model = physical_model(layout)
    load = torch.tensor(1., dtype=torch.float64)
    edges = geometry()[2]
    ix, source, capture, decay = (fields[k] for k in ("ix", "source", "capture", "lam"))
    _, fitted_source, fitted_capture, _ = model.closure(ix, load, layout)
    assert min(x.min() for x in (source, capture, fitted_source, fitted_capture)) > 0
    source_depth, capture_depth = torch.log(source/fitted_source), torch.log(capture/fitted_capture)
    np.testing.assert_allclose(model.lam[layout], decay, atol=2e-12, rtol=0)

    changes = {}
    for isotope, i in (("I", 0), ("Xe", 1)):
        quantity = ix[:, i].numpy()
        source_change = fitted_source[:, i] - source[:, i]
        capture_change = -(fitted_capture[:, i] - capture[:, i]) * ix[:, i]
        decay_change = -(model.lam[layout, i]-decay[i])*ix[:, i]
        native_change = source[:, i] - (capture[:, i]+decay[i])*ix[:, i]
        if i == 1:
            decay_change += (model.lam[layout, 0]-decay[0])*ix[:, 0]
            native_change += decay[0]*ix[:, 0]
        inputs = (source_change, capture_change, decay_change)
        slopes = {name: axial_derivative(quantity, value.numpy()*3600., edges)
                  for name, value in zip(("source", "capture", "decay"), inputs, strict=True)}
        combined = sum(slopes.values())
        changes[isotope] = {
            "native_axial_rate_pp_per_h": axial_derivative(quantity, native_change.numpy()*3600., edges).tolist(),
            "model_minus_native_source_pp_per_h": slopes["source"].tolist(),
            "model_minus_native_capture_pp_per_h": slopes["capture"].tolist(),
            "model_minus_native_decay_pp_per_h": slopes["decay"].tolist(),
            "model_minus_native_total_rms_pp_per_h": time_rmse(combined, clock),
            "source_rms_pp_per_h": time_rmse(slopes["source"], clock),
            "capture_rms_pp_per_h": time_rmse(slopes["capture"], clock),
        }

    all_fields = trajectory(model, layout, load, clock, ix, source_depth, capture_depth)
    np.testing.assert_array_equal(all_fields[:, 0], np.broadcast_to(ix[0], all_fields[:, 0].shape))
    direct = ix[0]
    maximum_difference = 0.0
    for i, width in enumerate(np.diff(clock), start=1):
        for _ in range(round(width / SAMPLE_STEP_H)):
            direct = model.advance(direct, load, load, layout, SAMPLE_STEP_H)
        maximum_difference = max(maximum_difference, float(np.max(np.abs((direct.numpy()-all_fields[0, i]) /
                                                                        direct.numpy()))))
    assert maximum_difference < 1e-13
    equilibr = float(axial_offset(model.eq_ix[layout, 1:2].numpy(), edges).item())
    reference = axial_offset(ix[:, 1].numpy(), edges) - equilibr
    late = clock >= 28.
    output = {}
    for method, frame in zip(METHODS, all_fields, strict=True):
        pred = axial_offset(frame[:, 1], edges) - equilibr
        output[method] = dict(
            axial_departure_pp=pred.tolist(),
            peak_at_or_after_32h=[e for e in late_events(clock, pred) if e["kind"] == "peak"],
            tail_axial_rmse_pp=time_rmse(pred - reference, clock),
            axial_rmse_at_or_after_28h_pp=time_rmse((pred - reference)[late], clock[late]),
        )
    return dict(case=case, layout=layout, **proof, tail_clock_h=clock.tolist(), replay_reset_h=float(clock[0]),
                frozen_replay_max_relative_difference_to_direct_advance=maximum_difference,
                inventory_calibration_sha256=INVENTORY[layout], response_calibration_sha256=RESPONSE[layout],
                native_axial_departure_pp=reference.tolist(),
                native_peak_at_or_after_32h=[e for e in late_events(clock, reference) if e["kind"] == "peak"],
                instantaneous_axial_derivative_discrepancy=changes, replay=output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE / "closure_replay160.json")
    parser.add_argument("--cases", nargs="+")
    args = parser.parse_args()
    torch.set_num_threads(1)
    cases = {}
    for name in ("long_constant158", "long_plans159"):
        root = RESEARCH / name
        collection = json.loads((root / "received" / "collection.json").read_bytes())
        assert collection["complete"] and not collection["failed"]
        for case in sorted(collection["completed"]):
            if args.cases and case not in args.cases:
                continue
            assert case not in cases
            cases[case] = analyze(root, case)
            print(case, {k: round(v["tail_axial_rmse_pp"], 5) for k, v in cases[case]["replay"].items()},
                  flush=True)
    assert len(cases) == (len(args.cases) if args.cases else 12)
    write_score(args.out, dict(
        scope="Forensic oracle on nominal-power tails; all branches reset to the native first tail state.",
        protocol="Production and capture log discrepancies are native minus model evaluated at true inventory; interpolate in time and replay through the existing midpoint physics. Both-discrepancy results need not be exact because native rates are saved only at accepted endpoints, not at midpoint thermal closures.",
        source_script_sha256=digest(Path(__file__)), steps_h=SAMPLE_STEP_H, cases=cases))


if __name__ == "__main__":
    main()
