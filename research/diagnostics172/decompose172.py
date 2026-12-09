"""Trace the error in stage 167 using matched initial states, trajectories and readouts."""
import argparse
from io import BytesIO
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
HOLDOUT = HERE.parent / "holdout171"
sys.path.insert(0, str(HOLDOUT))
from evaluate171 import (GEOMETRY, LEADS, WEIGHTS, LoadPlan, assemble_heads, digest,
                         from_public, geometry, make_request, physical_model, replay,
                         rows, signals, transverse_geometry, write_score)
from score167 import load_cases, observation_request

LEAD_NAMES = tuple(str(int(h)) for h in LEADS)
OBS = HOLDOUT / "observations171.zip"
REF = HOLDOUT / "references171.zip"
PRED = HOLDOUT / "predictions171.zip"
OBS164 = HERE.parent / "modular164/received"


def read_data(scope):
    if scope == "opened171":
        with ZipFile(OBS) as o, ZipFile(REF) as r, ZipFile(PRED) as p:
            for case, row in rows().items():
                request = make_request(row, o.read(f"{case}/observation.npz"))
                with np.load(BytesIO(r.read(f"{case}/trajectory.npz"))) as d, np.load(
                        BytesIO(p.read(f"{case}.npz"))) as f:
                    post = d["time_h"] >= 0.
                    clock = d["time_h"][post]
                    q = d["power"][post]
                    truth = d["ix"][post], q / q.mean(-1, keepdims=True)
                    outputs = f["power_sample_h"], f["power_shape"]
                yield case, row, request, clock, truth, outputs
    else:
        for case, record in load_cases("validation", full=True).items():
            request = observation_request(record.row, OBS164 / case, [0.])
            post = record.time_h >= 0.
            yield case, record.row, request, record.time_h[post], (
                record.fields["ix"][post].numpy(), record.fields["q"][post].numpy()), None


@torch.inference_mode()
def readout_on_path(clock, inventory, plan, head):
    """Prediction-time clock and memory, driven by a supplied inventory trajectory."""
    anchors = np.union1d(clock, plan.starts)
    np.testing.assert_array_equal(clock, anchors)
    head.reset()
    inventory = torch.as_tensor(inventory)
    previous = 0.
    reports = []
    for idx, t in enumerate(clock):
        state = inventory[idx]
        reports.append(head.preview(state, plan.endpoint(t), previous)[0])
        if idx + 1 < len(clock):
            end = clock[idx + 1]
            head.begin(state, plan.interval(t, end), previous)
            previous = end - t
    return torch.stack(reports).numpy()


@torch.inference_mode()
def static_readout(clock, inventory, plan, layout):
    model = physical_model(layout)
    state = torch.as_tensor(inventory)
    load = state.new_tensor([plan.endpoint(t) for t in clock])
    q, _, _, _ = model.closure(state, load, layout)
    return q.numpy()


def line_metrics(reference, estimate, ao, volume, ix_truth, estimates_ix):
    motion = reference - reference[0]
    error = estimate - reference
    norm = np.linalg.norm(reference, axis=-1)
    ao_error = 100. * (estimate @ ao / estimate.sum(-1) - reference @ ao / reference.sum(-1))
    metrics = {}
    for j, h in enumerate(LEAD_NAMES):
        row = dict(power_abs_pct=float(100. * np.linalg.norm(error[j]) / norm[j]),
                   power_axial_error_pp=float(abs(ao_error[j])))
        if j:
            row["power_change_pct"] = float(100. * np.linalg.norm(error[j]-error[0]) /
                                            np.linalg.norm(motion[j]))
        if estimates_ix is not None:
            d = estimates_ix[j] - ix_truth[j]
            ix = 100. * np.sqrt((d**2 @ volume) / (ix_truth[j]**2 @ volume))
            row["iodine_pct"], row["xenon_pct"] = ix.tolist()
        metrics[h] = row
    return metrics


def contributions(parts, truth, actual_error):
    np.testing.assert_allclose(sum(parts.values()), actual_error, rtol=1e-8, atol=1e-13)
    result = {}
    for key, k, difference in (("at_return", 0, False), ("at_plus24", 3, False),
                                ("redistribution_plus24", 3, True)):
        target = actual_error[k] - actual_error[0] if difference else actual_error[k]
        scale = np.linalg.norm(truth[k]-truth[0] if difference else truth[k])
        ref_power = target @ target
        result[key] = {}
        for name, values in parts.items():
            value = values[k] - values[0] if difference else values[k]
            result[key][name] = dict(norm_pct=float(100*np.linalg.norm(value)/scale),
                                     signed_alignment_share=float(value @ target / ref_power))
        np.testing.assert_allclose(sum(x["signed_alignment_share"] for x in result[key].values()), 1.,
                                   rtol=0., atol=1e-10)
    return result


def audit(case, row, request, clock, truth, archived, loaded, ao, volumes):
    layout = request["layout"]
    plan = LoadPlan(request["plan"], float(request["history"]["load_fraction"][-1]))
    time_ref = row["last_load_change_h_after_issue"]
    sample = np.searchsorted(clock, time_ref + LEADS)
    np.testing.assert_array_equal(clock[sample], time_ref + LEADS)
    obs, _ = from_public(request, "ridge")
    ix_native, q_native = truth
    q_base = q_native[sample]
    i_base = ix_native[sample]
    staged = {}
    for label, head in (("tail", loaded[layout]["tail_fixed_gate164"]),
                        ("direct", loaded[layout]["direct_cfc167"])):
        for suffix, initial in (("ridge", obs[0, :2]), ("true", ix_native[0])):
            staged[f"{label}_{suffix}"] = replay(clock, initial, layout, plan, head)
    if archived is not None:
        np.testing.assert_array_equal(clock[sample], archived[0])
        np.testing.assert_array_equal(staged["tail_ridge"][sample, 2], archived[1][2])
        np.testing.assert_array_equal(staged["direct_ridge"][sample, 2], archived[1][3])
    outputs = {key: value[sample, 2] for key, value in staged.items()}
    initial_direct = staged["direct_ridge"]
    direct_head = loaded[layout]["direct_cfc167"]
    np.testing.assert_array_equal(readout_on_path(clock, initial_direct[:, :2], plan, direct_head),
                                  initial_direct[:, 2])
    outputs["direct_readout_native_path"] = readout_on_path(clock, ix_native, plan, direct_head)[sample]
    outputs["direct_readout_tail_path"] = readout_on_path(
        clock, staged["tail_ridge"][:, :2], plan, direct_head)[sample]
    for name, path in (("native", ix_native), ("direct_ridge", initial_direct[:, :2]),
                       ("direct_true", staged["direct_true"][:, :2])):
        outputs[f"static_readout_{name}_path"] = static_readout(clock, path, plan, layout)[sample]

    direct_ridge, direct_true = outputs["direct_ridge"], outputs["direct_true"]
    direct_on_truth = outputs["direct_readout_native_path"]
    e = direct_ridge - q_base
    path_parts = dict(initial=direct_ridge-direct_true,
                      rollout_with_matched_initial=direct_true-direct_on_truth,
                      readout_given_native_history=direct_on_truth-q_base)
    p_r = outputs["static_readout_direct_ridge_path"]
    p_t = outputs["static_readout_direct_true_path"]
    p_n = outputs["static_readout_native_path"]
    separated = dict(direct_minus_static_readout=direct_ridge-p_r,
                     initial_on_static_readout=p_r-p_t,
                     inventory_rollout_on_static_readout=p_t-p_n,
                     residual_static_readout=p_n-q_base)
    scores = {name: line_metrics(q_base, power, ao, volumes, i_base,
                                 staged[name][sample,:2] if name in staged else None)
              for name, power in outputs.items()}
    return dict(group=row["group"], layout=layout, final_load_change_h=time_ref, metrics=scores,
                stepwise_contributions=contributions(path_parts, q_base, e),
                separate_readout_contributions=contributions(separated, q_base, e))


def aggregate(rows):
    methods = next(iter(rows.values()))["metrics"]
    result = {}
    for name, leads in methods.items():
        result[name] = {h: {key: float(np.median([r["metrics"][name][h][key] for r in rows.values()]))
                             for key in row} for h, row in leads.items()}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Use a new results path")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with np.load(GEOMETRY) as data:
        ao = data["ao_weights"]
    volumes = np.repeat(np.diff(geometry()[2]), 157)
    heads = assemble_heads(*WEIGHTS)
    samples = {}
    summaries = {}
    for scope in ("opened171", "development"):
        selected = {}
        for case, row, request, clock, truth, archive in read_data(scope):
            selected[case] = audit(case, row, request, clock, truth, archive, heads, ao, volumes)
            print(scope, case, flush=True)
        samples[scope] = selected
        summaries[scope] = {
            label: aggregate({case: row for case, row in selected.items()
                              if bool(row["final_load_change_h"]) == variable})
            for label, variable in (("varied", True), ("rated", False))}
    write_score(args.out, dict(cases=samples, median=summaries,
        provenance={p.name: digest(p) for p in (*WEIGHTS, OBS, REF, PRED, Path(__file__))}))


if __name__ == "__main__":
    main()
