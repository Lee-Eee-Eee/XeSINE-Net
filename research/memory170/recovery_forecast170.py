"""Compare deployed candidates on power redistribution after returning to rated power."""
import argparse
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parent
sys.path.insert(0, str(RESEARCH / "modular168"))
sys.path.insert(0, str(RESEARCH / "direct167"))
from compare168 import assemble_heads
from score167 import (LoadPlan, digest, from_public, load_cases, observation_request,
                       replay, write_score)

RECEIVED = RESEARCH / "modular164/received"
LEGACY = RESEARCH / "modular164"
DIRECT = RESEARCH / "direct167/results/rollout/autoregressive.pt"
GEOMETRY = RESEARCH / "sensor_geometry136/geometry136.npz"
LEADS = (4, 12, 24, 48)


def compare_after_return(cases, weights, ao):
    results = {}
    for name, record in cases.items():
        layout = record.layout
        request = observation_request(record.row, RECEIVED / name, [0.])
        monitored, _ = from_public(request, "ridge")
        plan = LoadPlan(request["plan"], request["history"]["load_fraction"][-1])
        use = record.time_h >= 0.
        clock = record.time_h[use]
        truth = record.fields["q"][use].numpy()
        restored_h = record.row["last_load_change_h_after_issue"]
        if restored_h <= 0.:
            raise ValueError("Expected a nonconstant forecast plan")
        probes = restored_h + np.r_[0., LEADS]
        ids = np.searchsorted(clock, probes)
        np.testing.assert_array_equal(clock[ids], probes)
        native = truth[ids]
        native_delta = native[1:] - native[0]
        norm_delta = np.linalg.norm(native_delta, axis=-1)
        native_ao = 100. * (native[1:] @ ao) / native[1:].sum(-1)
        models = {"physics": None, "tail_mlp164": weights[layout]["tail_mlp164"],
                  "tail_fixed_gate164": weights[layout]["tail_fixed_gate164"],
                  "direct_cfc167": weights[layout]["direct_cfc167"]}
        metrics = {}
        for method, model in models.items():
            pred = replay(clock, monitored[0, :2], layout, plan, model)[ids, 2]
            err = np.linalg.norm(pred[1:] - native[1:], axis=-1)
            motion_err = np.linalg.norm(pred[1:] - pred[0] - native_delta, axis=-1)
            pred_ao = 100. * (pred[1:] @ ao) / pred[1:].sum(-1)
            metrics[method] = {str(h): dict(q_shape_error_pct=float(100. * err[k] /
                                     np.linalg.norm(native[k + 1])),
                                redistribution_error_pct_of_native_change=float(100. * motion_err[k] /
                                     norm_delta[k]),
                                axial_offset_error_pp=float(abs(pred_ao[k] - native_ao[k])))
                               for k, h in enumerate(LEADS)}
        results[name] = dict(return_h=restored_h, role=record.source["role"],
                             trajectory_sha256=record.source["trajectory_sha256"],
                             methods=metrics)
        print(name, flush=True)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Output already exists")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    paths = (LEGACY / "weights164.pt", LEGACY / "mlp164.pt", DIRECT)
    all_cases = load_cases("validation", full=True)
    cases = {k: v for k, v in all_cases.items() if v.row["last_load_change_h_after_issue"] > 0.}
    assert len(cases) == 6
    with np.load(GEOMETRY, allow_pickle=False) as data:
        ao = data["ao_weights"]
    results = compare_after_return(cases, assemble_heads(*paths), ao)
    first = next(iter(results.values()))["methods"]
    aggregate = {}
    for method, phases in first.items():
        aggregate[method] = {
            h: {key: float(np.median([row["methods"][method][h][key] for row in results.values()]))
                for key in scores} for h, scores in phases.items()
        }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_score(args.out, dict(protocol="Six exposed varying-load cases; forecasts use frozen Ridge at issue",
                               cases=results, median=aggregate,
                               provenance={p.name: digest(p) for p in (*paths, Path(__file__), GEOMETRY)}))
    print(aggregate, flush=True)


if __name__ == "__main__":
    main()
