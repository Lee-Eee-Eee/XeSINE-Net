"""Replay the frozen tail and full-window closures on identical validation inputs."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys

import torch

HERE = Path(__file__).resolve().parent
DIRECT = HERE.parent / "direct167"
LEGACY = HERE.parent / "modular164"
sys.path.insert(0, str(DIRECT))

from score167 import digest, load_cases, physical_model, score_cases
from heads164 import load_heads as load_legacy
from heads167 import load_heads as load_direct
from mlp164 import CurrentStateMLP

HANDOVER_H = 12.


class TailClosure:
    """The fixed stage-164 handover, with the stage-167 integration interface."""

    def __init__(self, layout, correction):
        self.layout = layout
        self.physics = physical_model(layout)
        self.correction = correction
        self.reset()

    def reset(self):
        self.correction.reset()
        self.hour = 0.
        self.active = False

    def _physical_rates(self, inventory, load):
        return self.physics.closure(inventory, inventory.new_tensor(load), self.layout)[:3]

    def begin(self, inventory, load, elapsed_h):
        self.hour += elapsed_h
        q, source, capture = self._physical_rates(inventory, load)
        if self.hour >= HANDOVER_H:
            if abs(load - 1.) > 1e-7:
                raise ValueError("Tail correction at +12 h requires a rated continuation")
            source, capture = self.correction.begin(
                self.physics, inventory, source, capture, self.layout, elapsed_h if self.active else 0.
            )
            self.active = True
        return q, source, capture

    def preview(self, inventory, load, elapsed_h):
        q, source, capture = self._physical_rates(inventory, load)
        if self.active:
            source, capture = self.correction.midpoint(
                self.physics, inventory, source, capture, self.layout, elapsed_h
            )
        return q, source, capture


def assemble_heads(tail_weights, mlp_weights, direct_weights):
    mlp = torch.load(mlp_weights, map_location="cpu", weights_only=True)
    if mlp["rate_head_bundle_sha256"] != digest(tail_weights):
        raise ValueError("Tail MLP was fit against a different rate-head bundle")
    result = {}
    for layout in (0, 1):
        legacy = load_legacy(tail_weights, layout)
        networks = []
        for state in mlp["parameters"][str(layout)]:
            net = CurrentStateMLP()
            net.load_state_dict(state)
            networks.append(net.eval())
        legacy["mlp"] = replace(legacy["ridge"], networks=tuple(networks))
        direct = load_direct(direct_weights, layout)
        result[layout] = {
            **{f"tail_{name}164": TailClosure(layout, head) for name, head in legacy.items()},
            **{f"direct_{name}167": head for name, head in direct.items()},
        }
    return result


def compact_cases(cases, earlier):
    result = {}
    for case, row in cases.items():
        ref = earlier["cases"][case]
        if row["source"] != ref["source"] or row["native_time_h"] != ref["native_time_h"]:
            raise ValueError(f"{case}: reference payload or clock changed")
        starts = {}
        for start, data in row["starts"].items():
            methods = {}
            for name, scores in data["methods"].items():
                axis = scores["signals"]["axial"].copy()
                axis.pop("curve")
                from_archive = name.removeprefix("direct_").removesuffix("167")
                if not name.startswith("tail_"):
                    check = ref["starts"][start]["methods"][from_archive]["signals"]["axial"]
                    if axis["late_rmse_pp"] != check["late_rmse_pp"] or axis["rmse_pp"] != check["rmse_pp"]:
                        raise RuntimeError(f"{case} {start} {name}: baseline replay differs")
                methods[name] = {
                    "axial": axis,
                    "rated_axial_cycles": scores["rated_cycles"]["axial"],
                    "full_power_field_rms_pct": scores["full_field_relative_rms_pct"]["relative_power"],
                    "late_power_field_rms_pct": scores["late_field_relative_rms_pct"]["relative_power"],
                }
            starts[start] = methods
        result[case] = {
            "layout": row["layout"],
            "group": row["group"],
            "last_load_change_h": row["last_load_change_h"],
            "reference_rated_axial_cycles": row["rated_reference"]["axial"],
            "starts": starts,
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Output file already exists")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)

    tail = LEGACY / "weights164.pt"
    mlp = LEGACY / "mlp164.pt"
    direct = DIRECT / "results/rollout/autoregressive.pt"
    archive = DIRECT / "results/autoregressive167.json"
    earlier = json.loads(archive.read_bytes())
    if earlier["provenance"][direct.name] != digest(direct):
        raise ValueError("Archived comparison used different direct weights")
    cases = load_cases("validation", full=True)
    if cases.keys() != earlier["cases"].keys():
        raise ValueError("Unexpected validation split")
    heads = assemble_heads(tail, mlp, direct)
    scored = score_cases(cases, heads)
    result = {
        "scope": "visible_validation_12",
        "protocol": {
            **earlier["scoring"],
            "tail_handover_h": HANDOVER_H,
            "before_tail_handover": "static_response",
            "after_tail_handover": "stage164_positive_corrections_to_I_source_and_Xe_capture",
            "tail_training_history_count": 44,
            "direct_training_history_count": 32,
            "comparison": "frozen_systems_not_a_matching_data_architecture_ablation",
        },
        "checks": {"stage167_aggregate_from_common_solver": True, "stage167_per_case_axial_reproduced": True},
        "provenance": {path.name: digest(path) for path in (Path(__file__), tail, mlp, direct, archive)},
        "aggregate": scored["aggregate"],
        "cases": compact_cases(scored["cases"], earlier),
    }
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
