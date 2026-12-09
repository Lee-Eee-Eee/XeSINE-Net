"""Freeze the operation-group split and the twelve new load programs without solving them."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import sys

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parent
DATABASE = RESEARCH / "rep900_database82"
SUPPLEMENT = RESEARCH / "rep900_expand104"
sys.path.insert(0, str(DATABASE))
from prepare_database82 import Builder, make_profile

SEED = 20261123161
DESIGN = (
    # role, layout, future minimum, additional rated-power rest, history family
    ("validation", "L0", 1.00, 24., "repeated_cycles"),
    ("validation", "L1", 1.00, 0., "hidden_past"),
    ("validation", "L0", 0.85, 0., "recovery_rate"),
    ("validation", "L1", 0.90, 24., "irregular_order"),
    ("test", "L0", 1.00, 24., "dose_timing"),
    ("test", "L0", 1.00, 0., "window_excursion"),
    ("test", "L0", 0.90, 24., "irregular_order"),
    ("test", "L0", 0.80, 0., "recovery_rate"),
    ("test", "L1", 1.00, 24., "hidden_past"),
    ("test", "L1", 1.00, 0., "repeated_cycles"),
    ("test", "L1", 0.80, 24., "dose_timing"),
    ("test", "L1", 0.90, 0., "window_excursion"),
)


def read(path):
    return json.loads(path.read_bytes())


def digest(data):
    return hashlib.sha256(data).hexdigest()


def history_program(segments, duration):
    """Take strictly pre-issue controls; a zero-duration command at the issue is future."""
    result = []
    clock = 0.
    for segment in segments:
        if clock >= duration:
            break
        copied = dict(segment, hours=min(segment["hours"], duration-clock))
        result.append(copied)
        clock += copied["hours"]
    assert clock == duration
    return result


def history_sha(segments):
    """Group by physical load schedule, independent of step size, layout and file name."""
    rows = []
    for s in segments:
        if s["hours"] == 0:
            continue
        fraction, duration = float(s["fraction"]), float(s["hours"])
        if rows and rows[-1][0] == fraction:
            rows[-1][1] += duration
        else:
            rows.append([fraction, duration])
    return digest(json.dumps(rows, separators=(",", ":")).encode())


def new_profile(group, row, rng, forbidden):
    role, layout, minimum, rest, kind = row
    variant = rng.randrange(2)
    params = dict(low_a=round(rng.uniform(0.7005, 0.815), 6),
                  low_b=round(rng.uniform(0.83, 0.94), 6),
                  ramp_a=rng.choice((1., 1.5, 2.)), ramp_b=rng.choice((1., 1.5, 2.)),
                  hold=rng.choice((6., 8.)))
    base, metadata = make_profile(kind, variant, params)
    issue = metadata["anchor_h"]
    segments = history_program(base["segments"], issue)
    assert segments[-1]["fraction"] == 1.
    if rest:
        # The additional full-power hold becomes part of the history; observe only the final 8 h.
        segments.append(dict(fraction=1., hours=rest, dt_h=0.5, stage="added_full_power_rest"))
    issue += rest
    signature = history_sha(segments)
    assert signature not in forbidden
    forbidden.add(signature)

    future = Builder()
    last_load_change_h = 0.
    if minimum < 1.:
        future.hold(1., dt=.5, stage="future_before_first_command")
        ramp = 1.5 if minimum <= .85 else 2.
        future.ramp(minimum, ramp, "future_down")
        future.hold(3., dt=.5, stage="future_low_hold")
        future.ramp(1., ramp, "future_up")
        last_load_change_h = future.clock
    future.hold(72. - future.clock, dt=1., stage="future_full")
    segments.extend(future.segments)
    clock = 0.
    clocks = {0.}
    expected_steps = 0
    for seg in segments:
        assert .7 <= seg["fraction"] <= 1.
        n = round(seg["hours"]/seg["dt_h"])
        assert n*seg["dt_h"] == seg["hours"]
        clocks.update(clock + j*seg["dt_h"] for j in range(1, n+1))
        clock += seg["hours"]
        expected_steps += n
    observation = [issue-8.+j*.5 for j in range(17)]
    assert set(observation) <= clocks and clock == issue + 72.
    planned_profile = dict(time_origin_h=0., segments=segments)
    return dict(group=f"G{group:02d}", case=f"F{2*group+variant:03d}_{layout}",
                role=role, layout=layout, data_status="planned_uncomputed", kind=kind, variant=variant,
                sampled_history_parameters=params, history_sha256=signature, added_rest_h=rest,
                issue_h=issue, observation_h=observation, stop_h=clock, future_min_fraction=minimum,
                last_load_change_h_after_issue=last_load_change_h, expected_native_steps=expected_steps,
                profile=planned_profile)


def development(rows, archive, flux, train154):
    by_case = {item["id"]: item for item in archive}
    group_of = {key: next(item[k] for k in ("paired_group", "group") if k in item) for key, item in by_case.items()}
    group_of["S01_L0"] = "S01"
    def groups(ids):
        return {group_of[c] for c in ids}

    fitted = {split: set().union(*(groups(v[split]) for v in flux["training_folds"].values()))
              for split in ("fit", "selection")}
    for fold in train154["folds"]:
        check = train154["folds"][fold]
        for part, source in check.items():
            assert source["split_ids"] == flux["training_folds"][fold[-1]][part]
    evaluation = groups(flux["evaluation_ids"])
    conventional = lambda names: {g for g in names if g.startswith("G")}
    old_groups = conventional(fitted["fit"] | fitted["selection"] | evaluation)
    assert len(old_groups) == 32
    assert len(conventional(fitted["fit"])) == 16 and len(conventional(fitted["selection"])) == 4
    assert len(conventional(evaluation)) == 12
    assert fitted["fit"].isdisjoint(fitted["selection"] | evaluation) and fitted["selection"].isdisjoint(evaluation)
    development_rows = []
    for case, record in rows.items():
        group = group_of[case]
        assert group not in {"N06","N07"}
        roles = [k for k, seq in dict(fitted, short_evaluation=evaluation).items() if group in seq]
        development_rows.append(dict(case=case, group=group, layout=case[-2:], role="train_development",
                                     older_roles=roles or ["S01_development"], already_examined_at_72h=True,
                                     contains_complete_axial_cycle_on_hold=bool(record["traces"]["native"]["Xe_axial"]["cycles_on_hold"]),
                                     plan_changes_after_issue=record["earliest_post_change_h"] > 0))
    assert len({row["group"] for row in development_rows}) == len(development_rows) == 12
    return development_rows, dict(old_F_history_groups_by_role={k: sorted(conventional(seq))
                                                                for k, seq in dict(fitted, short_evaluation=evaluation).items()},
                                  unused_old_F_groups_for_blind_prehistory=0)


def build():
    old_manifest = DATABASE / "manifest.json"
    new_manifest = SUPPLEMENT / "manifest.json"
    summary = HERE.parent / "long_plans159" / "long_summary160.json"
    flux = RESEARCH / "ao_turning_pilot" / "flux_data150.json"
    pairs = RESEARCH / "ao_turning_pilot" / "training_pairs154.json"
    original, addition = read(old_manifest), read(new_manifest)
    established, old_split = development(read(summary)["cases"], original["cases"]+addition["cases"], read(flux), read(pairs))
    forbidden = set()
    for folder, manifest in ((DATABASE, original), (SUPPLEMENT, addition)):
        for case in manifest["cases"]:
            profile = read(folder / case["profile"])
            forbidden.add(history_sha(history_program(profile["segments"], case["anchor_h"])))

    rng = random.Random(SEED)
    new = [new_profile(i, row, rng, forbidden) for i, row in enumerate(DESIGN, 32)]
    assert len({row["group"] for row in [*established, *new]}) == 24
    for role, count in (("validation", 1), ("test", 2)):
        strata = Counter((r["layout"], r["future_min_fraction"] < 1) for r in new if r["role"] == role)
        assert len(strata) == 4 and set(strata.values()) == {count}
    assert len({(r["layout"], r["future_min_fraction"] < 1, r["added_rest_h"] > 0)
                for r in new if r["role"] == "test"}) == 8
    return dict(status="split_frozen_new_cases_uncomputed", seed=SEED,
                sources_sha256={p.relative_to(RESEARCH).as_posix(): digest(p.read_bytes())
                                for p in (old_manifest, new_manifest, summary, flux, pairs, Path(__file__))},
                unit="operation prehistory group; all variants, layouts, overlapping windows and noise replicates share a partition",
                reserved_external_groups=["N06", "N07"],
                rule="The twelve inspected trajectories are development fit data. Only new operation groups form validation and test. Do not inspect the test 72 h label or use its statistics until the model and evaluation are locked.",
                support=dict(old_split, planned_group_counts=dict(Counter(row["role"] for row in [*established, *new]))),
                long_scoring=dict(anchor="last observation, +0 h", horizon_h=72.,
                                  minimum_turn_prominence_pp=.02, sensitivity_pp=[.01, .05],
                                  hold_segment="Exclude endpoints and extrema during commanded load changes.",
                                  auxiliary="Short-horizon and plan-response scores, with intact full-field denominators reported alongside spatial variations.",
                                  test=["late axial peak timing and amplitude", "full axial cycles and false cycles",
                                        "axial Xe trajectory error", "center-to-periphery and lateral shape responses"]),
                cases=[*established, *new])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE / "xenon_split161.json")
    args = parser.parse_args()
    payload = (json.dumps(build(), indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    if args.out.exists():
        if args.out.read_bytes() != payload:
            raise ValueError(f"Existing assignment differs: {args.out}")
    else:
        with args.out.open("xb") as stream:
            stream.write(payload)
    print("SHA-256", digest(payload))


if __name__ == "__main__":
    main()
