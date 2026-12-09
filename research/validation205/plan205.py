from collections import Counter, defaultdict
from hashlib import sha256
from itertools import permutations, product
from pathlib import Path
import json
import random
import subprocess
import sys

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
R = HERE.parent
sys.path.insert(0, str(R / "xenon_split161"))
from prepare_xenon_split161 import Builder, history_program

SEED = 20506
METHODS = ("integrated", "space_time", "equal_capacity_mlp")
AGGREGATION_SEED = 20507
DURATIONS = (1.5, 2., 2.5)
DWELLS = (2., 4., 6., 8.)
RESTS = (2., 6., 12., 18.)
BANDS = ((.86, .90, .94), (.74, .77, .80))
FUTURES = ((1., .91, 2., 2., 2.), (1., .86, 2., 3., 2.), (2., .82, 2., 3., 2.))
SSH = ["ssh", "-T", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", "grid"]


def read(path):
    return json.loads(path.read_bytes())


def digest_bytes(data):
    return sha256(data).hexdigest()


def pack(value):
    return (json.dumps(value, indent=2, allow_nan=False) + "\n").encode()


def freeze_file(path, value):
    content = pack(value)
    if path.exists():
        if path.read_bytes() != content:
            raise ValueError(f"Already frozen with different content: {path}")
        return
    with path.open("xb") as stream:
        stream.write(content)


def command_trace(profile, issue, omit_edges=True):
    """Canonical physical load and duration, ignoring identity, stage name, and solver steps."""
    command = []
    for segment in history_program(profile["segments"], issue):
        if not segment["hours"]:
            continue
        p = round(float(segment["fraction"]), 8)
        hours = float(segment["hours"])
        if command and command[-1][0] == p:
            command[-1] = (p, round(command[-1][1] + hours, 9))
        else:
            command.append((p, round(hours, 9)))
    if omit_edges:
        if command and command[0][0] == 1.:
            command.pop(0)
        if command and command[-1][0] == 1.:
            command.pop()
    return tuple(command)


def material_subprograms(trace):
    """Rated-to-rated clips may be recycled even when their archived parent is longer."""
    stops = [i for i, (power, _) in enumerate(trace) if power == 1.]
    return {trace[left+1:right] for left in [-1, *stops] for right in [*stops, len(trace)]
            if left < right and trace[left+1:right]}


def material_clips(trace):
    """Also recognise a repeated programme clipped at an archived command boundary."""
    for start in range(len(trace)):
        for end in range(start + 1, len(trace) + 1):
            if trace[start][0] < 1. and trace[end-1][0] < 1.:
                yield trace[start:end]


def remote_source():
    path = HERE / "legacy_source_profiles205.json"
    if path.exists():
        return read(path)
    script = """
from hashlib import sha256
import json
from pathlib import Path
home = Path.home()
sources = ("rep900_database95_physical_r3", "rep900_expand104", "rep900_ao_turning_single130")
out = {}
for folder in sources:
    root = home / folder
    raw = (root / "manifest.json").read_bytes()
    manifest = json.loads(raw)
    profiles = {}
    rows = []
    for row in manifest["cases"]:
        file = root / row["profile"]
        profile = file.read_bytes()
        digest = sha256(profile).hexdigest()
        assert digest == row["profile_sha256"], (folder, row["id"])
        profiles.setdefault(row["profile"], json.loads(profile))
        rows.append({k: row[k] for k in ("id", "group", "paired_group", "family_id",
                    "split", "loading", "profile", "profile_sha256", "anchor_h") if k in row})
    out[folder] = dict(manifest_sha256=sha256(raw).hexdigest(), rows=rows, profiles=profiles)
print(json.dumps(out))
"""
    output = subprocess.run([*SSH, "python3 -"], input=script.encode(), capture_output=True, check=True,
                            timeout=50)
    obj = json.loads(output.stdout)
    assert [len(obj[key]["rows"]) for key in obj] == [256, 32, 2]
    freeze_file(path, obj)
    return obj


def sources():
    case_map = defaultdict(set)
    programs = {}
    groups = set()
    documents = {}
    by_source = Counter()

    def read_document(name):
        source = R / name
        raw = source.read_bytes()
        documents[name] = digest_bytes(raw)
        return json.loads(raw)

    def register(case, group, profile, issue, source, family=None):
        groups.add(group)
        case_map[case].add(group)
        if family:
            groups.add(family)
        prefix = command_trace(profile, issue, False)
        core = command_trace(profile, issue)
        if core:
            evidence = programs.setdefault(core, dict(cases=set(), mother_ids=set(), sources=set()))
            evidence["cases"].add(case)
            evidence["mother_ids"].add(group)
            evidence["sources"].add(source)
        if not prefix:
            raise ValueError(f"Empty historical prefix in {case}")
        by_source[source] += 1

    for directory in ("rep900_database82", "rep900_expand104"):
        source = f"{directory}/manifest.json"
        for row in read_document(source)["cases"]:
            profile = read_document(f"{directory}/{row['profile']}")
            register(row["id"], row.get("paired_group", row.get("group")), profile, row["anchor_h"],
                     source, row.get("family_id"))
    for server, archive in remote_source().items():
        source = f"GRID/{server}/manifest.json"
        documents[source] = archive["manifest_sha256"]
        for row in archive["rows"]:
            group = "S01" if server.endswith("single130") else row.get("paired_group", row.get("group"))
            register(row["id"], group, archive["profiles"][row["profile"]], row["anchor_h"], source,
                     row.get("family_id"))

    labels = defaultdict(set)
    for name in ("xenon_split161/xenon_split161.json", "xenon_split162/xenon_split162.json",
                 "diagnostics184/split184.json"):
        for row in read_document(name)["cases"]:
            if "profile" in row:
                register(row["case"], row["group"], row["profile"], row["issue_h"], name)
            else:
                assert row["group"] in case_map[row["case"]], row["case"]
            labels[name].add(row["case"])

    def add(name, keys):
        keys = set(keys)
        absent = sorted(k for k in keys if k not in case_map)
        if absent:
            raise ValueError(f"Missing known operation history in {name}: {absent}")
        labels[name].update(keys)

    for label in ("train", "dev"):
        key = f"publication196/cache196/{label}.json"
        add(key, (Path(name).stem.split("__", 1)[-1] for name in read_document(key)["files"]))
    for cohort in ("171", "184"):
        key = f"publication199/robust_replay199_{cohort}.json"
        add(key, read_document(key)["cases"])
    name = "upgrade183/eim183.json"
    fit = read_document(name)
    for section in ("training_groups", "validation_groups"):
        add(f"{name}:{section}", fit[section])
        assert all(group in case_map[case] for case, group in fit[section].items())
    name = "publication194/power_readout194.json"
    h4 = read_document(name)["split"]
    for section in ("fit_cases", "validation_cases"):
        add(f"{name}:{section}", (x["case"] for x in h4[section]))
    name = "publication195/phase_a/scan_residual_covariance.json"
    add(name, (case for item in read_document(name)["layouts"].values() for case in item["training_histories"]))
    name = "modular164/weights164.json"
    add(name, (case for layout in read_document(name)["layouts"].values() for case in layout["cases"]))
    name = "holdout171/protocol171.json"
    add(name, read_document(name)["case_ids"])
    for name in ("long_constant158/received/collection.json", "long_plans159/received/collection.json"):
        add(name, read_document(name)["completed"])
    name = "validation204/source_scan204.json"
    add(name, read_document(name))
    add("175 issued long references", (case for case in ("F014_L2", "F043_L2", "F010_L3", "F043_L3")))
    name = "publication203/replay203.json"
    add(name, (case for cohort in read_document(name)["cohorts"].values() for case in cohort["cases"]))

    if None in groups:
        raise ValueError("Historical mother identifier unresolved")
    catalog = dict(profile_records_by_source=dict(sorted(by_source.items())),
                   manifests_sha256=dict(sorted(documents.items())),
                   referenced_roles={role: sorted(cases) for role, cases in sorted(labels.items())},
                   historic_cases={case: sorted(names) for case, names in sorted(case_map.items())},
                   historical_mother_ids=sorted(groups),
                   programs=[dict(command=trace, **{k: sorted(v) for k,v in evidence.items()})
                             for trace, evidence in sorted(programs.items())])
    return catalog, case_map, programs, groups


def build_history(commands, separation, rest):
    builder = Builder()
    builder.hold(8., dt=.5, stage="prehistory_equilibrium")
    for index, (low, down, dwell, up) in enumerate(commands):
        if index:
            builder.hold(separation, dt=.5, stage="prehistory_between_excursions")
        stage = f"prehistory_excursion{index+1}"
        builder.ramp(low, down, stage + "_down")
        builder.hold(dwell, dt=.5, stage=stage + "_dwell")
        builder.ramp(1., up, stage + "_up")
    builder.hold(rest, dt=.5, stage="prehistory_rated_before_issue")
    return builder


def candidate_grid(excursions, band):
    shapes = tuple(product(DURATIONS, DWELLS, DURATIONS))
    if excursions == 1:
        return [(((low, *shape),), 0.) for low in band for shape in shapes]
    return [(((first, *s1), (second, *s2)), dwell) for first, second in permutations(band, 2)
            for s1, s2, dwell in product(shapes, shapes, (3., 5., 7.))]


def make_future(spec):
    builder = Builder()
    if spec:
        wait, low, down, dwell, up = spec
        builder.hold(wait, dt=.5, stage="future_rated_before_command")
        builder.ramp(low, down, "future_excursion_down")
        builder.hold(dwell, dt=.5, stage="future_excursion_dwell")
        builder.ramp(1., up, "future_excursion_up")
    returned = builder.clock
    assert returned in (0., 7., 8., 9.)
    builder.hold(12. - returned, dt=1., stage="future_rated_before_handover")
    builder.hold(60., dt=1., stage="future_rated_tail")
    return returned, builder.segments


def case_row(mother, layout, pre, future, returned):
    issue = pre.clock
    program = pre.segments + future
    clock = 0.
    frames = {0.}
    steps = 0
    for row in program:
        count = round(row["hours"] / row["dt_h"])
        assert count * row["dt_h"] == row["hours"] and .7 <= row["fraction"] <= 1.
        frames.update(clock + j * row["dt_h"] for j in range(1, count + 1))
        clock += row["hours"]
        steps += count
    observation = [issue - 8. + j * .5 for j in range(17)]
    assert set(observation).issubset(frames) and clock == issue + 72.
    assert {issue + hour for hour in range(73)} <= frames
    assert {issue + returned + h for h in (0., 24., 48.)}.issubset(frames)
    assert all(row["fraction"] == 1. for row in future[-2:])
    assert 0. <= returned < 12.
    return dict(case=f"X205{mother['group'][4:]}_{layout}", group=mother["group"], layout=layout,
                role="test", numerical_role="primary", reference_for=None,
                data_status="planned_uncomputed", issue_h=issue, observation_h=observation,
                stop_h=clock, last_load_change_h_after_issue=returned, expected_native_steps=steps,
                profile=dict(time_origin_h=0., segments=program),
                registered_readings=276)


def plan():
    catalog, cases_old, programs, groups_old = sources()
    freeze_file(HERE / "history_catalog205.json", catalog)
    rng = random.Random(SEED)
    historical_clips = defaultdict(set)
    for old in programs:
        for clip in material_clips(old):
            historical_clips[clip].add(old)
    mothers, rows, refused = [], [], []
    accepted = {}
    new_clips = set()
    variable_index = 0
    for n, depth, planned in product((1, 2), (0, 1), ("rated", "varying")):
        pool = sorted(candidate_grid(n, BANDS[depth]))
        rng.shuffle(pool)
        start = 0
        for rest in RESTS:
            for rank in range(start, len(pool)):
                commands, between = pool[rank]
                pre = build_history(commands, between, rest)
                core = command_trace(dict(segments=pre.segments), pre.clock)
                material = material_subprograms(core)
                hits = set().union(*(historical_clips.get(clip, set()) for clip in material))
                # Both directions catch exact recycled cuts or extensions across command boundaries.
                if hits or any(clip in programs or clip in accepted for clip in material_clips(core)) or core in new_clips or core in accepted:
                    refused.append(dict(cell=[n, depth, planned], issue_rest_h=rest, candidate_index=rank,
                                        reason="recorded_or_already_selected_operation_or_exact_clip",
                                        commands=commands, between_rated_h=between,
                                        old_cases=sorted({key for item in hits for key in programs[item]["cases"]})))
                    continue
                start = rank + 1
                break
            else:
                raise ValueError(f"No independent candidate in {n}/{depth}/{planned}/{rest}")
            group = f"P205{len(mothers)+1:02d}"
            assert group not in groups_old
            spec = None if planned == "rated" else FUTURES[variable_index % len(FUTURES)]
            if spec is not None:
                variable_index += 1
            returned, future = make_future(spec)
            evidence = dict(group=group, cell=[n, ("shallow","deep")[depth], planned],
                            candidate_index=rank, commands=commands, between_rated_h=between,
                            recovery_to_issue_h=rest, future_template=spec, post_issue_return_h=returned,
                            mother_program=core, mother_program_sha256=digest_bytes(pack(core)),
                            extraction_source="new_from_frozen_rated_equilibrium",
                            historic_id_matches=[], historic_operation_matches=[],
                            independent_group_matches=[])
            group_rows = [case_row(evidence, layout, pre, future, returned) for layout in ("L0", "L1")]
            for row in group_rows:
                assert row["case"] not in cases_old
                row["nominal_noise_case_key"] = row["case"]
                # Use the frozen function's stable case key; no new noise or randomized dropout is added.
                from_case = command_trace(row["profile"], row["issue_h"])
                assert from_case == core
            assert group_rows[0]["profile"] == group_rows[1]["profile"]
            assert group_rows[0]["observation_h"] == group_rows[1]["observation_h"]
            mothers.append(evidence)
            rows.extend(group_rows)
            accepted[core] = group
            new_clips.update(material_clips(core))

    assert len(mothers) == 32 and len(rows) == 64
    assert Counter(r["layout"] for r in rows) == {"L0": 32, "L1": 32}
    assert set(Counter(tuple(m["cell"]) for m in mothers).values()) == {4}
    assert Counter(m["cell"][2] for m in mothers) == {"rated": 16, "varying": 16}
    assert len({r["case"] for r in rows}) == 64 and len({row["group"] for row in rows}) == 32
    split = dict(stage=205, status="prospective_profiles_frozen", methods=METHODS, seed=SEED,
                 aggregation_seed=AGGREGATION_SEED, primary_count=64, mother_count=32,
                 protocol_md_sha256=digest_bytes((R.parent / "docs/205_L0L1独立长窗验证协议.md").read_bytes()),
                 history_catalog_sha256=digest_bytes((HERE / "history_catalog205.json").read_bytes()),
                 historical_counts=dict(cases=len(cases_old), canonical_operations=len(programs),
                                        mother_and_family_identifiers=len(groups_old)),
                 rejected_candidates=refused, mothers=mothers, cases=rows)
    freeze_file(HERE / "split205.json", split)
    print(f"32 mothers, 64 valid cases; {len(cases_old)} historical cases and "
          f"{len(programs)} old programmes checked, {len(refused)} candidates excluded.")


if __name__ == "__main__":
    plan()
