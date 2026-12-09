"""Export sealed issue packets before accepting a receipt for reference release."""

from argparse import ArgumentParser
from hashlib import file_digest
from pathlib import Path
import json
import subprocess
import sys

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parent
SPLIT = HERE / "split184.json"
PRIOR = RESEARCH / "holdout171/archive171.py"
sys.path.insert(0, str(RESEARCH / "xenon_split162"))
from dispatch162 import replace_checked

PREVIEW_CLOCK = '''def planned_times(frozen):
    issue = frozen["issue_h"]
    clock = 0.
    future = set()
    for segment in frozen["profile"]["segments"]:
        dt = segment["dt_h"]
        for j in range(1, round(segment["hours"]/dt)+1):
            lead = clock + j*dt - issue
            if lead >= 0.:
                future.add(lead)
        clock += segment["hours"]
    assert min(future) == 0. and max(future) == 72.
    return np.array(sorted(future))


def observation_rows(run, spec):
    """Resolve issue-only state snapshots without reading future arrays."""
    expected = set(spec["observation_times_h"])
    preissue = {row["study_time_h"]: row for row in read(run / "states.json")
                if row["study_time_h"] in expected}
    assert preissue.keys() == expected, "Wait for all issue observations to be written"
    return [preissue[time] for time in spec["observation_times_h"]], FROZEN_OBSERVATION_CLOCK


'''


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def bundle_code(split_sha):
    source = PRIOR.read_text(encoding="utf-8-sig").split('\ndef main():', 1)[0]
    start = source.index("LOCKED = {")
    end = source.index("FROZEN_OBSERVATION_CLOCK", start)
    source = source[:start] + f"LOCKED = {{184: {split_sha!r}}}\n" + source[end:]
    source = replace_checked(source, [
        ("def verify_run(home, stage, frozen):", "def verify_run(home, stage, frozen, before):"),
        ('    assert status["status"] == "native_complete_pending_audit" and status["last_step_phase"] == "end_step"\n'
         '    assert status["issue_h"] == spec["anchor_h"] and status["end_h"] == status["last_time_h"] == spec["duration_h"]\n'
         '    assert status["accepted_steps"] == status["planned_steps"] == spec["native_steps"]\n'
         '    assert status["field_closures"] == spec["expected_field_closures"]',
         '    assert status["issue_h"] == spec["anchor_h"] and status["end_h"] == spec["duration_h"]\n'
         '    assert status["planned_steps"] == spec["native_steps"]\n'
         '    if before:\n'
         '        assert status["status"] in ("running", "native_complete_pending_audit")\n'
         '        assert status["last_time_h"] >= spec["anchor_h"], "Wait until the issue state is written"\n'
         '    else:\n'
         '        assert status["status"] == "native_complete_pending_audit" and status["last_step_phase"] == "end_step"\n'
         '        assert status["last_time_h"] == spec["duration_h"]\n'
         '        assert status["accepted_steps"] == spec["native_steps"]\n'
         '        assert status["field_closures"] == spec["expected_field_closures"]'),
        ('def output_frames(run, spec):', PREVIEW_CLOCK + 'def output_frames(run, spec):'),
        ('    run, spec, profile, status = verify_run(home, stage, frozen)\n'
         '    latest, clock = output_frames(run, spec)\n'
         '    before = config["phase"] == "observations"\n'
         '    if before:\n'
         '        rows, frame_clock = [row for row, t in zip(latest, clock, strict=True) if t <= 0.], clock[clock <= 0.]',
         '    before = config["phase"] == "observations"\n'
         '    run, spec, profile, status = verify_run(home, stage, frozen, before)\n'
         '    future = planned_times(frozen)\n'
         '    if before:\n'
         '        rows, frame_clock = observation_rows(run, spec)\n'
         '        clock = frame_clock'),
        ('        rows, frame_clock = latest, clock',
         '        rows, clock = output_frames(run, spec)\n'
         '        np.testing.assert_array_equal(clock[clock >= 0.], future)\n'
         '        frame_clock = clock'),
        ('clock_h=clock.tolist(), future_time_h=clock[clock >= 0.].tolist(),',
         'clock_h=clock.tolist(), future_time_h=future.tolist(),\n'
         '                 numerical_role=frozen["numerical_role"], reference_for=frozen["reference_for"],'),
        ('            if row["role"] == "test":\n                assert row["case"] not in observed',
         '            if row["role"] == "test" and (config["phase"] == "references"\n'
         '                    or row["numerical_role"] == "primary"):\n'
         '                assert row["case"] not in observed'),
        ('    assert len(observed) == 16 and set(observed) == set(config["case_ids"])',
         '    assert len(observed) == (16 if config["phase"] == "observations" else 20)\n'
         '    assert set(observed) == set(config["case_ids"])'),
        ('            legacy_auditor_sha256=config["legacy_auditor_sha256"], case_ids=sorted(observed),',
         '            legacy_auditor_sha256=config["legacy_auditor_sha256"], case_ids=sorted(observed),\n'
         '            locked_split_sha256=LOCKED[184],'),
        ('            if earlier is not None:\n'
         '                prev = earlier["cases"][case]\n'
         '                for key in ("source_status_sha256", "source_profile_sha256", "source_states_sha256", "clock_h"):',
         '            if (proof["numerical_role"], proof["reference_for"]) != (frozen["numerical_role"], frozen["reference_for"]):\n'
         '                raise ValueError(f"Numerical reference identity differs: {case}")\n'
         '            if earlier is not None and case in earlier["cases"]:\n'
         '                prev = earlier["cases"][case]\n'
         '                np.testing.assert_array_equal(prev["clock_h"], proof["clock_h"][:17])\n'
         '                for key in ("source_profile_sha256", "future_time_h"):'),
    ])
    return source.replace("xesine-holdout171-v1", "xesine-holdout184-v1")


def inputs(args, split_sha):
    protocol = json.loads(args.protocol_lock.read_bytes())
    protocol_sha = digest(args.protocol_lock)
    split = json.loads(SPLIT.read_bytes())
    rows = {r["case"]: (184, r) for r in split["cases"]}
    primary = {case: item for case, item in rows.items() if item[1]["numerical_role"] == "primary"}
    acknowledged_split = protocol.get("locked_split_sha256", protocol.get("split_sha256"))
    if sorted(protocol["case_ids"]) != sorted(primary) or acknowledged_split != split_sha:
        raise ValueError("Model and scoring protocol must bind the exact prospective split")
    return protocol_sha, rows, primary


def run(args):
    split_sha = digest(SPLIT)
    protocol_sha, rows, primary = inputs(args, split_sha)
    members = primary if args.phase == "observations" else rows
    context = {"__file__": str(__file__)}
    source = bundle_code(split_sha)
    exec(compile(source, "archive184 transport", "exec"), context)
    config = dict(phase=args.phase, case_ids=sorted(members), protocol_sha256=protocol_sha,
                  legacy_auditor_sha256=digest(RESEARCH / "modular164/qualify_native164.py"))
    hashes = {}
    preceding = None
    if args.phase == "references":
        if any(path is None for path in (args.observations, args.predictions, args.prediction_receipt)):
            raise ValueError("Reference release requires observations and a frozen prediction receipt")
        receipt = json.loads(args.prediction_receipt.read_bytes())
        hashes = dict(observations_sha256=digest(args.observations), prediction_sha256=digest(args.predictions),
                      prediction_receipt_sha256=digest(args.prediction_receipt))
        if (receipt["phase"] != "forecasts_frozen" or receipt["protocol_sha256"] != protocol_sha
                or sorted(receipt["case_ids"]) != sorted(primary)
                or any(receipt[key] != hashes[key] for key in ("observations_sha256", "prediction_sha256"))):
            raise ValueError("Prediction receipt failed the exact model protocol and archive binding")
        preceding = context["verify_bundle"](args.observations, "observations", protocol_sha, primary)
        if preceding["locked_split_sha256"] != split_sha:
            raise ValueError("Observation archive split digest differs")
        config.update(hashes)
    elif any(path is not None for path in (args.observations, args.predictions, args.prediction_receipt)):
        raise ValueError("Observation export accepts no reference-release arguments")
    if args.check:
        print(f"Validated {args.phase} transport with {len(members)} locked members")
        return
    if args.out.exists():
        raise FileExistsError(args.out)
    temporary = args.out.with_suffix(args.out.suffix + ".part")
    script = source + "\nremote_entry(" + repr(config) + ")\n"
    command = ["ssh", "-T", "-o", "BatchMode=yes", "-o", "ConnectTimeout=12", "grid",
               "PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -"]
    with temporary.open("xb") as stream:
        try:
            subprocess.run(command, input=script.encode("utf-8"), stdout=stream, check=True, timeout=3600,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except BaseException:
            stream.close()
            temporary.unlink()
            raise
    bundle = context["verify_bundle"](temporary, args.phase, protocol_sha, members, preceding, hashes)
    if bundle["locked_split_sha256"] != split_sha:
        raise ValueError("Output archive did not bind the exact split")
    temporary.rename(args.out)
    print(f"{args.out.name} verified SHA-256 {digest(args.out)}")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--phase", required=True, choices=("observations", "references"))
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--protocol-lock", required=True, type=Path)
    parser.add_argument("--prediction-receipt", type=Path)
    parser.add_argument("--observations", type=Path)
    parser.add_argument("--predictions", type=Path)
    parser.add_argument("--check", action="store_true", help="Verify the immutable transport configuration without contacting GRID")
    run(parser.parse_args())
