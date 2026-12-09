"""Release exactly the frozen issue bundle and guard access to the reference bundle."""
from argparse import ArgumentParser
from pathlib import Path
import json
import subprocess
import sys
from zipfile import ZipFile

sys.dont_write_bytecode = True
from plan205 import HERE, R, SSH, METHODS, digest_bytes, freeze_file, read

sys.path[:0] = [str(R / "diagnostics184"), str(R / "xenon_split162")]
from archive184 import bundle_code, digest
from dispatch162 import replace_checked

SPLIT = HERE / "split205.json"
OBS = HERE / "observations205.zip"
PRED = HERE / "predictions205.zip"
RECEIPT = HERE / "predictions205.json"
REFS = HERE / "references205.zip"
LOCK = HERE / "models205.json"

REMOTE_POLL = """
import json
import time
from pathlib import Path
home = Path.home()
root = home / "rep900_long_xenon205"
manifest = json.loads((root/"manifest.json").read_bytes())
report = {}
for case in manifest["cases"]:
    name = case["id"]
    path = root / name / "tail" / "status.json"
    if path.is_file():
        s = json.loads(path.read_bytes())
        report[name] = {k: s.get(k) for k in ("status", "issue_h", "end_h", "pid",
                       "last_time_h", "accepted_steps", "planned_steps", "exception",
                       "started_unix", "finished_unix")}
        s = report[name]
        if s["status"] == "running" and not Path(f"/proc/{s['pid']}").exists():
            s["status"] = "worker_exited_without_receipt"
    else:
        report[name] = {"status": "starting"}
print(json.dumps(dict(observed_unix=time.time(), cases=report)))
"""


def transport(split_sha):
    src = bundle_code(split_sha)
    src = replace_checked(src, [
        ('assert len(observed) == (16 if config["phase"] == "observations" else 20)',
         'assert len(observed) == 64'),
    ]).replace("rep900_long_xenon184", "rep900_long_xenon205").replace(
        "xesine-holdout184-v1", "xesine-validation205-v1").replace("184: ", "205: ").replace(
        "LOCKED[184]", "LOCKED[205]")
    ctx = {"__file__": str(__file__)}
    exec(compile(src, "archive205 transport", "exec"), ctx)
    return src, ctx


def bind():
    rows = {row["case"]: (205, row) for row in read(SPLIT)["cases"]}
    launch = read(HERE/"launch205.json")
    if set(rows) != {row["case"] for row in launch["runs"]} or launch["roster_sha256"] != digest(SPLIT):
        raise ValueError("Launch receipt is outside the frozen split.")
    lock = read(LOCK)
    if (lock["split_sha256"] != digest(SPLIT) or lock["methods"] != list(METHODS)
            or set(lock["case_ids"]) != set(rows)):
        raise ValueError("Frozen methods do not match the launched roster.")
    for name, check in lock["assets_sha256"].items():
        if digest(R/name) != check:
            raise ValueError(f"Changed frozen asset: {name}")
    return rows, digest(LOCK)


def poll():
    result = subprocess.run([*SSH, "python3 -"], input=REMOTE_POLL.encode(), capture_output=True,
                            check=True, timeout=35)
    stats = json.loads(result.stdout)
    if set(stats["cases"]) != {row["case"] for row in read(SPLIT)["cases"]}:
        raise ValueError("Remote status roster differs.")
    return stats


def prediction_binding():
    receipt = read(RECEIPT)
    hashes = dict(observations_sha256=digest(OBS), prediction_sha256=digest(PRED),
                  prediction_receipt_sha256=digest(RECEIPT))
    if (receipt["phase"] != "forecasts_frozen" or receipt["protocol_sha256"] != digest(LOCK)
            or receipt["methods"] != list(METHODS)
            or receipt["observations_sha256"] != hashes["observations_sha256"]
            or receipt["prediction_sha256"] != hashes["prediction_sha256"]):
        raise ValueError("Blocked reference release without a matching three-method forecast receipt.")
    expected = {row["case"] for row in read(SPLIT)["cases"]}
    if set(receipt["cases"]) != expected:
        raise ValueError("Forecast receipt does not account for all 64 trajectory rows.")
    with ZipFile(PRED) as archive:
        members = {key for row in receipt["cases"].values() for key in row["payloads"]}
        if members != set(archive.namelist()) or archive.testzip() is not None:
            raise ValueError("Prediction archive membership or CRC failed.")
        for case in expected:
            detail = receipt["cases"][case]
            if set(detail["status"]) != set(METHODS):
                raise ValueError(f"Missing frozen method status: {case}")
            for method, state in detail["status"].items():
                key = f"{case}/{method}.npz"
                if state == "ok":
                    if digest_bytes(archive.read(key)) != detail["payloads"].get(key):
                        raise ValueError(f"Changed forecast payload: {key}")
                elif key in detail["payloads"]:
                    raise ValueError(f"Failed forecast had a payload: {key}")
    return hashes


def export(phase, check=False):
    members, lock_sha = bind()
    split_sha = digest(SPLIT)
    src, ctx = transport(split_sha)
    predecessor = None
    hashes = {}
    if phase == "references" and not check:
        hashes = prediction_binding()
        predecessor = ctx["verify_bundle"](OBS, "observations", lock_sha, members)
    elif phase not in ("observations", "references"):
        raise ValueError(phase)
    output = OBS if phase == "observations" else REFS
    if check:
        print(f"Validated sealed {phase} export for {len(members)} trajectory rows.")
        return
    if output.exists():
        return ctx["verify_bundle"](output, phase, lock_sha, members, predecessor, hashes)
    config = dict(phase=phase, protocol_sha256=lock_sha, case_ids=sorted(members),
                  legacy_auditor_sha256=digest(R/"modular164/qualify_native164.py"), **hashes)
    guard = """
import os as _os
import runpy as _runpy
from pathlib import Path as _Path
_home = _Path.home()
_cpu_gate = _runpy.run_path(str(_home/"rep900_project_resources/admission.py"))["cpu_admission"]
with _cpu_gate(1):
    _os.chdir(_home/"rep900_long_xenon205")
"""
    script = guard + src + "\nremote_entry(" + repr(config) + ")\n"
    command = [*SSH, "PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -"]
    temporary = output.with_suffix(".zip.part")
    try:
        with temporary.open("xb") as stream:
            subprocess.run(command, input=script.encode(), stdout=stream, check=True,
                           timeout=(900 if phase == "observations" else 10800))
        result = ctx["verify_bundle"](temporary, phase, lock_sha, members, predecessor, hashes)
        if result["locked_split_sha256"] != split_sha:
            raise ValueError("Bound split differs after archive export.")
        temporary.rename(output)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    print(f"Verified {output.name} for {len(members)} trajectory rows.", flush=True)
    return result


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("status", "observations", "references"))
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.action == "status":
        result = poll()
        from collections import Counter
        print(Counter(row["status"] for row in result["cases"].values()))
        print("Accepted / planned", sum(row.get("accepted_steps") or 0 for row in result["cases"].values()),
              "/", sum(row.get("planned_steps") or 0 for row in result["cases"].values()))
    else:
        export(args.action, args.check)
