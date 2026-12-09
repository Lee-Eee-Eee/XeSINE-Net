"""Launch the 48 new frozen histories under an isolated GRID run directory."""
import argparse
from base64 import b64encode
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys


HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent / "xenon_split161"
sys.path.insert(0, str(HERE.parents[1] / "tools"))
from grid_cpu_guard import guarded_message

PRIOR_SPLIT_SHA = "d258bedb6bcf6d7e757a777b883954711c666d6ad64e2f0f33e487d26cb23e28"
REMOTE_TEMPLATE_SHA = "afaeac5309fc12b0d6e82d3a6852b123cc45a9923fd9a18217ac179c9e519844"
NATIVE_TEMPLATE_SHA = "2adcfa09a6406eabe132b3a547bc243031fd8eba9fdedf72fd554a3b02c65ff8"
ROLE_COUNTS = {"train_development": 32, "validation": 8, "test": 8}
GROUPS = {f"G{i}" for i in range(44, 92)}


CAPACITY_GATE = """
previous_split = home / "rep900_long_xenon161" / "xenon_split161.json"
assert sha(previous_split.read_bytes()) == PAYLOAD["prior_sha"]
previous = json.loads(previous_split.read_bytes())
assert {c["case"] for c in previous["cases"]}.isdisjoint(c["case"] for c in chosen)
assert {c["group"] for c in previous["cases"]}.isdisjoint(c["group"] for c in chosen)
assert {c["group"] for c in chosen} == set(PAYLOAD["groups"])
assert len({c["case"] for c in chosen}) == len(chosen)
assert not root.exists()
def ticks():
    return [int(v) for v in Path("/proc/stat").read_text().splitlines()[0].split()[1:9]]
begin = ticks()
time.sleep(2)
elapsed = [end - initial for end, initial in zip(ticks(), begin)]
idle = elapsed[3] / sum(elapsed) * len(os.sched_getaffinity(0))
assert idle >= len(chosen), f"Only {idle:.1f} logical CPUs idle at dispatch"
"""


def replace_checked(script, replacements):
    for old, new in replacements:
        assert script.count(old) == 1, old
        script = script.replace(old, new)
    return script


def stage_scripts():
    sys.path.insert(0, str(PREVIOUS))
    from dispatch161 import REMOTE
    assert sha256(REMOTE.encode()).hexdigest() == REMOTE_TEMPLATE_SHA

    remote = replace_checked(REMOTE, [
        ('root = home / "rep900_long_xenon161"', 'root = home / "rep900_long_xenon162"'),
        (f'PAYLOAD["locked_sha"] == "{PRIOR_SPLIT_SHA}"',
         'PAYLOAD["locked_sha"] == PAYLOAD["approved_sha"]'),
        ('chosen = [c for c in locked["cases"] if c["role"] in ("validation", "test")]',
         'chosen = locked["cases"]'),
        ('assert len(chosen) == 12 and sum(c["role"] == "validation" for c in chosen) == 4',
         'assert {role: sum(c["role"] == role for c in chosen) for role in PAYLOAD["roles"]} == PAYLOAD["roles"]'),
        ('assert len({c["group"] for c in chosen}) == 12',
         'assert len(chosen) == len({c["group"] for c in chosen}) == 48'),
        ('os.umask(0o077)', CAPACITY_GATE + '\nos.umask(0o077)'),
        ('root/"xenon_split161.json"', 'root/"xenon_split162.json"'),
        ('root/"native161.py"', 'root/"native162.py"'),
        ('dict(stage=161,', 'dict(stage=162,'),
        ('root/"launch161.tmp"', 'root/"launch162.tmp"'),
        ('root/"launch161.json"', 'root/"launch162.json"'),
    ])
    raw_native = (PREVIOUS / "native161.py").read_bytes()
    assert sha256(raw_native).hexdigest() == NATIVE_TEMPLATE_SHA
    native = replace_checked(raw_native.decode(), [
        ("stage-161", "stage-162"),
        ('ROOT / "xenon_split161.json"', 'ROOT / "xenon_split162.json"'),
        ('case["split"] in ("validation", "test")',
         'case["split"] in ("train_development", "validation", "test")'),
    ])
    compile(native, "native162.py", "exec")
    return remote, native.encode()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("approved_sha", help="SHA-256 of the frozen stage-162 input manifest")
    parser.add_argument("--check", action="store_true", help="Validate the local inputs without contacting GRID")
    args = parser.parse_args()
    split = (HERE / "xenon_split162.json").read_bytes()
    assert sha256(split).hexdigest() == args.approved_sha
    locked = json.loads(split)
    assert locked["prior_split_sha256"] == PRIOR_SPLIT_SHA
    cases = locked["cases"]
    assert {c["group"] for c in cases} == GROUPS
    assert Counter(c["role"] for c in cases) == ROLE_COUNTS
    assert len({c["case"] for c in cases}) == 48
    remote, native = stage_scripts()
    payload = dict(
        split=b64encode(split).decode("ascii"),
        native=b64encode(native).decode("ascii"),
        locked_sha=args.approved_sha,
        approved_sha=args.approved_sha,
        prior_sha=PRIOR_SPLIT_SHA,
        groups=sorted(GROUPS),
        roles=ROLE_COUNTS,
    )
    message = guarded_message(payload, remote, requested_threads=len(cases))
    compile(message, "dispatch162.py[remote]", "exec")
    if args.check:
        print(f"Validated {len(cases)} histories, split SHA-256 {args.approved_sha}")
        return

    receipt = HERE / "launch162.json"
    assert not receipt.exists(), "A local launch receipt already exists"
    call = ["ssh", "-T", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", "grid", "python3 -"]
    result = subprocess.run(call, input=message, capture_output=True, timeout=120)
    if result.returncode:
        raise RuntimeError(result.stderr.decode("utf-8", errors="replace"))
    jobs = json.loads(result.stdout)
    assert len(jobs) == len({r["pid"] for r in jobs}) == 48
    assert {r["case"] for r in jobs} == {r["case"] for r in cases}
    with receipt.open("x", encoding="utf-8") as stream:
        json.dump(jobs, stream, indent=2)
        stream.write("\n")
    print(f"Launched {len(jobs)} GRID jobs, PIDs {min(r['pid'] for r in jobs)}–{max(r['pid'] for r in jobs)}")


if __name__ == "__main__":
    main()
