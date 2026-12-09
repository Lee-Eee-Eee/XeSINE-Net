"""Shared CPU admission for the XeSINE-Net jobs on GRID."""

import argparse
from base64 import b64encode
from contextlib import contextmanager
import json
import os
from pathlib import Path
import subprocess


POLICY_DIR = "rep900_project_resources"
POLICY_SCHEMA = "xesine-grid-cpu-admission-v1"
UPPER_LIMIT = 128
PROJECT_PREFIXES = ("rep900_", "rep900-", "xesine_", "xesine-", "xenon_", "xenon-")
LOGIN_SERVICES = {"systemd", "(sd-pam)", "sshd-session"}


def read_limit(home):
    policy = json.loads((home / POLICY_DIR / "cpu_limit.json").read_bytes())
    limit = policy["max_logical_cpus"]
    if policy["schema"] != POLICY_SCHEMA or type(limit) is not int or not 1 <= limit <= UPPER_LIMIT:
        raise RuntimeError("Invalid XeSINE-Net GRID CPU admission policy")
    return limit


def project_path(value, home, cwd=None):
    path = Path(value.split("=", 1)[-1] if value.startswith("--") else value)
    if not path.is_absolute() and cwd is not None and len(path.parts) > 1:
        path = Path(cwd) / path
    if path == home or not path.is_absolute() or not path.is_relative_to(home):
        return False
    folder = path.relative_to(home).parts[0].casefold()
    return folder != POLICY_DIR and folder.startswith(PROJECT_PREFIXES)


def project_processes(home, proc_root):
    for directory in proc_root.iterdir():
        if not directory.name.isdecimal() or int(directory.name) == os.getpid():
            continue
        try:
            if directory.stat().st_uid != os.getuid():
                continue
            fields = dict(line.split(":", 1) for line in (directory / "status").read_text().splitlines())
            if fields["State"].split()[0] in {"Z", "X"}:
                continue
            args = (directory / "cmdline").read_bytes().decode(errors="replace").strip("\0").split("\0")
            if any(project_path(arg, home) for arg in args):
                yield int(directory.name), int(fields["Threads"])
                continue
            try:
                cwd = os.readlink(directory / "cwd")
            except PermissionError:
                # Some login services hide cwd even from the same UID.
                if fields["Name"].strip() not in LOGIN_SERVICES:
                    yield int(directory.name), int(fields["Threads"])
            else:
                if project_path(cwd, home) or any(project_path(arg, home, cwd) for arg in args):
                    yield int(directory.name), int(fields["Threads"])
        except (FileNotFoundError, ProcessLookupError):
            # A process can finish between listing /proc and reading its metadata.
            continue


def resource_status(home=None, proc_root=Path("/proc")):
    home = Path.home() if home is None else Path(home)
    limit = read_limit(home)
    processes = dict(project_processes(home, proc_root))
    active = sum(processes.values())
    return dict(max_logical_cpus=limit, active_threads=active, process_count=len(processes),
                available_threads=max(0, limit - active))


@contextmanager
def cpu_admission(requested_threads, *, home=None, proc_root=Path("/proc")):
    """Check and hold the lock until workers, or reserved worker slots, are live."""
    import fcntl

    if type(requested_threads) is not int or requested_threads < 1:
        raise ValueError("Supply the total number of logical CPU threads requested")
    home = Path.home() if home is None else Path(home)
    with (home / POLICY_DIR / "dispatch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        status = resource_status(home, proc_root)
        if status["active_threads"] + requested_threads > status["max_logical_cpus"]:
            raise RuntimeError(f"XeSINE-Net GRID CPU limit: {status['active_threads']} active + "
                               f"{requested_threads} requested exceeds {status['max_logical_cpus']}")
        yield status


def guarded_message(payload, script, requested_threads):
    """Wrap the frozen solver dispatch body without editing the body itself."""
    header = (
        "import runpy as _runpy\n"
        "from pathlib import Path as _Path\n"
        "_admission = _runpy.run_path(str(_Path.home() / "
        f"{POLICY_DIR!r} / 'admission.py'))['cpu_admission']\n"
        f"PAYLOAD = {payload!r}\n"
        f"with _admission({requested_threads!r}):\n"
        f"    exec(compile({script!r}, 'GRID dispatch', 'exec'), globals())\n"
    )
    return header.encode("ascii")


INSTALL_REMOTE = """
import base64
import fcntl
import json
import os
from pathlib import Path

directory = Path.home() / policy_dir
os.umask(0o077)
directory.mkdir(mode=0o700, exist_ok=True)
with (directory / "dispatch.lock").open("a") as lock:
    fcntl.flock(lock, fcntl.LOCK_EX)
    policy = directory / "cpu_limit.json"
    if policy.exists():
        active = json.loads(policy.read_bytes())
        assert active["schema"] == schema and 1 <= active["max_logical_cpus"] <= limit
    else:
        pending = policy.with_suffix(".tmp")
        pending.write_text(json.dumps(dict(schema=schema, max_logical_cpus=limit))+"\\n", encoding="utf-8")
        pending.replace(policy)
    pending = directory / "admission.tmp"
    pending.write_bytes(base64.b64decode(payload))
    pending.replace(directory / "admission.py")
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--install", action="store_true", help="Install the shared GRID CPU policy")
    action.add_argument("--check", type=int, metavar="THREADS", help="Verify an admission without starting jobs")
    args = parser.parse_args()
    path = f"_Path.home() / {POLICY_DIR!r} / 'admission.py'"
    message = (
        "import runpy as _runpy\nimport json\nfrom pathlib import Path as _Path\n"
        f"_guard = _runpy.run_path(str({path}))\n"
    )
    if args.check is None:
        message += "print(json.dumps(_guard['resource_status']()))\n"
    else:
        message += f"with _guard['cpu_admission']({args.check}):\n    print(json.dumps(_guard['resource_status']()))\n"
    if args.install:
        payload = b64encode(Path(__file__).read_bytes()).decode("ascii")
        message = (f"policy_dir = {POLICY_DIR!r}\nschema = {POLICY_SCHEMA!r}\n"
                   f"limit = {UPPER_LIMIT}\npayload = {payload!r}\n") + INSTALL_REMOTE + message
    ssh = ["ssh", "-T", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", "grid", "python3 -"]
    return subprocess.run(ssh, input=message.encode("ascii"), timeout=30).returncode


if __name__ == "__main__":
    raise SystemExit(main())
