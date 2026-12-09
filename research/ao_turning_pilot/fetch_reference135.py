"""Fetch the 73 audited, hourly N02_L2 zero-control reference fields over SSH."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np


PROJECT = Path(__file__).resolve().parents[2]
AUDIT = PROJECT / "research/xenon3d131/review_complete137/live_review136.json"
DEFAULT = Path(tempfile.gettempdir()) / "xesine_native_ref135.npz"
EXTRACT = """
import hashlib
import io
import json
import sys
from pathlib import Path
import numpy as np

rows = json.loads(ROWS)
case = json.loads(Path("/home/researcher/rep900_expand104/status/N02_L2.json").read_bytes())
original_start = Path(case["run_directory"]) / "state_0095.npz"
assert hashlib.sha256(original_start.read_bytes()).hexdigest() == rows[0]["sha256"]
ix, power = [], []
for row in rows:
    path = Path(row["snapshot"])
    raw = path.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == row["sha256"], path
    with np.load(io.BytesIO(raw), allow_pickle=False) as snapshot:
        ix.append(snapshot["ix"])
        power.append(snapshot["power"])
archive = io.BytesIO()
np.savez_compressed(
    archive, time_h=[row["elapsed_h"] for row in rows], ix=np.stack(ix),
    power=np.stack(power), sha256=[row["sha256"] for row in rows],
)
sys.stdout.buffer.write(archive.getvalue())
"""


def fetch_zero_reference(target=DEFAULT, host="grid"):
    """Validate all upstream digests and the audited powers and concentrations."""
    audit = json.loads(AUDIT.read_bytes())["modes"]["zero"]
    rows = audit["rows"]
    assert audit["progress"]["state"] == "completed" and len(rows) == 73
    assert all(row["elapsed_h"] == n and row["time_h"] == 27 + n for n, row in enumerate(rows))
    prefix = "/home/researcher/rep900_xenon3d131/runner_zero_"
    assert all(row["snapshot"].startswith(prefix) for row in rows)
    spec = [{key: row[key] for key in ("snapshot", "sha256", "elapsed_h")} for row in rows]
    code = "ROWS = " + repr(json.dumps(spec)) + "\n" + EXTRACT
    binary = subprocess.run(
        ["ssh", "-T", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", host, "python3 -"],
        input=code.encode(), stdout=subprocess.PIPE, check=True,
    ).stdout
    with np.load(io.BytesIO(binary), allow_pickle=False) as fields:
        np.testing.assert_array_equal(fields["time_h"], np.arange(73))
        np.testing.assert_array_equal(fields["sha256"], [r["sha256"] for r in rows])
        ix, power = fields["ix"], fields["power"]
        assert ix.shape == (73, 2, 4553) and power.shape == (73, 4553)
        assert np.isfinite(ix).all() and (ix > 0).all()
        assert np.isfinite(power).all() and (power > 0).all()
        for species, key in enumerate(("iodine_mean", "xenon_mean")):
            means = [row[key] for row in rows]
            np.testing.assert_allclose(ix[:, species].mean(-1), means, rtol=5e-7, atol=0)
        total_mw = [row["power_mw"] for row in rows]
        np.testing.assert_allclose(power.sum(-1) / 1000, total_mw, rtol=5e-7, atol=0)
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as spool:
        spool.write(binary)
        partial = Path(spool.name)
    try:
        os.replace(partial, target)
    finally:
        partial.unlink(missing_ok=True)
    print(f"{target}  {len(binary)} bytes  sha256={hashlib.sha256(binary).hexdigest()}")
    return target


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=DEFAULT)
    cli.add_argument("--host", default="grid")
    args = cli.parse_args()
    fetch_zero_reference(args.out, args.host)
