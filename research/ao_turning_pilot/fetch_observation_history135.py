"""Read the pre-forecast detector inputs from the original N02_L2 history."""
import argparse
from pathlib import Path
import subprocess
import tempfile


DEFAULT = Path(tempfile.gettempdir()) / "xesine_observation_history135.npz"
REMOTE = """
import hashlib
import io
import json
import sys
from pathlib import Path
import numpy as np

status = Path('/home/researcher/rep900_expand104/status/N02_L2.json')
run = Path(json.loads(status.read_bytes())['run_directory'])
states = json.loads((run / 'states.json').read_bytes())
selected = {}
for row in states:
    if 19 <= row['time_h'] <= 27:
        selected[row['time_h']] = row
power, boron, paths, hashes, phases = [], [], [], [], []
for time_h, row in sorted(selected.items()):
    path = run / row['snapshot']
    raw = path.read_bytes()
    with np.load(io.BytesIO(raw), allow_pickle=False) as fields:
        field = fields['power']
        cb = fields['cb'].item()
    np.testing.assert_allclose(field.sum(), row['power_sum_kW'], rtol=1e-9)
    np.testing.assert_allclose(cb, row['cb_ppm'], rtol=1e-9)
    power.append(field)
    boron.append(cb)
    paths.append(str(path))
    hashes.append(hashlib.sha256(raw).hexdigest())
    phases.append(row['phase'])
assert hashes[-1] == 'a7a365ec4b6dd1da6cb096e27b04d1ac648a31200bc353a6ae89a6de60790eaf'
archive = io.BytesIO()
np.savez_compressed(archive, time_h=sorted(selected), power=power, boron=boron,
                    snapshot=paths, sha256=hashes, phase=phases)
sys.stdout.buffer.write(archive.getvalue())
"""


def fetch(target, host):
    data = subprocess.run(
        ["ssh", "-T", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", host, "python3 -"],
        input=REMOTE.encode(), stdout=subprocess.PIPE, check=True,
    ).stdout
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as spool:
        spool.write(data)
        partial = Path(spool.name)
    try:
        partial.replace(target)
    finally:
        partial.unlink(missing_ok=True)
    print(target)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=DEFAULT)
    cli.add_argument("--host", default="grid")
    args = cli.parse_args()
    fetch(args.out, args.host)
