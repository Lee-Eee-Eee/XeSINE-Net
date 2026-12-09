"""Read pre-existing static flux responses and pre-issue state labels for the 157 replay."""
import hashlib
import inspect
import io
import json
from pathlib import Path
import subprocess

import numpy as np

from contrast144 import digest
from flux_data150 import project
from fit_flux150 import DATA, HERE, SEQUENCE


OUTPUT = HERE / "assimilation_archive157.npz"
RECEIPT = HERE / "assimilation_archive157.json"


def archived_arrays(request):
    base = Path("/home/researcher/rep900_sensor_physics137")
    path = base / "native138" / "plan138.json"
    raw_plan = path.read_bytes()
    plan_hash = hashlib.sha256(raw_plan).hexdigest()
    plan = json.loads(raw_plan)
    assert plan["basis_sha256"] == request["bases"]
    snapshots = []
    arrays = {}
    for job in plan["jobs"]:
        ident = job["id"]
        rec = json.loads(path.with_name(ident + ".json").read_bytes())
        assert rec["state"] == "completed" and rec["job"] == job and rec["plan_sha256"] == plan_hash
        assert rec["script_sha256"] == plan["probe_sha256"]
        source = Path(rec["snapshot"])
        raw = source.read_bytes()
        h = hashlib.sha256(raw).hexdigest()
        assert h == rec["snapshot_sha256"]
        with np.load(io.BytesIO(raw), allow_pickle=False) as field:
            thermal = field["flux"][:, 1]
            assert thermal.shape == (4553,) and np.isfinite(thermal).all() and (thermal > 0).all()
            arrays[ident] = project(thermal, request["bands"], request["band_weights"])[request["sites"]]
        snapshots.append(dict(id=ident, sha256=h))
    assert len(snapshots) == 153
    for held in (0, 1):
        prefix = f"L{held}_"
        datafile = base / "prepared137" / f"data_L{held}.npz"
        ids = request["folds"][str(held)]
        with np.load(datafile, allow_pickle=False) as data:
            selected = np.r_[data["fit"], data["selection"]]
            assert data["ids"][selected].tolist() == ids
            coeff = data["coeff"][selected, :17].astype(float)
            assert coeff.shape == (80, 17, 12) and np.isfinite(coeff).all()
            arrays[prefix+"ids"] = data["ids"][selected]
            arrays[prefix+"start_coeff"] = coeff[:, 0]
            arrays[prefix+"issue_coeff"] = coeff[:, -1]
            arrays[prefix+"history_clock"] = data["history_time"][selected].astype(float)
            arrays[prefix+"history_power"] = data["history"][selected, :,10].astype(float)
        source = hashlib.sha256()
        with datafile.open("rb") as stream:
            for chunk in iter(lambda: stream.read(4 << 20), b""):
                source.update(chunk)
        arrays[prefix+"prepared_labels_sha256"] = np.asarray(source.hexdigest())
    arrays["native_plan_sha256"] = np.asarray(plan_hash)
    arrays["native_snapshot_sources"] = np.asarray(json.dumps(snapshots, sort_keys=True))
    out = io.BytesIO()
    np.savez_compressed(out, **arrays)
    return out.getvalue()


def verify(request):
    with np.load(OUTPUT, allow_pickle=False) as data, np.load(DATA, allow_pickle=False) as flux:
        lookup = {cid: i for i, cid in enumerate(flux["ids"])}
        sources = json.loads(data["native_snapshot_sources"].item())
        assert len(sources) == len({r["id"] for r in sources}) == 153
        for row in sources:
            got = data[row["id"]]
            assert got.shape == (16, 3) and np.isfinite(got).all() and (got>0).all()
        prepared = {}
        for held in (0, 1):
            prefix = f"L{held}_"
            ids = request["folds"][str(held)]
            np.testing.assert_array_equal(data[prefix+"ids"], ids)
            rows = [lookup[cid] for cid in ids]
            clock = data[prefix+"history_clock"]
            np.testing.assert_allclose(clock-clock[:, -1:], flux["time_h"][rows]-flux["time_h"][rows,-1:],
                                       atol=1e-7, rtol=0)
            np.testing.assert_allclose(data[prefix+"history_power"], flux["load_fraction"][rows], atol=2e-6, rtol=0)
            prepared[str(held)] = data[prefix+"prepared_labels_sha256"].item()
        return dict(archive_sha256=digest(OUTPUT), stage138_plan_sha256=data["native_plan_sha256"].item(),
                    stage138_snapshots=sources, stage137_prepared_labels_sha256=prepared,
                    inventory_bases_sha256=request["bases"])


def main():
    with np.load(HERE/"flux_ridge150.npz", allow_pickle=False) as reg:
        sites = reg["native_indices"].tolist()
    spec = json.loads((HERE/"flux_data150.json").read_bytes())
    folds = {}
    for held in (0, 1):
        with np.load(SEQUENCE/f"L{held}"/"training_data.npz", allow_pickle=False) as old:
            folds[str(held)] = old["ids"][np.r_[old["fit"],old["selection"]]].tolist()
    request = dict(sites=sites, bands=spec["band_layers_1based"], band_weights=spec["band_weights"], folds=folds,
                   bases={str(h):digest(SEQUENCE/f"L{h}"/"artifacts.npz") for h in (0,1)})
    if not OUTPUT.is_file():
        source = "import json, hashlib, io, sys\nfrom pathlib import Path\nimport numpy as np\n"
        source += inspect.getsource(project) + "\n" + inspect.getsource(archived_arrays)
        source += "\nsys.stdout.buffer.write(archived_arrays(" + repr(request) + "))\n"
        got = subprocess.run(["ssh","-T","-o","BatchMode=yes","-o","ConnectTimeout=8","grid","python3 -"],
                             input=source.encode("utf8"), stdout=subprocess.PIPE, check=True)
        with np.load(io.BytesIO(got.stdout), allow_pickle=False) as f:
            assert len(f.files) == 167
        pending = OUTPUT.with_suffix(".partial")
        pending.write_bytes(got.stdout)
        pending.replace(OUTPUT)
    info = verify(request)
    info["source_sha256"] = {p.name:digest(p) for p in (Path(__file__), DATA, HERE/"flux_data150.json",
                                                         HERE/"flux_ridge150.npz")}
    text = json.dumps(info, indent=2, allow_nan=False) + "\n"
    RECEIPT.write_text(text, encoding="utf8")
    print(OUTPUT.name, OUTPUT.stat().st_size, len(info["stage138_snapshots"]), info["archive_sha256"])


if __name__ == "__main__":
    main()
