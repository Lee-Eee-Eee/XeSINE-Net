"""Project archived DONJON group-2 flux into three virtual sensor bands for XeSINE-Net."""
import argparse
import hashlib
import inspect
import io
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np


HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parent
OUT = HERE / "flux_data150.npz"
REPORT = HERE / "flux_data150.json"
DB = "/home/researcher/rep900_database95_physical_r3"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def archive_request():
    all_ids = set()
    folds = {}
    for held in (0, 1):
        with np.load(RESEARCH / f"sequence_encoder_pilot/input/L{held}/training_data.npz") as data:
            members = {key: data["ids"][data[key]].tolist() for key in ("fit", "selection")}
        assert len(members["fit"]) == 64 and len(members["selection"]) == 16
        folds[str(held)] = members
        all_ids.update(members["fit"] + members["selection"])
    panel = json.loads((HERE / "pair_fields144.json").read_bytes())
    panel_ids = [row["case"] for row in panel["cases"]]
    assert len(set(panel_ids)) == len(panel_ids) == 52
    index = json.loads((HERE / "archive_window141.json").read_bytes())["cases"]
    rows = {row["case"]: row for row in index if row["case"] in panel_ids or row["case"] == "S01_L0"}
    assert set(rows) == set(panel_ids) | {"S01_L0"}
    explicit_sources = {
        cid: (row["provenance"]["source"], row["provenance"]["trajectory_sha256"], row["issue_native_clock_h"])
        for cid, row in rows.items()
    }
    geometry = json.loads((HERE / "sensor_layout148.json").read_bytes())
    return dict(ids=sorted(all_ids | set(rows)), folds=folds, evaluation_ids=panel_ids,
                extra_ids=["S01_L0"], sources=explicit_sources, database=DB,
                bands=geometry["band_layers_1based"], weights=geometry["band_weights"])


def project(field, bands, weights):
    cells = np.asarray(field, dtype=np.float64).reshape(*field.shape[:-1], 29, 157)
    return np.stack([np.einsum("...za,z->...a", cells[..., lo-1:hi, :], weight)
                     for (lo, hi), weight in zip(bands, weights)], axis=-1)


def read_archives(request):
    root = Path(request["database"])
    manifest = (root / "manifest.json").read_bytes()
    specs = {obj["id"]: obj for obj in json.loads(manifest)["cases"]}
    index = json.loads((root / "published_index95.json").read_bytes())
    assert index["manifest_sha256"] == digest(manifest)
    published = {row["id"]: next(f for f in row["exports"] if Path(f["path"]).name == "trajectory.npz")
                 for row in index["histories"]}
    sources = request["sources"]
    bands, weights = request["bands"], request["weights"]
    times, loads, thermal, hashes, layouts = [], [], [], [], []
    for cid in request["ids"]:
        if cid in sources:
            archive, expected_hash, anchor = sources[cid]
        else:
            archive, expected_hash = published[cid]["path"], published[cid]["sha256"]
            anchor = specs[cid]["anchor_h"]
        if cid in published:
            assert expected_hash == published[cid]["sha256"] and anchor == specs[cid]["anchor_h"]
        path = Path(archive)
        raw = path.read_bytes()
        assert digest(raw) == expected_hash
        with np.load(io.BytesIO(raw), allow_pickle=False) as f:
            t = f["time_h"]
            wanted = float(anchor) + np.arange(-16, 1) / 2.
            frames = [np.flatnonzero(np.isclose(t, h, atol=1e-8, rtol=0))[-1] for h in wanted]
            flux = f["flux"]
            assert flux.shape == (len(t), 4553, 2)
            thermal.append(project(flux[frames, :, 1], bands, weights))
            times.append(t[frames])
            loads.append(f["power_mw"][frames] / 2750.)
        layouts.append(int(cid.rsplit("_L", 1)[1]))
        hashes.append(expected_hash)
    equilibrium, equilibrium_hashes = [], []
    for layout in range(3):
        base = root / f"equilibria/L{layout}"
        record = json.loads((base / "result95.json").read_bytes())
        assert record["status"] == "passed"
        eq_raw = (base / "native/equilibrium95.npz").read_bytes()
        with np.load(io.BytesIO(eq_raw), allow_pickle=False) as eq:
            np.testing.assert_allclose(eq["power"].sum(), 2_750_000., rtol=1e-6)
            assert eq["flux"].shape == (4553, 2)
            equilibrium.append(project(eq["flux"][:, 1], bands, weights))
        equilibrium_hashes.append(digest(eq_raw))
    # SAPHYB ENRGS gives the condensed energy boundaries, in descending MeV.
    bounds = []
    for fuel in ("UOX", "MOX"):
        library = root / f"equilibria/L0/native/Saphyb_{fuel}"
        with library.open("rb") as stream:
            for line in stream:
                if line.strip() == b"ENRGS":
                    bounds.append([float(x) for x in next(stream).split()])
                    break
    assert len(bounds) == 2 and len(bounds[0]) == 3
    np.testing.assert_array_equal(bounds[0], bounds[1])
    assert bounds[0][0] > 1 and 0.5 < bounds[0][1] * 1e6 < 2 and 0 < bounds[0][2] < bounds[0][1]
    units = json.loads((root / "exports/F000_L0/trajectory.json").read_bytes())["quantity_units"]["flux"]
    assert units == "neutrons/(cm^2 s)"
    result = io.BytesIO()
    np.savez_compressed(result, ids=request["ids"], layout=layouts, raw_sha256=hashes,
                        region_flux=thermal, equilibrium_flux=equilibrium, time_h=times,
                        load_fraction=loads, equilibrium_sha256=equilibrium_hashes, flux_units=units,
                        group_edges_MeV=bounds[0], manifest_sha256=digest(manifest))
    return result.getvalue()


def verify(raw, request):
    with np.load(io.BytesIO(raw), allow_pickle=False) as f:
        ids = f["ids"].tolist()
        assert ids == request["ids"] and len(set(ids)) == len(ids)
        signals, reference = f["region_flux"], f["equilibrium_flux"]
        assert signals.shape == (len(ids), 17, 157, 3) and reference.shape == (3, 157, 3)
        assert all(np.isfinite(v).all() and v.min() > 0 for v in (signals, reference, f["load_fraction"]))
        np.testing.assert_allclose(np.diff(f["time_h"], axis=1), .5, atol=1e-8, rtol=0)
        loads = f["load_fraction"]
        # The registered public history and this independent native projection must share the load clock.
        for held, members in request["folds"].items():
            with np.load(RESEARCH / f"sequence_encoder_pilot/input/L{held}/training_data.npz") as prior:
                ix = np.r_[prior["fit"], prior["selection"]]
                positions = [ids.index(cid) for cid in prior["ids"][ix].tolist()]
                np.testing.assert_allclose(loads[positions], prior["power"][ix], rtol=0, atol=1e-6)
                np.testing.assert_array_equal(f["layout"][positions], prior["layout"][ix])
        prior = json.loads((HERE / "readout_check146.json").read_bytes())
        hashes, times = f["raw_sha256"], f["time_h"]
        for row in prior["cases"]:
            i = ids.index(row["case"])
            assert hashes[i] == row["native_sha256"]
            np.testing.assert_allclose(times[i], row["hours"], rtol=0, atol=1e-8)
        return dict(unique_trajectories=len(ids), training_folds=request["folds"],
                    evaluation_ids=request["evaluation_ids"], extra_ids=request["extra_ids"],
                    band_layers_1based=request["bands"], band_weights=request["weights"],
                    near_boundary_check="The two original REP900 SAPHYB libraries give identical descending ENRGS.",
                    group_edges_MeV=f["group_edges_MeV"].tolist(), group_1based=2,
                    native_source="FLUX-BUND reshaped with Fortran ordering into (4553, 2)",
                    raw_units=f["flux_units"].item(), data_sha256=digest(raw),
                    eq_file_pattern=DB + "/equilibria/L{layout}/native/equilibrium95.npz",
                    equilibrium_sha256=f["equilibrium_sha256"].tolist(),
                    clock="Last native state at each historical half-hour, including issue; power_mw/2750.",
                    protocol="Clean virtual band flux for sensor selection and training augmentation. The observer reads the scheduled visits only. Both energy groups remain in the original DONJON archives.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="grid")
    args = parser.parse_args()
    request = archive_request()
    src = "\n\n".join(inspect.getsource(fn) for fn in (digest, project, read_archives))
    command = ("import io,json,hashlib,sys\nfrom pathlib import Path\nimport numpy as np\n" + src +
               "\nsys.stdout.buffer.write(read_archives(" + repr(request) + "))\n")
    result = subprocess.run(["ssh", "-T", "-o", "BatchMode=yes", "-o", "ConnectTimeout=12",
                             args.host, "python3 -"], input=command.encode(), capture_output=True)
    if result.returncode:
        raise RuntimeError(result.stderr.decode(errors="replace"))
    report = verify(result.stdout, request)
    with tempfile.NamedTemporaryFile(dir=OUT.parent, suffix=".npz", delete=False) as temp:
        temp.write(result.stdout)
        temporary = Path(temp.name)
    temporary.replace(OUT)
    REPORT.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"{report['unique_trajectories']} trajectories, 3 equilibrium calibrations, {len(result.stdout)} bytes", flush=True)


if __name__ == "__main__":
    main()

