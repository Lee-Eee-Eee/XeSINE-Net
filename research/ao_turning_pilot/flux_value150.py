"""Ablate all local thermal-flux readings in the frozen observer on the 52 registered windows."""
import json

import numpy as np
import torch

from acceptance147 import read, request_for
from contrast144 import checked_path
from flux_scores150 import DATA, FLUX_KEY, HERE, digest, flux_request, forecast, matched_noise


MEASURES = ("issue", "hours_1_12", "at_12h")


def run_forecast(request, expected_count):
    result = forecast(request, physics_only=True)
    assert result["local_observable"] == FLUX_KEY and result["estimator"] == "spatial_gru"
    assert result["propagation"] == "physical"
    assert result["local_readings_per_frame"].sum() == expected_count
    np.testing.assert_array_equal(result["lead_h"], np.arange(13))
    return result["xenon135_atoms_cm3"].reshape(13, 4553) / 1e24


def errors(prediction, truth):
    assert np.all(np.isfinite(prediction)) and prediction.min() > 0
    e = 100. * np.linalg.norm(prediction - truth, axis=1) / np.linalg.norm(truth, axis=1)
    return dict(issue=float(e[0]), hours_1_12=float(e[1:].mean()), at_12h=float(e[-1]))


def summarize(rows):
    groups = sorted({r["group"] for r in rows})
    summaries = {}
    for field in MEASURES:
        by_group = {}
        for group in groups:
            chosen = [r for r in rows if r["group"] == group]
            values = {k:float(np.mean([r[k][field] for r in chosen])) for k in ("with_flux", "masked")}
            by_group[group] = dict(**values, improvement_pp=values["masked"]-values["with_flux"])
        summaries[field] = dict(
            with_flux=float(np.mean([v["with_flux"] for v in by_group.values()])),
            masked=float(np.mean([v["masked"] for v in by_group.values()])),
            improvement_pp=float(np.mean([v["improvement_pp"] for v in by_group.values()])),
            groups_improved=sum(v["improvement_pp"] > 0 for v in by_group.values()),
            windows_improved=sum(r["with_flux"][field] < r["masked"][field] for r in rows),
            by_group=by_group)
    return summaries


def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    archive = {r["case"]:r for r in read("archive_window141.json")["cases"]}
    with np.load(DATA, allow_pickle=False) as d:
        ids = {cid:i for i,cid in enumerate(d["ids"].tolist())}
        thermal, clocks = d["region_flux"], d["time_h"]
    with np.load(HERE / "flux_ridge150.npz", allow_pickle=False) as scan:
        sites = scan["native_indices"]
        names = scan["coordinates"]
    rows = []
    empty_max = 0.
    for item in read("pair_fields144.json")["cases"]:
        cid, group = item["case"], item["group"]
        with np.load(checked_path(cid), allow_pickle=False) as pack:
            i = ids[cid]
            np.testing.assert_array_equal(names, pack["assemblies"])
            np.testing.assert_allclose(clocks[i], pack["history_time_h"], rtol=0, atol=1e-8)
            truth = pack["reference"][:, 1].astype(float)
            base = request_for(archive[cid], pack, np.arange(13))
        measured = matched_noise(cid, thermal[i], sites, sites)
        full = flux_request(base, measured)
        actual = run_forecast(full, 276)
        # Keep all 16 site labels, all 17 time frames and the measured physically positive flux
        # values. The public validity mask makes every scalar unobserved.
        masked_history = dict(full["history"], valid_mask=np.zeros_like(measured, dtype=bool))
        masked = run_forecast(dict(full, history=masked_history), 0)
        # The public JSON encoding of an empty sensor collection is an independent check.
        empty_history = dict(full["history"], assemblies=[], **{FLUX_KEY:[[] for _ in range(17)]})
        empty = run_forecast(dict(full, history=empty_history), 0)
        maximum = float(np.max(np.abs(masked/empty-1)))
        np.testing.assert_allclose(masked, empty, rtol=1e-12, atol=0.)
        empty_max = max(empty_max, maximum)
        rows.append(dict(case=cid, group=group, with_flux=errors(actual, truth), masked=errors(masked, truth)))
    assert len(rows) == 52 and len({r["group"] for r in rows}) == 16
    out = dict(protocol="Frozen spatial GRU with the same public load, boron, positions, time history and future "
               "load plan. Compare 276 simulated noisy group-2 flux observations with all observations marked "
               "unavailable. Both modes use only the frozen physical propagation and 13 hourly native Xe fields. "
               "Per-time score is 100 * norm(pred-truth) / norm(truth); average inside windows, within groups, "
               "and then over the 16 groups. The separately encoded empty position collection produces the same forecast.",
               windows=len(rows), groups=16, zero_reading_max_relative_mismatch=empty_max,
               summary=summarize(rows), cases=rows,
               source_sha256={p.name:digest(p) for p in
                     (DATA, HERE/"flux_fit150.json", HERE/"forecast150.py", HERE/"flux_scores150.py",
                      HERE/"acceptance147.py", HERE/"pair_fields144.json", HERE/"archive_window141.json",
                      HERE/"flux_value150.py")})
    dest = HERE/"flux_value150.json"
    temp = dest.with_suffix(".partial")
    temp.write_text(json.dumps(out, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    temp.replace(dest)
    print({k:{a:b for a,b in v.items() if a!="by_group"} for k,v in out["summary"].items()})


if __name__ == "__main__":
    main()

