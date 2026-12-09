"""Compare flux- and power-based I/Xe observers on the same archived scan windows."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

from acceptance147 import metrics, read, request_for, summarize
from contrast144 import checked_path
from fit_flux150 import DATA
from forecast150 import FLUX_KEY
from location_transfer143 import matched_noise
from runtime147 import HERE
from subhour_reference146 import NATIVE
from channel_choice137 import digest

sys.path.insert(0, str(HERE.parents[1] / "tools"))
from forecast_xesine import forecast


MODES = {"physical": {"physics_only": True}, "cfc": {},
         "ridge_physical": {"fixed_scan_ridge": True}, "ridge_cfc": {"fixed_scan_cfc": True}}


def fields(request, options):
    product = forecast(request, **options)
    names = ("iodine135_atoms_cm3", "xenon135_atoms_cm3", "power_relative_to_core_mean")
    prediction = np.stack([product[k].reshape(len(request["query_h"]), 4553) for k in names], axis=1)
    prediction[:, :2] /= 1e24
    np.testing.assert_array_equal(product["local_readings_per_frame"].sum(), 276)
    return prediction


def flux_request(power_request, measured):
    history = power_request["history"].copy()
    original = history.pop("regional_power")
    np.testing.assert_array_equal(np.isfinite(original), np.isfinite(measured))
    history[FLUX_KEY] = measured
    return dict(power_request, history=history)


def export_example(request):
    example = json.loads(json.dumps(request, default=lambda a: a.tolist()))
    a = np.asarray(example["history"][FLUX_KEY], dtype=float)
    values = a.astype(object)
    values[~np.isfinite(a)] = None
    example["history"][FLUX_KEY] = values.tolist()
    out = HERE / "examples150" / "N00_L0.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(example, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def score_window(requests, truth, native, times, archived):
    hourly = np.isclose(times, np.round(times), rtol=0, atol=1e-10)
    np.testing.assert_array_equal(times[hourly], np.arange(13))
    np.testing.assert_allclose(native[hourly], truth[:, :2], rtol=1e-7, atol=0)
    timeslots = {"issue": {}, "hourly": {}, "at_12h": {}}
    if (~hourly).any():
        timeslots["noninteger"] = {}
    max_difference = 0.
    for observable, req in requests.items():
        for model, options in MODES.items():
            key = f"{observable}_{model}"
            predicted = fields(req, options)
            timeslots["issue"][key] = metrics(predicted[:1], truth[:1])
            timeslots["at_12h"][key] = metrics(predicted[-1:], truth[-1:])
            timeslots["hourly"][key] = metrics(predicted[hourly][1:], truth[1:])
            if "noninteger" in timeslots:
                timeslots["noninteger"][key] = metrics(predicted[~hourly, :2], native[~hourly])
            if observable == "power":
                for clock in ("hourly", "noninteger"):
                    if clock not in timeslots:
                        continue
                    for name, value in timeslots[clock][key].items():
                        diff = abs(value - archived[clock][model][name])
                        max_difference = max(max_difference, diff)
    if max_difference > 1e-10:
        raise AssertionError(f"Legacy power replay diverged from release 147 by {max_difference}")
    return timeslots, max_difference


def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    archive = {r["case"]: r for r in read("archive_window141.json")["cases"]}
    baseline = {r["case"]: r for r in read("acceptance147.json")["cases"]}
    with np.load(HERE/"flux_ridge150.npz", allow_pickle=False) as model:
        sites, names = model["native_indices"], model["coordinates"]
    with np.load(DATA, allow_pickle=False) as dataset:
        index = {name: i for i, name in enumerate(dataset["ids"].tolist())}
        history = {k:dataset[k] for k in ("region_flux", "time_h", "load_fraction", "raw_sha256")}
    windows = []
    parity = 0.
    for item in read("pair_fields144.json")["cases"]:
        cid = item["case"]
        row, i = archive[cid], index[cid]
        with np.load(checked_path(cid), allow_pickle=False) as pack, np.load(NATIVE/f"{cid}.npz", allow_pickle=False) as ref:
            assert str(history["raw_sha256"][i]) == str(ref["source_sha256"]) == row["provenance"]["trajectory_sha256"]
            np.testing.assert_array_equal(names, pack["assemblies"])
            np.testing.assert_allclose(history["time_h"][i], pack["history_time_h"], rtol=0, atol=1e-6)
            np.testing.assert_allclose(history["load_fraction"][i], pack["history_load"], rtol=0, atol=2e-6)
            truth, native, times = pack["reference"], ref["ix"].astype(float), ref["time_h"]
            old_request = request_for(row, pack, times)
            new_request = flux_request(old_request, matched_noise(cid, history["region_flux"][i], sites, sites))
            if cid == "N00_L0":
                export_example(new_request)
            scores, difference = score_window(dict(power=old_request, flux=new_request), truth, native, times,
                                               baseline[cid])
            parity = max(difference, parity)
            windows.append(dict(case=cid, group=row["group"], layout=row["layout"],
                                query_h=times.tolist(), **scores))
    totals = {stage:summarize(windows, stage) for stage in ("issue", "hourly", "at_12h", "noninteger")}
    assert (totals["hourly"]["windows"], totals["hourly"]["groups"]) == (52, 16)
    assert (totals["noninteger"]["windows"], totals["noninteger"]["groups"]) == (12, 6)
    deps = [Path(__file__), DATA, HERE/"flux_fit150.json", HERE/"forecast150.py", HERE/"forecast147.py",
            HERE/"runtime147.py", HERE/"acceptance147.json", HERE/"archive_window141.json", HERE/"pair_fields144.json"]
    report = dict(protocol="For 52 archived held-loading windows, substitute only the observed local variable "
                  "and its training/normalization. Release 147's spatial and fixed-scan observers are refitted "
                  "with unchanged hyperparameters. 16 registered sites, 17 half-hour frames, original relative "
                  "0.25% noise draws for 276 acquired samples. Public boron/load, future load plan, forecast "
                  "clock, physical closure, all CfC weights and scoring truth are shared. Scores are 100*L2 "
                  "field error divided by reference L2. Average frames, then windows within each history group, "
                  "then groups equally. At 12 h all 52 windows have reference fields.",
                  legacy_max_score_difference=parity, summary=totals, cases=windows,
                  source_sha256={p.name:digest(p) for p in deps})
    dest = HERE/"flux_scores150.json"
    tmp = dest.with_suffix(".partial")
    tmp.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)+"\n", encoding="utf8")
    tmp.replace(dest)
    print(json.dumps({s:{m:r["group_equal"]["Xe_pct"] for m,r in a["methods"].items()}
                      for s,a in totals.items()}, indent=2))


if __name__ == "__main__":
    main()
