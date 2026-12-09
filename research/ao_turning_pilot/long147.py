"""Score the frozen 147 public forecasts on the 28-hour, full-power S01 recovery."""
import argparse
import hashlib
import inspect
import json
from pathlib import Path
from tempfile import gettempdir

import numpy as np
import torch

from acceptance147 import public_fields
from archive_window141 import schedule_at
from contrast144 import HERE, digest
from forecast147 import forecast
from coverage139 import layer_weights, project
from match_public144 import native_schedule
from noise_replay145 import random_errors


def exact_rows(clock, requested):
    rows = []
    for t in requested:
        hits = np.flatnonzero(np.isclose(clock, t, atol=1e-8, rtol=0))
        if not len(hits):
            raise ValueError(f"Missing native clock {t} h")
        rows.append(int(hits[-1]))  # Right-hand event state, as in the original audit.
    return rows


def prepare(source):
    cid = "S01_L0"
    archive = json.loads((HERE/"archive_window141.json").read_bytes())
    historical = next(r for r in archive["cases"] if r["case"] == cid)
    expected = historical["provenance"]
    paths = dict(manifest=source/"manifest.json", audit=source/"audits"/f"{cid}.json",
                 profile=source/"profiles"/f"{cid}.json", trajectory=source/"exports"/cid/"trajectory.npz")
    for name, path in paths.items():
        assert digest(path) == expected[name+"_sha256"]
    manifest, audit, profile = [json.loads(paths[k].read_bytes()) for k in ("manifest","audit","profile")]
    assert audit["status"] == "passed"
    spec = next(v for v in manifest["cases"] if v["id"] == cid)
    assert spec["loading"] == "L0" and spec["group"] == "S01"
    anchor = float(spec["anchor_h"])
    leads = np.arange(29.)
    observed = anchor+np.arange(-16,1)/2
    assert anchor == 16. and spec["duration_h"] == anchor+leads[-1]
    assert all(cid not in r["cases_by_role"]["fit"]+r["cases_by_role"]["selection"]
               for r in json.loads((HERE/"fixed_cell147.json").read_bytes())["development_start_audit"].values())
    with np.load(HERE/"scan_weights141.npz", allow_pickle=False) as w:
        sites, names, mask = w["native_indices"], w["coordinates"].tolist(), w["mask"]
    with np.load(paths["trajectory"], allow_pickle=False) as native:
        clock = native["time_h"]
        before = exact_rows(clock, observed)
        power = native["power"][before].astype(float)
        boron, load = native["cb_ppm"][before],native["power_mw"][before]/2750.
    assert power.shape == (17,4553) and np.isfinite(power).all() and (power>0).all()
    np.testing.assert_allclose(power.sum(1)/2750000.,load,rtol=0,atol=2e-6)
    local = project(power/power.mean(1,keepdims=True),layer_weights())[:,sites,:]
    measured = np.where(mask[...,None],local*(1.+.0025*random_errors(cid,0,sites)),np.nan)
    assert np.isfinite(measured).sum() == 276
    plan = native_schedule(profile,anchor,0,28)
    assert plan == [[0.,28.,1.]]
    req = dict(layout=0,case_id=cid,estimator="spatial_gru",query_h=leads.tolist(),
               plan=dict(segments=plan,terminal_load_fraction=schedule_at(profile,anchor+28)),
               history=dict(time_h=observed,boron_ppm=boron,load_fraction=load,
                            assemblies=names,regional_power=measured))
    return req, paths, manifest, before, mask


def reference(req, paths):
    anchor = req["history"]["time_h"][-1]
    with np.load(paths["trajectory"], allow_pickle=False) as native:
        after = exact_rows(native["time_h"],anchor+np.asarray(req["query_h"]))
        q = native["power"][after].astype(float)
        truth = np.concatenate((native["ix"][after],(q/q.mean(1,keepdims=True))[:,None,:]),axis=1)
    return truth, after


def unrestricted(req):
    modes = dict(spatial_cfc=dict(physics_only=False),spatial_physics=dict(physics_only=True),
                 fixed_physics=dict(physics_only=True,fixed_scan_ridge=True),
                 fixed_cfc=dict(physics_only=False,fixed_scan_cfc=True))
    if "extrapolate_cfc" in inspect.signature(forecast).parameters:
        for key in ("spatial_cfc","fixed_cfc"):
            modes[key]["extrapolate_cfc"] = True
    else:
        old = json.loads((HERE/"long147.json").read_bytes())
        assert digest(HERE/"forecast147.py") == old["program_sha256"]["forecast147.py"]
    return {name:public_fields(req,**flags) for name,flags in modes.items()}


def main(source):
    req, paths, manifest, before, mask = prepare(source)
    cid, leads = req["case_id"], np.asarray(req["query_h"])
    observed, measured = req["history"]["time_h"], req["history"]["regional_power"]
    anchor, plan = observed[-1], req["plan"]["segments"]
    predictions = unrestricted(req)
    truth, after = reference(req, paths)
    rows,summary = [],{}
    for name,fields in predictions.items():
        score = 100*np.linalg.norm(fields-truth,axis=-1)/np.linalg.norm(truth,axis=-1)
        summary[name] = {tag:score[sl].mean(0).tolist() for tag,sl in
                         (("h1_12",slice(1,13)),("h13_28",slice(13,29)),("h28",slice(28,29)))}
        rows.append(dict(mode=name,per_lead=score.tolist()))
    result = dict(case=cid,layout=0,anchor_h=anchor,history_times_h=observed.tolist(),lead_h=leads.tolist(),
                  history_native_indices=before,reference_native_indices=after,plan_segments=plan,
                  n_distinct_operating_histories=1,
                  prior_use="Stage 130 recovery development and stage 141 long forecast. No 147 training or selection.",
                  interpretation="Exactly 17 native pre-issue half-hour fields and native boron/thermal power. "
                      "The sensor projection, draw-0 synthetic 0.25% readout error and phase-zero mask "
                      "match the fixed 16-position protocol. Every forecast is computed before opening "
                      "future I/Xe/power for scoring. Training covered the first 12 h. Hours 13 to 28 "
                      "extrapolate on one full-power recovery. S01half_L0 repeats the same history at a "
                      "finer solver step. S01_L1 is absent from the source manifest.",
                  native_manifest_cases=[s["id"] for s in manifest["cases"]],
                  metric_order=["I135_relative_L2_pct","Xe135_relative_L2_pct","power_shape_relative_L2_pct"],
                  summary=summary,cases=rows,
                  source_sha256={k:digest(f) for k,f in paths.items()},
                  program_sha256={k:digest(HERE/k) for k in ("long147.py","forecast147.py","runtime147.py",
                                                             "acceptance147.py","scan_weights141.npz",
                                                             "observer142_L0.pt","rollout_cell146_cfc_14601_L0.pt",
                                                             "fixed_cell147_cfc_14601_L0.pt")},
                  readouts_sha256=hashlib.sha256(measured[mask].tobytes()).hexdigest())
    target = HERE/"long147.json"
    # The original, unrestricted report remains immutable across public-entry updates.
    historical = json.loads(target.read_bytes())
    for old,new in zip(historical["cases"], result["cases"], strict=True):
        assert old["mode"] == new["mode"]
        np.testing.assert_allclose(old["per_lead"],new["per_lead"],atol=2e-11,rtol=1e-11)
    assert historical["source_sha256"] == result["source_sha256"]
    assert historical["readouts_sha256"] == result["readouts_sha256"]
    print(json.dumps(summary,indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root",type=Path,
                        default=Path(gettempdir())/"rep900-S01-L0-audit-recovery-20261119")
    torch.set_num_threads(1)
    main(parser.parse_args().source_root)
