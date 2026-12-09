"""Project real intra-hour reference states and compare time interpolation on the 144-panel."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import subprocess
import tempfile
import zipfile

import numpy as np
import torch

from archive_window141 import interval_mean, schedule_at
from contrast144 import checked_path
from match_public144 import native_schedule
from scan_start141 import prepare_scan

HERE = Path(__file__).resolve().parent
R = HERE.parent
CACHE = Path(tempfile.gettempdir()) / "xesine_subhour146"
NATIVE = CACHE / "native"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(name):
    return json.loads((HERE / name).read_bytes())


def snapshot(raw, anchor, source_sha256, profile_sha256):
    times = raw["time_h"] - anchor
    selected = np.unique(np.round(times[(times >= -1e-8) & (times <= 12+1e-8)], 8))
    rows = [np.flatnonzero(np.isclose(times, t, atol=1e-8, rtol=0))[-1] for t in selected]
    assert set(range(13)) <= set(selected)
    return dict(time_h=selected, ix=raw["ix"][rows], anchor=anchor, source_sha256=source_sha256,
                profile_sha256=profile_sha256)


def get_raw(ids, expected, archive):
    NATIVE.mkdir(parents=True, exist_ok=True)
    pending = [c for c in ids if not (NATIVE/f"{c}.npz").is_file()]
    fixed = sorted(c for c in pending if c.startswith("F"))
    # Extract labeled states directly on the source host. No simulation is run.
    if fixed:
        import inspect
        remote = """import io,json,zipfile,hashlib,sys
from pathlib import Path
import numpy as np
root=Path('/home/researcher/rep900_database95_physical_r3')
spec={c['id']:c for c in json.loads((root/'manifest.json').read_bytes())['cases']}
"""
        remote += inspect.getsource(snapshot)
        remote += """
buf=io.BytesIO()
with zipfile.ZipFile(buf,'w') as outer:
    for cid,dig in needed.items():
        row=spec[cid]
        raw=(root/'exports'/cid/'trajectory.npz').read_bytes()
        assert hashlib.sha256(raw).hexdigest()==dig
        with np.load(io.BytesIO(raw),allow_pickle=False) as a:
            snap=snapshot(a,float(row['anchor_h']),dig,row['profile_sha256'])
        inner=io.BytesIO()
        np.savez_compressed(inner,**snap)
        outer.writestr(cid+'.npz',inner.getvalue())
sys.stdout.buffer.write(buf.getvalue())
"""
        request = "needed="+repr({c:expected[c] for c in fixed})+"\n"+remote
        result = subprocess.run(["ssh","-T","-o","BatchMode=yes","-o","ConnectTimeout=10","grid","python3 -"],
                                input=request.encode(),capture_output=True,timeout=180)
        if result.returncode:
            raise RuntimeError(result.stderr.decode(errors="replace"))
        with zipfile.ZipFile(io.BytesIO(result.stdout)) as outer:
            assert sorted(outer.namelist()) == sorted(c+".npz" for c in fixed)
            for c in fixed:
                dst = NATIVE/f"{c}.npz"
                tmp=dst.with_suffix(".partial")
                tmp.write_bytes(outer.read(c+".npz"))
                tmp.replace(dst)
    for c in (c for c in pending if c.startswith("N")):
        r=archive[c]
        path=R/"variable_window/input"/c/"trajectory.npz"
        assert sha(path)==expected[c]
        with np.load(path,allow_pickle=False) as a:
            snap=snapshot(a,r["issue_native_clock_h"],expected[c],r["provenance"]["profile_sha256"])
        dst=NATIVE/f"{c}.npz"
        with dst.with_suffix(".partial").open("wb") as out:
            np.savez_compressed(out, **snap)
        dst.with_suffix(".partial").replace(dst)


def profile_path(cid):
    family=cid.rsplit("_L",1)[0]
    if cid.startswith("F"):
        return R/"rep900_database82/profiles"/(family+".json")
    return R/"variable_window/input"/cid/(family+".json")


def prepare():
    source=read("pair_fields144.json")
    archive={r["case"]:r for r in read("archive_window141.json")["cases"]}
    test=source["cases"]
    with np.load(Path(tempfile.gettempdir())/"xesine_coverage139_v1.npz") as covers:
        expected=dict(zip(covers["ids"].tolist(),covers["raw_sha256"].tolist()))
    expected.update({r["case"]:archive[r["case"]]["provenance"]["trajectory_sha256"] for r in test})
    roles={}
    fits={}
    groups={}
    allcases=set()
    for held in (0,1):
        path=R/"sequence_encoder_pilot/input"/f"L{held}"/"training_data.npz"
        with np.load(path) as d:
            byrole={role:d["ids"][d[role]].tolist() for role in ("fit","selection")}
            byrole["test"]=[r["case"] for r in test if r["layout"]==held]
            roles[held]=byrole
            groups.update(dict(zip(d["ids"].tolist(),d["group"].tolist())))
            ix=np.r_[d["fit"],d["selection"]]
            fits[held]=dict(zip(d["ids"][ix].tolist(),d["curr_standardized"][ix]))
            allcases.update(sum(byrole.values(),[]))
    groups.update({r["case"]:r["group"] for r in test})
    get_raw(sorted(allcases),expected,archive)
    cases={}
    foldinfo={}
    cache_sha={}
    for held,byrole in roles.items():
        target={k:[] for k in ("case","role","group","layout","time_h","z","load_end","load_mean")}
        foldinfo[str(held)]={}
        with np.load(R/"sequence_encoder_pilot/input"/f"L{held}"/"artifacts.npz") as art:
            eq,basis,scale=art["eq_ix"],art["basis_ix"],art["coef_scale"]
        for role,ids in byrole.items():
            fine=[]
            plans=set()
            for cid in ids:
                layout=int(cid.rsplit("_L",1)[1])
                path=profile_path(cid)
                cfg=json.loads(path.read_bytes())
                with np.load(NATIVE/f"{cid}.npz",allow_pickle=False) as data:
                    assert str(data["source_sha256"])==expected[cid] and sha(path)==str(data["profile_sha256"])
                    anchor=float(data["anchor"]); t=data["time_h"]; ix=data["ix"].astype(float)
                    log=np.log(ix/eq[layout]);z=np.concatenate([log[:,k]@basis[k] for k in range(2)],axis=-1)/scale
                if role in ("fit","selection"):
                    np.testing.assert_allclose(z[0],fits[held][cid],atol=1e-5,rtol=1e-6)
                end=[schedule_at(cfg,anchor+tt) for tt in t]
                mean=[end[0]]+[interval_mean(cfg,anchor+i,anchor+j) for i,j in zip(t[:-1],t[1:])]
                for key,val in (("case",cid),("role",role),("group",groups[cid]),("layout",layout)):
                    target[key].extend([val]*len(t))
                for key,val in (("time_h",t),("z",z),("load_end",end),("load_mean",mean)):
                    target[key].extend(val)
                frac=t[np.abs(t-np.rint(t))>1e-8]
                if len(frac): fine.append(cid)
                plans.add(json.dumps(native_schedule(cfg,anchor,0,12)))
                cases[cid]=dict(group=groups[cid],layout=layout,anchor=anchor,noninteger_h=frac.tolist(),
                                native_sha256=expected[cid],profile_sha256=sha(path))
            foldinfo[str(held)][role]=dict(windows=len(ids),group_count=len({groups[c] for c in ids}),
                distinct_12h_declared_plans=len(plans),native_noninteger_windows=len(fine),
                native_noninteger_frames=sum(len(cases[c]["noninteger_h"]) for c in fine),
                fine_groups=sorted({groups[c] for c in fine}),fine_ids=fine)
        dst=CACHE/f"L{held}.npz"
        with dst.with_suffix(".partial").open("wb") as f:
            np.savez_compressed(f, **target)
        dst.with_suffix(".partial").replace(dst)
        cache_sha[dst.name]=sha(dst)
        print("Projected fold",held,dst,flush=True)
    return test,archive,cases,foldinfo,cache_sha


def interpolate(hourly, query):
    left = np.floor(query).astype(int)
    w = (query - left)[:, None]
    return (1 - w) * hourly[left] + w * hourly[left + 1]


@torch.inference_mode()
def plan_forecast(model, initial, layout, cfg, anchor, query):
    schedule = native_schedule(cfg, anchor, 0, 12)
    changes = {t for left, right, _ in schedule for t in (left, right)}
    clocks = sorted(changes | set(query) | set(np.arange(0, 12.5, .5)))
    inventory = torch.as_tensor(initial.copy(), dtype=torch.float64)
    xe = {0.: inventory[1].numpy()}
    location = torch.tensor(layout, dtype=torch.long)
    for left, right in zip(clocks[:-1], clocks[1:]):
        power = interval_mean(cfg, anchor + left, anchor + right)
        np.testing.assert_allclose(power, schedule_at(cfg, anchor + (left + right)/2), atol=1e-10)
        p = torch.tensor(power, dtype=torch.float64)
        inventory = model.advance(inventory, p, p, location, right - left)
        xe[right] = inventory[1].numpy()
    return np.stack([xe[t] for t in query]), np.stack([xe[t] for t in range(13)])


def summarize(rows):
    groups = sorted({r["group"] for r in rows})
    keys = rows[0]["mean_xe_rel_pct"]
    return dict(windows=len(rows), independent_history_labels=groups,
                frames=sum(len(r["query_h"]) for r in rows),
                case_mean={k:float(np.mean([r["mean_xe_rel_pct"][k] for r in rows])) for k in keys},
                group_mean={k:float(np.mean([np.mean([r["mean_xe_rel_pct"][k] for r in rows
                             if r["group"]==g]) for g in groups])) for k in keys})


def score(test, archive, cases, foldinfo, cache_sha):
    torch.set_num_threads(1)
    rows = []
    for row in test:
        cid, layout = row["case"], row["layout"]
        meta = cases[cid]
        if not meta["noninteger_h"]:
            continue
        pack_path = checked_path(cid)
        with np.load(NATIVE / f"{cid}.npz") as raw, np.load(pack_path) as pack:
            clocks = raw["time_h"]
            mask = np.abs(clocks - np.rint(clocks)) > 1e-8
            query = clocks[mask]
            truth = raw["ix"].astype(float)
            np.testing.assert_array_equal(clocks[~mask], np.arange(13))
            np.testing.assert_allclose(truth[~mask], pack["reference"][:,:2], rtol=1e-7, atol=0)
            ref_xe = truth[mask,1]
            cfg = json.loads(profile_path(cid).read_bytes())
            anchor = meta["anchor"]
            np.testing.assert_allclose([schedule_at(cfg, anchor + j) for j in range(1,13)],pack["end_load"])
            np.testing.assert_allclose([interval_mean(cfg, anchor+j, anchor+j+1) for j in range(12)],
                                       pack["mean_load"])
            preds = {label+"_hour_interpolation":interpolate(pack[label][:,1],query)
                     for label in ("gru_local","ridge_local","reference")}
            physics = prepare_scan(layout)["physics"]
            refined, hourly = plan_forecast(physics, pack["gru_local"][0,:2],
                                            layout,cfg,anchor,query)
            preds["gru_declared_plan_substep"] = refined
            preds["gru_declared_plan_hour_interpolation"] = interpolate(hourly,query)
            ridge_refined, _ = plan_forecast(physics, pack["ridge_local"][0,:2], layout,cfg,anchor,query)
            preds["ridge_declared_plan_substep"] = ridge_refined
            errors = {key:(100*np.linalg.norm(val-ref_xe,axis=1)/np.linalg.norm(ref_xe,axis=1)).tolist()
                      for key,val in preds.items()}
        rows.append(dict(case=cid,group=meta["group"],layout=layout,cohort=archive[cid]["cohort"],
                         anchor_native_h=anchor,query_h=query.tolist(),declared_schedule=native_schedule(cfg,anchor,0,12),
                         trajectory_sha256=meta["native_sha256"],profile_sha256=meta["profile_sha256"],
                         paired_field_sha256=sha(pack_path),frame_xe_rel_pct=errors,
                         mean_xe_rel_pct={key:float(np.mean(vals)) for key,vals in errors.items()}))
    assert len(rows)==12 and sum(len(r["query_h"]) for r in rows)==144
    groups = sorted({r["group"] for r in rows})
    report = dict(
        metric="100 * L2(predicted Xe field - native DONJON Xe field) / L2(native Xe field); 4553 nodes",
        scores="Case means weight native noninteger snapshots equally; group means weight groups equally.",
        semantics={"gru_local_hour_interpolation":"Frozen GRU initial I/X and archived physical hourly forecasts, linearly interpolated as fields.",
                   "ridge_local_hour_interpolation":"Frozen ridge initial I/X and same physical hourly forecasts, linearly interpolated as fields.",
                   "reference_hour_interpolation":"Retrospective shape diagnostic using both ground-truth hourly fields; unavailable at issue time.",
                   "gru_declared_plan_substep":"Same frozen GRU start and same physical closure. Advance through actual half-hour grid, query times and declared plan events with the scheduled constant load on each interval.",
                   "gru_declared_plan_hour_interpolation":"Linear interpolation of the preceding event-resolved forecast's own hourly fields.",
                   "ridge_declared_plan_substep":"Same event-resolved physics forecast, query clock and declared load schedule as gru_declared_plan_substep, initialized with the frozen ridge I/X field."},
        provenance="Case hashes refer to original trajectory.npz and declared profile JSON. Overlapping native records use the last record at the timestamp.",
        source_sha256={name:sha(HERE/name) for name in ("archive_window141.json","pair_fields144.json","subhour_reference146.py")},
        projected_cache=dict(directory=str(CACHE),fold_file_sha256=cache_sha,
                       rows="time_h and standardized I/X POD truth z; load_end is right-continuous planned endpoint; load_mean covers prior native timestamp to this row."),
        fold_coverage=foldinfo,test_windows_total=len(test),test_windows_with_native_noninteger=len(rows),
        overall=summarize(rows),by_family={prefix:summarize([r for r in rows if r["case"].startswith(prefix)]) for prefix in ("F","N")},
        by_history_group={g:summarize([r for r in rows if r["group"]==g]) for g in groups},cases=rows)
    dest = HERE/"subhour_reference146.json"
    dest.with_suffix(".partial").write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    dest.with_suffix(".partial").replace(dest)
    print(json.dumps(report["overall"],ensure_ascii=False), flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--prepare-only",action="store_true")
    args=parser.parse_args()
    inputs=prepare()
    if not args.prepare_only:
        score(*inputs)
