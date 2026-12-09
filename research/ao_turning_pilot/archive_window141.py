"""Match nine native historical hours to full hourly I/Xe/power references at original issue times."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

from fetch_observation_history135 import fetch as fetch_history
from fetch_reference135 import fetch_zero_reference
from spatial_signal139 import HERE, R, digest

sys.path.insert(0,str(R/"rep900_training99"))
from build_data99 import interval_mean, schedule_at


OUT = Path(tempfile.gettempdir())/"xesine_native_truth141"
EXP = "rep900_expand104"
PILOT = "rep900_ao_turning_single130"
DB = "rep900_database95_physical_r3"
NX = ("N00_L0","N01_L1","N04_L0","N05_L1")

REMOTE = """
import hashlib, io, json, sys
from pathlib import Path
import numpy as np
def sha(raw):
    return hashlib.sha256(raw).hexdigest()
base=Path('/home/researcher')/dbname
manifest=(base/'manifest.json').read_bytes()
doc=json.loads(manifest)
spec=next(s for s in doc['cases'] if s['id']==cid)
audit=(base/'audits'/(cid+'.json')).read_bytes()
auditdata=json.loads(audit)
assert auditdata['status']=='passed' and auditdata['id']==cid
profile=(base/spec['profile']).read_bytes()
assert sha(profile)==spec['profile_sha256']
raw=(base/'exports'/cid/'trajectory.npz').read_bytes()
rh=sha(raw)
if 'trajectory' in auditdata:
    assert auditdata['trajectory']['sha256']==rh
provenance={'source':str(base/'exports'/cid/'trajectory.npz'),'trajectory_sha256':rh,
            'manifest_sha256':sha(manifest),'audit_sha256':sha(audit),'source_flags':doc['physics'],
            'duration_histogram':{str(t):sum(v['duration_h']-v['anchor_h']==t for v in doc['cases'])
                                  for t in sorted(set(v['duration_h']-v['anchor_h'] for v in doc['cases']))}}
if dbname=='rep900_database95_physical_r3':
    published=(base/'published_index95.json').read_bytes()
    index=json.loads(published)
    record=next(s for s in index['histories'] if s['id']==cid)
    source=next(s for s in record['exports'] if Path(s['path']).name=='trajectory.npz')
    assert source['sha256']==rh and source['bytes']==len(raw) and index['manifest_sha256']==sha(manifest)
    provenance.update(published_index_sha256=sha(published),published_trajectory_sha256=source['sha256'])
with np.load(io.BytesIO(raw),allow_pickle=False) as f:
    t0=spec['anchor_h']; times=f['time_h']
    uniq=lambda t:np.flatnonzero(np.isclose(times,t,atol=1e-8,rtol=0))[-1]
    h=[uniq(t0+j) for j in range(-8,1)]
    future=[uniq(t0+j) for j in range(int(spec['duration_h']-t0)+1)]
    buf=io.BytesIO()
    np.savez_compressed(buf,spec=json.dumps(spec),profile=profile.decode(),provenance=json.dumps(provenance),
                        original_end=times[-1],history_power_kw=f['power'][h],history_boron=f['cb_ppm'][h],
                        history_load=f['power_mw'][h]/2750.,ix=f['ix'][future],power_kw=f['power'][future],
                        load_at_points=f['power_mw'][future]/2750.)
sys.stdout.buffer.write(buf.getvalue())
"""


def remote(code, host):
    return subprocess.run(["ssh","-T","-o","BatchMode=yes","-o","ConnectTimeout=12",host,"python3 -"],
                          input=code.encode(),stdout=subprocess.PIPE,check=True).stdout


def native_data(case, root, host):
    local=R/"variable_window/input"/case
    if root==EXP and (local/"trajectory.npz").exists():
        audit_path=local/"audit.json"
        audit=json.loads(audit_path.read_bytes()); spec=audit["case"]
        path=local/"trajectory.npz"; profile_path=local/Path(spec["profile"]).name
        profile=profile_path.read_bytes()
        assert audit["status"]=="passed" and digest(path)==audit["trajectory"]["sha256"]
        assert hashlib.sha256(profile).hexdigest()==spec["profile_sha256"]
        with np.load(path,allow_pickle=False) as f:
            t0=spec["anchor_h"];times=f["time_h"]; end=times[-1]
            index=lambda grid:[np.flatnonzero(np.isclose(times,t,atol=1e-8,rtol=0))[-1] for t in grid]
            h=index(t0+np.arange(-8,1)); z=index(np.arange(t0,end+1.))
            fields=dict(original_end=end,history_power_kw=f["power"][h],history_boron=f["cb_ppm"][h],
                        history_load=f["power_mw"][h]/2750.,ix=f["ix"][z],power_kw=f["power"][z],
                        load_at_points=f["power_mw"][z]/2750.)
        return spec,json.loads(profile),{"source":audit["trajectory"]["path"],"trajectory_sha256":digest(path),
                    "manifest_sha256":audit["manifest_sha256"],"audit_sha256":digest(audit_path)},fields
    code=f"dbname={root!r}\ncid={case!r}\n"+REMOTE
    with np.load(io.BytesIO(remote(code,host)),allow_pickle=False) as f:
        meta=[json.loads(str(f[k])) for k in ("spec","profile","provenance")]
        return *meta,{k:f[k] for k in f.files if k not in ("spec","profile","provenance")}


def save_case(dst, case, cohort, group, layout, anchor, fields, use, provenance):
    # Physical power is retained for the public history. Future q is the shape normalized to regional mean 1.
    p=fields["history_power_kw"]; hload=fields["history_load"]; clock=anchor+np.arange(-8,1)
    ix=fields["ix"];raw=fields["power_kw"]; lead=np.arange(len(raw),dtype=float)
    assert p.shape==(9,4553) and ix.shape==(len(lead),2,4553) and raw.shape==(len(lead),4553)
    assert all(np.isfinite(x).all() and np.min(x)>0 for x in (p,raw,ix,fields["history_boron"]))
    np.testing.assert_allclose(p.sum(-1)/2750000.,hload,atol=2e-6,rtol=0)
    np.testing.assert_allclose(p[-1],raw[0],rtol=2e-6)
    np.testing.assert_allclose(raw.sum(-1)/2750000.,fields["load_at_points"],atol=2e-6,rtol=0)
    q=raw.astype(float)/raw.mean(-1,dtype=float,keepdims=True)
    shared=dict(case_id=case,group=group,cohort=cohort,layout=layout,held=(layout if layout<=1 else 0),
                anchor_h=anchor, time_h=lead,history_time_h=clock,history_power_kw=p,
                history_q=p.astype(float)/p.mean(-1,dtype=float,keepdims=True),
                history_load=hload,history_boron=fields["history_boron"],ix=ix,q=q,
                future_power=fields["future_power"],future_interval_power=fields["future_interval_power"])
    np.testing.assert_allclose(shared["future_power"],fields["load_at_points"][1:],atol=2e-6,rtol=0)
    path=dst/(case+".npz")
    with tempfile.NamedTemporaryFile(dir=dst,delete=False,suffix=".npz") as fp:
        tmp=Path(fp.name)
        np.savez_compressed(fp,**shared)
    tmp.replace(path)
    print(case,anchor,lead[-1],flush=True)
    return {"case":case,"cohort":cohort,"group":group,"layout":layout,"held":shared["held"],
            "issue_native_clock_h":anchor,"nine_history_native_hours":clock.tolist(),
            "future_native_hour_range":[float(anchor+1),float(anchor+lead[-1])],"horizon_h":int(lead[-1]),
            "history_load":hload.tolist(),"future_hourly_end_load":fields["future_power"].tolist(),
            "future_hourly_interval_mean_load":fields["future_interval_power"].tolist(),
            "evaluation_role":use,"provenance":provenance,"cache_name":path.name,"cache_sha256":digest(path)}


def standard(case, root, name, cohort, use, host, dst, f_hashes):
    spec,profile,source,fields=native_data(case,root,host)
    layout=int(spec["loading"][1:]); anchor=float(spec["anchor_h"]); end=float(fields["original_end"])
    assert end==spec["duration_h"] and spec["id"]==case
    times=np.arange(anchor+1,end+1)
    fields["future_power"]=np.array([schedule_at(profile,t) for t in times])
    fields["future_interval_power"]=np.array([interval_mean(profile,t-1,t) for t in times])
    np.testing.assert_allclose([schedule_at(profile,t) for t in anchor+np.arange(-8,1)],
                               fields["history_load"],atol=2e-6,rtol=0)
    if root==DB and case in f_hashes:
        assert source["trajectory_sha256"]==f_hashes[case]
    group=spec.get("paired_group",spec.get("group",case))
    source.update(original_case=case,manifest_split=spec["split"],family=spec.get("family_id"),
                  kind=spec.get("kind"),profile_sha256=spec["profile_sha256"],
                  native_predefined_anchor_h=spec.get("anchors_h",[anchor]),
                  declared_native_end_h=end)
    return save_case(dst,name,cohort,group,layout,anchor,fields,use,source)


def n02_long(dst,host):
    folder=Path(tempfile.gettempdir());h=folder/"xesine_observation_history135.npz";ref=folder/"xesine_native_ref135.npz"
    if not h.is_file():fetch_history(h,host)
    if not ref.is_file():fetch_zero_reference(ref,host)
    assert digest(h)==json.loads((HERE/"sparse_start135.json").read_bytes())["history_cache_sha256"]
    assert digest(ref)==json.loads((HERE/"long_forecast135.json").read_bytes())["archive"]["reference_cache_sha256"]
    with np.load(h,allow_pickle=False) as a,np.load(ref,allow_pickle=False) as b:
        clock=np.arange(19.,28.); idx=[np.flatnonzero(a["time_h"]==j).item() for j in clock]
        np.testing.assert_array_equal(b["time_h"],np.arange(73))
        assert a["sha256"][idx[-1]]==b["sha256"][0]
        power=a["power"][idx]
        fields=dict(history_power_kw=power,history_boron=a["boron"][idx],ix=b["ix"],power_kw=b["power"],
                    history_load=power.sum(-1,dtype=float)/2750000.,load_at_points=np.ones(73),
                    future_power=np.ones(72),future_interval_power=np.ones(72))
        profile=json.loads((R/"rep900_expand104/profiles/N02.json").read_bytes())
        prescribed=np.array([schedule_at(profile,t) for t in clock])
        np.testing.assert_allclose(fields["history_load"],prescribed,atol=2e-6,rtol=0)
        fields["history_load"]=prescribed
        provenance={"source":"135: pre-restart N02_L2 + independently audited zero spatial absorber continuation",
                    "history_pack_sha256":digest(h),"truth_pack_sha256":digest(ref),
                    "issue_snapshot_sha256":str(b["sha256"][0]),"simulation_native_end_h":99.,
                    "branch":"zero","history_original_case":"N02_L2"}
    return save_case(dst,"N02_L2","recovery_long","N02",2,27.,fields,
                "Stage 135/137 existing 72h worked example; uses original native clock 27 restart. Shares N02 history with N02_L2_original.",provenance)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--host",default="grid");cli.add_argument("--out",type=Path,default=OUT)
    args=cli.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    coverage_path=HERE/"coverage139.json";f_hashes=json.loads(coverage_path.read_bytes())["archive_trajectory_sha256"]
    obs_path=R/"fixed_observation/input/observations.npz"
    models=[R/f"fixed_observation/results/time_sampling/L{i}_fit.json" for i in (0,1)]
    records=[]
    fold_receipts=[json.loads(p.read_bytes()) for p in models]
    with np.load(obs_path,allow_pickle=False) as ob:
        operations=dict(zip(ob["ids"],ob["group"],strict=True))
        ix=np.flatnonzero((ob["layout"]<=1)&np.isin(ob["group"],["G04","G16","G26","G27"]))
        assert len(ix)==16
        for j in ix:
            cid=str(ob["ids"][j]);g=operations[cid]
            assert all(g not in {operations[c] for c in fit["fit_ids"]+fit["selection_ids"]} for fit in fold_receipts)
            assert ob["split"][j]=="validation" and cid not in f_hashes
            plan=ob["future_power"][j]; mean_load=ob["future_interval_power"][j]
            cohort="transfer_flat" if np.allclose(plan,1) and np.allclose(mean_load,1) else "transfer_variable"
            rec=standard(cid,DB,cid,cohort,"Original R3 validation groups outside both frozen 9-frame GRU fit/selection groups and the 140 evaluation. Previously exposed in the project, reported as supplemental cases.",args.host,args.out,f_hashes)
            with np.load(args.out/(cid+".npz"),allow_pickle=False) as z:
                np.testing.assert_allclose(z["future_power"],plan,rtol=0,atol=2e-6)
                np.testing.assert_allclose(z["future_interval_power"],mean_load,rtol=0,atol=2e-6)
                np.testing.assert_allclose(z["history_boron"],ob["boron"][j,::2],rtol=1e-6,atol=1e-6)
                np.testing.assert_allclose(z["history_load"],ob["power"][j,::2],rtol=0,atol=2e-6)
            records.append(rec)
    records.append(n02_long(args.out,args.host))
    for c in NX:
        records.append(standard(c,EXP,c,"variable","Existing variable-load holdouts previously scored in 126/139/140.",
                                args.host,args.out,f_hashes))
    records.append(standard("S01_L0",PILOT,"S01_L0","recovery_development","Earlier recovery experiment 130 first issue at 16 h, at return to rated power; prior study used the trajectory for development.",args.host,args.out,f_hashes))
    records.append(standard("N02_L2",EXP,"N02_L2_original","variable_L2","Original N02 issue at clock 18 h. Distinct forecast from the clock-27 restart of the same trajectory; exploratory L2 replication, no extra independent history.",args.host,args.out,f_hashes))
    outer_path=R/"fixed_observation/input/outer_truth.npz"
    with np.load(outer_path,allow_pickle=False) as lab:
        for c in lab["ids"].tolist():
            rec=standard(c,DB,c,"archive","Established held-loading and held-history outer case, previously scored in 134/139/140.",args.host,args.out,f_hashes)
            idx=np.flatnonzero(lab["ids"]==c).item()
            with np.load(args.out/(c+".npz"),allow_pickle=False) as z:
                np.testing.assert_allclose(z["ix"],lab["ix"][idx],rtol=2e-6,atol=0)
                np.testing.assert_allclose(z["q"],lab["q"][idx],rtol=2e-6,atol=0)
            records.append(rec)
    for row in records:
        record=fold_receipts[row["held"]]
        row["gru_fit_or_selection"]={role:{"same_case":row["case"] in record[role],
             "same_history_group":row["group"] in {operations[c] for c in record[role]},
             "same_layout":row["layout"] in {int(c.split("_L")[-1]) for c in record[role]}}
             for role in ("fit_ids","selection_ids")}
        assert not any(r["same_case"] or r["same_history_group"] for r in row["gru_fit_or_selection"].values())
    assert len(records)==len({r["case"] for r in records})==55
    out={"cases":records,"schema":"history_time_h absolute native clock; nine observations one hour apart through issue. Hours are relative to issue and can fall on native half-integer clock values. history_power_kw raw per-region kW, history_load rated fraction, history_boron in ppm. q(T,4553) spatial mean one; ix(T,2,4553) I,Xe atoms/(barn cm); T includes issue hour. Future load endpoints and exact profile interval means are fractions of 2750 MW. For repeated event timestamps use the last native record at the same time. No interpolation or padding of field labels.",
         "horizon_counts":{str(h):sum(r["horizon_h"]>=h for r in records) for h in (12,24,28,48,72)},
         "scope":"32 established flat windows, 4 prior variable-load windows, 16 supplemental R3 validation windows (4 groups, eight variable and eight flat), one original N02 variable-window plus its separately anchored flat restart, and original early S01. 55 windows; N02 accounted for once when counting independent histories. Long-horizon results on S01 and N02 are development cases already used in earlier analyses.",
         "audited_manifests":"The 256-case R3 and 32-case expansion plans prescribe original issue+12h throughout. Expansion104 delivered nominal L0/L1 cases N00/N01/N04/N05, L2 N02 and L3 N03. N03 has no compatible layout in the fixed model. S01half and N00half are timestep-resolution repeats. The 72h fixed/feedback branches share N02 history and add spatial control outside these inputs. The older long-cycle physics has native core SHA 51a0f96dced82b586a46dca55fc013a44ce65148387c2145c4b28e1db1cb431a, different from the qualified R3 SHA 4e8a14ff7e5a005349ba396b1134d170023932230c792f2f538796a53006be1a.",
         "source_sha256":{p.relative_to(R.parent).as_posix():digest(p) for p in
                          (Path(__file__),coverage_path,outer_path,obs_path,*models,HERE/"sparse_start135.json",HERE/"long_forecast135.json",
                           R/"rep900_training99/build_data99.py")}}
    target=HERE/"archive_window141.json";tmp=target.with_suffix(".tmp")
    tmp.write_text(json.dumps(out,indent=2,allow_nan=False)+"\n",encoding="utf-8");tmp.replace(target)
    print(out["horizon_counts"])


if __name__=="__main__":
    main()
