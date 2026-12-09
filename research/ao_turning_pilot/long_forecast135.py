"""Free 72 h rollout of the frozen native-response closure for N02_L2.

Run fetch_reference135.py first. Only the initial I/X snapshot enters rollout.
The remaining hourly DONJON fields are opened for scoring after rollout.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
R = ROOT / "research"
FOLD = R / "sequence_encoder_pilot/input/L0"
GEOM = R / "sensor_geometry136"
AUDIT = R / "xenon3d131/review_complete137/live_review136.json"
sys.path.insert(0, str(R / "sensor_physics137"))
from model138 import NativePhysics138


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_model():
    manifest = json.loads((FOLD / "manifest.json").read_bytes())["sources"]
    for name, path in (("artifacts", FOLD/"artifacts.npz"), ("response", FOLD/"response.npz"),
                       ("geometry", GEOM/"geometry136.npz")):
        if digest(path) != manifest[name]["sha256"]:
            raise ValueError(f"Frozen input digest mismatch: {path}")
    with np.load(FOLD/"artifacts.npz") as art, np.load(FOLD/"response.npz") as response:
        return NativePhysics138(art, response).eval()


@torch.no_grad()
def rollout(model, initial_ix, end_h, dt):
    """Only the single initial I/X field and the prescribed full load enter."""
    assert initial_ix.shape == (2, 4553) and np.all(initial_ix > 0)
    steps = int(round(1 / dt))
    assert dt > 0 and np.isclose(steps * dt, 1)
    ix = torch.as_tensor(initial_ix, dtype=torch.float64).clone()
    one, layout = torch.tensor(1., dtype=torch.float64), torch.tensor(2)
    result = []
    for hour in range(end_h + 1):
        q = model.closure(ix, one, layout)[0]
        result.append(torch.cat((ix, q[None])).numpy())
        if hour < end_h:
            for _ in range(steps):
                ix = model.advance(ix, one, one, layout, dt)
    fields = np.stack(result)
    assert np.isfinite(fields).all() and (fields > 0).all()
    return fields


def relpct(pred, ref):
    return 100*np.linalg.norm(pred-ref, axis=-1)/np.linalg.norm(ref, axis=-1)


def axial(q, weights):
    return 100*(q @ weights)/q.sum(axis=-1)


def turns(series):
    return {kind: [{"lead_h": t, "ao_pct": float(series[t])} for t in range(1,len(series)-1)
                   if compare(series[t], series[t-1]) and compare(series[t], series[t+1])]
            for kind, compare in (("minima", np.less), ("maxima", np.greater))}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--reference", type=Path, default=Path(tempfile.gettempdir())/"xesine_native_ref135.npz")
    args = ap.parse_args()
    torch.set_num_threads(1)
    rows = json.loads(AUDIT.read_bytes())["modes"]["zero"]["rows"]
    model = load_model()
    # Zip members are loaded separately. No future I/X frame is passed to the integrator.
    with np.load(args.reference, allow_pickle=False) as archive:
        initial_ix = archive["ix"][0].copy()
    pred = rollout(model, initial_ix, 72, .5)
    fine = rollout(model, initial_ix, 72, .25)
    # Same recursive step as the original predictor, checked through its own 12-hour entry point.
    with torch.no_grad():
        plan = torch.ones(12, dtype=torch.float64)
        old = model.forecast(torch.tensor(initial_ix, dtype=torch.float64), plan, plan, torch.tensor(2))
    np.testing.assert_array_equal(old.numpy(), pred[1:13])
    np.testing.assert_array_equal(pred[0,:2], initial_ix)
    with np.load(args.reference, allow_pickle=False) as archive:
        times = archive["time_h"]
        np.testing.assert_array_equal(times, np.arange(73))
        np.testing.assert_array_equal(archive["sha256"], [r["sha256"] for r in rows])
        power = np.asarray(archive["power"], dtype=np.float64)
        ref_q = power / power.mean(-1, keepdims=True)
        ref = np.concatenate([np.asarray(archive["ix"], dtype=np.float64), ref_q[:,None]], axis=1)
    assert max(abs(power.sum(-1)/1000 - 2750)) < .01
    eq = model.eq_ix[2].numpy()
    eq_q = model.native_base_q[2].numpy().copy()
    eq_q /= eq_q.mean()
    meta = json.loads((GEOM/"geometry_mapping.json").read_bytes())
    assembly = sorted(meta["assemblies"], key=lambda a:a["radial_channel_index_0"])
    np.testing.assert_array_equal([a["native_zone_indices_0_by_active_layer"] for a in assembly],
                                  np.arange(4553).reshape(29,157).T)
    with np.load(GEOM/"geometry136.npz") as geo:
        weights = geo["ao_weights"]
    ao_ref, ao_pred = axial(ref[:,2], weights), axial(pred[:,2], weights)
    ao_eq = float(axial(eq_q, weights))
    ao_audit_max = float(np.max(np.abs(ao_ref - [r["ao_percent"] for r in rows])))
    assert ao_audit_max < 2e-5
    np.testing.assert_allclose(pred[:,2].mean(-1),1,rtol=0,atol=2e-15)
    np.testing.assert_allclose(ref_q.mean(-1),1,rtol=0,atol=2e-15)

    packed = dict(time_h=times, i_eq=eq[0].reshape(29,157), xe_eq=eq[1].reshape(29,157),
                  q_eq=eq_q.reshape(29,157), x_cm=[a["x_cm"] for a in assembly],
                  y_cm=[a["y_cm"] for a in assembly], assembly_label=[a["coordinate"] for a in assembly],
                  z_edges_cm=meta["geometry"]["active_z_edges_cm"], ao_ref_pct=ao_ref,
                  ao_pred_pct=ao_pred, ao_eq_pct=ao_eq)
    for name, values in (("ref",ref),("pred",pred)):
        for j, field in enumerate(("i","xe","q")):
            packed[f"{field}_{name}"] = values[:,j].reshape(73,29,157)
    output = HERE/"long_fields135.npz"
    # Write complete file before replacing an earlier run; renderers may run in parallel.
    with tempfile.NamedTemporaryFile(dir=HERE, delete=False, suffix=".npz") as f:
        temp = Path(f.name)
    try:
        np.savez_compressed(temp, **packed)
        temp.replace(output)
    finally:
        temp.unlink(missing_ok=True)

    timeseries = {}
    for j, field in enumerate(("i", "xe", "q")):
        timeseries[field + "_field_rel_l2_pct"] = relpct(pred[:,j],ref[:,j]).tolist()
    for key, values in (("ref",ao_ref),("pred",ao_pred)):
        timeseries[f"ao_{key}_pct"] = values.tolist()
    err = ao_pred - ao_ref
    def metrics(t):
        return dict(**{k:v[t] for k,v in timeseries.items()},
                    ao_error_pp=float(err[t]),
                    xe_ref_peak=float(np.max(ref[t,1])),xe_pred_peak=float(np.max(pred[t,1])))
    sens = relpct(fine, pred)
    # Quantify spatial perturbation error on a common, fixed initial amplitude scale.
    equiv = np.vstack((eq,eq_q))
    amplitude = np.linalg.norm(ref[0]-equiv,axis=-1)
    err_scaled = 100*np.linalg.norm(pred-ref,axis=-1)/amplitude
    with torch.no_grad():
        coord = model.encode(torch.tensor(pred[:,:2]), torch.tensor(2))/model.coef_scale
    paths = [AUDIT,FOLD/"manifest.json", FOLD/"artifacts.npz", FOLD/"response.npz",
             GEOM/"geometry_mapping.json", GEOM/"geometry136.npz", R/"sensor_physics137/model137.py",
             R/"sensor_physics137/model138.py", HERE/"fetch_reference135.py", Path(__file__)]
    rec = dict(case="N02_L2", branch="zero: L2, 2750 MW, critical soluble boron, zero added spatial control",
        protocol=dict(anchor_clock_h=27, end_clock_h=99, lead_h=72, substep_h=.5,
          initial="Single reference I/X field at lead 0 only. Power, boron and four rates are calculated.",
          fold="Existing L0-held embedding/scale (L1 and L2 fit layouts); native closure uses row 2 for L2.",
          rates="Static native138 R3/DONJON equilibrium and +/-0.25 fitted SD inventory perturbations. Regenerated from own I/X at start and midpoint each step.",
          power_head="Original horizon-specific heads available for hours 1-12 only; none applied here.",
          scope="Known full initial inventory diagnostic, one reference trajectory; no sparse observation estimator."),
        definitions=dict(q="Region power divided by same-hour mean of 4553 powers; average 1.",
          units_ix="DONJON native atom/(barn cm); multiply by 1e24 for atom/cm3.",
          field_rel_l2_pct="100*norm(pred-ref)/norm(ref), per hour over 4553 fuel zones.",
          normalized_change_error_pct="100*norm(pred-ref)/norm(ref[0]-equilibrium), fixed denominator by field.",
          inventory_equilibrium="L2 frozen equilibrium I/X used by native138; q equilibrium from L2 native response normalized to mean 1.",
          ao_pct="100*(upper power-lower power)/total; share of center layer split at active midplane.",
          axis_order="Time, axial layer (bottom up), native radial assembly; 29 by 157."),
        snapshots={str(t):dict(**metrics(t), change_error_pct_of_initial_departure=dict(zip(
            ("i","xe","q"),err_scaled[t].tolist()))) for t in (0,12,24,48,72)},
        ao_summary=dict(equilibrium_pct=ao_eq,mae_pp_h1to72=float(np.mean(abs(err[1:]))),
                        max_abs_error_pp=float(max(abs(err))), native=turns(ao_ref), forecast=turns(ao_pred)),
        stability=dict(half_step_repeats_original_12h_exactly=True, finer_substep_h=.25,
            finer_vs_main_max_field_rel_l2_pct=dict(zip(("i","xe","q"),sens.max(0).tolist())),
            finer_vs_main_max_ao_diff_pp=float(np.max(np.abs(axial(fine[:,2],weights)-ao_pred))),
            initial_max_abs_coordinate_in_fit_sd=float(coord[0].abs().max()),
            max_abs_coordinate_in_fit_sd_all_hours=float(coord.abs().max()),static_probe_half_width_sd=.25),
        archive=dict(reference_audit_case="modes.zero.rows[0:73]", reference_cache_sha256=digest(args.reference),
                    sha256={str(p.relative_to(ROOT).as_posix()):digest(p) for p in paths},
                    fields_sha256=digest(output), audit_ao_max_diff_pp=ao_audit_max),
        time_series=timeseries)
    (HERE/"long_forecast135.json").write_text(json.dumps(rec,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(json.dumps({k:rec[k] for k in ("snapshots","ao_summary","stability")},indent=2))


if __name__ == "__main__":
    main()
