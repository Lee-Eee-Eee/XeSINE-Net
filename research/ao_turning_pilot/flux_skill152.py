"""Group-paired forecast skill on the 52 existing held-loading flux windows."""
import json
import os
from pathlib import Path

os.environ.update(OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1")
import numpy as np
import torch

from acceptance147 import errors, read, request_for
from contrast144 import checked_path, digest
from flux_scores150 import DATA, HERE, MODES, fields, flux_request, matched_noise
from flux_value150 import run_forecast
from persistence148 import physical_from_start
from ridge_sources148 import fit_estimators, prepare_scan
from runtime147 import physical_model, relative_power


FIELD_NAMES = ("I", "Xe", "q")
HOURS = np.arange(13)
DRAW_COUNT = 20000
SEED = 152


def public_prediction(history, layout, estimator):
    """Exactly the 171 public columns of the 148 refit, built without accessing a local reading."""
    prep = prepare_scan(layout)
    t = history["time_h"]
    known = np.column_stack((history["boron_ppm"] - prep["eq_boron"], history["load_fraction"],
                             t - t[-1], np.r_[0., np.diff(t)]))
    common = np.zeros((17, 10), dtype=np.float32)
    common[:, 6:] = (known - prep["common_mean"]) / prep["common_sd"]
    features = np.r_[common.ravel(), prep["context"]][None]
    assert features.shape == (1, 171)
    coeff = torch.from_numpy(estimator(features)[0])
    physics = physical_model(layout)
    return physics.inventory(coeff * physics.coef_scale, torch.tensor(layout))


def repeated(issue):
    return np.broadcast_to(issue, (len(HOURS), *issue.shape))


def xe_components(changes, scale):
    """Orthogonal decomposition of a signed native-field increment on the release-150 Euclidean norm."""
    cube = changes.reshape(len(changes), 29, 157)
    layer = cube.mean(axis=-1, keepdims=True)
    core = layer.mean(axis=1, keepdims=True)
    energies = np.column_stack((
        core[:, 0, 0]**2 * 4553,
        np.sum((layer - core)**2, axis=(1, 2)) * 157,
        np.sum((cube - layer)**2, axis=(1, 2))))
    np.testing.assert_allclose(energies.sum(axis=1), np.sum(changes**2, axis=1), rtol=1e-12, atol=0)
    return energies / scale


def collect(row, thermal, times, source_hash, sites, names, estimator, published, public148, mask150):
    cid, layout = row["case"], row["layout"]
    with np.load(checked_path(cid), allow_pickle=False) as pack:
        assert source_hash == row["provenance"]["trajectory_sha256"]
        np.testing.assert_array_equal(names, pack["assemblies"])
        np.testing.assert_allclose(times, pack["history_time_h"], rtol=0, atol=1e-8)
        request = request_for(row, pack, HOURS)
        truth = pack["reference"]
    measured = matched_noise(cid, thermal, sites, sites)
    request = flux_request(request, measured)
    forecasts = {name: fields(request, opts) for name, opts in MODES.items()}
    for name, estimate in forecasts.items():
        values = errors(estimate, truth)[1:].mean(axis=0)
        expected = published["hourly"][f"flux_{name}"]
        np.testing.assert_allclose(values, [expected[n+"_pct"] for n in FIELD_NAMES], rtol=0, atol=2.e-10)
    for key, k in (("physical", "cfc"), ("ridge_physical", "ridge_cfc")):
        np.testing.assert_array_equal(forecasts[key][0], forecasts[k][0])
    forecasts["gru_issue_hold"] = repeated(forecasts["physical"][0])
    forecasts["ridge_issue_hold"] = repeated(forecasts["ridge_physical"][0])
    physics = physical_model(layout)
    eq_ix = physics.eq_ix[layout]
    eq_q = relative_power(physics, eq_ix, layout, eq_ix.new_tensor(1.))
    equilibrium = torch.cat([eq_ix, eq_q[None]]).numpy()
    forecasts["equilibrium_hold"] = repeated(equilibrium)
    forecasts["equilibrium_physical"] = physical_from_start(request, eq_ix)
    public_ix = public_prediction(request["history"], layout, estimator)
    public = physical_from_start(request, public_ix)
    verify_public = errors(public, truth)[1:].mean(axis=0)
    np.testing.assert_allclose(verify_public, public148["scores"]["public"]["hourly_ixq"],
                               rtol=0, atol=2.e-10)
    forecasts["public_ridge_physical"] = public
    forecasts["public_ridge_issue_hold"] = repeated(public[0])
    forecasts["oracle_issue_hold"] = repeated(truth[0])
    forecasts["oracle_issue_physical"] = physical_from_start(request, truth[0, :2])
    masked_history = dict(request["history"], valid_mask=np.zeros_like(measured, dtype=bool))
    masked_xe = run_forecast(dict(request, history=masked_history), 0)
    masked_rel = errors(masked_xe[:, None], truth[:, 1:2])[:, 0]
    full_rel = errors(forecasts["physical"][:, 1:2], truth[:, 1:2])[:, 0]
    for e, old in ((masked_rel, mask150["masked"]), (full_rel, mask150["with_flux"])):
        np.testing.assert_allclose([e[0], e[1:].mean(), e[-1]],
                                   [old[k] for k in ("issue", "hours_1_12", "at_12h")],
                                   rtol=0, atol=2.e-10)

    scale = np.sum(equilibrium ** 2, axis=-1)
    assert np.all(scale > 0)

    def energy(x):
        return np.sum(x ** 2, axis=-1) / scale

    ref_move = truth[1:] - truth[:1]
    den = dict(eq_anomaly=energy(truth[1:] - equilibrium), issue_change=energy(ref_move))
    metrics = {}
    components = {"truth": xe_components(ref_move[:, 1], scale[1]).tolist()}
    for key, p in forecasts.items():
        difference = (p[1:] - p[:1]) - ref_move
        metrics[key] = {"level": energy(p[1:] - truth[1:]), "change": energy(difference)}
        components[key] = xe_components(difference[:, 1], scale[1]).tolist()
    # The zero-readings run is Xe-only, exactly as in the release-150 evidence.
    xm = masked_xe[1:] - masked_xe[:1]
    masked = dict(level=np.sum((masked_xe[1:] - truth[1:, 1])**2, axis=-1) / scale[1],
                  change=np.sum((xm - ref_move[:, 1])**2, axis=-1) / scale[1])
    np.testing.assert_allclose(metrics["equilibrium_hold"]["level"], den["eq_anomaly"])
    for name in ("equilibrium_hold", "oracle_issue_hold", "gru_issue_hold", "ridge_issue_hold"):
        np.testing.assert_array_equal(metrics[name]["change"], den["issue_change"])
    return dict(case=cid, group=row["group"], layout=layout, source_sha256=source_hash,
                denominator={k:v.tolist() for k,v in den.items()},
                error={k:{s:v.tolist() for s,v in d.items()} for k,d in metrics.items()},
                masked_Xe={k:v.tolist() for k,v in masked.items()}, xe_change_components=components,
                release150_Xe_full_pct=dict(with_flux=full_rel.tolist(), masked=masked_rel.tolist()))


def summarize(rows):
    groups = sorted({r["group"] for r in rows})
    assert len(groups) == 16 and len(rows) == 52
    draw = np.random.default_rng(SEED).multinomial(len(groups), np.full(len(groups), 1/len(groups)),
                                                   size=DRAW_COUNT) / len(groups)

    def grouped(get):
        return np.stack([np.mean([get(row) for row in rows if row["group"] == group], axis=0)
                         for group in groups])

    def calc(a, b, kind):
        def transform(n, d):
            assert np.all(d > 0)
            return 100 * (np.sqrt(n/d) if kind == "nrmse" else 1-n/d)
        estimate = transform(a.mean(axis=0), b.mean(axis=0))
        lo, hi = np.percentile(transform(draw @ a, draw @ b), [2.5, 97.5], axis=0)
        return dict(estimate=estimate.tolist(), low95=lo.tolist(), high95=hi.tolist())

    den = {s:grouped(lambda r:np.asarray(r["denominator"][s])) for s in rows[0]["denominator"]}
    losses = {k:{s:grouped(lambda r: np.asarray(r["error"][k][s])) for s in ("level","change")}
              for k in rows[0]["error"]}
    mx = {s:grouped(lambda r: np.asarray(r["masked_Xe"][s])) for s in ("level","change")}
    comparators = {
        "physical":("gru_issue_hold", "equilibrium_hold", "equilibrium_physical", "public_ridge_physical"),
        "cfc":("gru_issue_hold", "equilibrium_hold", "public_ridge_physical", "physical"),
        "ridge_physical":("ridge_issue_hold", "equilibrium_hold", "equilibrium_physical", "public_ridge_physical", "physical"),
        "ridge_cfc":("ridge_issue_hold", "equilibrium_hold", "public_ridge_physical", "ridge_physical"),
        "public_ridge_physical":("public_ridge_issue_hold", "equilibrium_hold", "equilibrium_physical"),
        "oracle_issue_physical":("oracle_issue_hold",),
    }
    summaries = {}
    for clock, ii in {"h1_12":np.arange(12), "h1":[0], "h3":[2], "h6":[5], "h12":[11]}.items():
        def use(x):
            return x[:, ii].mean(axis=1)
        scores = {}
        for name, by in losses.items():
            scores[name] = {s:calc(use(by[s]), use(den[d]), "nrmse")
                            for s,d in (("level","eq_anomaly"), ("change","issue_change"))}
        skills = {name:{base:calc(use(losses[name]["level"]), use(losses[base]["level"]), "skill")
                        for base in baselines} for name, baselines in comparators.items()}
        masked = {s:calc(use(mx[s]), use(den[d])[:, 1], "nrmse")
                  for s,d in (("level","eq_anomaly"), ("change","issue_change"))}
        masked["level_skill_for_local_flux"] = calc(use(losses["physical"]["level"])[:, 1],
                                                    use(mx["level"]), "skill")
        summaries[clock] = dict(nrmse_pct_ixq=scores, level_mse_skill_pct_ixq=skills,
                                masked_Xe=masked)
    original = {}
    for stage,ii in {"issue":[0], "h1_12":np.arange(1,13), "h12":[12]}.items():
        v = {m:grouped(lambda r: np.mean(np.asarray(r["release150_Xe_full_pct"][m])[ii]))
             for m in ("masked", "with_flux")}
        delta = v["masked"] - v["with_flux"]
        lo, hi = np.percentile(draw @ delta, [2.5, 97.5])
        original[stage] = dict(masked=float(v["masked"].mean()), with_flux=float(v["with_flux"].mean()),
                               gain_pp=float(delta.mean()), low95=float(lo), high95=float(hi),
                               improved_groups=int((delta>0).sum()), group_gain_pp=dict(zip(groups,delta.tolist())))
    components = {k:grouped(lambda r:np.mean(r["xe_change_components"][k], axis=0))
                  for k in rows[0]["xe_change_components"]}
    d = components.pop("truth")
    total = d.sum(axis=-1, keepdims=True)
    share = 100*d.mean(axis=0)/total.mean()
    bshare = 100*(draw@d)/(draw@total)
    lo, hi = np.percentile(bshare,[2.5,97.5], axis=0)
    component_summary = dict(order=["whole-core mean","axial layer means minus whole-core mean",
                                    "within-layer departures from each layer mean"],
              metric="Exploratory orthogonal decomposition on the release-150 equal-cell norm. Use the "
              "estimated vs true Xe change from their respective issue fields, over hours 1..12. Within-layer "
              "changes include all assemblywise patterns, including a change in amplitude at fixed locations.",
              signal_energy_pct=dict(estimate=share.tolist(), low95=lo.tolist(), high95=hi.tolist()),
              change_nrmse_pct={k:calc(v,d,"nrmse") for k,v in components.items()})
    return summaries, original, component_summary


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    def index(name):
        return {r["case"]:r for r in read(name)["cases"]}
    old = index("flux_scores150.json")
    mask = index("flux_value150.json")
    public = index("ridge_sources148.json")
    panel = index("pair_fields144.json")
    archive = index("archive_window141.json")
    assert set(old) == set(mask) == set(public) == set(panel)
    with np.load(DATA, allow_pickle=False) as source:
        ids = {cid:i for i,cid in enumerate(source["ids"].tolist())}
        thermal, clocks, source_hashes = (source[k] for k in ("region_flux","time_h","raw_sha256"))
    with np.load(HERE/"flux_ridge150.npz", allow_pickle=False) as reg:
        sites, names = reg["native_indices"], reg["coordinates"]
    fit, choices = {}, {}
    for layout in (0,1):
        ext = {r["group"] for r in panel.values() if r["layout"] == layout}
        estimators, selection = fit_estimators(layout, ext)
        fit[layout] = estimators["public"]
        choices[str(layout)] = selection["choices"]["public"]
    rows = []
    for cid, meta in panel.items():
        i = ids[cid]
        rows.append(collect(archive[cid], thermal[i], clocks[i], str(source_hashes[i]), sites, names,
                            fit[meta["layout"]], old[cid], public[cid], mask[cid]))
        if len(rows) % 10 == 0:
            print(len(rows), "of", len(panel), flush=True)
    summaries, original, components = summarize(rows)
    depends = [Path(__file__), DATA, *[HERE/n for n in ("flux_fit150.json", "flux_scores150.json",
               "flux_value150.json", "pair_fields144.json", "archive_window141.json", "ridge_sources148.json",
               "ridge_sources148.py", "forecast150.py", "persistence148.py", "acceptance147.py",
               "flux_scores150.py", "flux_value150.py")]]
    result = dict(fields=FIELD_NAMES, windows=len(rows), history_groups=16, leads_h=HOURS[1:].tolist(),
                  estimand=dict(level="100 sqrt(E[sum((pred(t)-truth(t))^2)] / E[sum((truth(t)-eq)^2)]). "
                      "eq is the calibrated full-power equilibrium of that layout, q at full power.",
                      change="Compare (pred(t)-pred(0)) with (truth(t)-truth(0)); normalize against truth(t)-truth(0). "
                      "Truth(0) is used only to score this estimand. A frozen field has exactly 100% error here.",
                      weights="Each native cell equal. Before averaging, divide each squared norm by the same squared "
                      "norm of the layout full-power equilibrium for the field. Average over selected times inside "
                      "window, windows within history, and histories equally; take the ratio last.",
                      skill="100*(1-MSE_model/MSE_baseline), on actual future fields. Positive means lower MSE.",
                      persistence="GRU/Ridge/Public holds copy that observer's actual available issue field. "
                      "Oracle hold and oracle physics consume the simulator's true issue field for diagnostics only. "
                      "Equilibrium baselines use the registered known loading calibration.",
                      public_only="Separate stage-148 expected-noise Ridge refit on public history and layout only; "
                      "same physical rollout and declared plan as the flux branches. Per-window legacy metric of "
                      "the public baseline checked against 148 and the four flux branches against 150.",
                      masked="Exact release-150 frozen GRU at zero local readings; valid_mask is false for all entries. "
                      "Same model used again with the registered 276 scalar readings.",
                      uncertainty=f"Paired nonparametric history-group percentile bootstrap, {DRAW_COUNT} resamples of "
                      f"16 entire groups with random seed {SEED}; matched layouts/windows/leads retained. Descriptive "
                      "uncertainty conditional on this repeatedly used panel and two held loadings; no multiplicity "
                      "adjustment. All ratios have strictly positive aggregate denominators."),
                  public_fit=choices, scores=summaries, release150_Xe_mask_paired=original,
                  xe_change_spatial_components_h1_12=components,
                  cases=rows, source_sha256={p.name:digest(p) for p in depends})
    out = HERE/"flux_skill152.json"
    temp = out.with_suffix(".partial")
    temp.write_text(json.dumps(result, ensure_ascii=False, allow_nan=False, separators=(",",":"))+"\n",
                    encoding="utf-8")
    temp.replace(out)
    print(json.dumps(original["h1_12"]), flush=True)


if __name__ == "__main__":
    main()
