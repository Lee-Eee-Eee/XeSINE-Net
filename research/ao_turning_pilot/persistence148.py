"""Compare complete issue-field persistence and frozen forecasts on the release-147 clock."""
import json

from acceptance147 import (
    HERE, NATIVE, checked_path, digest, errors, np, public_fields, read,
    request_for, summarize, torch,
)
from forecast147 import LoadPlan
from runtime147 import physical_model, relative_power


def physical_from_start(request, initial_ix):
    """Apply the published stage-147 physics and clock to an arbitrary initial concentration."""
    layout = request["layout"]
    model = physical_model(layout)
    plan = LoadPlan(request["plan"], request["history"]["load_fraction"][-1])
    query = np.asarray(request["query_h"])
    clock = plan.clock(query.max())
    ix = torch.as_tensor(initial_ix, dtype=torch.float64)
    result = {}

    def step(start, a, b):
        load = start.new_tensor(plan.interval(a, b))
        return model.advance(start, load, load, layout, float(b-a))

    for i, t in enumerate(clock):
        if i:
            ix = step(ix, clock[i-1], t)
        left = query.searchsorted(t)
        right = query.searchsorted(clock[i+1]) if i+1 < len(clock) else len(query)
        for at in query[left:right]:
            snap = ix if at == t else step(ix, t, at)
            q = relative_power(model, snap, layout, snap.new_tensor(plan.endpoint(at)))
            result[at] = torch.cat([snap, q[None]]).numpy()
    return np.stack([result[t] for t in query])


def constant(field, count):
    return np.broadcast_to(field, (count, *field.shape))


def score(pred, truth):
    fields = ("I_pct", "Xe_pct", "q_pct")[:truth.shape[1]]
    return dict(zip(fields, errors(pred, truth).mean(axis=0).tolist(), strict=True))


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    archive = {r["case"]: r for r in read("archive_window141.json")["cases"]}
    release = read("acceptance147.json")
    rows, parity = [], []
    modes = {
        "physical": (True, {}), "cfc": (False, {}),
        "ridge_physical": (True, {"fixed_scan_ridge": True}),
        "ridge_cfc": (False, {"fixed_scan_cfc": True}),
    }
    for official in release["cases"]:
        case = official["case"]
        row = archive[case]
        layout = row["layout"]
        times = np.asarray(official["query_h"])
        hourly = np.isclose(times, times.round(), atol=1e-10, rtol=0)
        np.testing.assert_array_equal(times[hourly], np.arange(13))
        with np.load(checked_path(case), allow_pickle=False) as pack:
            request = request_for(row, pack, times)
            assert np.isfinite(request["history"]["regional_power"]).sum() == 276
            raw = {k: public_fields(request, physical, **mode) for k, (physical, mode) in modes.items()}
            for stem, pfx, archive_key in (("spatial", "", "gru_local"), ("ridge", "ridge_", "ridge_local")):
                issue = raw[pfx+"physical"][0]
                np.testing.assert_array_equal(issue, raw[pfx+"cfc"][0])
                np.testing.assert_allclose(issue[:2], pack[archive_key][0, :2], rtol=1e-12, atol=0)
                raw[stem+"_hold_issue"] = constant(issue, len(times))
            # Confirm arbitrary-start physics matches the actual public branch before using it at equilibrium.
            np.testing.assert_allclose(physical_from_start(request, raw["physical"][0, :2]), raw["physical"],
                                       rtol=2e-13, atol=1e-20)
            model = physical_model(layout)
            eq_ix = model.eq_ix[layout]
            eq_q = relative_power(model, eq_ix, layout, eq_ix.new_tensor(1.))
            eq_fields = torch.cat([eq_ix, eq_q[None]]).numpy()
            raw["hold_full_power_equilibrium"] = constant(eq_fields, len(times))
            raw["equilibrium_with_plan_physics"] = physical_from_start(request, eq_ix)
            truth_h = pack["reference"][1:]
        with np.load(NATIVE/f"{case}.npz", allow_pickle=False) as native:
            assert str(native["source_sha256"]) == row["provenance"]["trajectory_sha256"]
            np.testing.assert_array_equal(native["time_h"], times)
            truth_native = native["ix"].astype(float)
        np.testing.assert_allclose(truth_native[hourly][1:], truth_h[:, :2], rtol=1e-7, atol=0)
        record = dict(case=case, group=official["group"], layout=layout,
                      future_load="variable" if np.ptp(row["future_hourly_end_load"][:12]) > 1e-8 else "constant",
                      query_h=times.tolist())
        for horizon, where, truth in (("hourly", hourly & (times > 0), truth_h),
                                      ("noninteger", ~hourly, truth_native[~hourly])):
            if not where.any():
                continue
            scores = {}
            for name, values in raw.items():
                scores[name] = score(values[where, :truth.shape[1]], truth)
                if name in modes:
                    for metric, value in scores[name].items():
                        delta = abs(value-official[horizon][name][metric])
                        assert delta < 2e-9, (case, horizon, name, metric, delta)
                        parity.append(delta)
            record[horizon] = scores
        rows.append(record)

    comparisons = {
        "spatial_hold_to_physics": ("spatial_hold_issue", "physical"),
        "spatial_hold_to_cfc": ("spatial_hold_issue", "cfc"),
        "ridge_hold_to_physics": ("ridge_hold_issue", "ridge_physical"),
        "ridge_hold_to_cfc": ("ridge_hold_issue", "ridge_cfc"),
        "equilibrium_plan_to_spatial_physics": ("equilibrium_with_plan_physics", "physical"),
        "equilibrium_plan_to_ridge_physics": ("equilibrium_with_plan_physics", "ridge_physical"),
        "equilibrium_plan_to_spatial_cfc": ("equilibrium_with_plan_physics", "cfc"),
        "equilibrium_plan_to_ridge_cfc": ("equilibrium_with_plan_physics", "ridge_cfc"),
    }
    result = {}
    for horizon in ("hourly", "noninteger"):
        block = summarize(rows, horizon)
        eligible = [r for r in rows if horizon in r]
        block["frames"] = sum(sum(t > 0 and ((t % 1 == 0) == (horizon == "hourly"))
                                  for t in r["query_h"]) for r in eligible)
        by = block["methods"]
        for p, (base, alt) in comparisons.items():
            base_by = by[base]["by_history_group"]
            alt_by = by[alt]["by_history_group"]
            block.setdefault("xe_paired", {})[p] = dict(
                improved_groups=[g for g in base_by if base_by[g]["Xe_pct"] - alt_by[g]["Xe_pct"] > 1e-10],
                delta_pp=by[base]["group_equal"]["Xe_pct"]-by[alt]["group_equal"]["Xe_pct"])
        result[horizon] = block
    assert [(b["windows"], b["groups"], b["frames"]) for b in result.values()] == [(52,16,624),(12,6,144)]
    cohorts = {}
    for cohort in ("constant", "variable"):
        group_rows = [r for r in rows if r["future_load"] == cohort]
        cohorts[cohort] = {h: summarize(group_rows,h) for h in ("hourly","noninteger")}
    report = dict(
        metric="100*L2(pred-reference)/L2(reference) per field per frame over 4553 native cells; mean over times, windows within history, then equal weight per archived history. End-to-end q is the spatial power shape divided by the whole-core mean.",
        clock="Original stage-147 public forecast, frozen half-hour clock including known load breakpoints. Hourly 1..12, and native noninteger queries where DONJON reference exists. Off-hour labels cover iodine and xenon.",
        persistence="Copy all 4553 values for each I/Xe/q from each observer's actual public issue output to every future query. All compared observers receive the identical 276 local readings plus public history and layout.",
        equilibrium="Hold the layout-specific full-power equilibrium (no window readings), or propagate its I/Xe fields with the public known load plan and calibrated physical solver. The equilibrium q shape is evaluated at full power. The latter control uses the issue load for q at t=0.",
        selections=release["development_selection"],
        max_original_score_delta_pp=max(parity), original_score_entries=len(parity),
        source_sha256={f: digest(HERE/f) for f in ("acceptance147.json","archive_window141.json",
                                                   "pair_fields144.json","forecast147.py","runtime147.py")},
        summary=result, by_future_load=cohorts, cases=rows,
    )
    filename=HERE/"persistence148.json"
    temp=filename.with_suffix(".tmp")
    temp.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf8")
    temp.replace(filename)
    for h,b in result.items():
        print(h, {m:v["group_equal"] for m,v in b["methods"].items()}, flush=True)
        print({name:len(v["improved_groups"]) for name,v in b["xe_paired"].items()})
    print("max release delta (percentage points):",max(parity))


if __name__ == "__main__":
    main()

