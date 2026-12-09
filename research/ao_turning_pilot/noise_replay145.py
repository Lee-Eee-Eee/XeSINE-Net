"""Check whether the published fixed-scan comparison depends on a single draw of detector noise."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from contrast144 import checked_path
from coverage139 import EMPIRICAL, layout_order
from field_forecast141 import compute_forecast
from observer142 import infer_spatial
from scan_start141 import infer_scan, prepare_scan

HERE = Path(__file__).resolve().parent
DRAWS = ("archived", "repeat_31", "repeat_32", "repeat_33", "repeat_34", "gain_plus", "gain_minus")
METHODS = ("ridge_local", "gru_local")


def read(name):
    return json.loads((HERE / name).read_bytes())


def random_errors(cid, draw, positions):
    key = hashlib.sha256(f"scan139_{cid}_{draw}".encode()).digest()[:8]
    return np.random.default_rng(int.from_bytes(key, "little")).normal(size=(17, 157, 3))[:, positions]


def observations(cid, saved, positions):
    # Remove only the known archived synthetic error; keep the original valid-slot mask throughout.
    noise0 = random_errors(cid, 0, positions)
    clean = saved / (1. + .0025 * noise0)
    np.testing.assert_allclose(clean * (1. + .0025 * noise0), saved, rtol=2e-15, atol=0, equal_nan=True)
    out = {"archived": saved}
    for draw in (31, 32, 33, 34):
        out[f"repeat_{draw}"] = clean * (1. + .0025 * random_errors(cid, draw, positions))
    out["gain_plus"] = saved * (1. + EMPIRICAL)
    out["gain_minus"] = saved * (1. - EMPIRICAL)
    return out


def shape_change(x):
    change = x-x[0]
    return change-change.mean(axis=1, keepdims=True)


def norm(x):
    return np.linalg.norm(x, axis=-1)


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    archive = read("pair_fields144.json")
    pairs = read("match_public144.json")["group_disjoint_strict_pairs"]
    chosen = {r[k] for r in pairs for k in ("a", "b")}
    positions = layout_order()[0][:16]
    records, pair_fields = [], {}
    for row in archive["cases"]:
        cid = row["case"]
        with np.load(checked_path(cid)) as pack:
            args = dict(layout=int(pack["layout"]), boron_ppm=pack["history_boron"],
                        time_h=pack["history_time_h"], load_fraction=pack["history_load"])
            names = pack["assemblies"].tolist()
            model = prepare_scan(args["layout"])["physics"]
            plan = (pack["end_load"], pack["mean_load"], args["layout"], float(pack["issue_load"]))
            ref = pack["reference"][:, 1]
            original = {m:pack[m] for m in METHODS}
            inputs = observations(cid, pack["history_regional_power"], positions)
        scores = {}
        if cid in chosen:
            pair_fields[cid] = {"ref":ref}
        for condition, readings in inputs.items():
            obs = dict(**args, regional_power=readings)
            estimates = (infer_scan(**obs), infer_spatial(**obs, assemblies=names))
            scores[condition] = {}
            for name, est in zip(METHODS, estimates, strict=True):
                pred = compute_forecast(model, est["initial_ix"][0], *plan)
                if condition == "archived":
                    np.testing.assert_array_equal(pred, original[name])
                xe = pred[:, 1].copy()
                errors = 100 * norm(xe-ref) / norm(ref)
                scores[condition][name] = {"start": float(errors[0]), "h1_12": float(errors[1:].mean())}
                if cid in chosen:
                    pair_fields[cid][condition, name] = xe
        records.append(dict(case=cid, group=row["group"], scores=scores))
    groups = sorted({r["group"] for r in records})
    by_draw, pair_scores = {}, []
    for pair in pairs:
        a, b = pair_fields[pair["a"]], pair_fields[pair["b"]]
        ref = shape_change(a["ref"]-b["ref"])
        denom = norm((a["ref"]+b["ref"])/2)
        scores = {d:{} for d in DRAWS}
        for d in DRAWS:
            for m in METHODS:
                pred = shape_change(a[d,m]-b[d,m])
                scores[d][m] = float(np.mean((100*norm(pred-ref)/denom)[1:]))
        pair_scores.append(dict(a=pair["a"], b=pair["b"], scores=scores))
    for draw in DRAWS:
        by_group = {g:{m:float(np.mean([r["scores"][draw][m]["h1_12"] for r in records if r["group"] == g]))
                       for m in METHODS} for g in groups}
        by_draw[draw] = dict(
            case_group_equal={m:float(np.mean([v[m] for v in by_group.values()])) for m in METHODS},
            cases_ridge_wins=sum(r["scores"][draw]["ridge_local"]["h1_12"] < r["scores"][draw]["gru_local"]["h1_12"]
                                 for r in records),
            groups=by_group,
            dynamic_pair_equal={m:float(np.mean([r["scores"][draw][m] for r in pair_scores])) for m in METHODS},
            pairs_ridge_wins=sum(r["scores"][draw]["ridge_local"] < r["scores"][draw]["gru_local"] for r in pair_scores))
    sources = ["noise_replay145.py", "pair_fields144.json", "match_public144.json", "observer142.py",
               "scan_start141.py", "field_forecast141.py", "scan_weights141.npz", "observer142_L0.pt",
               "observer142_L1.pt", "coverage139.py"]
    output = dict(
        protocol="Frozen stage-144 estimators; identical public preissue inputs; 276 valid readings on the original "
                 "16-position phase. Draws 31..34 independently redraw the archived relative Gaussian 0.25% "
                 "noise for every trajectory/slot. Gains apply a common, time-independent three-band shift to "
                 "draw 0, identical on both sides of each pair. No weights, truth, histories, pairs or plans "
                 "changed between conditions. Whole-field metrics are h1..12 group-equal and paired metrics "
                 "subtract each forecast's own issue contrast and spatial mean before scoring. Four fresh noise "
                 "realizations do not create new operating histories; signed gain magnitudes are a stress test.",
        gain_magnitude_pct=(100*EMPIRICAL).tolist(), summary=by_draw, cases=records, pairs=pair_scores,
        source_sha256={s:hashlib.sha256((HERE/s).read_bytes()).hexdigest() for s in sources})
    dest=HERE/"noise_replay145.json"
    tmp=dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(output, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    tmp.replace(dest)


if __name__ == "__main__":
    main()
