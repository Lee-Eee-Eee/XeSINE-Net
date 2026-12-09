"""Compare synchronous and rotating scan schedules at the same spatial positions."""
import hashlib
import json
import math
from pathlib import Path

import coverage139 as coverage
from channel_choice137 import HERE, digest, features, fit_ridge, forecast, rel, write_json
import numpy as np
import torch


def mask_for(count, phase):
    if phase is None:
        return np.ones((17, count), dtype=bool)
    batches = math.ceil(count/6)
    mask = np.arange(count)[None, :]//6 == (np.arange(17)[:, None] + phase) % batches
    assert mask.sum(axis=1).max() <= 6 and mask.any(axis=0).all()
    return mask


def normalizer(train, order, mask):
    # For the rotating pass the fitted normalization also sees only available samples.
    value = train["levels"][train["fit"]][:, :, order, :]
    weight = mask.sum(axis=0)[:, None] * len(value)
    mean = np.einsum("ntad,ta->ad", value, mask)/weight
    var = np.einsum("ntad,ta->ad", (value-mean)**2, mask)/weight
    return mean, np.maximum(np.sqrt(var), 1e-7)


def design(train, data, art, order, mask, scale, draw=None):
    value = data["levels"][:, :, order, :].astype(float, copy=True)
    if draw is not None:
        for i, cid in enumerate(data["ids"]):
            key = int.from_bytes(hashlib.sha256(f"scan139_{cid}_{draw}".encode()).digest()[:8],"little")
            noise = np.random.default_rng(key).normal(size=(17, 157, 3))
            value[i] *= 1 + .0025 * noise[:, order, :]
    normalized = (value - scale[0])/scale[1]
    sampled = normalized[:, mask, :].reshape(len(value), -1)
    return np.column_stack([sampled, features(train, data, art, ())])


def main():
    torch.set_num_threads(1)
    signals, geometry, order, source = coverage.prepare_sources()
    rows, choices = [], []
    for held in (0, 1):
        art, model, train, cohorts, truths, dev = coverage.fold_data(held, signals, geometry, source)
        idx = np.r_[train["fit"], train["selection"]]
        np.testing.assert_array_equal(dev["ids"][idx], train["ids"])
        target = dev["curr_standardized"][idx]
        for count in (16, 48):
            selected = np.asarray(order[:count])
            for phase in (None, *range(math.ceil(count/6))):
                mask = mask_for(count, phase)
                scale = normalizer(train, selected, mask)
                x = design(train, train, art, selected, mask, scale)
                predictor, record = fit_ridge(x, target, train["fit"], train["selection"])
                choices.append(dict(held=held, count=count, phase=phase, observed_section_readings=int(mask.sum()*3),
                                    alpha=record["alpha"]))
                for cohort, data in cohorts.items():
                    truth = truths[cohort]
                    ref = truth[1][:, :, 1].astype(float)
                    for draw in (None, 0, 1):
                        measured = design(train, data, art, selected, mask, scale, draw)
                        _, fut = forecast(model, data, coeff=predictor(measured))
                        assert np.isfinite(fut).all() and (fut > 0).all()
                        pred = fut[:, :, 1]
                        err = rel(pred, ref).mean(axis=1)
                        for cid, group, score in zip(data["ids"], data["group"], err, strict=True):
                            rows.append(dict(case=str(cid), group=str(group), cohort=cohort, held=held, count=count,
                                             phase=phase, draw=draw, future_xe_pct=float(score)))
    summaries = {}
    for cohort in ("archive", "variable"):
        summaries[cohort] = {}
        for count in (16, 48):
            for mode in ("synchronous","rotating"):
                for noise in ("clean", "independent_025"):
                    group = {}
                    for r in rows:
                        if (r["cohort"]==cohort and r["count"]==count and (r["phase"] is None)==(mode=="synchronous")
                                and (r["draw"] is None)==(noise=="clean")):
                            group.setdefault(r["group"], []).append(r["future_xe_pct"])
                    assert len(group) == (8 if cohort == "archive" else 4)
                    means = {key: float(np.mean(v)) for key,v in sorted(group.items())}
                    summaries[cohort][f"{count}_{mode}_{noise}"] = {
                        "mean":float(np.mean(list(means.values()))), "by_group":means}
    files = (Path(__file__), HERE/"coverage139.py", HERE/"channel_choice137.py", coverage.CACHE)
    report = {"definition":"17 half-hour frames from minus eight hours to issue. Synchronous reads every selected position. Rotating reads up to 6 positions per frame, three band means per visit. All 3 or 8 starting phases tested; no carry-forward, interpolation or future observations. This is an acquisition-budget scenario, not a copy of a plant scan.",
              "timing":"For 16 positions: one complete cycle is 1.5 h, age at issue up to 1.0 h. For 48: cycle 4 h, age up to 3.5 h. The three depths per visit are treated as simultaneous within a model step. No secondary site visits or calibration stops.",
              "model":"Separate clean-trained ridge for each schedule and phase; normalization, fit and penalty selection use only accessible input entries. Same physics rollout. White noise SD 0.25% per observed reading, two paired draws. Both B history and global load are exact. The held-out results are descriptive, not plant calibration.",
              "sha256":{f.name:digest(f) for f in files},"choices":choices,"summary":summaries,"rows":rows}
    write_json(HERE/"scan_timing139.json",report)
    print(json.dumps({k:{m:round(v["mean"],4) for m,v in g.items()} for k,g in summaries.items()}))


if __name__=="__main__":
    main()
