"""Re-score archived forecast cycles and digitize a published independent code comparison."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

import numpy as np


HERE = Path(__file__).resolve().parent
HOLDOUT = HERE.parent / "holdout171"
SCORES = HOLDOUT / "results171.json"
RINGHALS = HOLDOUT / "ringhals2_fig2_plant171.json"
FIGURE9 = "https://figures.academia-assets.com/69795686/figure_009.jpg"
FIGURE9_SHA256 = "febe0249f8888caf6d01e9bef38595c634dde7faf7e46cab6dddfac5c08739fe"
METHODS = ("physics", "tail_mlp164", "tail_fixed_gate164")
REFERENCE = "physics"
WINDOWS_H = (5., 7., 9.)
PRIMARY_WINDOW_H = 7.


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def describe_cycle(turns):
    """Amplitude ratio of the second leg to the first in a peak–trough–peak."""
    if [e["kind"] for e in turns] != ["peak", "trough", "peak"]:
        raise ValueError("Score an identified peak–trough–peak")
    times = [e["lead_h"] for e in turns]
    levels = [e["departure_pp"] for e in turns]
    legs = levels[0] - levels[1], levels[2] - levels[1]
    if not (times[0] < times[1] < times[2]) or min(legs) <= 0.:
        raise ValueError("Cycle must have ordered extremum times and two positive amplitudes")
    return dict(late_peak_h=times[-1], peak_value_pp=levels[-1],
                peak_spacing_h=times[-1] - times[0], peak_to_trough_pp=list(legs),
                later_over_earlier=legs[1] / legs[0])


def pair(reference, forecast):
    scores = describe_cycle(reference)
    estimated = describe_cycle(forecast)
    return dict(reference=scores, estimate=estimated,
                late_peak_error_h=estimated["late_peak_h"] - scores["late_peak_h"],
                peak_value_error_pp=estimated["peak_value_pp"] - scores["peak_value_pp"],
                amplitude_ratio_error=estimated["later_over_earlier"] - scores["later_over_earlier"])


def rep900():
    archive = json.loads(SCORES.read_bytes())
    proof = archive["provenance"]
    pinned = {"references_sha256": "references171.zip",
              "observations_sha256": "observations171.zip",
              "prediction_sha256": "predictions171.zip",
              "protocol_sha256": "protocol171.json"}
    for key, name in pinned.items():
        if digest(HOLDOUT / name) != proof[key]:
            raise ValueError(f"Stage 171 input has changed: {name}")
    cases, missed, negatives = {}, {m: 0 for m in METHODS}, []
    for name, row in archive["cases"].items():
        if row["reference_cycle_count"] == 0:
            negatives.append(name)
            continue
        if row["reference_cycle_count"] != 1:
            raise ValueError("Expected one observed complete cycle per positive case")
        matched = {}
        for method in METHODS:
            cycles = row["methods"][method]["rated_cycles"]["matched_cycles"]
            if not cycles:
                missed[method] += 1
                continue
            match, = cycles
            matched[method] = pair(match["reference"]["events"], match["predicted"]["events"])
        if matched:
            cases[name] = dict(layout=row["layout"], return_h=row["return_h"], methods=matched)
    keys = ("late_peak_error_h", "peak_value_error_pp", "amplitude_ratio_error")
    results = {}
    for method in METHODS:
        comparable = [c["methods"] for c in cases.values() if {REFERENCE, method} <= c["methods"].keys()]
        results[method] = dict(
            n_compared=len(comparable), missed_reference_cycles=missed[method],
            median_absolute_errors={key: median(abs(c[method][key]) for c in comparable) for key in keys},
            improved_over_physics={key: sum(abs(c[method][key]) < abs(c[REFERENCE][key]) for c in comparable)
                                   for key in keys},
            negative_cases_with_false_cycle=sum(archive["cases"][name]["methods"][method]["rated_cycles"]
                                                ["false_cycle_in_negative_case"] for name in negatives))
    return dict(scope="Post-reveal re-scoring of the stage-171 frozen same-simulator forecasts. "
                      "The observable is the axial xenon inventory departure.",
                source_hashes=proof, positive_histories=len(archive["cases"]) - len(negatives),
                negative_histories=negatives, cases=cases, summary=results)


def observed_turns():
    observed = json.loads(RINGHALS.read_bytes())["after_return"]
    turns = []
    for label, kind in (("main_di_peaks", "peak"), ("main_di_troughs", "trough")):
        for point in observed[label]:
            turns.append(dict(kind=kind, lead_h=point["hours_after_return"],
                              departure_pp=point["excore_delta_flux_pct"]))
    return sorted(turns, key=lambda t: t["lead_h"])[:5]


def colored_heights(rgb, columns):
    r, g, b = rgb.transpose(2, 0, 1)
    old = (b > 120) & (b - r > 45) & (b - g > 40)
    new = (r > 145) & (g > 85) & (r - g > 35) & (g - b > 50)
    result = {}
    for name, mask in (("C4_IP3_S3", old), ("C5_S5", new)):
        tracks = [np.flatnonzero(mask[185:620, x]) + 185 for x in columns]
        result[name] = np.array([np.median(ys) if ys.size else np.nan for ys in tracks])
    return result


def locate_turns(clock, values, observed, radius):
    turns = []
    for anchor in observed:
        selected = np.flatnonzero((np.abs(clock - anchor["lead_h"]) <= radius) & np.isfinite(values))
        if not selected.size:
            raise ValueError(f"Figure trace is unreadable near {anchor['lead_h']} h")
        select = np.argmax if anchor["kind"] == "peak" else np.argmin
        index = selected[select(values[selected])]
        turns.append(dict(kind=anchor["kind"], lead_h=float(clock[index]),
                          departure_pp=float(values[index]), colored_columns=int(selected.size)))
    return turns


def ringhals(figure_path):
    from PIL import Image

    if digest(figure_path) != FIGURE9_SHA256:
        raise ValueError("Digitization uses the pinned Fig. 9 raster and coordinate calibration")
    rgb = np.asarray(Image.open(figure_path).convert("RGB"), dtype=np.int16)
    if rgb.shape != (829, 950, 3):
        raise ValueError("Unexpected raster dimensions")
    # Tick locations for Sept 17/25 on the printed clock. Fig. 2 places the
    # last return at Sept 28 about 19:00, or 283 h from the first date tick.
    x_left, x_right = 100.5, 400.2
    y_zero, y_pixels_per_pp = 287., 70.5
    columns = np.arange(536, 700)
    clock = (columns - x_left) * 192. / (x_right - x_left) - 283.
    observed = observed_turns()
    methods = {}
    for name, heights in colored_heights(rgb, columns).items():
        values = (y_zero - heights) / y_pixels_per_pp
        sensitivity = {}
        for radius in WINDOWS_H:
            turns = locate_turns(clock, values, observed, radius)
            comparison = [pair(observed[k:k+3], turns[k:k+3]) for k in (0, 2)]
            sensitivity[str(int(radius))] = dict(turns=turns, cycles=comparison)
        methods[name] = sensitivity
    return dict(
        scope="Figure-level score of published C4/IP3/S3 and C5/S5 calculations "
              "against measured Ringhals-2 excore delta flux for the same load-follow. "
              "The plant panel is not a compatible observation-to-forecast input for stage 164.",
        source=json.loads(RINGHALS.read_bytes())["source"],
        fig2_extraction_sha256=digest(RINGHALS), fig9_url=FIGURE9, fig9_sha256=FIGURE9_SHA256,
        time_calibration=dict(x_september17=x_left, x_september25=x_right, hours_between_ticks=192.,
                              return_hours_from_september17=283.),
        signal_calibration=dict(y_zero=y_zero, pixels_per_pp=y_pixels_per_pp),
        primary_window_h=PRIMARY_WINDOW_H, prominence_rule="visually established measured extrema, "
        "re-read counterpart by color within fixed matching windows; pixel-level sensitivity reported",
        observed_turns=observed, estimates=methods)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ringhals-fig9", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a fresh output path")
    report = dict(method="Last peak timing error and second-to-first peak/trough leg amplitude ratio. "
                         "The ratio is offset-independent and is not a fitted exponential damping constant.",
                  rep900=rep900(), external_cms=ringhals(args.ringhals_fig9),
                  stage164_external=dict(executed=False, status="missing compatible start inputs",
                                         candidates=["Ringhals-2", "VVER-1200 KARATE", "X2 Task 4.2"],
                                         missing=["registered in-core thermal-flux scans and synchronized load/boron/control history",
                                                  "matching configuration calibration or independent reference on a known L0/L1 configuration"]),
                  script_sha256=digest(Path(__file__)))
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(report["rep900"]["summary"], indent=2))


if __name__ == "__main__":
    main()
