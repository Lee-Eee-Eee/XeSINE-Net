"""Frozen benchmark of unavailable whole virtual thimbles, with matched retained counts."""
from argparse import ArgumentParser
from io import BytesIO
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import torch

import replay189 as base

MASKS = {
    "distributed_paths": [0, 1, 2, 3],
    "southern_cluster": [4, 9, 10, 11],
}
SCOPE = ("Retrospective replay of prior simulator references, with virtual whole-path exclusions "
         "and frozen weights. Not an EDF route map, observed outage, or operability demonstration.")
SOURCES = {
    "degraded_survey": "https://recherche-expertise.asnr.fr/sites/default/files/documents/expertise/avis/2020/Avis-IRSN-2020-00207.pdf",
    "unavailable_thimble": "https://westinghousenuclear.com/data-sheet-library/flux-mapping-system-flux-mapping-console-and-detector-drive-system-upgrades-enhancements-and-replacements/",
}
POWER_METRICS = ("q24_motion_error_relative_to_return_pct", "endpoint_power_shape_pct",
                 "q24_assembly_peak_relative_error_pct")


def paths(out):
    return out / "predictions190.zip", out / "predictions190.json", out / "fault190.json"


def receipt(primary):
    sites, _ = base.assimilation.registered()
    xy = base.geometry()[1]
    return {
        **base.receipt_header(primary),
        "scope": SCOPE,
        "conditions": list(MASKS),
        "code_sha256": base.digest(Path(__file__)),
        "replay_code_sha256": base.digest(Path(base.__file__)),
        "sources": SOURCES,
        "masks": {
            name: {
                "excluded_columns": columns,
                "excluded_assembly_indices": sites[columns].tolist(),
                "excluded_positions_cm": xy[sites[columns]].tolist(),
                "retained_paths_of_16": 12,
                "retained_readings_of_276": 204,
            }
            for name, columns in MASKS.items()
        },
    }


@torch.inference_mode()
def forecast(out):
    primary, _ = base.roster()
    zip_path, receipt_path, result_path = paths(out)
    temporary = zip_path.with_suffix(".partial.zip")
    if any(p.exists() for p in (zip_path, receipt_path, result_path, temporary)):
        raise FileExistsError("Use a fresh output directory")
    settings = receipt(primary)
    train = base.source_examples("train_development")
    base.qualify_training(train)
    if {row["group"] for row in primary.values()} & {example.group for example in train}:
        raise ValueError("Fit and replay profiles overlap")
    networks, eim = base.weight_models(), base.fit_subspace(train)
    models = base.assimilation.load_models()
    heads = {layout: base.TailClosure(layout, base.load_legacy(base.WEIGHTS[0], layout)["ridge"])
             for layout in (0, 1)}
    sites, _ = base.assimilation.registered()
    xy = base.geometry()[1]
    positions = xy[sites] / np.abs(xy).max()
    volumes = base.physical_basis()[1].numpy()
    with ZipFile(base.OBSERVATIONS) as obs, ZipFile(temporary, "x", ZIP_DEFLATED) as archive:
        base.collection(obs, "observations", primary, base.LOCK)
        for name, row in primary.items():
            raw, audit = base.member(obs, name, "observation")
            request = base.make_request(row, raw)
            local, mask, public, ridge = base.raw_prefix(request)
            example = base.Example(name, row["group"], request, local, mask, public, ridge, None, None)
            layout = request["layout"]
            system = base.physical_tangent(request, models[layout], positions)
            measurement_sites = system[0]["site"]
            for condition, columns in MASKS.items():
                valid = ~np.isin(measurement_sites, columns)
                if valid.shape != (276,) or valid.sum() != 204 or np.unique(measurement_sites[valid]).size != 12:
                    raise ValueError(f"{name}: virtual path or reading coverage changed")
                perturbation = (np.zeros(276, dtype=np.float64), valid)
                inventory = base.anchored_starts(example, system, eim, perturbation, volumes, networks)
                record = base.forecast_record(request, audit, inventory, heads[layout])
                stream = BytesIO()
                np.savez(stream, **record, observation_valid=valid)
                archive.writestr(f"{condition}/{name}.npz", stream.getvalue())
            print(f"{name}: forecast written", flush=True)
    temporary.rename(zip_path)
    base.write(receipt_path, {**settings, "predictions_sha256": base.digest(zip_path)})


def assembly_shapes(power, thickness):
    reshaped = power.reshape(*power.shape[:-1], thickness.size, 157)
    profile = np.average(reshaped, axis=-2, weights=thickness)
    return profile / profile.mean(axis=-1, keepdims=True)


def summarize_extra(rows, method, metric):
    cases = np.asarray([row["methods"][method][metric] for row in rows.values()])
    groups = sorted({row["group"] for row in rows.values()})
    against = {}
    for baseline in ("robust_subspace", "anchored_huber"):
        deltas = {
            group: float(np.mean([row["methods"][baseline][metric] - row["methods"][method][metric]
                                 for row in rows.values() if row["group"] == group]))
            for group in groups
        }
        gains = np.asarray(list(deltas.values()))
        against[baseline] = dict(median_paired_gain=float(np.median(gains)), wins=int((gains > 0).sum()),
                                 n_groups=len(groups), gain_by_group=deltas)
    return dict(median=float(np.median(cases)), against=against)


def score(out):
    primary, all_rows = base.roster()
    zip_path, receipt_path, destination = paths(out)
    settings = {**receipt(primary), "predictions_sha256": base.digest(zip_path)}
    if base.read(receipt_path) != settings:
        raise ValueError("Forecast archive or manifest differs")
    rows = {condition: {} for condition in MASKS}
    volumes = base.physical_basis()[1].numpy()
    thickness = np.diff(base.geometry()[2])
    with ZipFile(zip_path) as preds, ZipFile(base.REFERENCES) as refs:
        audit = base.collection(refs, "references", all_rows, base.LOCK)
        if audit["prediction_sha256"] != base.read(base.STUDY / "predictions184.json")["prediction_sha256"]:
            raise ValueError("Reference archive differs from original release")
        for name, row in primary.items():
            payload, _ = base.member(refs, name, "trajectory")
            with np.load(BytesIO(payload), allow_pickle=False) as track:
                reference = {key: track[key] for key in ("time_h", "ix", "power")}
            for condition in MASKS:
                with np.load(BytesIO(preds.read(f"{condition}/{name}.npz")), allow_pickle=False) as pred:
                    item = base.evaluated_case(pred, reference, row, volumes)
                    last = np.flatnonzero(reference["time_h"] == pred["power_sample_h"][-1]).item()
                    predicted = assembly_shapes(pred["qe"][:, -1], thickness)
                    actual = assembly_shapes(reference["power"][last], thickness)
                for method, error in zip(base.METHODS, 100. * abs(predicted / actual - 1.).max(-1), strict=True):
                    item["methods"][method]["q24_assembly_peak_relative_error_pct"] = float(error)
                rows[condition][name] = item
    results = {}
    for condition, cases in rows.items():
        summary = base.summarize(cases, base.METHODS, ("robust_subspace", "anchored_huber"))
        for method in base.METHODS:
            for metric in POWER_METRICS:
                summary[method][metric] = summarize_extra(cases, method, metric)
        results[condition] = dict(summary=summary, cases=cases)
    base.write(destination, dict(scope=SCOPE, receipt=settings, references_sha256=base.digest(base.REFERENCES),
                                 results=results))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("forecast", "score"))
    parser.add_argument("--output-dir", type=Path, default=base.HERE)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    if args.command == "forecast":
        forecast(args.output_dir)
    else:
        score(args.output_dir)


if __name__ == "__main__":
    main()

