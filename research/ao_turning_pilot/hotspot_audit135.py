"""Measure persistence errors and compare xenon peaks at the archived hourly frames."""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np


HERE = Path(__file__).resolve().parent
NATIVE = Path(tempfile.gettempdir()) / "xesine_native_ref135.npz"
GEOMETRY = HERE.parent / "sensor_geometry136/geometry_mapping.json"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def percent_error(prediction, reference):
    return float(100 * np.linalg.norm(prediction - reference) / np.linalg.norm(reference))


def peak_series(field, labels, tolerance):
    series = []
    for hour, frame in enumerate(field):
        maximum = frame.max()
        layer, channel = np.nonzero(frame >= maximum * (1 - tolerance))
        series.append({
            "elapsed_h": hour,
            "peak_atoms_per_cm3": float(maximum * 1e24),
            "near_peak_cells": [[int(z + 1), str(labels[r])] for z, r in zip(layer, channel)],
        })
    return series


def spans(series):
    """Compress adjacent hours only when their entire near-peak cell sets agree."""
    result = []
    for row in series:
        cells = row["near_peak_cells"]
        if result and result[-1]["near_peak_cells"] == cells:
            result[-1]["through_h"] = row["elapsed_h"]
        else:
            result.append({
                "from_h": row["elapsed_h"], "through_h": row["elapsed_h"], "near_peak_cells": cells,
            })
    return result


def extremes(series):
    return {
        key: {k: row[k] for k in ("elapsed_h", "peak_atoms_per_cm3")}
        for key, row in (
            ("minimum", min(series, key=lambda s: s["peak_atoms_per_cm3"])),
            ("maximum", max(series, key=lambda s: s["peak_atoms_per_cm3"])),
        )
    }


def highest_layer(field):
    closest = field.max(axis=2).argmax(axis=1) + 1
    result = []
    for hour, layer in enumerate(closest):
        if result and layer == result[-1]["layer"]:
            result[-1]["through_h"] = hour
        else:
            result.append({"from_h": hour, "through_h": hour, "layer": int(layer)})
    return result


def radial_shape_residual(field, model, equilibrium):
    """Fit each layer and hour to that layer's starting radial shape by least squares."""
    initial = field[0]
    scales = np.einsum("tzr,zr->tz", field, initial) / np.einsum("zr,zr->z", initial, initial)
    fitted = scales[:, :, None] * initial
    residual = field[1:] - fitted[1:]
    change = field[1:] - initial
    denominator = float(np.sum(change ** 2))
    oracle_squared_error = float(np.sum(residual ** 2))
    model_squared_error = float(np.sum((field[1:] - model[1:]) ** 2))
    # Independent radial coefficients on both known shapes provide a stronger oracle.
    two_shape_squared_error = 0.0
    for layer in range(initial.shape[0]):
        start = initial[layer]
        basis = np.column_stack((start, equilibrium[layer] - start))
        targets = field[1:, layer].T
        weights, _, rank, _ = np.linalg.lstsq(basis, targets, rcond=None)
        assert rank == 2
        two_shape_squared_error += float(np.sum((targets - basis @ weights) ** 2))
    # With the scale free per layer, the residual is orthogonal to the initial shape.
    np.testing.assert_allclose(
        np.einsum("tzr,zr->tz", residual, initial) / np.einsum("zr,zr->z", initial, initial),
        0, atol=3e-14,
    )
    return {
        "sum_squared_change_from_initial": denominator,
        "sum_squared_oracle_error": oracle_squared_error,
        "sum_squared_model_error": model_squared_error,
        "percent_of_change_squared_norm_left": 100 * oracle_squared_error / denominator,
        "percent_of_change_squared_norm_left_by_model": 100 * model_squared_error / denominator,
        "two_shape_oracle_squared_error": two_shape_squared_error,
        "percent_of_change_squared_norm_left_by_two_shape_oracle": 100 * two_shape_squared_error / denominator,
        "relative_field_L2_error_percent": {
            str(h): percent_error(fitted[h], field[h]) for h in (12, 24, 48, 72)
        },
    }


def audit(fields_path, native_path):
    geometry = json.loads(GEOMETRY.read_bytes())
    assemblies = geometry["assemblies"]
    labels = [item["coordinate"] for item in assemblies]
    for r, item in enumerate(assemblies):
        assert item["native_zone_indices_0_by_active_layer"] == list(range(r, 4553, 157))
    with np.load(native_path, allow_pickle=False) as native, np.load(fields_path, allow_pickle=False) as fields:
        hours = fields["time_h"]
        np.testing.assert_array_equal(hours, np.arange(73))
        np.testing.assert_array_equal(hours, native["time_h"])
        np.testing.assert_array_equal(fields["assembly_label"], labels)
        ix = native["ix"].reshape(73, 2, 29, 157)
        power = native["power"].reshape(73, 29, 157)
        np.testing.assert_array_equal(fields["xe_ref"], ix[:, 1])
        np.testing.assert_array_equal(fields["i_ref"], ix[:, 0])
        q = power / power.mean(axis=(1, 2), keepdims=True)
        np.testing.assert_allclose(fields["q_ref"], q, rtol=1e-12, atol=0)
        initial_power_error = percent_error(fields["q_pred"][0], q[0])
        xe_pred, i_pred, q_pred = fields["xe_pred"], fields["i_pred"], fields["q_pred"]
        xe_eq, i_eq, q_eq = fields["xe_eq"], fields["i_eq"], fields["q_eq"]
        assert xe_pred.shape == (73, 29, 157) and np.isfinite(xe_pred).all() and (xe_pred > 0).all()
        np.testing.assert_array_equal(xe_pred[0], ix[0, 1])
    baseline = []
    for hour in (12, 24, 48, 72):
        baseline.append({
            "elapsed_h": hour,
            "iodine_percent": percent_error(ix[0, 0], ix[hour, 0]),
            "xenon_percent": percent_error(ix[0, 1], ix[hour, 1]),
            "power_shape_percent": percent_error(q[0], q[hour]),
        })
    tol = 1e-4
    reference = peak_series(ix[:, 1], labels, tol)
    predicted = peak_series(xe_pred, labels, tol)
    per_hour = []
    for ref, pred in zip(reference, predicted):
        per_hour.append({
            "elapsed_h": ref["elapsed_h"],
            "reference_peak_atoms_per_cm3": ref["peak_atoms_per_cm3"],
            "model_peak_atoms_per_cm3": pred["peak_atoms_per_cm3"],
            "relative_peak_error_percent": 100 * (pred["peak_atoms_per_cm3"] / ref["peak_atoms_per_cm3"] - 1),
            "identical_near_peak_cells": pred["near_peak_cells"] == ref["near_peak_cells"],
        })
    sensitivity = []
    for tolerance in (1e-5, tol, 1e-3):
        ref_sets = peak_series(ix[:, 1], labels, tolerance)
        pred_sets = peak_series(xe_pred, labels, tolerance)
        different_hours = [
            r["elapsed_h"] for r, p in zip(ref_sets, pred_sets)
            if r["near_peak_cells"] != p["near_peak_cells"]
        ]
        sensitivity.append({"relative_tolerance": tolerance, "different_cell_set_hours": different_hours,
                            "identical_frame_count": len(hours) - len(different_hours)})
    return {
        "trajectory": "N02_L2, elapsed 0..72 h from native study clock 27 h, zero spatial absorber",
        "model_initialization": "true full-field I and Xe only; power is computed by the model closure at every hour",
        "initial_power_shape_relative_L2_error_percent": initial_power_error,
        "files_sha256": {"native_reference": digest(native_path), "forecast_bundle": digest(fields_path),
                         "geometry": digest(GEOMETRY)},
        "persistence_definition": "100 * L2(initial - truth_at_h) / L2(truth_at_h) over 4553 zones",
        "persistence": baseline,
        "fixed_initial_radial_shapes_oracle": {
            "definition": "For each layer and hour, choose the exact least-squares scale on its starting "
                          "157-cell radial profile; 29 independent scalars per hour use future truth, "
                          "with no constraint on preserving layer totals. "
                          "Pool squared residuals over all cells and hours 1..72, divide by total "
                          "squared changes from t=0. The forecast comparison uses the same time range, "
                          "cells and denominator. Power is normalized to its core mean; isotope "
                          "concentrations use native atoms/(barn cm).",
            "two_shape_oracle_definition": "Per hour and layer, fit two unconstrained coefficients to "
                                           "future truth by least squares: profiles are the initial "
                                           "field and the fixed L2 equilibrium, equivalently initial "
                                           "and equilibrium-minus-initial. Uses 58 scalars per hour.",
            "xenon": radial_shape_residual(ix[:, 1], xe_pred, xe_eq),
            "iodine": radial_shape_residual(ix[:, 0], i_pred, i_eq),
            "power_shape": radial_shape_residual(q, q_pred, q_eq),
        },
        "near_peak_definition": "cell >= (1-relative_tolerance) * same-frame maximum; one-based axial layer",
        "relative_tolerance": tol,
        "z_centers_cm_above_active_bottom": geometry["geometry"]["active_z_centers_cm"],
        "reference_spans": spans(reference),
        "model_spans": spans(predicted),
        "highest_layer_definition": "one-based layer containing the absolute maximum over the 4553 cells",
        "highest_layer_reference": highest_layer(ix[:, 1]),
        "highest_layer_model": highest_layer(xe_pred),
        "tolerance_sensitivity": sensitivity,
        "reference_peak_extremes": extremes(reference),
        "model_peak_extremes": extremes(predicted),
        "identical_cell_set_frame_count": sum(row["identical_near_peak_cells"] for row in per_hour),
        "frame_count": len(per_hour),
        "maximum_absolute_peak_error_percent": max(abs(row["relative_peak_error_percent"]) for row in per_hour),
        "hourly": per_hour,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--fields", type=Path, default=HERE / "long_fields135.npz")
    cli.add_argument("--native", type=Path, default=NATIVE)
    cli.add_argument("--out", type=Path, default=HERE / "hotspot_audit135.json")
    args = cli.parse_args()
    result = audit(args.fields, args.native)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"{result['identical_cell_set_frame_count']} / {result['frame_count']} matching hourly cell sets")
