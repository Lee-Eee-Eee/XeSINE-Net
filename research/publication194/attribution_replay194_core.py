"""Readout swaps and volume-orthogonal initial-state interventions for Stage 194."""

from __future__ import annotations

from itertools import combinations
import json

import numpy as np


METHODS = ("anchored_attention", "pointwise_mlp", "deepset_pool")
CONDITIONS = ("archived_scan", "upper_band_outage")
METRICS = ("q24_pct", "q24_over_return_pct", "endpoint_shape_pct")
HEADS = ("H0", "H4")
BLOCKS = tuple(
    f"{isotope}_{shape}"
    for isotope in ("iodine", "xenon")
    for shape in ("core_mean", "axial_layer_means", "within_layer_3d")
)
BOOTSTRAP_SEED = 19401
BOOTSTRAP_RESAMPLES = 10_000


def fit_h4():
    """Reconstruct the published H4 fit and validate it on the original development split."""
    import power_readout194 as readout

    archived = json.loads((readout.HERE / "power_readout194.json").read_bytes())
    train, _ = readout.development_cases("train_development")
    validation, _ = readout.development_cases("validation")
    if (len(train), len(validation)) != (44, 12):
        raise ValueError("Expected the archived 44/12 Stage 194 readout fits")
    for key, records in (("fit_cases", train), ("validation_cases", validation)):
        actual = [(case.name, case.group, case.layout) for case in records]
        expected = [(row["case"], row["group"], row["layout"]) for row in archived["split"][key]]
        if actual != expected:
            raise ValueError(f"Readout roster differs from archived {key}")
    primary, _ = readout.roster()
    groups = [{case.group for case in records} for records in (train, validation)]
    groups.append({row["group"] for row in primary.values()})
    if any(left & right for left, right in combinations(groups, 2)):
        raise ValueError("Overlapping history groups in the H4 readout split")

    volume = readout.physical_basis()[1].numpy()
    thickness = np.diff(readout.geometry()[2])
    fitted = readout.fit_readout_suite(train, validation, volume, thickness)
    for layout, fit in fitted.items():
        ref = archived["validation_tuning_by_layout"][str(layout)]["H4"]
        selected = readout.HEADS[min(("H1", "H2", "H3", "H4"), key=fit["val_medians"].__getitem__)]
        if fit["alpha_h4"] != ref["alpha"] or selected != archived["validation_selected_readout"][str(layout)]:
            raise ValueError(f"H4 development selection differs for layout {layout}")
        expected = ref["candidates"][str(ref["alpha"])]["cases"]
        actual = fit["tuning"]["H4"]["candidates"][fit["alpha_h4"]]["cases"]
        if actual.keys() != expected.keys():
            raise ValueError(f"H4 development case keys differ for layout {layout}")
        np.testing.assert_allclose(
            [actual[k] for k in expected], list(expected.values()), rtol=0., atol=1e-5,
            err_msg=f"H4 development q24 parity, layout {layout}",
        )
    return fitted


def spatial_blocks(error, volumes, n_layers):
    """Project each nuclide onto its mean, centered layer means, and layer residual."""
    n_isotopes, cells = error.shape
    if n_isotopes != 2 or cells % n_layers or volumes.shape != (cells,):
        raise ValueError("Expected two native nuclide fields on a layer-major grid")
    layer_error = error.reshape(n_isotopes, n_layers, -1)
    layer_weights = volumes.reshape(n_layers, -1)
    layer_mean = np.sum(layer_error * layer_weights, axis=-1) / layer_weights.sum(axis=-1)
    mean = np.sum(error * volumes, axis=-1) / volumes.sum()

    blocks = np.zeros((len(BLOCKS), *error.shape), dtype=np.float64)
    for isotope in range(n_isotopes):
        offset = 3 * isotope
        blocks[offset, isotope] = mean[isotope]
        blocks[offset + 1, isotope] = np.broadcast_to(
            (layer_mean[isotope] - mean[isotope])[:, None], layer_error[isotope].shape,
        ).ravel()
        blocks[offset + 2, isotope] = (layer_error[isotope] - layer_mean[isotope, :, None]).ravel()

    np.testing.assert_allclose(blocks.sum(axis=0), error, rtol=0., atol=2e-14)
    weighted = (blocks * np.sqrt(volumes / 2.)).reshape(len(BLOCKS), -1)
    gram = weighted @ weighted.T
    bound = 2e-13 * max(np.trace(gram), np.finfo(float).tiny)
    np.testing.assert_allclose(gram - np.diag(np.diag(gram)), 0., rtol=0., atol=bound)
    return blocks


def weighted_energy(field, volumes):
    return float(np.sum(field**2 * (volumes / 2.)))


def whitened_tangent_basis(basis, volumes):
    """Orthonormalize the 12 actual observation-tangent columns in the field metric."""
    tangent = np.array(basis, dtype=np.float64, copy=True).reshape(12, 2 * len(volumes))
    scale = np.sqrt(np.tile(volumes / 2., 2))
    _, spectrum, modes = np.linalg.svd(tangent * scale, full_matrices=False)
    rank = int(np.sum(spectrum > spectrum[0] * max(tangent.shape) * np.finfo(float).eps))
    if rank != 12:
        raise ValueError(f"Expected 12 independent observation tangent directions, found {rank}")
    return scale, modes


def tangent_partition(error, scale, modes):
    weighted_error = error.ravel() * scale
    part = (weighted_error @ modes.T) @ modes
    remainder = weighted_error - part
    energy_in = float(part @ part)
    energy_out = float(remainder @ remainder)
    energy = float(weighted_error @ weighted_error)
    np.testing.assert_allclose(energy_in + energy_out, energy, rtol=2e-12, atol=1e-26)
    return dict(inside_weighted_log_l2=float(np.sqrt(energy_in)),
                outside_weighted_log_l2=float(np.sqrt(energy_out)),
                inside_fraction_of_squared_norm=energy_in / energy if energy else None)


def power_change_residual(power, q_true):
    return np.diff(np.asarray(power, dtype=np.float64) - q_true, axis=0)[0]


def component_scores(parts, total, q_true):
    """Report norms and signed projections on the total residual in the same metric."""
    denominator = float(np.linalg.norm(q_true[1] - q_true[0]))
    total_sq = float(total @ total)
    return {
        name: dict(
            q24_norm_pct=float(100. * np.linalg.norm(part) / denominator),
            projection_on_total=float((part @ total) / total_sq) if total_sq else None,
        )
        for name, part in parts.items()
    }


def analyze_case(
    case_id, row, reference, clock, plan, heads, edges, transverse, volumes, basis,
    conditions, fitted_layout,
):
    """Replay one case and return independent JSON records and signed nodal arrays."""
    import power_readout194 as readout
    from unseen184 import replay, signal_axes

    layout = row["layout"]
    if isinstance(layout, str):
        layout = int(layout.removeprefix("L"))
    if set(conditions) != set(CONDITIONS):
        raise ValueError(f"{case_id}: attribution requires both registered scan conditions")
    thickness = np.diff(edges)
    volumes = np.asarray(volumes, dtype=np.float64)
    if np.any(volumes <= 0.) or not np.isfinite(volumes).all():
        raise ValueError(f"{case_id}: volume weights must be positive and finite")
    volumes = volumes / volumes.sum()
    scale, modes = whitened_tangent_basis(basis, volumes)
    clock = np.asarray(clock, dtype=np.float64)
    hours, at = readout.scored_endpoints(clock, plan.starts[-1])
    loads = np.array([plan.endpoint(float(hour)) for hour in hours], dtype=np.float64)
    np.testing.assert_array_equal(loads, 1.)
    # Prefix replay follows the same anchors and relative-power closure as ablation194.
    # A later requested time cannot change a sample on this unchanged native prefix.
    endpoint_clock = clock[:at[-1] + 1]
    native = reference["time_h"] >= 0.
    np.testing.assert_array_equal(reference["time_h"][native], clock)
    exact_ix = np.asarray(reference["ix"][native], dtype=np.float64)
    q_true = np.asarray(reference["power"][native][at]).copy()
    q_true = q_true / q_true.mean(axis=-1, keepdims=True)
    q_true = np.asarray(q_true, dtype=np.float64)
    truth_issue = exact_ix[0]
    truth_endpoints = exact_ix[at]
    if np.any(truth_issue <= 0.) or np.linalg.norm(q_true[1] - q_true[0]) == 0.:
        raise ValueError(f"{case_id}: positive inventories and nonzero power change required")
    exact_axes = signal_axes(truth_issue, edges, transverse)
    arrays = {"true_endpoint_power": q_true}
    record = dict(group=row["group"], layout=layout, power_sample_h=hours.tolist(),
                  reference_change_fraction_of_return=float(
                      np.linalg.norm(q_true[1] - q_true[0]) / np.linalg.norm(q_true[0])
                  ), oracles={}, conditions={})

    def readout_pair(ix_pair, q_h0=None):
        fitted_model = fitted_layout["model"]
        rebuilt_h0 = readout.reconstruct_from_coords(
            readout.raw_12modes(ix_pair, fitted_model, layout), fitted_model, layout, loads,
        )
        q_h4 = fitted_layout["pred_h4"](ix_pair, loads, fitted_layout["w_h4"])
        if q_h0 is None:
            return {"H0": rebuilt_h0, "H4": q_h4}, 0.
        parity = readout.h0_parity(rebuilt_h0, q_h0)
        return {"H0": q_h0, "H4": q_h4}, parity

    def forecast(initial):
        native_fields = replay(endpoint_clock, initial, layout, plan, heads)
        pair = native_fields[at]
        return readout_pair(pair[:, :2], pair[:, 2])

    def score_and_store(power, vector_key, baseline_power=None):
        metrics = readout.relative_power_metrics(power, q_true, thickness)
        residual = power_change_residual(power, q_true)
        arrays[vector_key] = residual
        result = dict(metrics=metrics, signed_q24_residual_npz_key=vector_key)
        if baseline_power is not None:
            before = power_change_residual(baseline_power, q_true)
            removed = before - residual
            components = component_scores({"removed_by_substitution": removed}, before, q_true)
            result["removed_residual"] = components["removed_by_substitution"]
            baseline = readout.relative_power_metrics(baseline_power, q_true, thickness)
            result["gain_over_estimated_issue_pp"] = {
                metric: baseline[metric] - metrics[metric] for metric in METRICS
            }
        return result

    oracle_issue, issue_parity = forecast(truth_issue)
    oracle_endpoints, _ = readout_pair(truth_endpoints)
    for label, oracle in (("true_issue_then_propagate", oracle_issue), ("true_endpoints", oracle_endpoints)):
        record["oracles"][label] = {
            head: score_and_store(power, f"{label}__{head}")
            for head, power in oracle.items()
        }
    record["max_h0_readout_parity_abs"] = issue_parity

    for condition in CONDITIONS:
        if set(conditions[condition]) != set(METHODS):
            raise ValueError(f"{case_id}/{condition}: wrong observer panel")
        method_records = record["conditions"][condition] = {}
        for method in METHODS:
            payload = conditions[condition][method]
            initial = np.asarray(payload["initial"], dtype=np.float64)
            if np.any(initial <= 0.) or not np.isfinite(initial).all():
                raise ValueError(f"{case_id}/{condition}/{method}: invalid initial concentrations")
            prefix = f"{condition}__{method}"
            estimate, parity = readout_pair(payload["inventory_endpoints"], payload["power_endpoints"])
            record["max_h0_readout_parity_abs"] = max(record["max_h0_readout_parity_abs"], parity)
            log_error = np.log(initial / truth_issue)
            blocks = spatial_blocks(log_error, volumes, len(thickness))
            all_corrected = initial * np.exp(-blocks.sum(axis=0))
            np.testing.assert_allclose(all_corrected, truth_issue, rtol=2e-13, atol=0.)
            base_results = {}
            for head, power in estimate.items():
                result = score_and_store(power, f"{prefix}__estimated_issue__{head}")
                total = arrays[result["signed_q24_residual_npz_key"]]
                issue_residual = np.diff(power - oracle_issue[head], axis=0)[0]
                propagation_residual = np.diff(oracle_issue[head] - oracle_endpoints[head], axis=0)[0]
                readout_residual = power_change_residual(oracle_endpoints[head], q_true)
                parts = {
                    "issue": issue_residual,
                    "propagation": propagation_residual,
                    "readout": readout_residual,
                }
                np.testing.assert_allclose(sum(parts.values()), total, rtol=0., atol=4e-15)
                result["components"] = component_scores(parts, total, q_true)
                for name, vector in parts.items():
                    vector_key = f"{prefix}__{head}__component_{name}"
                    arrays[vector_key] = vector
                    result["components"][name]["signed_q24_residual_npz_key"] = vector_key
                result["gain_if_only_true_endpoint_readout_residual_removed_pp"] = float(
                    100. * (np.linalg.norm(total) - np.linalg.norm(total - readout_residual))
                    / np.linalg.norm(q_true[1] - q_true[0])
                )
                base_results[head] = result
            interventions = {}
            for label, block in zip(BLOCKS, blocks, strict=True):
                corrected = initial * np.exp(-block)
                corrected_power, parity = forecast(corrected)
                record["max_h0_readout_parity_abs"] = max(record["max_h0_readout_parity_abs"], parity)
                interventions[label] = dict(
                    weighted_log_l2=float(np.sqrt(weighted_energy(block, volumes))),
                    corrected_issue_axial_signed_error_pp=(
                        signal_axes(corrected, edges, transverse) - exact_axes
                    ).tolist(),
                    by_head={
                        head: score_and_store(power, f"{prefix}__correct_{label}__{head}", estimate[head])
                        for head, power in corrected_power.items()
                    },
                )
            method_records[method] = dict(
                estimated_issue_axial_signed_error_pp=(signal_axes(initial, edges, transverse) - exact_axes).tolist(),
                initial_volume_weighted_log_l2=float(np.sqrt(weighted_energy(log_error, volumes))),
                observation_tangent_partition=tangent_partition(log_error, scale, modes),
                full_replacement_max_relative_error=float(np.max(np.abs(all_corrected / truth_issue - 1.))),
                estimated_issue=base_results,
                block_substitutions=interventions,
            )
    return record, arrays


def contrast(cases, difference, indices):
    gain_rows = {}
    for row in cases.values():
        group = gain_rows.setdefault(row["group"], {})
        if row["layout"] in group:
            raise ValueError("A prehistory group has a duplicate loading")
        group[row["layout"]] = difference(row)
    if len(gain_rows) != 8 or any(set(row) != {0, 1} for row in gain_rows.values()):
        raise ValueError("Expected eight prehistory groups each with loadings L0/L1")
    gains = {label: float(np.mean(list(gain_rows[label].values()))) for label in sorted(gain_rows)}
    values = np.asarray(list(gains.values()))
    interval = np.quantile(np.median(values[indices], axis=1), (0.025, 0.975))
    return dict(wins=int((values > 0.).sum()), losses=int((values < 0.).sum()),
                ties=int((values == 0.).sum()), n_groups=len(gains), median_gain_pp=float(np.median(values)),
                descriptive_95_pp=interval.tolist(), gain_by_group_pp=gains)


def summarize(cases):
    """Summarize all conditions using a common prehistory-group bootstrap."""
    if len(cases) != 16:
        raise ValueError("Expected 16 cases for the final attribution summary")
    indices = np.random.default_rng(BOOTSTRAP_SEED).integers(0, 8, size=(BOOTSTRAP_RESAMPLES, 8))
    results = {}
    for condition in CONDITIONS:
        def value(case, method, head, metric, block=None):
            row = case["conditions"][condition][method]
            scores = row["estimated_issue"] if block is None else row["block_substitutions"][block]["by_head"]
            return scores[head]["metrics"][metric]

        medians = {
            method: {
                head: {metric: float(np.median([value(case, method, head, metric) for case in cases.values()]))
                       for metric in METRICS}
                for head in HEADS
            }
            for method in METHODS
        }
        same_head = {
            head: {
                f"{candidate}__vs__{baseline}": {
                    metric: contrast(
                        cases, lambda c: value(c, baseline, head, metric) - value(c, candidate, head, metric),
                        indices,
                    )
                    for metric in METRICS
                }
                for candidate, baseline in combinations(METHODS, 2)
            }
            for head in HEADS
        }
        head_swap = {
            method: {
                metric: contrast(
                    cases, lambda c: value(c, method, "H0", metric) - value(c, method, "H4", metric), indices,
                )
                for metric in METRICS
            }
            for method in METHODS
        }
        interactions = {
            baseline: {
                metric: contrast(
                    cases,
                    lambda c: (
                        value(c, baseline, "H4", metric) - value(c, METHODS[0], "H4", metric)
                        - (value(c, baseline, "H0", metric) - value(c, METHODS[0], "H0", metric))
                    ),
                    indices,
                )
                for metric in METRICS
            }
            for baseline in METHODS[1:]
        }
        block_gains = {
            method: {
                block: {
                    head: {
                        metric: contrast(
                            cases, lambda c: value(c, method, head, metric) - value(c, method, head, metric, block),
                            indices,
                        )
                        for metric in METRICS
                    }
                    for head in HEADS
                }
                for block in BLOCKS
            }
            for method in METHODS
        }
        block_gap_changes = {
            block: {
                head: {
                    baseline: {
                        metric: contrast(
                            cases,
                            lambda c: (
                                value(c, baseline, head, metric, block) - value(c, METHODS[0], head, metric, block)
                                - (value(c, baseline, head, metric) - value(c, METHODS[0], head, metric))
                            ),
                            indices,
                        )
                        for metric in METRICS
                    }
                    for baseline in METHODS[1:]
                }
                for head in HEADS
            }
            for block in BLOCKS
        }
        oracle_gains = {
            method: {
                oracle: {
                    head: {
                        metric: contrast(
                            cases,
                            lambda c: value(c, method, head, metric) - c["oracles"][oracle][head]["metrics"][metric],
                            indices,
                        )
                        for metric in METRICS
                    }
                    for head in HEADS
                }
                for oracle in ("true_issue_then_propagate", "true_endpoints")
            }
            for method in METHODS
        }
        results[condition] = dict(
            medians=medians, same_head_comparisons=same_head, h4_minus_h0_skill=head_swap,
            h4_minus_h0_attention_advantage_over_baseline=interactions, block_replacement_gains=block_gains,
            block_replacement_change_in_attention_advantage=block_gap_changes, oracle_replacement_gains=oracle_gains,
        )
    return dict(
        gain_definition="baseline error minus alternative error, in percentage points; positive favors alternative",
        interactions_definition="change in baseline-minus-attention error after swapping head or correcting a block",
        bootstrap=dict(unit="operating history group", resamples=BOOTSTRAP_RESAMPLES, seed=BOOTSTRAP_SEED,
                       interval="2.5% and 97.5% quantiles of the paired group-median bootstrap"),
        condition_labels={"archived_scan": "nominal", "upper_band_outage": "upper_band_outage"},
        by_condition=results,
    )

