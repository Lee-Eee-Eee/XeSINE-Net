"""Matched prefix/no-plan power heads on a fixed GRU and fixed physics rollout.

Only fitting/selection cases are accepted by ``fit_matched_heads``. The caller
loads/checks the frozen encoder and physics, supplies *already encoded* state
and normalized 25-component context, and owns cohort construction and all IO.
A no-plan head has no access to the 24 plan slots, but its physics forecast is
still conditioned on the identical prescribed load schedule.
"""
from __future__ import annotations

import importlib
import sys
from pathlib import Path

import numpy as np

_RESEARCH = Path(__file__).resolve().parent.parent
HORIZON, STATE, PLAN, CONTEXT, WIDTH, MODES = 12, 12, 24, 25, 38, 6


def _reference():
    """Use the existing implementations for model, correction and scoring."""
    folder = str(_RESEARCH / 'power_response_pilot')
    if folder not in sys.path:
        sys.path.insert(0, folder)
    return importlib.import_module('run_response')


def _as_finite(name, value, shape):
    array = np.asarray(value)
    if array.shape != shape or not np.isfinite(array).all():
        raise ValueError(f'{name}: expected finite {shape}, got {array.shape}')
    return array


def prefix_inputs(initial, context):
    """Build exactly the original 38 features; context is already normalized.

    The 24 plan slots comprise 12 endpoint and 12 interval values; an element
    strictly after the target hour is zero. The final context value is loading.
    """
    initial = np.asarray(initial)
    if initial.ndim != 2 or initial.shape[1] != STATE:
        raise ValueError('initial must have shape (N,12)')
    n = len(initial)
    _as_finite('initial', initial, (n, STATE))
    context = _as_finite('context', context, (n, CONTEXT))
    masked = np.broadcast_to(context[:, None, :], (n, HORIZON, CONTEXT)).copy()
    for j in range(HORIZON):
        masked[:, j, j + 1:12] = 0
        masked[:, j, 12 + j + 1:24] = 0
    time = np.broadcast_to(np.arange(1, HORIZON + 1, dtype=np.float32)[None, :, None] / HORIZON,
                           (n, HORIZON, 1))
    return np.concatenate([np.broadcast_to(initial[:, None, :], (n, HORIZON, STATE)), masked, time], axis=-1)


def scaled_inputs(initial, context, mean, scale, mode):
    """Reapply the target-hour mask *after* scaling; no-plan zeros all 24 slots."""
    if mode not in ('prefix', 'no_plan'):
        raise ValueError("mode must be 'prefix' or 'no_plan'")
    mean = _as_finite('mean', mean, (WIDTH,))
    scale = _as_finite('scale', scale, (WIDTH,))
    if np.any(scale <= 0):
        raise ValueError('scale must be positive')
    x = ((prefix_inputs(initial, context) - mean) / scale).astype(np.float32)
    for j in range(HORIZON):
        x[:, j, 13 + j:24] = 0
        x[:, j, 25 + j:36] = 0
    if mode == 'no_plan':
        x[:, :, STATE:STATE + PLAN] = 0
    return x


def _cohorts(n, fit_idx, selection_idx, ids, groups):
    ids, groups = np.asarray(ids), np.asarray(groups)
    if ids.shape != (n,) or groups.shape != (n,) or len(set(ids.tolist())) != n:
        raise ValueError('ids/groups must match N and IDs must be unique')
    fit, sel = np.asarray(fit_idx), np.asarray(selection_idx)
    for name, idx in (('fit', fit), ('selection', sel)):
        if idx.ndim != 1 or not np.issubdtype(idx.dtype, np.integer) or not len(idx):
            raise ValueError(f'{name} must be a nonempty integer index vector')
        if len(np.unique(idx)) != len(idx) or np.any(idx < 0) or np.any(idx >= n):
            raise ValueError(f'{name} contains duplicates or out-of-range indices')
    if set(fit.tolist()) & set(sel.tolist()) or len(fit) + len(sel) != n:
        raise ValueError('fitting input must contain only disjoint fit/selection cases')
    if set(groups[fit].tolist()) & set(groups[sel].tolist()):
        raise ValueError('a history group occurs in both fit and selection')
    return fit, sel, ids, groups


def _power_arrays(initial, context, qphys, basis):
    initial, context = np.asarray(initial), np.asarray(context)
    if initial.ndim != 2 or initial.shape[1] != STATE:
        raise ValueError('initial must have shape (N,12)')
    n = len(initial)
    prefix_inputs(initial, context)
    qphys, basis = np.asarray(qphys), np.asarray(basis)
    if qphys.ndim != 3 or qphys.shape[:2] != (n, HORIZON):
        raise ValueError('qphys must have shape (N,12,regions)')
    regions = qphys.shape[-1]
    _as_finite('qphys', qphys, (n, HORIZON, regions))
    _as_finite('basis', basis, (regions, MODES))
    if (qphys <= 0).any():
        raise ValueError('physical power must be positive')
    return initial, context, qphys, basis


def fit_matched_heads(initial, context, qphys, truth, basis, fit_idx, selection_idx, ids, groups, seed,
                      *, target_projection=None, epochs=600, check_every=25, learning_rate=.002,
                      fixed_plan_scale=None, modes=('prefix', 'no_plan')):
    """Fit matching prefix/no-plan 38->64->6 heads on one frozen-GRU seed.

    Both get identical initial states, labels, normalization, optimizer, seed,
    budget and selection on full reconstructed power. Selection set is not used
    for optimizer updates or scalers. When target_projection is supplied, truth
    may contain only selection cases, in selection_idx order. For a physical
    scale pass plan deviations from full power in the context, and a positive
    fixed_plan_scale in the same units. Returns checkpoints.
    """
    import torch
    from torch import nn

    ref = _reference()
    initial, context, qphys, basis = _power_arrays(initial, context, qphys, basis)
    fit, sel, ids, groups = _cohorts(len(initial), fit_idx, selection_idx, ids, groups)
    n, _, regions = qphys.shape
    truth = np.asarray(truth)
    if truth.shape == (n, HORIZON, regions):
        truth_sel = truth[sel]
    elif truth.shape == (len(sel), HORIZON, regions):
        truth_sel = truth
    else:
        raise ValueError('truth must contain all cases or only selection cases in selection_idx order')
    _as_finite('selection truth', truth_sel, (len(sel), HORIZON, regions))
    if np.any(truth_sel <= 0):
        raise ValueError('selection power must be positive')
    if not isinstance(epochs, int) or epochs < 1 or not isinstance(check_every, int) or check_every < 1:
        raise ValueError('epochs and check_every must be positive integers')
    raw = prefix_inputs(initial, context)
    # Guard against accidental drift from the original feature implementation.
    if not np.array_equal(raw, ref.prefix_inputs(initial, context)):
        raise AssertionError('prefix features differ from the frozen reference implementation')
    mean = raw[fit].mean((0, 1))
    scale = np.maximum(raw[fit].std((0, 1)), 1e-6)
    if fixed_plan_scale is not None:
        if not np.isfinite(fixed_plan_scale) or fixed_plan_scale <= 0:
            raise ValueError('fixed_plan_scale must be positive')
        mean[STATE:STATE + PLAN] = 0.
        scale[STATE:STATE + PLAN] = fixed_plan_scale
    # Match 143: physical output is float32 before constructing log-residual labels.
    q32 = qphys.astype(np.float32)
    truth_sel32 = truth_sel.astype(np.float32)
    basis32 = basis.astype(np.float32)
    if target_projection is None:
        if truth.shape != (n, HORIZON, regions):
            raise ValueError('selection-only power requires target_projection for all fitting/selection cases')
        _as_finite('all truth', truth, (n, HORIZON, regions))
        if np.any(truth <= 0):
            raise ValueError('reference power must be positive')
        truth32 = truth.astype(np.float32)
        target = (np.log(np.maximum(truth32, 1e-20) / np.maximum(q32, 1e-20)) @ basis32).astype(np.float32)
    else:
        # Caller forms truth_q_basis_relative_eq - log(qphys / eq_q) @ basis;
        # this preserves target supervision without loading fit full fields.
        target = _as_finite('target_projection', target_projection, (n, HORIZON, MODES)).astype(np.float32)
    target_mean = target[fit].mean((0, 1))
    target_scale = float(max(np.sqrt(np.mean((target[fit] - target_mean)**2)), 1e-6))
    y = torch.as_tensor((target - target_mean) / target_scale, dtype=torch.float32)
    reference_scaled = ref.prefix_scale(raw, mean, scale)
    if not np.array_equal(scaled_inputs(initial, context, mean, scale, 'prefix'), reference_scaled):
        raise AssertionError('scaled prefix features differ from reference')
    out = {}
    for mode in modes:
        inputs = scaled_inputs(initial, context, mean, scale, mode)
        if mode == 'no_plan' and np.any(inputs[..., STATE:STATE + PLAN] != 0):
            raise AssertionError('future-plan leak into no-plan head')
        x = torch.as_tensor(inputs, dtype=torch.float32)
        torch.manual_seed(int(seed) + 500)
        model = ref.head_model()
        opt = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=.01)
        best = None
        history = []
        for epoch in range(1, epochs + 1):
            model.train()
            opt.zero_grad()
            loss = (model(x[fit]) - y[fit]).square().mean()
            if not torch.isfinite(loss):
                raise FloatingPointError(f'nonfinite training loss at epoch {epoch}')
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            if epoch == 1 or epoch % check_every == 0 or epoch == epochs:
                model.eval()
                with torch.no_grad():
                    coeff = model(x[sel]).numpy() * target_scale + target_mean
                q = ref.correction(q32[sel], coeff, basis32)
                score = float((100 * np.linalg.norm(q - truth_sel32, axis=-1)
                               / np.linalg.norm(truth_sel32, axis=-1)).mean())
                if not np.isfinite(score):
                    raise FloatingPointError('nonfinite selection power error')
                history.append((epoch, float(loss.detach()), score))
                if best is None or score < best[0]:
                    best = score, epoch, {k: v.detach().clone() for k, v in model.state_dict().items()}
        out[mode] = dict(weights=best[2], xmean=mean.copy(), xscale=scale.copy(),
                         ymean=target_mean.copy(), yscale=target_scale, mode=mode,
                         seed=int(seed), epoch=best[1], selection_power_percent=best[0],
                         fit_ids=ids[fit].tolist(), selection_ids=ids[sel].tolist(),
                         fit_groups=sorted(set(groups[fit].tolist())),
                         selection_groups=sorted(set(groups[sel].tolist())),
                         selection_history=history)
    return out


def predict_heads(initial, context, qphys, basis, checkpoints):
    """Predict corrected fields; no reference power or labels are accepted."""
    import torch

    ref = _reference()
    initial, context, qphys, basis = _power_arrays(initial, context, qphys, basis)
    results = {}
    for name, cp in checkpoints.items():
        mode = cp['mode']
        x = scaled_inputs(initial, context, cp['xmean'], cp['xscale'], mode)
        model = ref.head_model()
        model.load_state_dict(cp['weights'])
        with torch.no_grad():
            coeff = model.eval()(torch.from_numpy(x)).numpy() * cp['yscale'] + cp['ymean']
        results[name] = ref.correction(qphys.astype(np.float32), coeff, basis.astype(np.float32))
    return results


def predict_frozen_prefix(initial, context, qphys, basis, checkpoint):
    """Replay the original 143 head using its original scaler and weights."""
    ref = _reference()
    initial, context, qphys, basis = _power_arrays(initial, context, qphys, basis)
    raw = prefix_inputs(initial, context)
    if not np.array_equal(raw, ref.prefix_inputs(initial, context)):
        raise AssertionError('frozen feature replay mismatch')
    coeff = ref.predict_prefix(raw, checkpoint)
    return ref.correction(qphys.astype(np.float32), coeff, basis.astype(np.float32))


def paired_power_metrics(predictions, truth, ids, groups, ao, pairs, *, n_boot=10000, seed=1442026):
    """Score identical cases and group-paired differences with shared bootstrap draws.

    ``predictions`` maps names to arrays (seeds,N,12,regions). Differences
    are first averaged over both cases and seeds within each physical group.
    """
    ref = _reference()
    truth, ids, groups, ao = map(np.asarray, (truth, ids, groups, ao))
    if truth.ndim != 3 or truth.shape[1] != HORIZON:
        raise ValueError('truth must have shape (N,12,regions)')
    n, _, regions = truth.shape
    _as_finite('truth', truth, (n, HORIZON, regions))
    _as_finite('ao', ao, (regions,))
    if np.any(truth <= 0) or ids.shape != (n,) or groups.shape != (n,) or len(set(ids.tolist())) != n:
        raise ValueError('positive truth, unique IDs and matching groups required')
    if not isinstance(n_boot, int) or n_boot < 1:
        raise ValueError('n_boot must be a positive integer')
    result = {}
    for name, prediction in predictions.items():
        p = np.asarray(prediction)
        if p.ndim != 4 or p.shape[1:] != truth.shape or not len(p):
            raise ValueError(f'{name}: predictions must have shape (seeds,N,12,regions)')
        result[name] = ref.metrics(p, truth, ids, groups, ao)
    unique = sorted(set(groups.tolist()))
    draws = np.random.default_rng(seed).integers(0, len(unique), size=(n_boot, len(unique)))
    metric_names = ('power_l2_percent', 'peak_error_percent', 'max_node_error_percent', 'ao_mae_pp')
    paired = {}
    for left, right in pairs:
        if left not in result or right not in result:
            raise KeyError((left, right))
        rows = {}
        for metric in metric_names:
            diff = np.array([result[left]['metrics']['per_group'][str(g)][metric]
                             - result[right]['metrics']['per_group'][str(g)][metric] for g in unique])
            ci = np.percentile(diff[draws].mean(axis=1), (2.5, 97.5))
            rows[metric] = dict(mean=float(diff.mean()), ci95=ci.tolist(),
                                per_group={str(g): float(d) for g, d in zip(unique, diff)})
        paired[f'{left} - {right}'] = rows
    return dict(methods=result, paired=paired, groups=[str(g) for g in unique],
                bootstrap_samples=n_boot, bootstrap_seed=int(seed))


def _selftest():
    """Pure NumPy feature and leakage checks; run_response parity requires PyTorch."""
    n = 3
    initial = np.arange(n * STATE, dtype=np.float32).reshape(n, STATE)
    context = np.arange(n * CONTEXT, dtype=np.float32).reshape(n, CONTEXT) + .3
    mean, scale = np.arange(WIDTH, dtype=np.float32) * .1, np.ones(WIDTH, dtype=np.float32) * 2
    p = scaled_inputs(initial, context, mean, scale, 'prefix')
    blank = scaled_inputs(initial, context, mean, scale, 'no_plan')
    assert not np.any(blank[:, :, 12:36])
    assert np.array_equal(p[:, :, :12], blank[:, :, :12])
    assert np.array_equal(p[:, :, 36:], blank[:, :, 36:])
    for j in range(12):
        assert not np.any(p[:, j, 13 + j:24])
        assert not np.any(p[:, j, 25 + j:36])
    altered = context.copy()
    altered[:, :24] += 4567
    assert np.array_equal(blank, scaled_inputs(initial, altered, mean, scale, 'no_plan'))
    try:
        _cohorts(3, [0, 1], [2], ['a', 'b', 'c'], ['x', 'y', 'x'])
    except ValueError:
        pass
    else:
        raise AssertionError('overlapping history group accepted')
    print('numpy feature, future-mask, no-plan invariance and cohort checks passed')


if __name__ == '__main__':
    _selftest()
