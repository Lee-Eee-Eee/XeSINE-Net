"""Public-prior 4D-Var from 144, for caller-supplied observation windows.

The optimized state is at the *start* of the 8-hour history. ``current_ix``
is the original, unprojected state after advancing that history; use it for
future physics rollout. No data are written or fetched by this module.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import least_squares

_RESEARCH = Path(__file__).resolve().parent.parent
_DIM, _HISTORY, _CHANNELS = 12, 17, 3


def _sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def _load(path):
    with np.load(path, allow_pickle=False) as z:
        return {key: z[key] for key in z.files}


def load_frozen_prior(held, *, input_dir=None, manifest=None):
    """Read prior/guess from isolated local input dir and enforce frozen hashes."""
    if held not in (0, 1):
        raise ValueError('only the frozen L0/L1 folds are supported')
    directory = Path(input_dir) if input_dir is not None else _RESEARCH / 'variable_window' / f'assim_input_L{held}'
    manifest = Path(manifest) if manifest is not None else _RESEARCH / 'closeout144' / 'external_assim_frozen144.json'
    sources = json.loads(manifest.read_text(encoding='utf8'))['sources']
    remote_prior = f'/home/researcher/rep900_sensor_physics137/native138/prior_L{held}_138.npz'
    remote_guess = f'/home/researcher/rep900_sensor_physics137/L{held}_ideal_current_q_3/initial_guess137.npz'
    local_prior, local_guess = directory / f'prior_L{held}_138.npz', directory / 'initial_guess137.npz'
    hashes = {'prior': _sha256(local_prior), 'guess': _sha256(local_guess)}
    if hashes['prior'] != sources[remote_prior] or hashes['guess'] != sources[remote_guess]:
        raise ValueError('frozen assimilation prior/guess hash mismatch')
    return _load(local_prior), _load(local_guess), hashes


def _array(name, array, shape):
    out = np.asarray(array)
    if out.shape != shape or not np.issubdtype(out.dtype, np.number) or not np.isfinite(out).all():
        raise ValueError(f'{name} must be numeric, finite and shape {shape}; got {out.shape}')
    return out


def prepare_prior(data, prior, guess, *, plan_override=None):
    """Build the exact public (schedule-conditioned) prior and ridge initial guess.

    data keys: ids, layout, obs[N,17,3], boron[N,17], power[N,17],
    context[N,25] = endpoint loads [12], interval loads [12], loading [1].
    plan_override optionally supplies [N,24] planned loads; the loading scalar
    remains unchanged. The override affects prior and guess only.
    """
    if any('truth' in str(k).lower() or k == 'fields' for k in data):
        raise ValueError('assimilation input must contain observations only')
    ids = np.asarray(data['ids'])
    if ids.ndim != 1 or len(set(ids.tolist())) != len(ids):
        raise ValueError('ids must be a unique 1-D vector')
    n = len(ids)
    layout = _array('layout', data['layout'], (n,))
    if not np.issubdtype(layout.dtype, np.integer):
        raise ValueError('layout must be integer')
    obs = _array('obs', data['obs'], (n, _HISTORY, _CHANNELS))
    boron = _array('boron', data['boron'], (n, _HISTORY))
    power = _array('power', data['power'], (n, _HISTORY))
    context = _array('context', data['context'], (n, 25)).copy()
    if plan_override is not None:
        context[:, :24] = _array('plan_override', plan_override, (n, 24))
    base = np.column_stack([np.stack([boron, power], axis=-1).reshape(n, 34), context])
    columns = np.asarray(prior['columns'])
    if columns.ndim != 1 or not np.issubdtype(columns.dtype, np.integer) or np.any(columns < 0) or np.any(columns >= 59):
        raise ValueError('invalid prior feature columns')
    k = len(columns)
    pmean = _array('prior.mean', prior['mean'], (k,))
    pscale = _array('prior.scale', prior['scale'], (k,))
    pw = _array('prior.weight', prior['weight'], (k, _DIM))
    pi = _array('prior.intercept', prior['intercept'], (_DIM,))
    cov = _array('prior.covariance', prior['covariance'], (_DIM, _DIM))
    if not np.allclose(cov, cov.T, rtol=1e-10, atol=1e-12):
        raise ValueError('prior covariance must be symmetric')
    L = np.linalg.cholesky(cov)
    x = np.column_stack([base, obs.reshape(n, -1)])
    if x.shape[1] != 110:
        raise AssertionError('invalid 144 ridge feature construction')
    gmean = _array('guess.mean', guess['mean'], (110,))
    gscale = _array('guess.scale', guess['scale'], (110,))
    gw = _array('guess.weight', guess['weight'], (110, _DIM))
    gi = _array('guess.intercept', guess['intercept'], (_DIM,))
    if np.any(pscale <= 0) or np.any(gscale <= 0):
        raise ValueError('prior and guess scales must be positive')
    means = (base[:, columns] - pmean) / pscale @ pw + pi
    guesses = (x - gmean) / gscale @ gw + gi
    return dict(prior=means, L=L, guess=guesses,
                plan_override_used=plan_override is not None)


def assimilate(data, model, artifacts, sm, prior, guess, beta, *, indices=None, plan_override=None):
    """Run both frozen 144 starts and return window-start and full current states.

    Timings include solving and the forward history evaluation, not the separate
    future forecast. Full-size inputs contain observation histories only. For
    different planned futures use the public prior separately per plan; supply
    a common plan_override solely for a separately identified controlled test.
    """
    prepared = prepare_prior(data, prior, guess, plan_override=plan_override)
    ids, layout = np.asarray(data['ids']), np.asarray(data['layout'])
    n = len(ids)
    if indices is None:
        indices = np.arange(n)
    indices = np.asarray(indices)
    if indices.ndim != 1 or not np.issubdtype(indices.dtype, np.integer) or np.any(indices < 0) or np.any(indices >= n) or len(set(indices.tolist())) != len(indices):
        raise ValueError('indices must be unique in-range integers')
    if not np.isfinite(beta) or beta <= 0:
        raise ValueError('beta must be finite and positive')
    eq = np.asarray(artifacts['eq_q'])
    if eq.ndim != 2 or not np.isfinite(eq).all() or (eq <= 0).any():
        raise ValueError('eq_q must contain positive finite loading/region fields')
    regions = eq.shape[1]
    sm = _array('sm', sm, (_CHANNELS, regions))
    if np.any(layout < 0) or np.any(layout >= len(eq)):
        raise ValueError('layout outside equilibrium fields')
    if np.asarray(model.coef_scale).shape != (_DIM,):
        raise ValueError('model coef_scale must have 12 coordinates')
    t = lambda value: torch.as_tensor(value, dtype=torch.float64)
    TL, TH = t(prepared['L']), t(sm)
    window_start = np.empty((len(indices), _DIM), dtype=np.float64)
    current = np.empty((len(indices), 2, regions), dtype=np.float64)
    current_q = np.empty((len(indices), regions), dtype=np.float64)
    current_coeff = np.empty((len(indices), _DIM), dtype=np.float64)
    records = []
    for out, ii in enumerate(indices):
        started = time.perf_counter()
        lay = torch.tensor([int(layout[ii])], dtype=torch.long)
        power = t(np.asarray(data['power'])[ii:ii+1])
        mu, yobs, boron = t(prepared['prior'][ii]), t(data['obs'][ii]), t(data['boron'][ii])
        reference = t(eq[int(layout[ii])] @ sm.T)
        if torch.any(reference <= 0):
            raise ValueError('channel equilibrium response must be positive')
        calls = []

        def residual(z):
            c = (mu + TL @ z)[None] * model.coef_scale
            _, q, b = model.history(c, power, lay)
            ys = (q[0] @ TH.T) / reference - 1
            return torch.cat([(ys-yobs).reshape(-1)/.005, b[0]-boron, np.sqrt(beta)*z])

        def fun(z):
            with torch.no_grad():
                rr = residual(t(z)).numpy()
            if not np.isfinite(rr).all():
                raise FloatingPointError('nonfinite assimilation residual')
            calls.append(float(rr @ rr))
            return rr

        def jac(z):
            return torch.autograd.functional.jacobian(residual, t(z), vectorize=True, strategy='forward-mode').numpy()

        starts = [('conditional_prior', np.zeros(_DIM)),
                  ('fit_only_history_ridge', np.linalg.solve(prepared['L'], prepared['guess'][ii]-prepared['prior'][ii]))]
        runs, solutions = [], []
        for name, initial in starts:
            begin = time.perf_counter()
            opt = least_squares(fun, np.clip(initial, -30, 30), jac=jac, bounds=(-30, 30),
                                method='trf', max_nfev=200, gtol=1e-5, ftol=1e-9, xtol=1e-10)
            gradient = 2 * opt.jac.T @ opt.fun
            projected = gradient.copy()
            projected[(opt.x <= -30 + 1e-7) & (projected > 0)] = 0
            projected[(opt.x >= 30 - 1e-7) & (projected < 0)] = 0
            runs.append(dict(initializer=name, success=bool(opt.success), status=int(opt.status), message=str(opt.message),
                             objective=float(2*opt.cost), iterations=int(opt.nfev),
                             function_evaluations=int(opt.nfev + opt.njev),
                             raw_gradient_max=float(abs(gradient).max()), projected_gradient_max=float(abs(projected).max()),
                             seconds=time.perf_counter()-begin, bound_coordinates=int(np.sum(abs(opt.x) > 29.999))))
            solutions.append(opt)
        chosen = int(np.argmin([2*x.cost for x in solutions]))
        opt = solutions[chosen]
        with torch.no_grad():
            c = (mu + TL @ t(opt.x))[None] * model.coef_scale
            history, q, _ = model.history(c, power, lay)
            ix = history[:, -1]
            coords = model.encode(ix, lay) / model.coef_scale
        window_start[out] = prepared['prior'][ii] + prepared['L'] @ opt.x
        current[out] = ix[0].numpy()
        current_q[out] = q[0, -1].numpy()
        current_coeff[out] = coords[0].numpy()
        if not (np.isfinite(current[out]).all() and (current[out] > 0).all() and np.isfinite(current_q[out]).all() and (current_q[out] > 0).all()):
            raise FloatingPointError('nonfinite or nonpositive inferred current state')
        records.append(dict(id=str(ids[ii]), beta=float(beta), selected_initializer=chosen,
                            objective=float(2*opt.cost), success=bool(opt.success), runs=runs,
                            total_seconds=time.perf_counter()-started, objective_trace=calls,
                            plan_override_used=prepared['plan_override_used']))
    return dict(ids=ids[indices], window_start_coeff=window_start, current_ix=current,
                current_q=current_q, current_coeff=current_coeff, records=records,
                prior=prepared['prior'][indices], guess=prepared['guess'][indices],
                plan_override_used=prepared['plan_override_used'])


def run_frozen_assimilation(held, data, model, artifacts, sm, *, plan_override=None):
    """Run the exact selected L0/L1 baseline on an observation-only cohort."""
    prior, guess, hashes = load_frozen_prior(held)
    archive = json.loads((_RESEARCH / 'closeout144' / 'external_assim_result144.json').read_text(encoding='utf8'))
    records = archive['folds'][str(held)]['optimizer_records']
    betas = {float(item['beta']) for item in records}
    if len(betas) != 1:
        raise ValueError('frozen 144 fold must have exactly one selected beta')
    beta = betas.pop()
    output = assimilate(data, model, artifacts, sm, prior, guess, beta, plan_override=plan_override)
    output['details'] = dict(held=int(held), beta=beta, prior_guess_sha256=hashes,
                             plan_override_used=output['plan_override_used'],
                             timing_scope='two-start optimization and observed history; excludes future rollout',
                             records=output['records'])
    return output
