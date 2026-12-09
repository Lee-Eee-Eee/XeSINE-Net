"""Public axial diffusion--iodine/xenon model with effective local feedback.

Basis: Mercier et al. (2020), doi:10.1051/epjn/2020009, Sec. 2 and 4.
Time is hours; I/X, thermal flux and the power proxy are dimensionless.
The model is quasi-static and homogeneous, with zero Dirichlet flux at both
axial ends. It is not a calibrated operating plant or a thermal-hydraulics code.

Project extensions are explicit: integral (rather than interior-node mean)
normalization, direct Xe yield, and a known smooth upper-core absorption input.
The scalar critical-compensation parameter is solved with the flux. It is not
boron ppm, a calibrated rod position or the keff of a fixed physical core.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import warnings

import numpy as np
from scipy.linalg import LinAlgWarning, eigh_tridiagonal, solve, solve_banded


@dataclass(frozen=True)
class Parameters:
    n: int = 79
    height_cm: float = 400.0
    m_sq_cm2: float = 64.0
    alpha: float = 0.0452
    a: float = 0.725
    lambda_i_s: float = 2.92e-5
    beta: float = 0.01 / 3.0
    epsilon: float = 0.001 / 0.064

    @property
    def lambda_i_h(self):
        return self.lambda_i_s * 3600.0

    def metadata(self):
        return dict(
            asdict(self),
            lambda_i_h=self.lambda_i_h,
            time_units="hours",
            field_units="dimensionless",
            boundary="phi(0)=phi(H)=0",
            normalization="integral(phi dz)/H; exact for piecewise-linear field",
            basis="Mercier2020 Sec2,4; disclosed direct-yield/absorption extensions",
            compensation="ideal scalar homogeneous critical compensation",
            feedback="effective local Doppler; no moderator/temperature field",
            rod="known nonnegative effective absorption amplitude; not a rod position",
        )


class AxialFeedback:
    def __init__(self, p=Parameters()):
        if p.n < 3 or p.height_cm <= 0 or p.m_sq_cm2 <= 0:
            raise ValueError("A positive geometry with at least three nodes is required")
        if min(p.alpha, p.a, p.beta, p.epsilon) < 0 or p.lambda_i_s <= 0:
            raise ValueError("Model coefficients must be physically nonnegative")
        self.p = p
        self.z = np.arange(1, p.n + 1) * p.height_cm / (p.n + 1)
        self.dz = p.height_cm / (p.n + 1)
        self.off = np.full(p.n - 1, -p.m_sq_cm2 / self.dz**2)
        self.base_diag = np.full(p.n, 1 + 2 * p.m_sq_cm2 / self.dz**2)
        # Smooth C1 transition from zero at 0.45H to unity at 0.60H.
        # Defined by physical coordinates, hence invariant under grid changes.
        u = np.clip((self.z / p.height_cm - 0.45) / 0.15, 0.0, 1.0)
        self.upper_shape = u**2 * (3 - 2 * u)
        self._norm_weights = np.full(p.n, 1.0 / (p.n + 1))
        edges = np.linspace(0, p.height_cm, 7)
        self._sensor_weights = np.array([
            self.integral_weights(left, right) / (right - left)
            for left, right in zip(edges[:-1], edges[1:])
        ])
        self._bottom_weights = self.integral_weights(0, p.height_cm / 2)
        self._top_weights = self.integral_weights(p.height_cm / 2, p.height_cm)
        self.reset_stats()

    def reset_stats(self):
        self.flux_calls = 0
        self.newton_iterations = 0
        self.dense_fallbacks = 0
        # These statistics include converged solutions only, not trial iterates.
        self.max_residual = 0.0
        self.max_relative_residual = 0.0
        self.max_normalization_error = 0.0

    def statistics(self):
        return dict(
            flux_calls=self.flux_calls,
            newton_iterations=self.newton_iterations,
            dense_fallbacks=self.dense_fallbacks,
            max_residual=self.max_residual,
            max_relative_residual=self.max_relative_residual,
            max_normalization_error=self.max_normalization_error,
            residual_definition="max|Cphi-k(1-beta phi)phi| at converged flux",
            relative_residual_definition="absolute residual / max(1,max|Cphi|,max|RHS|)",
            normalization_error_definition="abs(integral(phi dz)/H-prescribed power)",
        )

    def integral_weights(self, left, right):
        """Exact integral of nodal piecewise-linear interpolation, zero ends."""
        if not (0 <= left < right <= self.p.height_cm):
            raise ValueError("Integration interval lies outside the axial domain")
        nodes = np.r_[0.0, self.z, self.p.height_cm]
        weights = np.zeros(self.p.n + 2)
        for j, (x0, x1) in enumerate(zip(nodes[:-1], nodes[1:])):
            lo, hi = max(x0, left), min(x1, right)
            if hi <= lo:
                continue
            f0, f1 = (lo - x0) / (x1 - x0), (hi - x0) / (x1 - x0)
            weights[j] += (hi - lo) * (2 - f0 - f1) / 2
            weights[j + 1] += (hi - lo) * (f0 + f1) / 2
        return weights[1:-1]

    def domain_average(self, values):
        return np.asarray(values) @ self._norm_weights

    def sensor_weights(self):
        return self._sensor_weights.copy()

    def observe(self, phi):
        return np.asarray(phi) @ self._sensor_weights.T

    def axial_offset(self, phi):
        field = np.asarray(phi)
        top, bottom = field @ self._top_weights, field @ self._bottom_weights
        return (top - bottom) / (top + bottom)

    def _matvec(self, diagonal, field):
        value = diagonal * field
        value[:-1] += self.off * field[1:]
        value[1:] += self.off * field[:-1]
        return value

    def _record_solution(self, diagonal, phi, k, power):
        lhs = self._matvec(diagonal, phi)
        rhs = k * (1 - self.p.beta * phi) * phi
        absolute = float(np.max(abs(lhs - rhs)))
        relative = absolute / max(1.0, float(np.max(abs(lhs))), float(np.max(abs(rhs))))
        norm_error = float(abs(self.domain_average(phi) - power))
        if relative > 1e-9 or norm_error > 1e-10 * max(1.0, power):
            raise FloatingPointError(f"Unconverged flux: relative={relative}, norm={norm_error}")
        if np.min(phi) <= 0 or not np.isfinite(k) or k <= 0:
            raise FloatingPointError("Flux left the positive fundamental branch")
        self.max_residual = max(self.max_residual, absolute)
        self.max_relative_residual = max(self.max_relative_residual, relative)
        self.max_normalization_error = max(self.max_normalization_error, norm_error)

    def solve_flux(self, state_or_x, power, rod=0.0):
        """Solve positive nonlinear flux and scalar critical compensation.

        state_or_x accepts [I,X] (length 2N) or X only (length N).
        power is the dimensionless domain-average thermal flux, not a fraction.
        rod is a nonnegative effective upper-core absorption amplitude.
        """
        self.flux_calls += 1
        state_or_x = np.asarray(state_or_x, float)
        if state_or_x.shape == (2 * self.p.n,):
            x = state_or_x[self.p.n:]
        elif state_or_x.shape == (self.p.n,):
            x = state_or_x
        else:
            raise ValueError("Flux input must have shape (N,) or (2N,)")
        if not np.all(np.isfinite(x)) or np.any(x < 0):
            raise ValueError("X inventory must be finite and nonnegative")
        if not np.isfinite(power) or power <= 0 or not np.isfinite(rod) or rod < 0:
            raise ValueError("Positive power and finite nonnegative absorption are required")
        diagonal = self.base_diag + self.p.alpha * x + rod * self.upper_shape
        vals, vecs = eigh_tridiagonal(
            diagonal, self.off, select="i", select_range=(0, 0), check_finite=False
        )
        phi = vecs[:, 0]
        if phi.sum() < 0:
            phi = -phi
        phi *= power / self.domain_average(phi)
        k = float(vals[0])
        if self.p.beta == 0:
            self._record_solution(diagonal, phi, k, power)
            return phi, k
        denominator = np.sum(phi**2) - self.p.beta * np.sum(phi**3)
        if denominator <= 0 or np.max(self.p.beta * phi) >= 0.95:
            raise ValueError("Requested power exceeds the effective-feedback domain")
        k = float(phi @ self._matvec(diagonal, phi) / denominator)

        def residual(v, value):
            physical = self._matvec(diagonal, v) - value * (1 - self.p.beta * v) * v
            return np.r_[physical, self.domain_average(v) - power]

        for _ in range(30):
            r = residual(phi, k)
            if np.max(abs(r)) < 2e-11 * max(1.0, power):
                break
            self.newton_iterations += 1
            jac_diag = diagonal - k + 2 * k * self.p.beta * phi
            k_column = -(1 - self.p.beta * phi) * phi
            band = np.zeros((3, self.p.n))
            band[0, 1:] = self.off
            band[1] = jac_diag
            band[2, :-1] = self.off
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("error", LinAlgWarning)
                    solution = solve_banded(
                        (1, 1), band, np.c_[-r[:-1], -k_column], check_finite=False
                    )
                free, coupling = solution[:, 0], solution[:, 1]
                schur = self._norm_weights @ coupling
                if not np.isfinite(schur) or abs(schur) < 1e-12:
                    raise np.linalg.LinAlgError("Degenerate normalization Schur complement")
                dk = (-r[-1] - self._norm_weights @ free) / schur
                dphi = free + coupling * dk
                if not np.all(np.isfinite(dphi)) or not np.isfinite(dk):
                    raise np.linalg.LinAlgError("Nonfinite banded Newton update")
                # Detect inaccurate elimination close to a singular J_phi.
                linear_error = self._matvec(jac_diag, dphi) + k_column * dk + r[:-1]
                if np.max(abs(linear_error)) > 1e-7 * max(1.0, float(np.max(abs(r)))):
                    raise np.linalg.LinAlgError("Inaccurate banded Newton elimination")
            except (np.linalg.LinAlgError, LinAlgWarning, ValueError):
                self.dense_fallbacks += 1
                jac = np.zeros((self.p.n + 1, self.p.n + 1))
                jac[:-1, :-1] = np.diag(jac_diag) + np.diag(self.off, 1) + np.diag(self.off, -1)
                jac[:-1, -1] = k_column
                jac[-1, :-1] = self._norm_weights
                update = solve(jac, -r, check_finite=False)
                dphi, dk = update[:-1], update[-1]
            step = 1.0
            initial_norm = np.linalg.norm(r)
            while step >= 2**-24:
                trial, trial_k = phi + step * dphi, k + step * dk
                if (np.all(trial > 0) and trial_k > 0
                        and np.max(self.p.beta * trial) < 0.95
                        and np.linalg.norm(residual(trial, trial_k)) < initial_norm):
                    phi, k = trial, float(trial_k)
                    break
                step *= 0.5
            else:
                raise RuntimeError("Nonlinear positive-branch Newton line search failed")
        else:
            raise RuntimeError("Nonlinear flux failed to converge in 30 Newton iterations")
        self._record_solution(diagonal, phi, k, power)
        return phi, k

    def rhs(self, time, state, plan):
        state = np.asarray(state, float)
        if state.shape != (2 * self.p.n,) or not np.all(np.isfinite(state)):
            raise ValueError("State must be a finite [I,X] vector")
        power, rod = plan(float(time))
        phi, _ = self.solve_flux(state, float(power), float(rod))
        iodine, xenon = state[:self.p.n], state[self.p.n:]
        return self.p.lambda_i_h * np.r_[
            phi - iodine,
            iodine + self.p.epsilon * phi - (self.p.a + phi) * xenon,
        ]

    def equilibrium(self, power, rod=0.0, tolerance=2e-11):
        x = np.full(self.p.n, (1 + self.p.epsilon) * power / (self.p.a + power))
        for _ in range(10000):
            phi, _ = self.solve_flux(x, power, rod)
            updated = (1 + self.p.epsilon) * phi / (self.p.a + phi)
            if np.max(abs(updated - x)) < tolerance:
                state = np.r_[phi, updated]
                # Fixed point error is below tolerance; check full dynamic RHS.
                if np.max(abs(self.rhs(0.0, state, lambda t: (power, rod)))) > 1e-9:
                    raise RuntimeError("Equilibrium fixed point has excessive dynamic residual")
                return state
            x = 0.8 * x + 0.2 * updated
        raise RuntimeError("Equilibrium inventory fixed point did not converge")

    def integrate(self, state, times, plan, max_step=0.1):
        """RK4 on actual absolute-hour stage times, splitting plan.knots.

        plan(t) returns (power, absorption). It should be continuous piecewise
        linear; list every change in slope in its optional knots attribute.
        Output times need not begin at zero. Hidden state is continuous.
        """
        times = np.asarray(times, float)
        if times.ndim != 1 or times.size < 1 or not np.all(np.isfinite(times)):
            raise ValueError("times must be a nonempty finite one-dimensional array")
        if np.any(np.diff(times) <= 0) or not np.isfinite(max_step) or max_step <= 0:
            raise ValueError("Increasing times and a positive max_step are required")
        state = np.asarray(state, float).copy()
        if state.shape != (2 * self.p.n,) or np.min(state) < 0 or not np.all(np.isfinite(state)):
            raise ValueError("Initial I/X state must be finite and nonnegative")
        knots = np.asarray(getattr(plan, "knots", []), float).reshape(-1)
        if not np.all(np.isfinite(knots)):
            raise ValueError("Plan knots must be finite")
        rows = [state.copy()]
        for left, right in zip(times[:-1], times[1:]):
            boundaries = np.r_[left, np.unique(knots[(knots > left) & (knots < right)]), right]
            for start, end in zip(boundaries[:-1], boundaries[1:]):
                steps = max(1, int(np.ceil((end - start) / max_step - 1e-10)))
                h = (end - start) / steps
                for j in range(steps):
                    t = start + j * h
                    k1 = self.rhs(t, state, plan)
                    k2 = self.rhs(t + h / 2, state + h * k1 / 2, plan)
                    k3 = self.rhs(t + h / 2, state + h * k2 / 2, plan)
                    k4 = self.rhs(t + h, state + h * k3, plan)
                    state += h * (k1 + 2 * k2 + 2 * k3 + k4) / 6
                    if np.min(state) < 0 or not np.all(np.isfinite(state)):
                        raise FloatingPointError("RK4 left the positive finite inventory domain")
            rows.append(state.copy())
        states = np.array(rows)
        inputs = np.array([plan(float(t)) for t in times], float)
        solved = [self.solve_flux(s, u, r) for s, (u, r) in zip(states, inputs)]
        return dict(
            time_h=times,
            state=states,
            phi=np.array([item[0] for item in solved]),
            k=np.array([item[1] for item in solved]),
            power=inputs[:, 0],
            rod=inputs[:, 1],
        )
