"""A candidate iodine/xenon physical memory cell, not a trained estimator.

Physical inventory is positive and local; signed POD coefficients are ONLY a
readout. Time is in seconds, rates in s^-1, and inventory/source units match the
native DONJON export. No transient ground-truth rates are an estimator input.
"""
from __future__ import annotations

import torch
from torch import nn


def _phi_decay(z: torch.Tensor) -> torch.Tensor:
    """(1-exp(-z))/z, including a finite derivative at z=0."""
    small = z.abs() < 1e-4
    safe = torch.where(small, torch.ones_like(z), z)
    direct = -torch.expm1(-z) / safe
    series = 1 + z * (-1/2 + z * (1/6 + z * (-1/24 + z * (1/120 - z/720))))
    return torch.where(small, series, direct)


def _double_integral(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Dimensionless positive source-to-Xe convolution; valid also for x=y=0.

    h(x,y)=[phi(x)-phi(y)]/(y-x). The alternative expression avoids a nearly
    equal-rate division. A convergent local series avoids cancellation when
    BOTH rates are small. This is an analytic function evaluation, not an ODE
    timestep approximation.
    """
    lo, hi = torch.minimum(x, y), torch.maximum(x, y)
    g = torch.exp(-lo) * _phi_decay(hi - lo)
    small = (x + y) < 0.1
    safe_hi = torch.where(small, torch.ones_like(hi), hi)
    direct = (_phi_decay(lo) - g) / safe_hi
    # Complete homogeneous polynomial s_n=sum_{k=0}^n x^k y^(n-k).
    # h=sum (-1)^n s_n/(n+2)!. At x+y<0.1, 16 terms exceed float64 accuracy.
    xs = torch.where(small, x, torch.zeros_like(x))
    ys = torch.where(small, y, torch.zeros_like(y))
    previous = torch.ones_like(x)
    current = xs + ys
    series = previous / 2 - current / 6
    factorial = 6.0
    for n in range(2, 16):
        following = (xs + ys) * current - xs * ys * previous
        factorial *= n + 2
        series = series + ((-1) ** n) * following / factorial
        previous, current = current, following
    return torch.where(small, series, direct)


def frozen_rate_step(
    inventory: torch.Tensor,
    source: torch.Tensor,
    capture: torch.Tensor,
    decay: torch.Tensor,
    seconds: torch.Tensor | float,
) -> torch.Tensor:
    """Exact local constant-rate I/X evolution for nonnegative physical inputs.

    All field tensors have shape (...,2,N), species ordered [I,X]. decay is
    shape (2,). seconds is a scalar or a batch-shaped tensor (without 2,N).
    The function accepts zero decay/capture and equal total loss rates, too.
    Input validation belongs outside the differentiable hot path.
    """
    if inventory.shape[-2] != 2 or source.shape != inventory.shape or capture.shape != inventory.shape:
        raise ValueError("inventory/source/capture must share shape (...,2,N)")
    if decay.shape == (2,):
        decay_i, decay_x = decay[0], decay[1]
    elif decay.shape == inventory.shape[:-2] + (2,):
        decay_i, decay_x = decay[..., 0, None], decay[..., 1, None]
    else:
        raise ValueError("decay must be [2] or batch_shape+[2] in s^-1")
    dt = torch.as_tensor(seconds, dtype=inventory.dtype, device=inventory.device)
    dt = dt.unsqueeze(-1)
    a, b = decay_i + capture[..., 0, :], decay_x + capture[..., 1, :]
    x, y = a * dt, b * dt
    ea, eb = torch.exp(-x), torch.exp(-y)
    f_a, f_b = dt * _phi_decay(x), dt * _phi_decay(y)
    g = dt * torch.exp(-torch.minimum(x, y)) * _phi_decay(torch.abs(y - x))
    h = dt.square() * _double_integral(x, y)
    i0, x0 = inventory[..., 0, :], inventory[..., 1, :]
    s_i, s_x = source[..., 0, :], source[..., 1, :]
    iodine = i0 * ea + s_i * f_a
    xenon = x0 * eb + s_x * f_b + decay_i * (i0 * g + s_i * h)
    return torch.stack([iodine, xenon], dim=-2)


class PhysicalMemoryCell(nn.Module):
    """Fixed native decay constants with trainable parts supplied as rates."""
    def __init__(self, decay: torch.Tensor):
        super().__init__()
        value = torch.as_tensor(decay).clone()
        if value.shape != (2,) or torch.any(value < 0) or not torch.isfinite(value).all():
            raise ValueError("Expected two finite nonnegative native decay constants")
        self.register_buffer("decay", value)

    def forward(self, inventory, source, capture, seconds):
        return frozen_rate_step(inventory, source, capture, self.decay, seconds)


class LowRankRateMemory(nn.Module):
    """Small neural heads + a full-field, cheap physical inventory state.

    The caller supplies a *single known loading's* equilibrium context. A
    deployment model can dispatch through one context per loading while sharing
    the neural heads. `basis` is the frozen COMMON log-I/log-X POD basis (2N,r).
    This adapter does not fit/refit that basis or use its coefficients as atoms.

    `features` is obtained from available signals (e.g. SensorModeEncoder).
    `power_ratio` is prescribed total power / equilibrium total power.
    Rate corrections and initial/reset corrections start at zero. There is no
    supervised training, teacher forcing or future native-rate input here.
    """
    def __init__(
        self,
        equilibrium_inventory: torch.Tensor,
        equilibrium_source: torch.Tensor,
        equilibrium_capture: torch.Tensor,
        decay: torch.Tensor,
        basis: torch.Tensor,
        feature_size: int = 32,
        head_width: int = 32,
        shared_source: bool = False,
        pod_reference_inventory: torch.Tensor | None = None,
    ):
        super().__init__()
        eq = torch.as_tensor(equilibrium_inventory).clone()
        source = torch.as_tensor(equilibrium_source).to(eq).clone()
        capture = torch.as_tensor(equilibrium_capture).to(eq).clone()
        modes = torch.as_tensor(basis).to(eq).clone()
        if eq.ndim != 2 or eq.shape[0] != 2 or torch.any(eq <= 0):
            raise ValueError("equilibrium_inventory must be strictly positive (2,N)")
        if source.shape != eq.shape or capture.shape != eq.shape or torch.any(source < 0) or torch.any(capture < 0):
            raise ValueError("Expected nonnegative equilibrium source/capture (2,N)")
        if modes.ndim != 2 or modes.shape[0] != eq.numel():
            raise ValueError("basis must be the common log-inventory POD basis (2N,r)")
        self.n, self.rank = eq.shape[1], modes.shape[1]
        self.shared_source = bool(shared_source)
        for name, value in [("equilibrium_inventory",eq), ("equilibrium_source",source),
                            ("equilibrium_capture",capture), ("basis",modes)]:
            self.register_buffer(name, value)
        # The project's common modes have joint RMS=1, hence B.T B=2N I,
        # rather than Euclidean norm 1. General left inverse handles both.
        self.register_buffer("basis_encoder", torch.linalg.solve(modes.T @ modes, modes.T))
        pod_reference = eq if pod_reference_inventory is None else torch.as_tensor(pod_reference_inventory).to(eq)
        if pod_reference.shape != eq.shape or torch.any(pod_reference <= 0):
            raise ValueError("POD reference inventory must be positive (2,N)")
        self.register_buffer("pod_reference_inventory", pod_reference.clone())
        # Each full log-field correction is represented by r coefficients.
        # I/X rows are kept together; for a source correction only the relevant
        # species row is used. No 4553-node trainable MLP is introduced.
        groups = 3 if shared_source else 4
        self.rate_head = nn.Sequential(nn.Linear(feature_size + self.rank + 1, head_width), nn.GELU(),
                                       nn.Linear(head_width, groups * self.rank))
        self.initial_head = nn.Linear(feature_size, self.rank)
        self.reset_head = nn.Linear(feature_size + self.rank, self.rank)
        for head in (self.rate_head[-1], self.initial_head, self.reset_head):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)
        self.cell = PhysicalMemoryCell(torch.as_tensor(decay).to(eq))
        self.to(dtype=eq.dtype, device=eq.device)

    def _log_field(self, coefficients: torch.Tensor) -> torch.Tensor:
        return (coefficients @ self.basis.T).reshape(*coefficients.shape[:-1], 2, self.n)

    def initial_inventory(self, first_features: torch.Tensor) -> torch.Tensor:
        """Unknown window-start state is estimated from the common positive prior."""
        return self.equilibrium_inventory * torch.exp(self._log_field(self.initial_head(first_features)))

    def rates(self, features: torch.Tensor, power_ratio: torch.Tensor, inventory: torch.Tensor):
        groups = 3 if self.shared_source else 4
        # State feedback lets the learned rates respond to the estimated xenon
        # shape, while only r coefficients enter this neural calculation.
        inputs = torch.cat([features, self.pod_readout(inventory), power_ratio.to(features)[...,None]], -1)
        weights = self.rate_head(inputs).reshape(*features.shape[:-1], groups, self.rank)
        # Four positive residual multipliers, never raw unconstrained sources.
        if self.shared_source:
            source_i = weights[...,0,:] @ self.basis[:self.n].T
            source_x = source_i  # optional fixed effective-yield-ratio assumption
            capture_i = weights[...,1,:] @ self.basis[:self.n].T
            capture_x = weights[...,2,:] @ self.basis[self.n:].T
        else:
            source_i = weights[...,0,:] @ self.basis[:self.n].T
            source_x = weights[...,1,:] @ self.basis[self.n:].T
            capture_i = weights[...,2,:] @ self.basis[:self.n].T
            capture_x = weights[...,3,:] @ self.basis[self.n:].T
        power = power_ratio.to(features)[..., None, None]
        source = power * self.equilibrium_source * torch.exp(torch.stack([source_i,source_x],-2))
        capture = power * self.equilibrium_capture * torch.exp(torch.stack([capture_i,capture_x],-2))
        return source, capture

    def observation_reset(self, predicted: torch.Tensor, features: torch.Tensor,
                          signal_available: torch.Tensor):
        """An analysis correction, deliberately separate from physical evolution.

        A missing entire observation sets the correction to EXACT identity.
        This step changes the state estimate; it is not nuclear production.
        """
        available = signal_available.to(features.dtype)[...,None,None]
        inputs = torch.cat([features, self.pod_readout(predicted)], -1)
        correction = self._log_field(self.reset_head(inputs)) * available
        return predicted * torch.exp(correction)

    def pod_readout(self, inventory: torch.Tensor) -> torch.Tensor:
        """Coefficients read from the physical state; this does not modify it."""
        return torch.log(inventory / self.pod_reference_inventory).flatten(-2) @ self.basis_encoder.T

    def step(self, inventory, features, power_ratio, seconds, signal_available):
        source, capture = self.rates(features, power_ratio, inventory)
        predicted = self.cell(inventory, source, capture, seconds)
        posterior = self.observation_reset(predicted, features, signal_available)
        return {
            "physical_prediction": predicted,
            "posterior_inventory": posterior,
            "pod_coefficients": self.pod_readout(posterior),
            "source": source,
            "capture": capture,
        }
