"""Differentiable wall-law inversion with broadcastable parameter fields.

The scalar probes in this package differentiate the implicit root of

    R(x; theta) = x * f(y * x / nu_eff; kappa, b) - u = 0,

where ``nu_eff = max(nu, nu_floor)``.  This module extends that contract to
wall-resolved or wall-modelled fields: ``y``, ``nu``, ``nu_floor``, ``kappa``
and ``b`` may be scalars or tensors broadcastable to the tangential-velocity
field.  The forward solve is a strict FP64 bracketed bisection; the backward
pass applies the implicit function theorem elementwise.  PyTorch's broadcast
backward then reduces scalar-parameter gradients over the field.

The exact-zero velocity convention returns zero output and zero gradients.
The viscosity floor is a hard maximum: its gradient is zero when inactive and
the molecular-viscosity gradient is zero when active.  Exact ties are rejected
because the derivative is undefined at the kink.
"""

from __future__ import annotations

import numbers

import torch

from .wall_model_les.laws import reichardt_u_plus, spalding_u_plus, spalding_y_plus

__all__ = ["differentiable_solve_u_tau_field"]

_SUPPORTED_LAWS = ("log", "spalding", "reichardt")
_SUPPORTED_DTYPES = (torch.float32, torch.float64)
_RTOL = 1.0e-12
_ATOL = 1.0e-14


def _parameter_tensor(value, *, device: torch.device, name: str) -> torch.Tensor:
    if isinstance(value, torch.Tensor):
        if value.dtype not in _SUPPORTED_DTYPES:
            raise TypeError(f"{name} must be float32 or float64")
        return value.to(device=device, dtype=torch.float64)
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise TypeError(f"{name} must be a real scalar or float32/float64 tensor")
    return torch.as_tensor(value, dtype=torch.float64, device=device)


def _validate_iterations(iterations: int) -> int:
    if isinstance(iterations, bool) or not isinstance(iterations, int) or iterations < 1:
        raise ValueError("iterations must be a positive integer")
    return iterations


def _spalding_small_target(target, kappa, a):
    """Whether ``u_plus = y_plus`` is accurate to better than 1e-12 relative."""
    ku = kappa * target
    return (ku < 1.0e-3) & (a * ku.pow(4) < 1.0e-12)


def _spalding_small_series(ku, root, kappa, a, small):
    """Stable damping and inverse derivatives on the selected small branch."""
    safe_ku = torch.where(small, ku, torch.zeros_like(ku))
    safe_root = torch.where(small, root, torch.zeros_like(root))
    safe_kappa = torch.where(small, kappa, torch.ones_like(kappa))
    safe_a = torch.where(small, a, torch.zeros_like(a))
    bracket = safe_ku.pow(4) * (
        1.0 / 24.0
        + safe_ku * (1.0 / 120.0 + safe_ku * (1.0 / 720.0 + safe_ku / 5040.0))
    )
    y_u = 1.0 + safe_a * (
        safe_kappa.pow(4) * safe_root.pow(3) / 6.0
        + safe_kappa.pow(5) * safe_root.pow(4) / 24.0
        + safe_kappa.pow(6) * safe_root.pow(5) / 120.0
    )
    y_kappa_explicit = safe_a * (
        safe_kappa.pow(3) * safe_root.pow(4) / 6.0
        + safe_kappa.pow(4) * safe_root.pow(5) / 24.0
        + safe_kappa.pow(5) * safe_root.pow(6) / 120.0
    )
    return bracket, y_u, y_kappa_explicit


def _spalding_u_plus_forward(y_plus, *, kappa, a):
    """Production inverse with a stable viscous-sublayer branch.

    The historical inverse bisects on ``[0, 60]``.  Its absolute resolution is
    therefore about ``60 / 2**60`` even when the target is many orders of
    magnitude smaller.  In that regime the damping term is ``O(y_plus**4)``,
    so ``u_plus = y_plus`` is accurate when the scaled damping is negligible.
    Ordinary targets retain the production values.
    """
    target = y_plus.clamp_min(0.0)
    root = spalding_u_plus(target, kappa=kappa, a=a)
    return torch.where(_spalding_small_target(target, kappa, a), target, root)


def _law_u_plus(y_plus, *, law: str, kappa, b):
    if law == "log":
        # Use the unclamped logarithm for positive y+ so the forward equation
        # and the analytic implicit derivative describe the same function.
        safe = torch.where(y_plus > 0.0, y_plus, torch.ones_like(y_plus))
        value = torch.log(safe) / kappa + b
        return torch.where(y_plus > 0.0, value, torch.zeros_like(value))
    if law == "reichardt":
        direct = reichardt_u_plus(y_plus, kappa=kappa)
        # ``1 - exp(-z/11)`` loses all significant digits as z -> 0.  expm1
        # keeps the leading viscous term accurate without changing the
        # ordinary-range production expression.  Evaluate the stable branch
        # on a safe argument so an unselected huge-z branch cannot create NaNs.
        small = y_plus < 1.0e-3
        stable_z = torch.where(small, y_plus, torch.zeros_like(y_plus))
        stable = torch.log1p(kappa * stable_z) / kappa + 7.8 * (
            -torch.expm1(-stable_z / 11.0)
            - (stable_z / 11.0) * torch.exp(-stable_z / 3.0)
        )
        return torch.where(small, stable, direct)
    a = torch.exp(-kappa * b)
    return _spalding_u_plus_forward(y_plus, kappa=kappa, a=a)


def _solve_forward(u, y, nu_eff, kappa, b, *, law: str, iterations: int) -> torch.Tensor:
    if not bool(torch.isfinite(u).all()):
        raise ValueError("u_tangential must be finite")
    if bool((u < 0.0).any()):
        raise ValueError("u_tangential must be non-negative")
    if not bool(torch.isfinite(y).all()) or bool((y <= 0.0).any()):
        raise ValueError("y must be finite and positive")
    if not bool(torch.isfinite(nu_eff).all()) or bool((nu_eff <= 0.0).any()):
        raise ValueError("nu and nu_floor must produce a finite positive effective viscosity")
    if not bool(torch.isfinite(kappa).all()) or bool((kappa <= 0.0).any()):
        raise ValueError("kappa must be finite and positive")
    if not bool(torch.isfinite(b).all()):
        raise ValueError("b must be finite")
    if law == "spalding":
        a = torch.exp(-kappa * b)
        if not bool(torch.isfinite(a).all()) or bool((a <= 0.0).any()):
            raise ValueError("Spalding damping constant must be finite and positive")

    def residual(root: torch.Tensor) -> torch.Tensor:
        y_plus = y * root / nu_eff
        return root * _law_u_plus(y_plus, law=law, kappa=kappa, b=b) - u

    positive = u > 0.0
    viscous = torch.sqrt(u * nu_eff / y)
    viscous_high = 8.0 * viscous
    # The composite laws have u_tau ~ sqrt(u * nu_eff / y) as u -> 0+.
    # An absolute upper-bracket floor destroys that scale and, after a fixed
    # number of bisections, can leave a plausible but grossly inaccurate root.
    # The pure log law instead has a finite non-zero small-u root, so retain
    # its historical floor and ordinary-range bracket exactly.
    if law == "log":
        high = torch.maximum(viscous_high, torch.full_like(u, 1.0e-12))
    else:
        high = viscous_high
    expanded = False
    for _ in range(80):
        need = positive & (residual(high) < 0.0)
        if not bool(need.any()):
            expanded = True
            break
        high = torch.where(need, high * 4.0, high)
    if not expanded:
        raise RuntimeError("failed to expand the wall-law upper bracket")
    if not bool(torch.isfinite(high).all()):
        raise RuntimeError("wall-law upper bracket is non-finite")
    high_residual = residual(high)
    if bool((positive & ~(high_residual >= 0.0)).any()):
        raise RuntimeError("wall-law upper bracket does not straddle the root")

    low = torch.zeros_like(u)
    lo = low
    hi = high
    for _ in range(iterations):
        mid = 0.5 * (lo + hi)
        below = residual(mid) < 0.0
        lo = torch.where(below, mid, lo)
        hi = torch.where(below, hi, mid)
    root = 0.5 * (lo + hi)
    root = torch.where(u == 0.0, torch.zeros_like(root), root)
    if not bool(torch.isfinite(root).all()):
        raise RuntimeError("wall-law inversion produced a non-finite root")

    # A residual-only absolute gate accepts any root once u is below its
    # atol.  Certify the root by the relative bisection bracket width as well;
    # this is scale-free and remains meaningful for subnormal-scale speeds.
    bracket_width = hi - lo
    root_scale = torch.where(positive, root.abs(), torch.ones_like(root))
    bracket_ratio = bracket_width / root_scale
    bad_bracket = positive & (
        ~torch.isfinite(bracket_ratio) | (bracket_ratio > _RTOL)
    )
    if bool(bad_bracket.any()):
        worst = float(bracket_ratio.max().item())
        raise RuntimeError(
            f"wall-law inversion did not converge: max bracket-width/gate ratio {worst:.6e} exceeds 1"
        )

    final_residual = residual(root)
    scale = torch.maximum(u.abs(), torch.full_like(u, _ATOL))
    roundoff = (
        64.0
        * torch.finfo(torch.float64).eps
        * torch.maximum(root.abs(), torch.full_like(root, _ATOL))
    )
    allowed = _RTOL * scale + roundoff
    residual_ratio = final_residual.abs() / allowed
    if bool((~torch.isfinite(residual_ratio) | (residual_ratio > 1.0)).any()):
        worst = float(residual_ratio.max().item())
        raise RuntimeError(
            f"wall-law inversion did not converge: max residual/gate ratio {worst:.6e} exceeds 1"
        )

    if law == "spalding":
        a = torch.exp(-kappa * b)
        max_y_plus = spalding_y_plus(torch.full_like(root, 40.0), kappa=kappa, a=a)
        y_plus = y * root / nu_eff
        if bool((positive & (y_plus > max_y_plus * (1.0 + 1.0e-12))).any()):
            raise ValueError("Spalding y+ exceeds the invertible range")
    return root


class _SpaldingUPlus(torch.autograd.Function):
    """Spalding inverse with an analytic, double-backward-safe first derivative.

    The production inverse is a vectorised bisection.  Differentiating the
    Boolean branch selections in that iteration gives an incorrect second
    derivative when this inverse is itself used inside another implicit
    backward.  Keep the established forward values bit-for-bit, but expose the
    analytic derivative of ``Y(u+) = y+`` instead.
    """

    @staticmethod
    def forward(ctx, y_plus, kappa, a):
        target = y_plus.clamp_min(0.0)
        low = torch.zeros_like(target)
        high = torch.full_like(target, 60.0)
        for _ in range(60):
            mid = 0.5 * (low + high)
            below = spalding_y_plus(mid, kappa=kappa, a=a) < target
            low = torch.where(below, mid, low)
            high = torch.where(below, high, mid)
        root = 0.5 * (low + high)
        # Preserve the historical exact-zero value for direct callers while
        # stabilising positive targets in the viscous sublayer.
        small = _spalding_small_target(target, kappa, a)
        root = torch.where((target > 0.0) & small, target, root)
        ctx.save_for_backward(y_plus, kappa, a, root)
        return root

    @staticmethod
    def backward(ctx, grad_output):
        y_plus, kappa, a, root = ctx.saved_tensors
        ku = kappa * root
        exp_ku = torch.exp(ku)
        direct_bracket = exp_ku - 1.0 - ku - 0.5 * ku.square() - ku.pow(3) / 6.0
        direct_y_u = 1.0 + a * (
            kappa * exp_ku - kappa - kappa.square() * root
            - 0.5 * kappa.pow(3) * root.square()
        )
        direct_y_kappa = a * (
            root * exp_ku - root - kappa * root.square()
            - 0.5 * kappa.square() * root.pow(3)
        )
        small = _spalding_small_target(y_plus.clamp_min(0.0), kappa, a)
        series_bracket, series_y_u, series_y_kappa = _spalding_small_series(
            ku, root, kappa, a, small
        )
        bracket = torch.where(small, series_bracket, direct_bracket)
        y_u = torch.where(small, series_y_u, direct_y_u)
        y_kappa = torch.where(small, series_y_kappa, direct_y_kappa)
        if bool((~torch.isfinite(y_u) | (y_u == 0.0)).any()):
            raise RuntimeError("Spalding inverse derivative is singular or non-finite")
        grad = grad_output / y_u
        # The forward clamps negative targets to zero.  Wall-law backward only
        # evaluates positive targets, but preserve that convention for direct
        # callers and keep the mask out of the derivative arithmetic.
        active = y_plus >= 0.0
        grad = torch.where(active, grad, torch.zeros_like(grad))
        return (
            grad,
            torch.where(active, -grad * y_kappa, torch.zeros_like(grad)),
            torch.where(active, -grad * bracket, torch.zeros_like(grad)),
        )


class _FieldWallLawUTau(torch.autograd.Function):
    @staticmethod
    def forward(ctx, u, y, nu, nu_floor, kappa, b, law, iterations):
        nu_eff = torch.maximum(nu, nu_floor)
        root = _solve_forward(u, y, nu_eff, kappa, b, law=law, iterations=iterations)
        ctx.save_for_backward(u, y, nu, nu_floor, kappa, b, root)
        ctx.law = law
        return root

    @staticmethod
    def backward(ctx, grad_output):
        u, y, nu, nu_floor, kappa, b, root = ctx.saved_tensors
        grad = grad_output.to(torch.float64)
        nu_eff = torch.maximum(nu, nu_floor)
        positive = u > 0.0
        ones = torch.ones_like(root)
        x = torch.where(positive, root, ones)
        z = torch.where(positive, y * x / nu_eff, ones)

        if ctx.law == "log":
            log_z = torch.log(z)
            f = log_z / kappa + b
            f_z = 1.0 / (kappa * z)
            f_kappa = -log_z / kappa.square()
            f_b = torch.ones_like(z)
        elif ctx.law == "reichardt":
            exp_11 = torch.exp(-z / 11.0)
            exp_3 = torch.exp(-z / 3.0)
            direct_f = torch.log1p(kappa * z) / kappa + 7.8 * (
                1.0 - exp_11 - (z / 11.0) * exp_3
            )
            small = z < 1.0e-3
            stable_z = torch.where(small, z, torch.zeros_like(z))
            stable_f = torch.log1p(kappa * stable_z) / kappa + 7.8 * (
                -torch.expm1(-stable_z / 11.0)
                - (stable_z / 11.0) * torch.exp(-stable_z / 3.0)
            )
            f = torch.where(small, stable_f, direct_f)
            direct_f_z = 1.0 / (1.0 + kappa * z) + 7.8 * (
                exp_11 / 11.0 - exp_3 / 11.0 + (z / 33.0) * exp_3
            )
            stable_f_z = 1.0 / (1.0 + kappa * stable_z) + 7.8 * (
                -torch.exp(-stable_z / 11.0)
                * torch.expm1(-stable_z * (1.0 / 3.0 - 1.0 / 11.0))
                / 11.0
                + (stable_z / 33.0) * torch.exp(-stable_z / 3.0)
            )
            f_z = torch.where(small, stable_f_z, direct_f_z)
            f_kappa = (kappa * z / (1.0 + kappa * z) - torch.log1p(kappa * z)) / kappa.square()
            f_b = torch.zeros_like(z)
        else:
            a = torch.exp(-kappa * b)
            u_plus = _SpaldingUPlus.apply(z, kappa, a)
            ku = kappa * u_plus
            exp_ku = torch.exp(ku)
            direct_bracket = exp_ku - 1.0 - ku - 0.5 * ku.square() - ku.pow(3) / 6.0
            direct_y_u = 1.0 + a * (
                kappa * exp_ku
                - kappa
                - kappa.square() * u_plus
                - 0.5 * kappa.pow(3) * u_plus.square()
            )
            direct_y_kappa_explicit = a * (
                u_plus * exp_ku
                - u_plus
                - kappa * u_plus.square()
                - 0.5 * kappa.square() * u_plus.pow(3)
            )
            small = _spalding_small_target(z, kappa, a)
            series_bracket, series_y_u, series_y_kappa_explicit = _spalding_small_series(
                ku, u_plus, kappa, a, small
            )
            bracket = torch.where(small, series_bracket, direct_bracket)
            y_u = torch.where(small, series_y_u, direct_y_u)
            y_kappa_explicit = torch.where(
                small, series_y_kappa_explicit, direct_y_kappa_explicit
            )
            y_kappa = y_kappa_explicit - b * a * bracket
            y_b = -kappa * a * bracket
            f = u_plus
            f_z = 1.0 / y_u
            f_kappa = -y_kappa / y_u
            f_b = -y_b / y_u

        r_x = f + x * f_z * (y / nu_eff)
        r_kappa = x * f_kappa
        r_b = x * f_b
        r_nu = -x * f_z * z / nu_eff
        r_y = x * f_z * x / nu_eff

        bad = positive & (~torch.isfinite(r_x) | (r_x == 0.0))
        if bool(bad.any()):
            raise RuntimeError("implicit wall-law derivative is singular or non-finite")
        safe_r_x = torch.where(positive, r_x, torch.ones_like(r_x))
        factor = torch.where(positive, -grad / safe_r_x, torch.zeros_like(grad))
        grad_u = torch.where(positive, grad / safe_r_x, torch.zeros_like(grad))
        grad_y = factor * r_y
        grad_nu_eff = factor * r_nu
        grad_kappa = factor * r_kappa
        grad_b = factor * r_b
        active_floor = nu_floor > nu
        grad_nu = torch.where(active_floor, torch.zeros_like(grad_nu_eff), grad_nu_eff)
        grad_floor = torch.where(active_floor, grad_nu_eff, torch.zeros_like(grad_nu_eff))
        return grad_u, grad_y, grad_nu, grad_floor, grad_kappa, grad_b, None, None


def differentiable_solve_u_tau_field(
    u_tangential: torch.Tensor,
    y: float | torch.Tensor,
    nu: float | torch.Tensor,
    *,
    nu_floor: float | torch.Tensor = 0.0,
    law: str = "spalding",
    kappa: float | torch.Tensor = 0.41,
    b: float | torch.Tensor = 5.2,
    iterations: int = 100,
) -> torch.Tensor:
    """Invert a wall law with scalar or broadcastable tensor parameters.

    All parameters are evaluated in FP64.  The result has the shape, dtype and
    device of ``u_tangential``; gradients flow back through dtype conversion and
    broadcasting to the original inputs.  ``y`` and ``nu`` must be positive,
    ``nu_floor`` non-negative, and ``kappa`` positive.  Exact ``nu_floor == nu``
    ties are rejected elementwise because the maximum has no unique derivative.
    """
    if not isinstance(u_tangential, torch.Tensor):
        raise TypeError("u_tangential must be a torch.Tensor")
    if u_tangential.dtype not in _SUPPORTED_DTYPES:
        raise TypeError("u_tangential must be float32 or float64")
    if not isinstance(law, str):
        raise TypeError("law must be a string")
    key = law.lower()
    if key not in _SUPPORTED_LAWS:
        raise ValueError(f"unknown wall law {law!r}; expected one of {_SUPPORTED_LAWS}")
    iterations = _validate_iterations(iterations)

    device = u_tangential.device
    u64 = u_tangential.to(dtype=torch.float64)
    y64 = _parameter_tensor(y, device=device, name="y")
    nu64 = _parameter_tensor(nu, device=device, name="nu")
    floor64 = _parameter_tensor(nu_floor, device=device, name="nu_floor")
    kappa64 = _parameter_tensor(kappa, device=device, name="kappa")
    b64 = _parameter_tensor(b, device=device, name="b")
    try:
        u_b, y_b, nu_b, floor_b, kappa_b, b_b = torch.broadcast_tensors(
            u64, y64, nu64, floor64, kappa64, b64
        )
    except RuntimeError as exc:
        raise ValueError("wall-law parameters must be broadcastable to u_tangential") from exc
    if u_b.shape != u_tangential.shape:
        raise ValueError("wall-law parameters must be broadcastable to u_tangential")
    if not bool(torch.isfinite(nu_b).all()) or bool((nu_b <= 0.0).any()):
        raise ValueError("nu must be finite and positive")
    if not bool(torch.isfinite(floor_b).all()) or bool((floor_b < 0.0).any()):
        raise ValueError("nu_floor must be finite and non-negative")
    if bool((floor_b == nu_b).any()):
        raise ValueError("nu_floor == nu is a non-differentiable kink")

    root = _FieldWallLawUTau.apply(u_b, y_b, nu_b, floor_b, kappa_b, b_b, key, iterations)
    return root.to(dtype=u_tangential.dtype)
