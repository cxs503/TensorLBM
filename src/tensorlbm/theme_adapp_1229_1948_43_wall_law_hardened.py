"""Fail-closed wall-law inversion with an implicit differentiable wrapper.

This module is an additive companion to :mod:`tensorlbm.wall_model_les.laws`.
It keeps the historical solver unchanged as a negative control while providing
a stricter inversion path for AD experiments and for callers that need invalid
inputs, non-converged iterations, and out-of-range Spalding states to fail
loudly instead of returning a plausible-looking number.

The pure log law is not physically valid in the viscous sublayer.  For backward
compatibility this module preserves the historical convention ``u_tau(0) = 0``
and zero parameter gradients at exactly zero velocity; that convention is not
claimed to be the ``u -> 0+`` limit of the pure log law.
"""

from __future__ import annotations

import math

import torch

from .wall_model_les.laws import (
    law_u_plus,
    spalding_A_from_B,
    spalding_u_plus,
    spalding_y_plus,
)

__all__ = ["solve_u_tau_hardened", "differentiable_solve_u_tau_hardened"]

_SUPPORTED_DTYPES = (torch.float32, torch.float64)
_SUPPORTED_LAWS = ("log", "spalding", "reichardt")


def _scalar_tensor(value, *, device: torch.device, name: str) -> torch.Tensor:
    if isinstance(value, torch.Tensor):
        if value.dtype not in _SUPPORTED_DTYPES:
            raise TypeError(f"{name} must be float32 or float64")
        if value.numel() != 1:
            raise ValueError(f"{name} must be a scalar")
        tensor = value.to(device=device, dtype=torch.float64)
    else:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"{name} must be a real scalar")
        tensor = torch.as_tensor(value, dtype=torch.float64, device=device)
    if not bool(torch.isfinite(tensor)):
        raise ValueError(f"{name} must be finite")
    return tensor.reshape(())


def _positive_scalar(value, *, device: torch.device, name: str) -> torch.Tensor:
    tensor = _scalar_tensor(value, device=device, name=name)
    if float(tensor) <= 0.0:
        raise ValueError(f"{name} must be positive")
    return tensor


def _validate_iterations(iterations: int) -> int:
    if isinstance(iterations, bool) or not isinstance(iterations, int):
        raise TypeError("iterations must be an integer")
    if iterations < 1:
        raise ValueError("iterations must be positive")
    if iterations > 10000:
        raise ValueError("iterations must not exceed 10000")
    return iterations


def _validate_rtol_atol(rtol: float, atol: float) -> tuple[float, float]:
    for name, value in (("rtol", rtol), ("atol", atol)):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"{name} must be a real scalar")
        if not math.isfinite(float(value)) or float(value) <= 0.0:
            raise ValueError(f"{name} must be finite and positive")
    return float(rtol), float(atol)


def solve_u_tau_hardened(
    u_tangential: torch.Tensor,
    y: float | torch.Tensor,
    nu: float | torch.Tensor,
    *,
    law: str = "spalding",
    kappa: float | torch.Tensor = 0.41,
    b: float | torch.Tensor = 5.2,
    iterations: int = 100,
    rtol: float = 1.0e-11,
    atol: float = 1.0e-14,
) -> torch.Tensor:
    """Invert a wall law with strict validation and a convergence gate.

    The returned tensor is FP64 on the input device.  A zero lower bracket is
    used for every law: the viscous estimate is not a lower bound for the
    Reichardt law over its buffer-layer range.  The upper bracket is expanded
    before bisection, and the final model residual must satisfy the declared
    relative/absolute tolerance.  Spalding requests above the invertible
    ``u+ <= 40`` range are rejected rather than silently saturated.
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
    rtol, atol = _validate_rtol_atol(rtol, atol)

    device = u_tangential.device
    u = u_tangential.detach().to(dtype=torch.float64)
    if not bool(torch.isfinite(u).all()):
        raise ValueError("u_tangential must be finite")
    if bool((u < 0.0).any()):
        raise ValueError("u_tangential must be non-negative")

    y_t = _positive_scalar(y, device=device, name="y")
    nu_t = _positive_scalar(nu, device=device, name="nu")
    kappa_t = _positive_scalar(kappa, device=device, name="kappa")
    b_t = _scalar_tensor(b, device=device, name="b")
    y_value = float(y_t)
    nu_value = float(nu_t)
    kappa_value = float(kappa_t)
    b_value = float(b_t)

    a_value = None
    if key == "spalding":
        try:
            a_value = spalding_A_from_B(kappa_value, b_value)
        except OverflowError as exc:
            raise ValueError("Spalding damping constant is not finite") from exc
        if not math.isfinite(a_value) or a_value <= 0.0:
            raise ValueError("Spalding damping constant must be finite and positive")

    def residual(root: torch.Tensor) -> torch.Tensor:
        y_plus = y_value * root / nu_value
        if key == "log":
            # The historical helper clamps y+ to 1e-12.  The strict companion
            # evaluates the actual log law for every positive y+ so its forward
            # residual and implicit backward use the same discrete equation.
            safe_y_plus = torch.where(
                y_plus > 0.0, y_plus, torch.ones_like(y_plus)
            )
            value = root * (torch.log(safe_y_plus) / kappa_value + b_value) - u
            return torch.where(y_plus > 0.0, value, -u)
        return root * law_u_plus(
            y_plus,
            law=key,
            kappa=kappa_value,
            b=b_value,
        ) - u

    viscous = torch.sqrt(u * nu_value / y_value)
    high = torch.maximum(8.0 * viscous, torch.full_like(u, 1.0e-12))
    for _ in range(80):
        need = residual(high) < 0.0
        if not bool(need.any()):
            break
        high = torch.where(need, high * 4.0, high)
    else:  # pragma: no cover - defensive guard for pathological inputs
        raise RuntimeError("failed to expand the wall-law upper bracket")

    if not bool(torch.isfinite(high).all()) or bool((residual(high) < 0.0).any()):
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

    # Preserve the established exact-zero convention.  For the pure log law
    # this is explicitly a convention, not the one-sided physical limit.
    root = torch.where(u == 0.0, torch.zeros_like(u), root)
    if not bool(torch.isfinite(root).all()):
        raise RuntimeError("wall-law inversion produced a non-finite root")

    final_residual = residual(root)
    scale = torch.maximum(u.abs(), torch.full_like(u, atol))
    # A pure log-law root can have ``f(y+)`` at roundoff even when the root
    # itself is well resolved.  Include a root-scaled roundoff floor so the
    # guard rejects genuinely loose iteration budgets without rejecting a
    # converged tiny-velocity limit merely because ``u`` is subnormal.
    roundoff = (
        64.0
        * torch.finfo(torch.float64).eps
        * torch.maximum(root.abs(), torch.full_like(root, atol))
    )
    allowed = rtol * scale + roundoff
    residual_ratio = final_residual.abs() / allowed
    if bool((residual_ratio > 1.0).any()):
        worst = float(residual_ratio.max().item())
        raise RuntimeError(
            "wall-law inversion did not converge: "
            f"max residual/gate ratio {worst:.6e} exceeds 1"
        )

    if key == "spalding":
        y_plus = y_value * root / nu_value
        max_y_plus = float(
            spalding_y_plus(
                torch.tensor(40.0, dtype=torch.float64, device=device),
                kappa=kappa_value,
                a=a_value,
            )
        )
        if not math.isfinite(max_y_plus):
            raise ValueError("Spalding invertible range is not finite")
        if bool((y_plus > max_y_plus * (1.0 + 1.0e-12)).any()):
            raise ValueError(
                "Spalding y+ exceeds the invertible range; "
                f"maximum is {max_y_plus:.6e}"
            )

    return root


class _ImplicitHardenedWallLawUTau(torch.autograd.Function):
    @staticmethod
    def forward(ctx, u, y, nu, nu_floor, kappa, b, law, iterations):
        u64 = u.detach().to(torch.float64)
        y64 = y.detach().to(torch.float64)
        nu64 = nu.detach().to(torch.float64)
        floor64 = nu_floor.detach().to(torch.float64)
        kappa64 = kappa.detach().to(torch.float64)
        b64 = b.detach().to(torch.float64)

        if not bool(torch.isfinite(u64).all()):
            raise ValueError("u_tangential must be finite")
        if bool((u64 < 0.0).any()):
            raise ValueError("u_tangential must be non-negative")
        if float(y64) <= 0.0:
            raise ValueError("y must be positive")
        if float(nu64) <= 0.0:
            raise ValueError("nu must be positive")
        if float(floor64) < 0.0:
            raise ValueError("nu_floor must be non-negative")
        if float(kappa64) <= 0.0:
            raise ValueError("kappa must be positive")
        if float(floor64) == float(nu64):
            raise ValueError("nu_floor == nu is a non-differentiable kink")

        nu_eff = torch.maximum(nu64, floor64)
        root64 = solve_u_tau_hardened(
            u64,
            float(y64),
            float(nu_eff),
            law=law,
            kappa=float(kappa64),
            b=float(b64),
            iterations=iterations,
        )
        ctx.save_for_backward(u64, y64, nu64, floor64, kappa64, b64, root64)
        ctx.law = law
        ctx.input_dtypes = (u.dtype, y.dtype, nu.dtype, nu_floor.dtype, kappa.dtype, b.dtype)
        return root64.to(dtype=u.dtype, device=u.device)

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
            f = torch.log1p(kappa * z) / kappa + 7.8 * (
                1.0 - exp_11 - (z / 11.0) * exp_3
            )
            f_z = 1.0 / (1.0 + kappa * z) + 7.8 * (
                exp_11 / 11.0 - exp_3 / 11.0 + (z / 33.0) * exp_3
            )
            f_kappa = (
                kappa * z / (1.0 + kappa * z) - torch.log1p(kappa * z)
            ) / kappa.square()
            f_b = torch.zeros_like(z)
        else:  # spalding
            a = torch.exp(-kappa * b)
            u_plus = spalding_u_plus(
                z,
                kappa=float(kappa),
                a=float(a),
            ).to(torch.float64)
            ku = kappa * u_plus
            exp_ku = torch.exp(ku)
            bracket = exp_ku - 1.0 - ku - 0.5 * ku.square() - ku.pow(3) / 6.0
            y_u = 1.0 + a * (
                kappa * exp_ku
                - kappa
                - kappa.square() * u_plus
                - 0.5 * kappa.pow(3) * u_plus.square()
            )
            y_kappa_explicit = a * (
                u_plus * exp_ku
                - u_plus
                - kappa * u_plus.square()
                - 0.5 * kappa.square() * u_plus.pow(3)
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

        safe_r_x = torch.where(positive, r_x, torch.ones_like(r_x))
        factor = torch.where(positive, -grad / safe_r_x, torch.zeros_like(grad))
        grad_u = torch.where(positive, grad / safe_r_x, torch.zeros_like(grad))
        grad_y = (factor * r_y).sum()
        grad_nu_eff = (factor * r_nu).sum()
        grad_kappa = (factor * r_kappa).sum()
        grad_b = (factor * r_b).sum()
        active_floor = nu_floor > nu
        grad_nu = torch.where(active_floor, torch.zeros_like(grad_nu_eff), grad_nu_eff)
        grad_floor = torch.where(active_floor, grad_nu_eff, torch.zeros_like(grad_nu_eff))

        dtypes = ctx.input_dtypes
        return (
            grad_u.to(dtype=dtypes[0]),
            grad_y.to(dtype=dtypes[1]),
            grad_nu.to(dtype=dtypes[2]),
            grad_floor.to(dtype=dtypes[3]),
            grad_kappa.to(dtype=dtypes[4]),
            grad_b.to(dtype=dtypes[5]),
            None,
            None,
        )


def differentiable_solve_u_tau_hardened(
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
    """Differentiable counterpart of :func:`solve_u_tau_hardened`.

    The forward value is the strict FP64 inversion cast back to the velocity
    dtype.  The custom backward applies the implicit function theorem to the
    same discrete root.  As in the historical probe, the exact-zero velocity
    convention returns zero gradients.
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
    y_t = _positive_scalar(y, device=device, name="y")
    nu_t = _positive_scalar(nu, device=device, name="nu")
    floor_t = _scalar_tensor(nu_floor, device=device, name="nu_floor")
    if float(floor_t) < 0.0:
        raise ValueError("nu_floor must be non-negative")
    kappa_t = _positive_scalar(kappa, device=device, name="kappa")
    b_t = _scalar_tensor(b, device=device, name="b")
    return _ImplicitHardenedWallLawUTau.apply(
        u_tangential,
        y_t,
        nu_t,
        floor_t,
        kappa_t,
        b_t,
        key,
        iterations,
    )
