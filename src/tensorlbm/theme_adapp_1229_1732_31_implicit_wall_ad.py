"""Differentiable implicit inversion of the WMLES law of the wall.

The production :func:`tensorlbm.wall_model_les.laws.solve_u_tau` finds the
friction velocity by bisection.  Its branch decisions are discrete, so a
wall-law coefficient passed as a tensor does not receive the implicit
derivative of the root.  This module keeps the production forward solve and
adds a custom backward pass based on the implicit function theorem::

    R(x; theta) = x * f(y * x / nu_eff; kappa, B) - u = 0
    dx/dtheta = -(dR/dtheta) / (dR/dx)

Here ``x`` is the friction velocity, ``nu_eff = max(nu, nu_floor)``, and
``theta`` denotes the learnable wall-model parameters.  The implementation is
an AD application probe, not a replacement for the production solver.  It
supports the log, Spalding, and Reichardt laws already present in the WMLES
module.

The viscosity floor is treated as a hard maximum.  Its gradient is zero when
inactive.  The exact tie ``nu_floor == nu`` is rejected because the derivative
is undefined at that kink.  At exactly zero tangential velocity the root and
all parameter gradients are defined to be zero; the derivative with respect
to velocity is singular there and is also returned as zero by convention.
"""

from __future__ import annotations

import torch

from .wall_model_les.laws import solve_u_tau, spalding_u_plus

__all__ = ["differentiable_solve_u_tau"]

_SUPPORTED_LAWS = ("log", "spalding", "reichardt")
_SUPPORTED_DTYPES = (torch.float32, torch.float64)


def _scalar_tensor(value, *, device: torch.device, name: str) -> torch.Tensor:
    if isinstance(value, torch.Tensor):
        if value.dtype not in _SUPPORTED_DTYPES:
            raise TypeError(f"{name} must be float32 or float64")
        tensor = value.to(device=device)
    else:
        # Python scalars keep double precision even when the velocity field is
        # FP32, matching the production solver's scalar-parameter convention.
        tensor = torch.as_tensor(value, dtype=torch.float64, device=device)
    if tensor.numel() != 1:
        raise ValueError(f"{name} must be a scalar")
    return tensor.reshape(())


class _ImplicitWallLawUTau(torch.autograd.Function):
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
        if not bool(torch.isfinite(y64)) or float(y64) <= 0.0:
            raise ValueError("y must be finite and positive")
        if not bool(torch.isfinite(nu64)) or float(nu64) <= 0.0:
            raise ValueError("nu must be finite and positive")
        if not bool(torch.isfinite(floor64)) or float(floor64) < 0.0:
            raise ValueError("nu_floor must be finite and non-negative")
        if not bool(torch.isfinite(kappa64)) or float(kappa64) <= 0.0:
            raise ValueError("kappa must be finite and positive")
        if not bool(torch.isfinite(b64)):
            raise ValueError("b must be finite")
        if float(floor64) == float(nu64):
            raise ValueError("nu_floor == nu is a non-differentiable kink")

        nu_eff = torch.maximum(nu64, floor64)
        root64 = solve_u_tau(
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
        elif ctx.law == "spalding":
            # Spalding is supplied as y+ = Y(u+).  Recover u+ at the root and
            # differentiate the inverse map Y(u+) = z analytically.
            a = torch.exp(-kappa * b)
            u_plus = spalding_u_plus(z, kappa=float(kappa), a=float(a)).to(torch.float64)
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
        else:  # pragma: no cover - validated by the public wrapper
            raise ValueError(f"unsupported wall law {ctx.law!r}")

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
        grad_nu = torch.where(
            active_floor,
            torch.zeros_like(grad_nu_eff),
            grad_nu_eff,
        )
        grad_floor = torch.where(
            active_floor,
            grad_nu_eff,
            torch.zeros_like(grad_nu_eff),
        )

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


def differentiable_solve_u_tau(
    u_tangential: torch.Tensor,
    y: float | torch.Tensor,
    nu: float | torch.Tensor,
    *,
    nu_floor: float | torch.Tensor = 0.0,
    law: str = "spalding",
    kappa: float | torch.Tensor = 0.41,
    b: float | torch.Tensor = 5.2,
    iterations: int = 80,
) -> torch.Tensor:
    """Solve the WMLES friction velocity with implicit parameter gradients.

    Parameters are scalar tensors or Python numbers.  ``u_tangential`` may have
    any shape and must be FP32 or FP64.  The returned tensor has the same shape,
    dtype, and device as ``u_tangential``.  The forward value is produced by the
    existing production :func:`solve_u_tau`, so this probe does not introduce a
    second numerical root finder.
    """
    u = torch.as_tensor(u_tangential)
    if u.dtype not in _SUPPORTED_DTYPES:
        raise TypeError("u_tangential must be float32 or float64")
    key = law.lower()
    if key not in _SUPPORTED_LAWS:
        raise ValueError(f"unknown wall law {law!r}; expected one of {_SUPPORTED_LAWS}")
    if not isinstance(iterations, int) or iterations < 1:
        raise ValueError("iterations must be a positive integer")

    device = u.device
    y_t = _scalar_tensor(y, device=device, name="y")
    nu_t = _scalar_tensor(nu, device=device, name="nu")
    floor_t = _scalar_tensor(nu_floor, device=device, name="nu_floor")
    kappa_t = _scalar_tensor(kappa, device=device, name="kappa")
    b_t = _scalar_tensor(b, device=device, name="b")
    return _ImplicitWallLawUTau.apply(
        u,
        y_t,
        nu_t,
        floor_t,
        kappa_t,
        b_t,
        key,
        iterations,
    )
