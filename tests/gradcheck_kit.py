"""Gradient-comparison kit shared by the tensor-series repositories.

The same file is vendored under ``tests/`` of every repository in the series so
that a gradient checked in one solver is checked the same way in the others:
reverse-mode autograd against a central finite difference, in float64, with
explicit guards against the five ways a naive comparison passes when it should
not:

1. mechanised constraints -- an input that the objective never touches must be
   reported, not silently given an empty gradient; frozen degrees of freedom
   are checked with ``check_zero_gradient`` on their sub-block;
2. near-zero components -- the error is measured against the largest component
   of the gradient, never component by component;
3. physically zero gradients -- asserted to be exactly zero, never "close to
   the finite difference";
4. finite-difference step -- the step is swept over decades and the *best* step
   must clear the tolerance; a single step can sit on the rounding floor
   (``check_fd_floor`` demonstrates the floor on a curved objective);
5. fp32 parameters -- every tensor must be float64.

The kit is test-only: it is not part of any package.
"""

from __future__ import annotations

import torch

__all__ = [
    "FD_STEPS",
    "central_fd",
    "central_fd_batched",
    "check_fd_floor",
    "check_gradient",
    "check_zero_gradient",
    "fd_sweep",
    "format_sweep",
    "perturbation_stack",
    "rel_error",
    "require_float64",
]

# Relative perturbations of the inputs, one per decade.
FD_STEPS = (1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8, 1e-9, 1e-10)


def require_float64(*tensors: torch.Tensor) -> None:
    """Trap 5: float32 inputs lose the digits the comparison is made with."""
    for tensor in tensors:
        if torch.is_tensor(tensor) and tensor.is_floating_point() and tensor.dtype != torch.float64:
            raise AssertionError(f"gradient checks need float64 inputs, got {tensor.dtype}")


def _perturbation(x: torch.Tensor, step: float) -> tuple[torch.Tensor, torch.Tensor]:
    """``(x, h)`` in float64; element ``k`` of ``x`` is perturbed by ``h_k``.

    ``step`` is relative to the magnitude of the component itself,
    ``h_k = step * |x_k|``; a component that is exactly zero is perturbed by
    ``step * max|x|`` instead.  A parameter vector routinely mixes magnitudes
    (a stiffness of 2000 N/m next to a radius of 0.1 m), and a step tied to
    the largest component would turn the small ones into a different model.
    """
    require_float64(x)
    x0 = x.detach().to(torch.float64)
    scale = x0.abs().max()
    if not bool(scale > 0):
        scale = torch.ones_like(scale)
    return x0, step * torch.where(x0 != 0, x0.abs(), scale)


def central_fd(fn, x: torch.Tensor, step: float) -> torch.Tensor:
    """Central finite difference of the scalar ``fn`` at ``x``.

    ``fn`` maps a tensor of any shape to a scalar tensor; the result has the
    shape of ``x``.  Every perturbed input is evaluated in its own call; use
    :func:`central_fd_batched` when the objective can evaluate many inputs at
    once.
    """
    x0, h = _perturbation(x, step)
    grad = torch.zeros_like(x0)
    flat, grad_flat, h_flat = x0.reshape(-1), grad.reshape(-1), h.reshape(-1)
    for k in range(flat.numel()):
        plus, minus = x0.clone(), x0.clone()
        plus.reshape(-1)[k] += h_flat[k]
        minus.reshape(-1)[k] -= h_flat[k]
        grad_flat[k] = (fn(plus) - fn(minus)) / (2.0 * h_flat[k])
    return grad


def perturbation_stack(x: torch.Tensor, step: float) -> tuple[torch.Tensor, torch.Tensor]:
    """The ``2n`` inputs of a central difference at ``x``, and their steps.

    Returns ``(stack, h)``: ``stack`` has shape ``(2n, *x.shape)`` where ``n``
    is the number of components of ``x``; member ``2k`` is ``x`` with ``h[k]``
    added to component ``k`` and member ``2k+1`` is ``x`` with it subtracted.
    Exposed so that a test can look at the whole batch -- for instance to
    assert that a discrete event (bond failure, contact activation) occurs in
    the same step for every member: if it does not, the difference is not
    taken on the same branch as the autograd gradient.
    """
    x0, h = _perturbation(x, step)
    flat, h_flat = x0.reshape(-1), h.reshape(-1)
    k = torch.arange(flat.numel(), device=x0.device)
    stack = (
        x0.unsqueeze(0).expand(2 * flat.numel(), *x0.shape).clone().reshape(2 * flat.numel(), -1)
    )
    stack[2 * k, k] += h_flat
    stack[2 * k + 1, k] -= h_flat
    return stack.reshape(2 * flat.numel(), *x0.shape), h_flat


def central_fd_batched(fn_batch, x: torch.Tensor, step: float) -> torch.Tensor:
    """Central finite difference with all ``2n`` evaluations in one call.

    ``fn_batch`` maps a stack of inputs, shape ``(E, *x.shape)``, to a 1-D
    tensor of ``E`` objective values and must evaluate every member
    independently of the others (a batched rollout does).  The evaluations run
    under ``no_grad``.
    """
    x0, _ = _perturbation(x, step)
    stack, h_flat = perturbation_stack(x, step)
    with torch.no_grad():
        values = fn_batch(stack)
    if not torch.is_tensor(values) or tuple(values.shape) != (2 * h_flat.numel(),):
        shape = tuple(values.shape) if torch.is_tensor(values) else type(values)
        raise AssertionError(
            "fn_batch must return one scalar per member, shape "
            f"{(2 * h_flat.numel(),)}; got {shape}"
        )
    return ((values[0::2] - values[1::2]) / (2.0 * h_flat)).reshape(x0.shape)


def rel_error(ad: torch.Tensor, fd: torch.Tensor) -> float:
    """``|ad - fd|_inf / max(|ad|_inf, |fd|_inf)``; zero when both are zero.

    The denominator is the largest component (trap 2): a component whose true
    gradient is near zero must not dominate the comparison.
    """
    require_float64(ad, fd)
    denominator = torch.clamp(ad.detach().abs().max(), min=fd.detach().abs().max())
    if not bool(denominator > 0):
        return 0.0
    return float((ad.detach() - fd.detach()).abs().max() / denominator)


def fd_sweep(
    fn, x: torch.Tensor, ad: torch.Tensor, steps=FD_STEPS, fn_batch=None, zero=None
) -> dict[float, float]:
    """Relative error of the central difference against ``ad`` for every step.

    ``fn_batch``, when given, replaces the per-input ``fn`` inside the
    difference (see :func:`central_fd_batched`).  ``zero`` masks the
    components that are left out (see :func:`check_gradient`).
    """
    require_float64(x, ad)
    difference = central_fd_batched if fn_batch is not None else central_fd
    evaluator = fn_batch if fn_batch is not None else fn
    keep = torch.ones_like(ad, dtype=torch.bool) if zero is None else ~zero.to(torch.bool)
    return {step: rel_error(difference(evaluator, x, step)[keep], ad[keep]) for step in steps}


def format_sweep(sweep: dict[float, float]) -> str:
    return " ".join(f"{step:.0e}:{error:.2e}" for step, error in sweep.items())


def autograd_of(fn, x: torch.Tensor) -> torch.Tensor:
    """Gradient of the scalar ``fn`` at ``x``, as a tensor shaped like ``x``."""
    require_float64(x)
    leaf = x.detach().to(torch.float64).clone().requires_grad_(True)
    value = fn(leaf)
    if not value.requires_grad:
        raise AssertionError(
            "the objective does not require grad: a no_grad context or a "
            "detached constant disconnects it from its inputs"
        )
    if value.numel() != 1:
        raise AssertionError("the objective must be scalar")
    try:
        (grad,) = torch.autograd.grad(value, leaf)
    except RuntimeError as error:  # trap 1: input never reached the graph
        raise AssertionError(f"the objective does not depend on its input: {error}") from error
    if not bool(torch.isfinite(grad).all()):
        raise AssertionError("autograd returned a non-finite gradient")
    return grad


def check_gradient(
    fn,
    x: torch.Tensor,
    *,
    tol: float = 1e-6,
    steps=FD_STEPS,
    name: str = "",
    fn_batch=None,
    zero=None,
) -> dict[float, float]:
    """Assert that autograd of ``fn`` at ``x`` agrees with its central difference.

    The comparison must clear ``tol`` for at least one step of the sweep
    (trap 4) and the autograd gradient must be non-zero, otherwise the check
    would be vacuous.  ``fn_batch`` evaluates a whole sweep in one batched call
    when the objective supports it.

    ``zero`` (trap 3) is an optional boolean mask, shaped like ``x``, of the
    components whose gradient vanishes by construction while the others do
    not.  Autograd must return rounding debris on them -- at least ``1e12``
    times smaller than the largest live component -- and they are left out of
    the difference, where the comparison would be ``0/0``.  Returns the sweep
    ``{step: relative error}``.
    """
    ad = autograd_of(fn, x)
    if zero is None:
        if not bool(ad.abs().max() > 0):
            raise AssertionError(
                f"{name}: autograd gradient is identically zero; use "
                "check_zero_gradient if that is the expected physics"
            )
    else:
        zero = zero.to(torch.bool)
        if bool(zero.all()):
            raise AssertionError(
                f"{name}: every component is declared zero-gradient; use check_zero_gradient"
            )
        live = float(ad[~zero].abs().max())
        if not live > 0:
            raise AssertionError(
                f"{name}: autograd gradient is identically zero; use "
                "check_zero_gradient if that is the expected physics"
            )
        debris = float(ad[zero].abs().max())
        if debris > 1e-12 * live:
            raise AssertionError(
                f"{name}: components declared zero-gradient carry autograd gradient "
                f"{debris:.3e} against a largest live component of {live:.3e}"
            )
    sweep = fd_sweep(fn, x, ad, steps, fn_batch, zero)
    best = min(sweep, key=sweep.get)
    if sweep[best] >= tol:
        raise AssertionError(
            f"{name}: autograd vs central FD, best relative error "
            f"{sweep[best]:.3e} at step {best:.0e} >= {tol:.0e}; sweep: "
            f"{format_sweep(sweep)}"
        )
    return sweep


def check_zero_gradient(
    fn, x: torch.Tensor, *, tol: float = 1e-12, steps=FD_STEPS, name: str = ""
) -> float:
    """Trap 3: the gradient is zero by construction (conservation, cap, frozen).

    Autograd must return exactly zero and the objective must still be connected
    to ``x``.  The central difference is then pure rounding noise; its size
    relative to the objective is returned for inspection (it is bounded by
    ``tol`` over the sweep).  Returns the largest such relative noise.
    """
    grad = autograd_of(fn, x)
    if bool(grad.abs().max() > 0):
        raise AssertionError(
            f"{name}: gradient should be exactly zero, autograd gives "
            f"{float(grad.detach().abs().max()):.3e}"
        )
    x0 = x.detach().to(torch.float64)
    objective = fn(x0)
    if not bool(objective.abs() > 0):
        raise AssertionError(f"{name}: objective is zero; the check is vacuous")
    unit = x0.abs().max().clamp_min(1.0)
    noise = 0.0
    for step in steps:
        fd = central_fd(fn, x0, step)
        noise = max(noise, float(fd.abs().max() * unit / objective.abs()))
    if noise > tol:
        raise AssertionError(
            f"{name}: finite difference of a zero gradient reaches {noise:.3e} "
            f"of the objective (> {tol:.0e})"
        )
    return noise


def check_fd_floor(fn, x: torch.Tensor, *, steps=FD_STEPS) -> dict[float, float]:
    """Trap 4, demonstrated on a *curved* objective: the sweep must be U-shaped.

    The smallest step must sit on the rounding floor, i.e. be at least a
    hundred times worse than the best step.  If it is not, the objective is too
    flat or the gradient too small for a single-step comparison to mean
    anything.  Returns the sweep.
    """
    sweep = fd_sweep(fn, x, autograd_of(fn, x), steps)
    best = min(sweep.values())
    if not sweep[steps[-1]] >= 100.0 * best:
        raise AssertionError(
            f"finite-difference sweep has no rounding floor: {format_sweep(sweep)}"
        )
    return sweep
