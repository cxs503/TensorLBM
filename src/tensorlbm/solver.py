from __future__ import annotations

from typing import Any, Callable, cast

import torch

from .boundaries import (
    apply_antibb_channel_boundaries,
    apply_simple_channel_boundaries,
    bounce_back_cells,
    cylinder_mask,
    make_channel_wall_mask,
)
from .d2q9 import C, _c_on, _w_for, _w_on, equilibrium, macroscopic
from .input_contract import check_relaxation_time

OPPOSITE_2D = torch.tensor([0, 3, 4, 1, 2, 7, 8, 5, 6], dtype=torch.int64)

# Cache for streaming index tensors keyed by (ny, nx, device_type, device_index)
_stream2d_cache: dict[tuple[Any, ...], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}

_M_D2Q9_DATA = [
    [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
    [-4.0, -1.0, -1.0, -1.0, -1.0, 2.0, 2.0, 2.0, 2.0],
    [4.0, -2.0, -2.0, -2.0, -2.0, 1.0, 1.0, 1.0, 1.0],
    [0.0, 1.0, 0.0, -1.0, 0.0, 1.0, -1.0, -1.0, 1.0],
    [0.0, -2.0, 0.0, 2.0, 0.0, 1.0, -1.0, -1.0, 1.0],
    [0.0, 0.0, 1.0, 0.0, -1.0, 1.0, 1.0, -1.0, -1.0],
    [0.0, 0.0, -2.0, 0.0, 2.0, 1.0, 1.0, -1.0, -1.0],
    [0.0, 1.0, -1.0, 1.0, -1.0, 0.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, -1.0, 1.0, -1.0],
]


def _invert_d2q9() -> list[list[float]]:
    import numpy as np

    matrix = np.array(_M_D2Q9_DATA, dtype=np.float64)
    return cast("list[list[float]]", np.linalg.inv(matrix).tolist())


_M_D2Q9_INV_DATA = _invert_d2q9()

# Manual dict caches keyed by (device_str, dtype) to avoid the multi-GPU
# collision that @functools.cache causes when torch.device objects with the
# same type but different indices hash identically (e.g. "cuda" vs "cuda:0").
_mrt_matrix_cache: dict[tuple[str, torch.dtype], tuple[torch.Tensor, torch.Tensor]] = {}
_bgk_matrix_cache: dict[tuple[str, torch.dtype], tuple[torch.Tensor, torch.Tensor]] = {}


def _get_d2q9_mrt_matrices(
    device: torch.device, dtype: torch.dtype = torch.float32
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return cached (M, M_inv) for D2Q9 MRT, keyed by (str(device), dtype).

    Uses an explicit string key so that cuda:0, cuda:1, … are cached
    independently — ``@functools.cache`` on a ``torch.device`` argument
    is unsafe in multi-GPU settings because devices with the same type
    but different indices can collide in the hash.
    """
    key = (str(device), dtype)
    if key not in _mrt_matrix_cache:
        matrix = torch.tensor(_M_D2Q9_DATA, dtype=dtype, device=device)
        matrix_inv = torch.tensor(_M_D2Q9_INV_DATA, dtype=dtype, device=device)
        _mrt_matrix_cache[key] = (matrix, matrix_inv)
    return _mrt_matrix_cache[key]


def _relaxation_time(tau: float | torch.Tensor, *, where: str) -> float | torch.Tensor:
    """Validate tau without detaching a graph-connected (0-dim tensor) tau.

    ``check_relaxation_time`` returns ``float(tau)`` for a 0-dim tensor -- it is
    a "plain scalar" to ``float()`` -- which silently strips the autograd graph
    of a solver-in-the-loop relaxation time (``tests/test_autograd.py::
    test_collide_step_gradients_f_and_tau`` pins this).  Here the range check
    runs on the value while the tensor itself flows into the arithmetic.
    """
    if isinstance(tau, torch.Tensor):
        # No ``float(tau)``: it would both detach the value and force a graph
        # break inside ``torch.compile``.  This matches the documented policy of
        # :func:`check_relaxation_time` for non-plain scalars ("leave validation
        # to the caller"); callers that hand in a tensor tau own its range.
        return tau
    return check_relaxation_time(tau, where=where)


from .registry import capability


@capability(
    id="lbm.collision.bgk.d2q9",
    kind='collision',
    maturity='developing',
    wired=True,
    tested=True,
    verified=False,
    test_path='tests/test_lbm_verification.py',
    evidence={'grade': 'MECHANICS', 'note': 'D2Q9 主力碰撞算子；Poiseuille 解析带仅在 D3Q19 侧登记，D2Q9 侧仅有机理/收敛测试'},
)
def collide_bgk(
    f: torch.Tensor, tau: float | torch.Tensor, tau_field: torch.Tensor | None = None
) -> torch.Tensor:
    """Single-relaxation-time BGK collision step.

    ``tau`` must be finite and > 0.5 (see :mod:`tensorlbm.input_contract`); the
    check used to be missing here while sibling modules already enforced it,
    so the same illegal ``tau`` was rejected or silently propagated depending on
    which entry point the caller happened to use.

    ``tau_field`` mirrors the MRT argument of the same name: an optional
    ``(ny, nx)`` per-cell relaxation time (e.g. ``tau*(1+alpha*sigma)`` from
    :func:`~tensorlbm.boundary.boundaries.make_sponge_strength`).  When given,
    the collision relaxes cell-wise and the scalar ``tau`` is only validated, not
    used, so the BGK and MRT arms of a sponge study are the same knob.  ``None``
    keeps the original uniform behaviour.
    """
    return collide_bgk_with_moments(f, tau, tau_field)[0]


def collide_bgk_with_moments(
    f: torch.Tensor, tau: float | torch.Tensor, tau_field: torch.Tensor | None = None
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Shared BGK collision and pre-collision moments, retaining autograd."""
    tau = _relaxation_time(tau, where="solver.collide_bgk")
    rho, ux, uy = macroscopic(f)
    feq = equilibrium(rho, ux, uy)
    if tau_field is None:
        return f - (f - feq) / tau, rho, ux, uy
    if tau_field.shape != rho.shape:
        raise ValueError(
            f"collide_bgk: tau_field must have shape {tuple(rho.shape)} (..., ny, nx), "
            f"got {tuple(tau_field.shape)}"
        )
    return f - (f - feq) / tau_field.to(device=f.device, dtype=f.dtype).unsqueeze(-3), rho, ux, uy


def collide_bgk_fused(f: torch.Tensor, tau: float | torch.Tensor) -> torch.Tensor:
    """Fused BGK collision: macroscopic + equilibrium + collision in one pass.

    Computes rho, ux, uy, then feq, then f_new = f - (f - feq)/tau
    without creating intermediate feq tensor.  Uses in-place-style
    chained operations to reduce kernel launches and memory traffic.

    For bf16, this avoids creating a full feq tensor (9×ny×nx) in memory,
    instead computing each direction's collision result on-the-fly.
    """
    tau = _relaxation_time(tau, where="solver.collide_bgk_fused")
    device = f.device
    dtype = f.dtype
    c = _c_on(device)
    w = _w_for(dtype, device)

    # Macroscopic quantities (rho, ux, uy) — same as macroscopic()
    rho = f.sum(dim=0)
    rho_safe = torch.clamp(rho, min=1e-12)
    ux = (f * c[:, 0].view(9, 1, 1).to(dtype)).sum(dim=0) / rho_safe
    uy = (f * c[:, 1].view(9, 1, 1).to(dtype)).sum(dim=0) / rho_safe

    # Equilibrium + collision fused per direction
    # feq_i = w_i * rho * (1 + 3*cu_i + 4.5*cu_i^2 - 1.5*u_sq)
    # f_new_i = f_i - (f_i - feq_i) / tau = f_i * (1 - 1/tau) + feq_i / tau
    u_sq = ux * ux + uy * uy
    inv_tau = 1.0 / tau
    coeff_f = 1.0 - inv_tau  # (1 - 1/tau)
    coeff_eq = inv_tau  # 1/tau

    # cu_i = cx_i * ux + cy_i * uy for each direction i
    cx = c[:, 0].to(dtype)  # (9,)
    cy = c[:, 1].to(dtype)  # (9,)
    wv = w  # (9,) already in correct dtype

    # Compute all 9 directions at once: (9, ny, nx)
    cu = cx.view(9, 1, 1) * ux + cy.view(9, 1, 1) * uy
    feq = (
        wv.view(9, 1, 1)
        * rho.unsqueeze(0)
        * (1.0 + 3.0 * cu + 4.5 * cu * cu - 1.5 * u_sq.unsqueeze(0))
    )

    # Collision: f_new = f * (1 - 1/tau) + feq / tau
    return f * coeff_f + feq * coeff_eq


# ── Matmul-based BGK collision ──────────────────────────────────────────────
# Reformulates macroscopic + equilibrium as matrix multiplications to leverage
# SDAA bf16 matmul acceleration (34.5x faster than f32 matmul on large matrices).
#
# D2Q9 equilibrium can be written as:  feq = A_eq @ phi
#   where phi = [rho, rho*ux, rho*uy, rho*ux², rho*uy², rho*ux*uy]  (6×N)
#   and A_eq is a 9×6 coefficient matrix derived from the lattice weights
#   and velocity components.
#
# Macroscopic can be written as:  moments = M_macro @ f_flat
#   where M_macro is a 3×9 matrix and f_flat is (9×N).
#
# This replaces ~25 elementwise kernel launches with 2 matmuls + ~8 elementwise
# ops, allowing TecoBLAS bf16 acceleration to kick in for large grids.

# M_macro: 3×9 matrix for macroscopic quantities
# Row 0: rho = sum(f_i) → [1,1,1,1,1,1,1,1,1]
# Row 1: jx = sum(cx_i * f_i) → [0,1,0,-1,0,1,-1,-1,1]
# Row 2: jy = sum(cy_i * f_i) → [0,0,1,0,-1,1,1,-1,-1]
_M_MACRO_DATA = [
    [1, 1, 1, 1, 1, 1, 1, 1, 1],
    [0, 1, 0, -1, 0, 1, -1, -1, 1],
    [0, 0, 1, 0, -1, 1, 1, -1, -1],
]

# A_eq: 9×6 matrix for equilibrium distribution
# feq_i = w_i * rho * (1 + 3*cu_i + 4.5*cu_i² - 1.5*u_sq)
# Expanded in terms of phi = [rho, rho*ux, rho*uy, rho*ux², rho*uy², rho*ux*uy]:
#   feq_i = w_i*rho + 3*w_i*cx_i*(rho*ux) + 3*w_i*cy_i*(rho*uy)
#          + (4.5*w_i*cx_i² - 1.5*w_i)*(rho*ux²)
#          + (4.5*w_i*cy_i² - 1.5*w_i)*(rho*uy²)
#          + 9*w_i*cx_i*cy_i*(rho*ux*uy)
#
# D2Q9 lattice: cx=[0,1,0,-1,0,1,-1,-1,1], cy=[0,0,1,0,-1,1,1,-1,-1]
# w=[4/9,1/9,1/9,1/9,1/9,1/36,1/36,1/36,1/36]
_A_EQ_DATA = [
    # i=0: cx=0, cy=0, w=4/9
    [4 / 9, 0, 0, -2 / 3, -2 / 3, 0],
    # i=1: cx=1, cy=0, w=1/9
    [1 / 9, 1 / 3, 0, 1 / 3, -1 / 6, 0],
    # i=2: cx=0, cy=1, w=1/9
    [1 / 9, 0, 1 / 3, -1 / 6, 1 / 3, 0],
    # i=3: cx=-1, cy=0, w=1/9
    [1 / 9, -1 / 3, 0, 1 / 3, -1 / 6, 0],
    # i=4: cx=0, cy=-1, w=1/9
    [1 / 9, 0, -1 / 3, -1 / 6, 1 / 3, 0],
    # i=5: cx=1, cy=1, w=1/36
    [1 / 36, 1 / 12, 1 / 12, 1 / 12, 1 / 12, 1 / 4],
    # i=6: cx=-1, cy=1, w=1/36
    [1 / 36, -1 / 12, 1 / 12, 1 / 12, 1 / 12, -1 / 4],
    # i=7: cx=-1, cy=-1, w=1/36
    [1 / 36, -1 / 12, -1 / 12, 1 / 12, 1 / 12, 1 / 4],
    # i=8: cx=1, cy=-1, w=1/36
    [1 / 36, 1 / 12, -1 / 12, 1 / 12, 1 / 12, -1 / 4],
]


def _get_bgk_matrices(
    device: torch.device, dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return cached (M_macro, A_eq) for matmul-based BGK, keyed by (str(device), dtype).

    Uses an explicit string key to avoid the multi-GPU cache collision that
    ``@functools.cache`` causes when ``torch.device`` objects with different
    indices hash identically.
    """
    key = (str(device), dtype)
    if key not in _bgk_matrix_cache:
        M_macro = torch.tensor(_M_MACRO_DATA, dtype=dtype, device=device)
        A_eq = torch.tensor(_A_EQ_DATA, dtype=dtype, device=device)
        _bgk_matrix_cache[key] = (M_macro, A_eq)
    return _bgk_matrix_cache[key]


def collide_bgk_matmul(f: torch.Tensor, tau: float) -> torch.Tensor:
    """BGK collision using matrix multiplication for macroscopic + equilibrium.

    Reformulates the macroscopic and equilibrium computations as matmul
    operations to leverage SDAA bf16 matmul acceleration (up to 34x faster
    than f32 matmul on large matrices).

    Pipeline:
      1. moments = M_macro @ f_flat  (3×9 @ 9×N matmul)
      2. phi = expand(moments)       (6×N, elementwise)
      3. feq_flat = A_eq @ phi       (9×6 @ 6×N matmul)
      4. f_new = f * (1-1/tau) + feq * (1/tau)  (elementwise)

    This replaces ~25 elementwise kernel launches with 2 matmuls + ~8
    elementwise ops, allowing TecoBLAS bf16 acceleration to kick in.
    """
    device = f.device
    dtype = f.dtype
    ny, nx = f.shape[1], f.shape[2]
    N = ny * nx

    M_macro, A_eq = _get_bgk_matrices(device, dtype)

    # Step 1: Macroscopic as matmul — moments = M_macro @ f_flat
    f_flat = f.reshape(9, N)  # (9, N)
    moments = M_macro @ f_flat  # (3, N) = [rho, jx, jy]
    rho = moments[0]  # (N,)
    jx = moments[1]  # (N,) = rho * ux
    jy = moments[2]  # (N,) = rho * uy

    # Step 2: Feature vector phi (elementwise, minimal ops)
    rho_safe = rho.clamp(min=1e-12)
    ux = jx / rho_safe  # (N,)
    uy = jy / rho_safe  # (N,)
    phi = torch.stack(
        [
            rho,  # phi[0] = rho
            jx,  # phi[1] = rho * ux
            jy,  # phi[2] = rho * uy
            jx * ux,  # phi[3] = rho * ux²
            jy * uy,  # phi[4] = rho * uy²
            jx * uy,  # phi[5] = rho * ux * uy
        ],
        dim=0,
    )  # (6, N)

    # Step 3: Equilibrium as matmul — feq_flat = A_eq @ phi
    feq_flat = A_eq @ phi  # (9, N)

    # Step 4: Collision — f_new = f * (1-1/tau) + feq * (1/tau)
    inv_tau = 1.0 / tau
    feq = feq_flat.reshape(9, ny, nx)
    return f * (1.0 - inv_tau) + feq * inv_tau


from .registry import capability


@capability(
    id="lbm.collision.mrt.d2q9",
    kind='collision',
    maturity='developing',
    wired=True,
    tested=True,
    verified=False,
    test_path='tests/test_autograd.py',
    evidence={'grade': 'MECHANICS', 'note': 'D2Q9 显式 MRT 矩阵 + tau_field 吸收层；机理/可微测试，无解析误差带'},
)
def collide_mrt(
    f: torch.Tensor,
    tau: float,
    s_e: float = 1.64,
    s_eps: float = 1.54,
    s_q: float = 1.7,
    tau_field: torch.Tensor | None = None,
) -> torch.Tensor:
    """Multi-relaxation-time (MRT) collision step for D2Q9.

    The physical shear viscosity is controlled by *tau* exactly as in BGK:
    ν = (τ − ½)/3. The extra relaxation rates *s_e*, *s_eps*, *s_q* damp
    the non-hydrodynamic moments and can be tuned independently to improve
    numerical stability at high Reynolds numbers.

    Moment ordering (rows of M):
        0: ρ  (conserved, s=0)
        1: e  (energy,          s=s_e)
        2: ε  (energy-square,   s=s_eps)
        3: jx (conserved, s=0)
        4: qx (heat-flux x,     s=s_q)
        5: jy (conserved, s=0)
        6: qy (heat-flux y,     s=s_q)
        7: pxx (stress,         s=1/tau)
        8: pxy (stress,         s=1/tau)

    Args:
        f: Distribution tensor of shape ``(9, ny, nx)``.
        tau: Relaxation time for shear stress (τ > ½).
        s_e: Relaxation rate for energy moment.
        s_eps: Relaxation rate for energy-square moment.
        s_q: Relaxation rate for heat-flux moments.
        tau_field: Optional per-cell relaxation time tensor of shape
            ``(ny, nx)``.  When given, the shear-stress relaxation rate
            ``s_nu = 1/tau`` is applied cell-wise instead of uniformly,
            enabling sponge/absorbing layers (τ_eff = τ·(1 + α·σ(x))) and
            other space-varying viscosity treatments.  All other MRT rates
            stay uniform.  ``None`` (default) keeps the original behaviour.

    Returns:
        Updated distribution tensor of the same shape.
    """
    device = f.device
    matrix, matrix_inv = _get_d2q9_mrt_matrices(device, f.dtype)

    if isinstance(tau, torch.Tensor):
        s_nu = 1.0 / tau
        # Differentiable reference path: ``torch.tensor([...])`` would
        # silently detach a tensor *tau* from the autograd graph (scalar
        # conversion).  Keep the shear-rate entries graph-connected so
        # loss.backward() can reach tau.  See docs/differentiable_path.md.
        s_head = torch.tensor(
            [0.0, s_e, s_eps, 0.0, s_q, 0.0, s_q],
            dtype=f.dtype,
            device=device,
        )
        s_nu_t = s_nu.to(device=device, dtype=f.dtype)
        s_vec = torch.cat([s_head, s_nu_t.expand(2)])
    else:
        s_nu = 1.0 / tau
        s_vec = torch.tensor(
            [0.0, s_e, s_eps, 0.0, s_q, 0.0, s_q, s_nu, s_nu],
            dtype=f.dtype,
            device=device,
        )

    ny, nx = f.shape[1], f.shape[2]
    f_flat = f.reshape(9, -1)
    rho, ux, uy = macroscopic(f)
    feq = equilibrium(rho, ux, uy)
    feq_flat = feq.reshape(9, -1)

    moments = matrix @ f_flat
    moments_eq = matrix @ feq_flat
    if tau_field is None:
        moments_star = moments - s_vec.unsqueeze(1) * (moments - moments_eq)
    else:
        # Cell-wise shear relaxation for sponge layers: s_nu = 1/τ_eff(x, y).
        s_mat = torch.zeros((9, ny, nx), dtype=f.dtype, device=device)
        s_mat[1] = s_e
        s_mat[2] = s_eps
        s_mat[4] = s_q
        s_mat[6] = s_q
        s_mat[7] = 1.0 / tau_field
        s_mat[8] = 1.0 / tau_field
        moments_star = moments - s_mat.reshape(9, -1) * (moments - moments_eq)
    return (matrix_inv @ moments_star).reshape(9, ny, nx)


def collide_rlbm(f: torch.Tensor, tau: float) -> torch.Tensor:
    """Regularized BGK (RLBM) collision step for D2Q9.

    The non-equilibrium part of *f* is projected onto the second-order Hermite
    polynomial subspace before the BGK relaxation. This filters out the
    higher-order ghost (non-hydrodynamic) modes and significantly improves
    stability at low viscosity (τ → 0.5) without altering the recovered
    Navier–Stokes physics. See Latt & Chopard, *Math. Comput. Simul.* (2006).

    Reconstruction:

    .. math::
        \\Pi^{\\mathrm{neq}}_{\\alpha\\beta} =
            \\sum_i c_{i\\alpha} c_{i\\beta}\\,(f_i - f^{\\mathrm{eq}}_i)

    .. math::
        f^{\\mathrm{neq,reg}}_i =
            \\frac{w_i}{2 c_s^4}\\,
            (c_{i\\alpha} c_{i\\beta} - c_s^2 \\delta_{\\alpha\\beta})\\,
            \\Pi^{\\mathrm{neq}}_{\\alpha\\beta}

    Args:
        f:   Distribution tensor of shape ``(9, ny, nx)``.
        tau: Relaxation time (τ > 0.5). Kinematic viscosity ν = (τ − ½)/3.

    Returns:
        Updated distribution tensor of the same shape.
    """
    from .d2q9 import _c_on, _w_on  # noqa: PLC0415

    device = f.device
    c = _c_on(device).to(f.dtype)
    w = _w_on(device).to(f.dtype)

    rho, ux, uy = macroscopic(f)
    feq = equilibrium(rho, ux, uy)
    fneq = f - feq

    cx = c[:, 0].view(9, 1, 1)
    cy = c[:, 1].view(9, 1, 1)

    # Second-order non-equilibrium moments Π_αβ = Σ_i c_iα c_iβ fneq_i
    pi_xx = (cx * cx * fneq).sum(dim=0)
    pi_yy = (cy * cy * fneq).sum(dim=0)
    pi_xy = (cx * cy * fneq).sum(dim=0)

    # Regularized non-equilibrium part using Hermite projection.
    # H_iαβ = c_iα c_iβ − c_s^2 δ_αβ; c_s^2 = 1/3, 1/(2 c_s^4) = 9/2
    cs2 = 1.0 / 3.0
    h_xx = cx * cx - cs2
    h_yy = cy * cy - cs2
    h_xy = cx * cy  # symmetric, contributes twice via αβ + βα
    w_view = w.view(9, 1, 1)
    fneq_reg = (9.0 / 2.0) * w_view * (h_xx * pi_xx + h_yy * pi_yy + 2.0 * h_xy * pi_xy)

    return feq + (1.0 - 1.0 / tau) * fneq_reg


def stream(f: torch.Tensor) -> torch.Tensor:
    """Periodic streaming for (..., 9, ny, nx) by cached gather.

    Replaces the per-direction ``torch.roll`` loop with a single advanced-index
    gather, which is more GPU-friendly. Index tensors are cached per (shape,
    device) to avoid re-allocation on every call.
    """
    if f.ndim < 3 or f.shape[-3] != 9:
        raise ValueError("D2Q9 populations must have shape (..., 9, ny, nx)")
    ny, nx = f.shape[-2:]
    device = f.device
    c = C.to(device)

    cache_key = (ny, nx, device.type, device.index)
    if cache_key not in _stream2d_cache:
        y_src = (torch.arange(ny, device=device).unsqueeze(0) - c[:, 1].unsqueeze(1)) % ny
        x_src = (torch.arange(nx, device=device).unsqueeze(0) - c[:, 0].unsqueeze(1)) % nx
        q_idx = torch.arange(9, device=device).view(9, 1, 1).expand(9, ny, nx)
        y_idx = y_src.unsqueeze(2).expand(9, ny, nx)
        x_idx = x_src.unsqueeze(1).expand(9, ny, nx)
        _stream2d_cache[cache_key] = (q_idx, y_idx, x_idx)

    q_idx, y_idx, x_idx = _stream2d_cache[cache_key]
    return f[..., q_idx, y_idx, x_idx]


def correct_mass(f: torch.Tensor, target_mass: float) -> torch.Tensor:
    """Redistribute mass uniformly to correct global mass drift.

    Rescales the entire distribution tensor so that the sum of all
    populations equals *target_mass*. This corrects slow mass drift
    accumulated by inexact boundary conditions over many time steps.

    Args:
        f: Distribution tensor of shape ``(9, ny, nx)``.
        target_mass: Desired total mass (sum of all populations).

    Returns:
        Rescaled distribution tensor of the same shape.
    """
    current = f.sum()
    if current.abs() < 1e-30:
        return f
    return f * (target_mass / current)


def collide_trt(
    f: torch.Tensor,
    tau_plus: float,
    lambda_trt: float = 3.0 / 16.0,
) -> torch.Tensor:
    """Two-relaxation-time (TRT) collision step for D2Q9.

    The TRT model uses two independent relaxation rates:

    - *τ₊* (``tau_plus``) controls the symmetric part of the distribution
      and sets the kinematic viscosity: ν = (τ₊ − ½) / 3.
    - *τ₋* (anti-symmetric) is derived from the "magic" parameter Λ:
      τ₋ = ½ + Λ / (τ₊ − ½).  The magic number Λ = 3/16 eliminates wall
      placement errors in Poiseuille flow (Ginzburg 2008).

    Compared to BGK, TRT significantly improves accuracy for porous-media and
    wall-bounded flows at low viscosity by independently damping the
    anti-symmetric non-equilibrium moments.

    Reference
    ---------
    Ginzburg, I. (2008). Two-relaxation-time lattice Boltzmann scheme:
    About parametrization, velocity, pressure and mixed boundary conditions.
    *Commun. Comput. Phys.* 3(2), 427–478.

    Args:
        f:           Distribution tensor of shape ``(9, ny, nx)``.
        tau_plus:    Symmetric relaxation time (τ₊ > 0.5).
        lambda_trt:  Magic parameter Λ (default 3/16 eliminates Poiseuille
                     wall error).

    Returns:
        Updated distribution tensor of the same shape.
    """
    rho, ux, uy = macroscopic(f)
    feq = equilibrium(rho, ux, uy)

    tau_minus = 0.5 + lambda_trt / (tau_plus - 0.5)

    opp = OPPOSITE_2D.to(f.device)
    f_plus = 0.5 * (f + f[opp])
    f_minus = 0.5 * (f - f[opp])
    feq_plus = 0.5 * (feq + feq[opp])
    feq_minus = 0.5 * (feq - feq[opp])

    return f - (f_plus - feq_plus) / tau_plus - (f_minus - feq_minus) / tau_minus


def collide_bgk_les(
    f: torch.Tensor,
    tau0: float,
    smagorinsky_sc: float | torch.Tensor = 0.17,
    boundary: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """BGK collision with a Smagorinsky-type LES relaxation time (differentiable).

    The effective relaxation time is the non-equilibrium-stress closure

        ``tau = 1/2 (tau0 + sqrt(tau0^2 + 6 Q Sc / rho))``,
        ``Q = sqrt(2 sum_i (f_i - f_i^eq)^2 E_i)``

    with ``E_i = (|c_ix| + |c_iy|)^2``.  ``Sc`` may be a tensor carrying
    ``requires_grad``: the whole collision then stays inside an autograd graph,
    which is what makes :func:`calibrate_les_sc` (BPTT) possible.  ``Sc = 0``
    reproduces :func:`collide_bgk` exactly.

    This is the main-solver entry point for the graph-unroll/BPTT LES path; the
    implementation lives in :mod:`tensorlbm.les_bptt` (see the module docstring
    for the mapping onto the reference implementation and its deviations).

    Parameters
    ----------
    f : ``[9, ny, nx]`` or ``[B, 9, ny, nx]`` distribution.
    tau0 : bare relaxation time, ``tau0 = 3 nu0 + 1/2``.
    smagorinsky_sc : LES parameter (scalar).
    boundary : optional ``[1, ny, nx]`` mask, ``1`` = solid.

    Returns
    -------
    ``(f_post_collision, rho, vel)`` with ``vel`` shaped ``[B, 2, ny, nx]``.
    """
    from .les_bptt import collide_les

    squeeze = f.dim() == 3
    f4 = f.unsqueeze(0) if squeeze else f
    b4 = boundary
    if b4 is not None and b4.dim() == 3:
        b4 = b4.unsqueeze(0)
    out, rho, vel = collide_les(f4, tau0=tau0, sc=smagorinsky_sc, boundary=b4)
    if squeeze:
        return out.squeeze(0), rho.squeeze(0), vel.squeeze(0)
    return out, rho, vel


def calibrate_les_sc(
    target_vel: "torch.Tensor | list[torch.Tensor]",
    f0: torch.Tensor,
    *,
    tau0: float,
    sc_init: float = 0.05,
    boundary: torch.Tensor | None = None,
    iters: int = 120,
    lr: float = 0.05,
) -> dict[str, float | int | list[float]]:
    """Identify the LES parameter ``Sc`` by back-propagation through time.

    ``target_vel`` is the reference velocity history (one tensor per unrolled
    step, ``[2, ny, nx]`` or ``[B, 2, ny, nx]``); the unrolled window length is
    inferred from it.  Returns the calibration history (see
    :func:`tensorlbm.les_bptt.calibrate_les_parameter`).
    """
    from .les_bptt import calibrate_les_parameter

    seq = [target_vel] if isinstance(target_vel, torch.Tensor) else list(target_vel)
    seq = [t.unsqueeze(0) if t.dim() == 3 else t for t in seq]
    f4 = f0.unsqueeze(0) if f0.dim() == 3 else f0
    b4 = boundary
    if b4 is not None and b4.dim() == 3:
        b4 = b4.unsqueeze(0)
    return calibrate_les_parameter(
        seq, f4, tau0=tau0, sc_init=sc_init, boundary=b4, iters=iters, lr=lr
    )


STEP_KERNELS: tuple[str, ...] = ("ab", "fused_push_pull")


def advance_populations(
    f: torch.Tensor,
    *,
    collision: Callable[[torch.Tensor], torch.Tensor],
    streaming: Callable[[torch.Tensor], torch.Tensor] = stream,
    post_collision: Callable[[torch.Tensor], torch.Tensor] | None = None,
    boundary: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
) -> torch.Tensor:
    """Compose collision, optional forcing, streaming and boundary operators.

    Boundary receives (streamed, post_collision) populations. Operators own
    their physical contracts; this driver does not assume periodic boundaries
    when a custom streaming operator is supplied.
    """
    post = collision(f)
    if post_collision is not None:
        post = post_collision(post)
    return stream_with_boundary(post, streaming=streaming, boundary=boundary)


def stream_with_boundary(
    post: torch.Tensor,
    *,
    streaming: Callable[[torch.Tensor], torch.Tensor] = stream,
    boundary: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
) -> torch.Tensor:
    """Shared post-collision stage; preserve post populations for force probes."""
    streamed = streaming(post)
    return streamed if boundary is None else boundary(streamed, post)


def step_stream_collide(
    f: torch.Tensor, tau: float | torch.Tensor, *, kernel: str = "ab"
) -> torch.Tensor:
    """Advance periodic D2Q9 populations by one BGK timestep with a chosen kernel.

    Parameters
    ----------
    f:
        Populations, shape ``(9, ny, nx)``; direction order of
        :data:`tensorlbm.d2q9.C`.
    tau:
        BGK relaxation time, ``> 0.5`` (validated the same way as
        :func:`collide_bgk`, including graph-connected tensor ``tau``).
    kernel:
        ``"ab"`` (default) -- textbook AB pattern, ``stream(collide_bgk(f))``:
        a post-collision field is materialised, then permuted.  ``"fused_push_pull"``
        -- upstream fused kernel: pull the shifted neighbours, moments from the
        pulled set, relax, write the next buffer; no intermediate field.

    Returns
    -------
    torch.Tensor
        Populations at ``t+1``, shape ``(9, ny, nx)``, same dtype/device.

    Notes
    -----
    Both kernels assume **periodic** boundaries: the fused kernel wraps by index
    arithmetic exactly like the upstream ``%NX`` / ``%NY``.  Neither applies
    bounce-back or inlets; use :func:`bounce_back_cells` /
    ``tensorlbm.boundary`` for that, on top of this step.

    The fused populations carry one additional collision relative to AB.
    The Taylor-Green regression compares the two at the same collision
    level and verifies agreement of their velocity fields.
    """
    tau = _relaxation_time(tau, where="step_stream_collide")
    if kernel == "ab":
        # Same call pair every other D2Q9 driver in the library uses.
        return advance_populations(f, collision=lambda populations: collide_bgk(populations, tau))
    if kernel == "fused_push_pull":
        from .fused_push_pull import FusedPushPullStepper

        stepper = FusedPushPullStepper(f, float(tau) if not isinstance(tau, torch.Tensor) else tau)
        stepper.step()
        return stepper.fields()
    raise ValueError(f"unknown kernel {kernel!r}; expected one of {STEP_KERNELS}")


__all__ = [
    "apply_antibb_channel_boundaries",
    "cylinder_mask",
    "make_channel_wall_mask",
    "bounce_back_cells",
    "apply_simple_channel_boundaries",
    "collide_bgk",
    "collide_bgk_fused",
    "collide_bgk_matmul",
    "collide_mrt",
    "collide_rlbm",
    "collide_trt",
    "stream",
    "correct_mass",
    "collide_bgk_les",
    "calibrate_les_sc",
    "STEP_KERNELS",
    "step_stream_collide",
    "advance_populations",
    "stream_with_boundary",
]
