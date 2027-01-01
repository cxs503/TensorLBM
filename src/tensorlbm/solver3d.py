from __future__ import annotations

import functools
import os
from collections.abc import Sequence
from typing import Any, Union

import torch

from ._collision_primitives import mrt_relax, regularized_relax, trt_relax
from ._lattice3d_primitives import bgk_3d, roll_stream_3d
from .d3q19 import OPPOSITE as _OPPOSITE_3D
from .d3q19 import (
    C,
    equilibrium3d,
    equilibrium3d_low_memory,
    macroscopic3d,
    macroscopic3d_low_memory,
)

# Cache for streaming index tensors keyed by (nz, ny, nx, device_type, device_index)
_stream3d_cache: dict[
    tuple[Any, ...],
    tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
] = {}


def _build_d3q19_mrt_matrices() -> tuple[list[list[float]], list[list[float]]]:
    """Compute and return (M, M_inv) as nested Python lists (float64 precision)."""
    import numpy as np

    c_np = C.numpy().astype(np.float64)
    cx, cy, cz = c_np[:, 0], c_np[:, 1], c_np[:, 2]
    e2 = cx**2 + cy**2 + cz**2
    e4 = e2**2

    matrix = np.array(
        [
            np.ones(19),
            19.0 * e2 - 30.0,
            (21.0 * e4 - 53.0 * e2 + 24.0) / 2.0,
            cx,
            cx * e2 * (5.0 * e2 - 9.0) / 2.0,
            cy,
            cy * e2 * (5.0 * e2 - 9.0) / 2.0,
            cz,
            cz * e2 * (5.0 * e2 - 9.0) / 2.0,
            3.0 * cx**2 - e2,
            cx**2 - cy**2,
            cx * cy,
            cx * cz,
            cy * cz,
            (3.0 * e2 - 5.0) * (3.0 * cx**2 - e2) / 2.0,
            (3.0 * e2 - 5.0) * (cx**2 - cy**2) / 2.0,
            cx**2 * cy,
            cx**2 * cz,
            cy**2 * cx,
        ]
    )
    # Use the verified rank/inverse helpers rather than calling LAPACK
    # directly.  They retain the fast torch path and provide a pure-torch
    # fallback for wheels without LAPACK (see ``tensorlbm.linalg_safe`` and
    # ``tensorlbm.theme_siteadapt_1230_0753_29_rank``).
    from .linalg_safe import inverse_f64
    from .theme_siteadapt_1230_0753_29_rank import rank_f64_robust as rank_f64

    assert rank_f64(matrix) == 19, "D3Q19 MRT matrix is rank-deficient"
    matrix_inv = inverse_f64(matrix)
    return matrix.tolist(), matrix_inv.tolist()


_MRT3D_CACHE: tuple[list[list[float]], list[list[float]]] | None = None


def _get_d3q19_mrt_data() -> tuple[list[list[float]], list[list[float]]]:
    """Lazily build (and cache) the D3Q19 MRT ``(M, M_inv)`` data.

    The build is deferred from import time to first use so that importing
    ``tensorlbm.solver3d`` cannot fail on wheels whose LAPACK-backed
    ``torch.linalg`` is missing: only code paths that actually need the MRT
    matrices pay for (or fail on) the build.  The build itself keeps the
    no-numpy-LAPACK contract of ``linalg_safe`` / the robust rank helper.
    A failed build leaves the cache empty, so the next access retries.
    """
    global _MRT3D_CACHE
    if _MRT3D_CACHE is None:
        _MRT3D_CACHE = _build_d3q19_mrt_matrices()
    return _MRT3D_CACHE


def __getattr__(name: str) -> Any:
    # PEP 562: keep ``solver3d._M_D3Q19_DATA`` / ``solver3d._M_D3Q19_INV_DATA``
    # working for existing consumers while the build itself stays lazy.
    if name == "_M_D3Q19_DATA":
        return _get_d3q19_mrt_data()[0]
    if name == "_M_D3Q19_INV_DATA":
        return _get_d3q19_mrt_data()[1]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


Rate = Union[float, torch.Tensor]


def _mrt3d_s_vec(
    s_e: Rate,
    s_eps: Rate,
    s_q: Rate,
    s_pi: Rate,
    s_nu: Rate,
    *,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    """Build the 19-entry D3Q19 MRT relaxation-rate vector.

    When *s_nu* (= 1/tau) is a tensor the shear-stress entries (indices
    9–13) stay connected to the autograd graph: ``torch.tensor([...])`` on a
    list containing a tensor silently detaches it (scalar conversion), which
    would block dLoss/dtau on the differentiable reference path (see
    docs/differentiable_path.md).  The same guard covers the moment rates
    *s_e/s_eps/s_q/s_pi* (B3 stage 4: rate calibration against pressure
    profiles needs dLoss/ds_e etc.).  For all-float inputs the result is
    identical to the previous literal construction.
    """
    head = [0.0, s_e, s_eps, 0.0, s_q, 0.0, s_q, 0.0, s_q]
    tail = [s_pi, s_pi, 1.0, 1.0, 1.0]
    if isinstance(s_nu, torch.Tensor) or any(isinstance(v, torch.Tensor) for v in head + tail):

        def _stack(vals: Sequence[Rate]) -> torch.Tensor:
            return torch.stack([torch.as_tensor(v, dtype=dtype, device=device) for v in vals])

        s_nu_t = torch.as_tensor(s_nu, dtype=dtype, device=device)
        return torch.cat([_stack(head), s_nu_t.expand(5), _stack(tail)])
    return torch.tensor(head + [s_nu] * 5 + tail, dtype=dtype, device=device)


@functools.cache
def _get_d3q19_mrt_matrices(
    device: torch.device, dtype: torch.dtype | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Moment matrix and inverse for the D3Q19 MRT collision.

    Built at *dtype* (default float32, the historical behaviour).  Pass the
    distribution's dtype so fp64 domains — e.g. the differentiable
    calibration path — do not crash on ``matrix @ f``.
    """
    _dtype = torch.float32 if dtype is None else dtype
    data, inv = _get_d3q19_mrt_data()
    matrix = torch.tensor(data, dtype=_dtype, device=device)
    matrix_inv = torch.tensor(inv, dtype=_dtype, device=device)
    return matrix, matrix_inv


from .registry import capability


@capability(
    id="lbm.collision.bgk.d3q19",
    kind="collision",
    maturity="mature",
    wired=True,
    tested=True,
    verified=True,
    test_path="tests/test_lbm_verification.py",
    evidence={
        "grade": "ANALYTIC",
        "reference": "Poiseuille 解析剖面（Guo 体力, ny=12, tau=1.0, u_max=0.05）",
        "max_error_pct": 0.4122,
        "measured_by": "benchmarks/d3q19_collision_family/m23186_collision_family_verification.py",
        "protocol": "nx=24,ny=10,nz=2,steps=200",
        "note": "稳态剖面相对误差 0.338%（BGK 基准）",
    },
    endpoint="api:tensorlbm.solver3d.collide_bgk3d",
)
def collide_bgk3d(f: torch.Tensor, tau: float) -> torch.Tensor:
    """Single-relaxation-time BGK collision step for D3Q19."""
    return bgk_3d(f, tau, macroscopic3d, equilibrium3d)


from .registry import capability


@capability(
    id="lbm.collision.mrt.d3q19",
    kind="collision",
    maturity="mature",
    wired=True,
    tested=True,
    verified=True,
    test_path="tests/test_lbm_verification.py",
    evidence={
        "grade": "ANALYTIC",
        "reference": "同 BGK 的 Poiseuille 解析剖面（D2Q9/D3Q19 显式 MRT 矩阵）",
        "max_error_pct": 0.4124,
        "measured_by": "benchmarks/d3q19_collision_family/m23186_collision_family_verification.py",
        "anti_mock": {"mrt_vs_bgk_max_rel": 0.1542, "se_sensitivity_max_rel": 0.3318},
        "protocol": "nx=24,ny=10,nz=2,steps=200",
        "note": "稳态剖面 0.343%；本算例 s_e/s_eps/s_q 系数不激活，故与 BGK 同量级——非别名由 benchmarks/d3q19_collision_family/m23186_collision_family_verification.py 的 s_e 灵敏度探针单独证明（见该脚本 anti_mock 段）",
    },
    endpoint="api:tensorlbm.solver3d.collide_mrt3d",
)
def collide_mrt3d(
    f: torch.Tensor,
    tau: Rate,
    s_e: Rate = 1.19,
    s_eps: Rate = 1.4,
    s_q: Rate = 1.2,
    s_pi: Rate | None = None,
) -> torch.Tensor:
    """Multi-relaxation-time (MRT) collision step for D3Q19.

    The shear viscosity is determined by *tau* (same as BGK). Independent
    relaxation rates for non-hydrodynamic moments improve stability at high
    Reynolds numbers.

    Moment relaxation rates (vector s, length 19):
        0: rho      – 0 (conserved)
        1: e        – s_e
        2: eps      – s_eps
        3,5,7: jx,jy,jz – 0 (conserved)
        4,6,8: qx,qy,qz – s_q
        9–13: stress    – 1/tau
        14–15: Txx,Tww  – s_pi (defaults to s_e)
        16–18: cubic    – 1 (fully relax non-physical modes)

    Args:
        f: Distribution tensor of shape ``(19, nz, ny, nx)``.
        tau: Relaxation time for shear stress.
        s_e: Relaxation rate for energy moment.
        s_eps: Relaxation rate for energy-square moment.
        s_q: Relaxation rate for heat-flux moments.
        s_pi: Relaxation rate for higher-order stress moments
              (defaults to *s_e* when *None*).

    Returns:
        Updated distribution tensor of the same shape.
    """
    if s_pi is None:
        s_pi = s_e
    device = f.device
    matrix, matrix_inv = _get_d3q19_mrt_matrices(device, f.dtype)

    s_nu = 1.0 / tau
    s_vec = _mrt3d_s_vec(s_e, s_eps, s_q, s_pi, s_nu, dtype=f.dtype, device=device)

    feq = equilibrium3d(*macroscopic3d(f))
    return mrt_relax(f, feq, matrix, matrix_inv, s_vec.unsqueeze(1))


def collide_mrt3d_low_memory(
    f: torch.Tensor,
    tau: float,
    s_e: float = 1.19,
    s_eps: float = 1.4,
    s_q: float = 1.2,
    s_pi: float | None = None,
) -> torch.Tensor:
    """MRT collision with a fraction of :func:`collide_mrt3d`'s peak memory.

    Mathematically identical to :func:`collide_mrt3d` (same moment
    equations, same relaxation-rate vector) but avoids holding the full
    set of ``(19, N)`` intermediates simultaneously: moments are relaxed
    in-place and temporaries are freed eagerly.  ``macroscopic3d_low_memory``
    and ``equilibrium3d_low_memory`` keep the macroscopic/equilibrium
    phases free of ``(19, N)`` broadcasts, so on a 56M-cell grid the peak
    drops from ~31 GB to ~18 GB (fits a 24 GB GPU).

    Values differ from :func:`collide_mrt3d` only by float-association
    noise (~1e-8 relative; the momentum sums use a different but
    algebraically identical reduction order).
    """
    if s_pi is None:
        s_pi = s_e
    device = f.device
    matrix, matrix_inv = _get_d3q19_mrt_matrices(device, f.dtype)

    s_nu = 1.0 / tau
    s_vec = _mrt3d_s_vec(s_e, s_eps, s_q, s_pi, s_nu, dtype=f.dtype, device=device)

    nz, ny, nx = f.shape[1], f.shape[2], f.shape[3]
    f_flat = f.reshape(19, -1)
    rho, ux, uy, uz = macroscopic3d_low_memory(f)
    feq = equilibrium3d_low_memory(rho, ux, uy, uz)
    feq_flat = feq.reshape(19, -1)
    moments = matrix @ f_flat
    moments_eq = matrix @ feq_flat
    del feq, feq_flat
    diff = moments - moments_eq
    del moments_eq
    moments.sub_(s_vec.unsqueeze(1) * diff)  # in-place → moments_star
    del diff
    out = matrix_inv @ moments
    del moments, rho, ux, uy, uz
    return out.reshape(19, nz, ny, nx)


# Cache for the fused MRT relaxation matrix R = M^-1 diag(s) M, keyed by
# (device_type, device_index, dtype, s_e, s_eps, s_q, s_pi, tau).
_mrt_fused_cache: dict[tuple[Any, ...], torch.Tensor] = {}


def _mrt3d_fused_R(
    tau: Rate,
    s_e: Rate,
    s_eps: Rate,
    s_q: Rate,
    s_pi: Rate,
    *,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    """Build (and cache) the fused D3Q19 MRT relaxation matrix

    ``R = M^-1 · diag(s) · M`` so that one collision is a single ``R @ diff``
    gemm instead of two moment transforms plus a scaling.
    """
    key = (device.type, device.index, dtype, s_e, s_eps, s_q, s_pi, tau)
    cacheable = not any(isinstance(v, torch.Tensor) for v in (tau, s_e, s_eps, s_q, s_pi))
    cached = _mrt_fused_cache.get(key) if cacheable else None
    if cached is not None:
        return cached
    matrix, matrix_inv = _get_d3q19_mrt_matrices(device, dtype)
    s_vec = _mrt3d_s_vec(s_e, s_eps, s_q, s_pi, 1.0 / tau, dtype=dtype, device=device)
    from ._collision_primitives import mrt_relaxation_matrix

    r = mrt_relaxation_matrix(matrix, matrix_inv, s_vec)
    if cacheable:
        _mrt_fused_cache[key] = r
    return r


def collide_mrt3d_fused(
    f: torch.Tensor,
    tau: Rate,
    s_e: Rate = 1.19,
    s_eps: Rate = 1.4,
    s_q: Rate = 1.2,
    s_pi: Rate | None = None,
) -> torch.Tensor:
    """Single-gemm D3Q19 MRT collision (``f - R·(f - feq)``, ``R`` precomputed).

    Algebraically identical to :func:`collide_mrt3d` — it folds the two moment
    transforms and the relaxation scaling into one cached (19×19) matrix
    ``R = M^-1 diag(s) M`` so the hot path is a single gemm instead of
    ``M @ f``, ``M @ feq``, scaling, and ``M^-1 @ ·``.

    **NOT bit-exact.** On SDAA the fp32 (19×19)@(19×N) gemm reorders the sums
    relative to the three-transform path; measured max abs deviation vs
    :func:`collide_mrt3d` is ~1.5e-7 per step (float32 association noise, well
    below the ~1e-6 fluid tolerance).  Use only when this is acceptable; the
    default production path stays with :func:`collide_mrt3d_low_memory`.

    Args:
        f: Distribution tensor of shape ``(19, nz, ny, nx)``.
        tau: Relaxation time for the shear-stress moments.
        s_e, s_eps, s_q: Relaxation rates for e / eps / heat-flux moments.
        s_pi: Relaxation rate for higher-order stress moments (defaults to *s_e*).

    Returns:
        Updated distribution tensor of the same shape.
    """
    if s_pi is None:
        s_pi = s_e
    r = _mrt3d_fused_R(tau, s_e, s_eps, s_q, s_pi, dtype=f.dtype, device=f.device)
    rho, ux, uy, uz = macroscopic3d(f)
    feq = equilibrium3d(rho, ux, uy, uz)
    from ._collision_primitives import mrt_relax_fused

    return mrt_relax_fused(f, feq, r)


def stream3d_gather(f: torch.Tensor) -> torch.Tensor:
    """Vectorised streaming step for D3Q19 (periodic boundaries), int64 gather.

    Replaces the per-direction ``torch.roll`` loop with a single advanced-index
    gather over all 19 directions simultaneously. Index tensors are cached per
    (shape, device) to avoid re-allocation on every call.

    On SDAA this is *pathologically* slow (~420 ms/step at L=48): the int64
    advanced-index gather is emulated by a scalar loop. Prefer
    :func:`stream3d_cat` there.  Kept as the reference implementation and the
    ``TL_STREAM_MODE=gather`` path; it is bit-identical to :func:`stream3d_cat`.

    Args:
        f: Distribution tensor of shape ``(19, nz, ny, nx)``.

    Returns:
        Streamed tensor of the same shape.
    """
    nz, ny, nx = f.shape[1], f.shape[2], f.shape[3]
    device = f.device
    c = C.to(device)

    cache_key = (nz, ny, nx, device.type, device.index)
    if cache_key not in _stream3d_cache:
        z_src = (torch.arange(nz, device=device).unsqueeze(0) - c[:, 2].unsqueeze(1)) % nz
        y_src = (torch.arange(ny, device=device).unsqueeze(0) - c[:, 1].unsqueeze(1)) % ny
        x_src = (torch.arange(nx, device=device).unsqueeze(0) - c[:, 0].unsqueeze(1)) % nx
        q_idx = torch.arange(19, device=device).view(19, 1, 1, 1).expand(19, nz, ny, nx)
        z_idx = z_src.view(19, nz, 1, 1).expand(19, nz, ny, nx)
        y_idx = y_src.view(19, 1, ny, 1).expand(19, nz, ny, nx)
        x_idx = x_src.view(19, 1, 1, nx).expand(19, nz, ny, nx)
        _stream3d_cache[cache_key] = (q_idx, z_idx, y_idx, x_idx)

    q_idx, z_idx, y_idx, x_idx = _stream3d_cache[cache_key]
    return f[q_idx, z_idx, y_idx, x_idx]


def _rollcat(d: torch.Tensor, k: int, dim: int) -> torch.Tensor:
    """Periodic shift of *d* by *k* along *dim* using ``torch.cat`` splicing.

    Equivalent to ``torch.roll(d, k, dim)`` but implemented with two views +
    one ``cat``; on SDAA this is a single fast kernel instead of the emulated
    int64 gather. ``cat([d[..., -k:], d[..., :-k]])`` is correct for both signs
    of *k*.
    """
    pre = (slice(None),) * dim
    post = (slice(None),) * (d.dim() - dim - 1)
    head = d[pre + (slice(-k, None),) + post]
    tail = d[pre + (slice(None, -k),) + post]
    return torch.cat([head, tail], dim=dim)


def stream3d_cat(f: torch.Tensor) -> torch.Tensor:
    """Vectorised D3Q19 streaming via ``cat``-based periodic shifts.

    Each direction ``q`` is rolled by its own lattice velocity ``c_q`` along
    the three spatial axes using :func:`_rollcat` (``torch.cat`` splicing)
    instead of an int64 advanced-index gather.  This is **bit-identical** to
    :func:`stream3d_gather` (only data movement, no arithmetic) and ~58× faster
    on SDAA at L=48 (7.4 ms vs 421 ms).  It also avoids the 4×[19,N] int64
    index tensors of the gather path.

    Args:
        f: Distribution tensor of shape ``(19, nz, ny, nx)``.

    Returns:
        Streamed tensor of the same shape.
    """
    parts = [f[0]]
    for q in range(1, f.shape[0]):
        sx, sy, sz = _D3Q19_SHIFTS[q]
        d = f[q]
        if sz:
            d = _rollcat(d, sz, 0)
        if sy:
            d = _rollcat(d, sy, 1)
        if sx:
            d = _rollcat(d, sx, 2)
        parts.append(d)
    # stacked, not ``out[q] = d`` into a fresh buffer: an in-place assignment is a CopySlices
    # node whose backward clones the whole (19, nz, ny, nx) gradient (tests/test_stream_autograd.py)
    return torch.stack(parts, dim=0)


# Streaming backend selection.  "cat" (default) is bit-exact to "gather" and
# far faster on SDAA; "gather" is the legacy int64 advanced-index path;
# "roll" is the memory-light per-direction torch.roll path.
_STREAM_MODE_ENV = "TL_STREAM_MODE"
_STREAM_MODE_DEFAULT = "cat"
_STREAM_MODES = ("cat", "gather", "roll")


def get_stream_mode() -> str:
    """Return the active streaming backend name (``cat``/``gather``/``roll``)."""
    mode = os.environ.get(_STREAM_MODE_ENV, _STREAM_MODE_DEFAULT).strip().lower()
    return mode if mode in _STREAM_MODES else _STREAM_MODE_DEFAULT


def stream3d(f: torch.Tensor) -> torch.Tensor:
    """Streaming step for D3Q19 (periodic boundaries) — backend dispatcher.

    Selects the streaming kernel from the ``TL_STREAM_MODE`` environment
    variable (default ``cat``):

      * ``cat``    — :func:`stream3d_cat` (default; bit-exact, ~58× faster on SDAA)
      * ``gather`` — :func:`stream3d_gather` (legacy int64 advanced-index gather)
      * ``roll``   — :func:`stream3d_roll` (memory-light per-direction roll)

    All three backends are numerically identical (bit-exact); they differ only
    in performance and peak memory.

    Args:
        f: Distribution tensor of shape ``(19, nz, ny, nx)``.

    Returns:
        Streamed tensor of the same shape.
    """
    mode = get_stream_mode()
    if mode == "gather":
        return stream3d_gather(f)
    if mode == "roll":
        return stream3d_roll(f)
    return stream3d_cat(f)


# D3Q19 velocity shifts for roll-based streaming (matches C matrix order)
_D3Q19_SHIFTS: list[tuple[int, int, int]] = [
    (0, 0, 0),  #  0: rest
    (1, 0, 0),  #  1: +x
    (-1, 0, 0),  #  2: -x
    (0, 1, 0),  #  3: +y
    (0, -1, 0),  #  4: -y
    (0, 0, 1),  #  5: +z
    (0, 0, -1),  #  6: -z
    (1, 1, 0),  #  7: +x+y
    (-1, -1, 0),  #  8: -x-y
    (1, -1, 0),  #  9: +x-y
    (-1, 1, 0),  # 10: -x+y
    (1, 0, 1),  # 11: +x+z
    (-1, 0, -1),  # 12: -x-z
    (1, 0, -1),  # 13: +x-z
    (-1, 0, 1),  # 14: -x+z
    (0, 1, 1),  # 15: +y+z
    (0, -1, -1),  # 16: -y-z
    (0, 1, -1),  # 17: +y-z
    (0, -1, 1),  # 18: -y+z
]


def stream3d_roll(f: torch.Tensor) -> torch.Tensor:
    """Memory-efficient D3Q19 streaming using ``torch.roll`` per direction.

    Unlike :func:`stream3d` which caches 4×[19,N] int64 index tensors
    (~12 GB for 520×208×208), this function uses ``torch.roll`` per
    direction — trading a small speed cost for massive memory savings
    (only 1 extra copy of f vs 12 GB of index tensors).

    Args:
        f: Distribution tensor of shape ``(19, nz, ny, nx)``.

    Returns:
        Streamed tensor of the same shape.
    """
    return roll_stream_3d(f, _D3Q19_SHIFTS)


def correct_mass3d(f: torch.Tensor, target_mass: float) -> torch.Tensor:
    """Redistribute mass uniformly to correct global mass drift (3-D).

    Args:
        f: Distribution tensor of shape ``(19, nz, ny, nx)``.
        target_mass: Desired total mass.

    Returns:
        Rescaled distribution tensor.
    """
    current = f.sum()
    if current.abs() < 1e-30:
        return f
    return f * (target_mass / current)


from .registry import capability


@capability(
    id="lbm.collision.trt.d3q19",
    kind="collision",
    maturity="mature",
    wired=True,
    tested=True,
    verified=True,
    test_path="tests/test_trt.py",
    evidence={
        "grade": "ANALYTIC",
        "reference": "同 BGK 的 Poiseuille 解析剖面（TRT, magic=3/16 等效 tau）",
        "max_error_pct": 0.5709,
        "measured_by": "benchmarks/d3q19_collision_family/m23186_collision_family_verification.py",
        "protocol": "nx=24,ny=10,nz=2,steps=200",
        "note": "稳态剖面相对误差 0.0012%，比 BGK 低两个量级（半路反弹壁面误差被 TRT 抵消）",
    },
    endpoint="api:tensorlbm.solver3d.collide_trt3d",
)
def collide_trt3d(
    f: torch.Tensor,
    tau_plus: float,
    lambda_trt: float = 3.0 / 16.0,
) -> torch.Tensor:
    """Two-relaxation-time (TRT) collision step for D3Q19.

    Uses two independent relaxation rates: *τ₊* controls the symmetric part
    (sets viscosity ν = (τ₊ − ½) / 3) and *τ₋* controls the anti-symmetric
    part (derived from the magic parameter Λ). Setting Λ = 3/16 eliminates
    wall-placement errors in Poiseuille flow (Ginzburg 2008).

    Reference
    ---------
    Ginzburg, I. (2008). Two-relaxation-time lattice Boltzmann scheme.
    *Commun. Comput. Phys.* 3(2), 427–478.

    Args:
        f:           Distribution tensor of shape ``(19, nz, ny, nx)``.
        tau_plus:    Symmetric relaxation time (τ₊ > 0.5).
        lambda_trt:  Magic parameter Λ (default 3/16).

    Returns:
        Updated distribution tensor of the same shape.
    """
    rho, ux, uy, uz = macroscopic3d(f)
    feq = equilibrium3d(rho, ux, uy, uz)

    return trt_relax(f, feq, _OPPOSITE_3D, tau_plus, lambda_trt)


from .registry import capability


@capability(
    id="lbm.collision.rlbm.d3q19",
    kind="collision",
    maturity="mature",
    wired=True,
    tested=True,
    verified=True,
    test_path="tests/test_rlbm.py",
    evidence={
        "grade": "ANALYTIC",
        "reference": "同 BGK 的 Poiseuille 解析剖面（正则化）",
        "max_error_pct": 0.4122,
        "measured_by": "benchmarks/d3q19_collision_family/m23186_collision_family_verification.py",
        "protocol": "nx=24,ny=10,nz=2,steps=200",
        "note": "稳态剖面误差与 BGK 重合（0.338%），正则化只改高阶非平衡项",
    },
    endpoint="api:tensorlbm.solver3d.collide_rlbm3d",
)
def collide_rlbm3d(f: torch.Tensor, tau: float) -> torch.Tensor:
    """Regularized BGK (RLBM) collision step for D3Q19.

    Projects the non-equilibrium distribution onto the second-order Hermite
    polynomial subspace before BGK relaxation, filtering out higher-order
    ghost modes for improved stability at low viscosity (τ → 0.5).
    See Latt & Chopard, *Math. Comput. Simul.* (2006).

    Args:
        f:   Distribution tensor of shape ``(19, nz, ny, nx)``.
        tau: Relaxation time (τ > 0.5). Kinematic viscosity ν = (τ − ½)/3.

    Returns:
        Updated distribution tensor of the same shape.
    """
    from .d3q19 import _c_on, _w_on  # noqa: PLC0415

    device = f.device
    c = _c_on(device).to(f.dtype)
    # Construct weights directly at runtime precision; never upcast FP32.
    w = _w_on(device, f.dtype)

    rho, ux, uy, uz = macroscopic3d(f)
    feq = equilibrium3d(rho, ux, uy, uz)
    return regularized_relax(f, feq, c, w, tau)


# ---------------------------------------------------------------------------
# Differentiable / inverse-problem entry point (GAP-DIFFLBM-3D-COST)
# ---------------------------------------------------------------------------


def inversion_gradient_3d(
    f0, f_obs, steps, tau0=0.62, lr=0.5, iters=25, segment=4, dtype=None, device=None
):
    """Recover the BGK relaxation time ``tau`` from a 3-D population snapshot.

    Solver-side entry point for 3-D differentiable simulation: the forward chain
    is the D3Q19 kernel of this module (:func:`stream3d`, :func:`collide_bgk3d`
    semantics, re-implemented in :mod:`tensorlbm.diff3d` for autograd with an
    explicit ``tau`` leaf), and the gradient is obtained with the
    memory-bounded (disk-checkpointed) reverse mode, so the peak state count is
    independent of ``steps``.  See :func:`tensorlbm.diff3d.recover_tau`.

    Parameters
    ----------
    f0 : (19, n, n, n) tensor
        Initial populations, typically ``tensorlbm.diff3d.abc_initial(n, amp)``.
    f_obs : (19, n, n, n) tensor
        Target populations at ``t = steps`` (the "observed" state).
    steps : int
        Number of LBM steps in the inversion window.
    tau0 : float
        Initial guess for the relaxation time.

    Returns
    -------
    (tau_hat, history)
    """
    from .diff3d import recover_tau

    if dtype is None:
        dtype = f0.dtype
    return recover_tau(
        f0, f_obs, steps, tau0=tau0, lr=lr, iters=iters, segment=segment, dtype=dtype, device=device
    )


# ---------------------------------------------------------------------------
# Step-level kernel dispatch (anchor XVAL-LBM-FUSED-PUSH-PULL-AA-PATTERN, 3-D)
# ---------------------------------------------------------------------------
# Mirrors :func:`tensorlbm.solver.step_stream_collide` (2-D) for the D3Q19
# lattice: the same two step-level kernels, so a driver can select the
# textbook AB pattern or the upstream fused push-pull kernel by one flag.

STEP_KERNELS_3D: tuple[str, ...] = ("ab", "fused_push_pull")


def step_stream_collide3d(f: torch.Tensor, tau: float, *, kernel: str = "ab") -> torch.Tensor:
    """Advance periodic D3Q19 populations by one BGK timestep with a chosen kernel.

    Parameters
    ----------
    f:
        Populations, shape ``(19, nz, ny, nx)``; direction order of
        :data:`tensorlbm.d3q19.C`.
    tau:
        BGK relaxation time, ``> 0.5`` (validated inside the kernel).
    kernel:
        ``"ab"`` (default) -- textbook AB pattern,
        ``stream3d_gather(collide_bgk3d(f))``: a post-collision field is
        materialised, then permuted.  ``"fused_push_pull"`` -- the upstream
        fused kernel (:func:`tensorlbm.fused_push_pull3d.fused_push_pull_step3d`):
        pull the shifted neighbours, moments from the pulled set, relax, write
        the next buffer; no intermediate "streamed but not yet collided" field.

    Returns
    -------
    torch.Tensor
        Populations at ``t+1``, shape ``(19, nz, ny, nx)``, same dtype/device.

    Notes
    -----
    Both kernels assume **periodic** boundaries.  The fused populations carry
    one additional collision relative to AB; the exact same-order reference is
    ``collide_bgk3d(stream3d_gather(f))`` (pinned in
    ``tests/test_fused_push_pull3d.py`` and the referee
    ``benchmarks/verified/fused_push_pull_aa_pattern_3d/``).
    """
    if kernel == "ab":
        # Same call pair the 3-D AB drivers in the library use.
        return stream3d_gather(collide_bgk3d(f, tau))
    if kernel == "fused_push_pull":
        from .fused_push_pull3d import fused_push_pull_step3d

        return fused_push_pull_step3d(f, tau)
    raise ValueError(f"unknown kernel {kernel!r}; expected one of {STEP_KERNELS_3D}")


__all__ = [
    "collide_bgk3d",
    "collide_mrt3d",
    "collide_mrt3d_fused",
    "collide_rlbm3d",
    "collide_trt3d",
    "get_stream_mode",
    "stream3d",
    "stream3d_cat",
    "stream3d_gather",
    "stream3d_roll",
    "correct_mass3d",
    "inversion_gradient_3d",
    "STEP_KERNELS_3D",
    "step_stream_collide3d",
]
