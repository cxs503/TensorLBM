"""D3Q19 BGK step in GEMM form: device-independent, autograd-clean, one source for every SUBOFF solver.

The production step (:func:`tensorlbm.autograd_path.differentiable_step` with a soft solid) is a chain
of ~45 elementwise / shift passes over the ``(19, nz, ny, nx)`` populations, ~3.4 kB moved per cell per
step, so on every device it is bound by memory traffic, not arithmetic.  This module re-associates the
same mathematics into two small GEMMs plus the passes that are genuinely elementwise:

* collision — ``[rho, J] = P(4x19) @ f``, ``K_ij = J_i J_j / rho``, ``f_col = M(19x29) @ [f; rho; J; K]``
  with ``M = [(1 - 1/tau) I | A / tau]`` and ``A`` the equilibrium as a linear function of the ten
  moments ``(rho, J, K)`` — exactly ``feq = w_q rho (1 + 3 c.u + 4.5 (c.u)^2 - 1.5 u^2)`` at
  ``u = J / rho`` (fp64 build, device dtype result);  ~0.4 kB per cell;
* the soft operators (NoDynamics mix, bounce-back, momentum-exchange force) only touch the cells whose
  source lies in the bounding box of the band ``w < 1``; elsewhere ``w = 1`` makes them identities;
* streaming is a slice-copy pull, the boundaries overwrite planes of the freshly streamed state.

Two execution forms share the matrices, tables, band plan and kernels:

* :func:`differentiable_step_gemm` — drop-in for ``differentiable_step`` (soft solid, hard mask or
  plain periodic; same boundary specs) built so that every tensor a backward saves is never overwritten
  afterwards, hence usable under autograd on CPU, CUDA or SDAA (and under ``torch.utils.checkpoint``);
  its backward is one pass per phase (the streaming is a pure permutation, the solid / boundary phase
  a hand-written adjoint), never a clone of the whole gradient;
* :func:`collide_gemm`, :func:`stream_into`, :func:`apply_boundaries_`, :func:`soft_mix_into`,
  :func:`soft_bounce_into`, :func:`band_momentum` — the in-place kernels of the forward-only NUMA-sharded
  executor of :mod:`tensorlbm.suboff_fast_cpu`, which runs them under ``no_grad`` on preallocated
  buffers (no clone, no allocation per step).

Against the production chain the only differences are floating-point re-association (GEMM summation
order, ``f_col + s (f - f_col)`` for ``w f_col + s f``).  Measured on an identical L=12 grid over
50 steps (``docs/theme-siteadapt-1231-2127-29_gemm_eager_bound_evidence.json``): the fp64 production
reference differs by ~1e-15 per step (~1e-14 after 50 steps, force ~1e-14); fp32 differs by ~5e-7 per
step (~6e-6 after 50 steps, force ~7e-6) -- the fp32 scale, not a dtype-independent bound.
"""

from __future__ import annotations

import functools
import math
import numbers
import os
from dataclasses import dataclass, fields

import numpy as np
import torch

from ._lattice3d_primitives import (
    _copy_pieces,
    stream_permute,
    stream_shift_pieces_cached,
)
from .autograd_path import (
    InletSpec,
    OutletSpec,
    WallSpec,
    _validate_boundary_specs,
    apply_boundaries,
)
from .d3q19 import C as C3D
from .d3q19 import equilibrium3d
from .mixed_ad import mixed_mm
from .soft_geometry import SoftGeometry


def _smallk_mm(a, x, mode="float64"):
    """``mixed_mm`` on the optional small-K CPU kernel (falls back to ``mixed_mm`` when unavailable)."""
    from .kernels.small_k_gemm import small_k_mm_mixed

    return small_k_mm_mixed(a, x, mode)


#: matrix product of the collision per ``TENSORLBM_GEMM_MM`` (default ``torch`` = ``mixed_mm``)
_MM_BACKENDS = {"torch": mixed_mm, "smallk": _smallk_mm}


def _mm_backend():
    """Resolve the configured collision matrix-product backend."""
    backend = os.environ.get("TENSORLBM_GEMM_MM", "torch")
    try:
        return _MM_BACKENDS[backend]
    except KeyError:
        raise ValueError(
            f"unknown TENSORLBM_GEMM_MM backend {backend!r} (expected one of {sorted(_MM_BACKENDS)})"
        ) from None


def _mm(a, x, mode="float64"):
    """Matrix product of the collision; ``TENSORLBM_GEMM_MM=smallk`` routes it to the small-K kernel.

    Both the forward and the backward of ``collide_gemm`` go through here, so the opt-in backend
    speeds up the products ``P @ f``, ``M[:, 19:23] @ [rho, J]``, ``M[:, 23:] @ K`` and the
    packed ``M @ [f; rho; J; K]`` as well as their VJPs with respect to the state.
    """
    return _mm_backend()(a, x, mode)


def _storage_byte_span(tensor: torch.Tensor) -> tuple[int, int] | None:
    """Return the conservative byte interval occupied by a strided tensor."""
    if tensor.numel() == 0:
        return None
    if tensor.layout != torch.strided:
        raise ValueError("_mm_out requires strided tensors")
    item_size = tensor.element_size()
    offset = tensor.storage_offset() * item_size
    extents = [
        (size - 1) * stride
        for size, stride in zip(tensor.shape, tensor.stride())
        if size > 1
    ]
    low = offset
    high = offset + sum(extents) * item_size + item_size
    base = tensor.untyped_storage().data_ptr()
    return base + low, base + high


def _storage_overlaps(left: torch.Tensor, right: torch.Tensor) -> bool:
    """Whether two tensors have overlapping byte ranges, not merely a shared storage."""
    left_span = _storage_byte_span(left)
    right_span = _storage_byte_span(right)
    if left_span is None or right_span is None:
        return False
    return max(left_span[0], right_span[0]) < min(left_span[1], right_span[1])


def _mm_out(a, x, out, mode="float64"):
    """Inference-only matrix product into a preallocated output tensor.

    The default ``torch`` backend keeps the exact ``torch.mm(..., out=...)`` path.  The opt-in
    ``smallk`` backend first tries the kernel's direct-output entry point; unsupported shapes or a
    missing build fall back to the same torch output path.  When ``TENSORLBM_SME_F64_GEMM=1``,
    the SME FP64 GEMM kernel (via ``try_sme_f64_mm_out``) is tried first for float64 mode,
    falling back to ``torch.mm`` when the kernel is unavailable or shapes are unsupported.
    This lets allocation-free production loops share the common dispatcher without changing
    their default numerics.  ``out`` must not overlap the storage of either input.
    """
    expected = (a.shape[0], x.shape[1])
    if tuple(out.shape) != expected:
        raise RuntimeError(f"out has shape {tuple(out.shape)}; expected {expected}")
    if _storage_overlaps(a, out) or _storage_overlaps(x, out):
        raise ValueError("out must not overlap the storage of a or x")
    fn = _mm_backend()
    if fn is _smallk_mm:
        from .kernels.small_k_gemm import small_k_mm_out

        if small_k_mm_out(a, x, out):
            return out
    # SME F64 GEMM dispatch (opt-in via TENSORLBM_SME_F64_GEMM=1)
    if mode == "float64" and os.environ.get("TENSORLBM_SME_F64_GEMM", "0").strip().lower() in (
        "1", "true", "yes", "on",
    ):
        from .kernels.sme_f64_gemm import try_sme_f64_mm_out

        if try_sme_f64_mm_out(a, x, out):
            return out
    if mode == "float64":
        return torch.mm(a, x, out=out)
    out.copy_(fn(a, x, mode))
    return out


__all__ = [
    "C",
    "W",
    "OPP",
    "FLIP_Y",
    "FLIP_Z",
    "SHIFTS",
    "IN_Y_POS",
    "IN_Y_NEG",
    "IN_Z_POS",
    "IN_Z_NEG",
    "OUTGOING_X",
    "GemmKernels",
    "BandPlan",
    "build_mats",
    "moment_matrices",
    "collide_gemm",
    "stream_",
    "stream_into",
    "equilibrium_plane",
    "inlet_plane",
    "apply_boundaries_",
    "soft_mix_into",
    "soft_bounce_into",
    "band_momentum",
    "soft_force",
    "differentiable_step_gemm",
]

# Lattice tables in the tensorlbm.d3q19.C order (cx, cy, cz)
C: list[list[int]] = C3D.tolist()
W: list[float] = [1.0 / 3.0] + [1.0 / 18.0] * 6 + [1.0 / 36.0] * 12
_CL = [list(c) for c in C]
OPP: list[int] = [_CL.index([-c[0], -c[1], -c[2]]) for c in C]
FLIP_Y: list[int] = [_CL.index([c[0], -c[1], c[2]]) for c in C]
FLIP_Z: list[int] = [_CL.index([c[0], c[1], -c[2]]) for c in C]
SHIFTS: list[tuple[int, int, int]] = [(c[2], c[1], c[0]) for c in C]  # pull shifts (sz, sy, sx)
INV_SHIFTS: list[tuple[int, int, int]] = [(-a, -b, -c) for a, b, c in SHIFTS]
IN_Y_POS: list[int] = [q for q in range(19) if C[q][1] == 1]  # unknown (wrapped) at y = 0
IN_Y_NEG: list[int] = [q for q in range(19) if C[q][1] == -1]  # unknown at y = ny - 1
IN_Z_POS: list[int] = [
    q for q in range(19) if C[q][2] == 1
]  # unknown at z = 0    (halo from rank-1)
IN_Z_NEG: list[int] = [
    q for q in range(19) if C[q][2] == -1
]  # unknown at z = nz-1 (halo from rank+1)
OUTGOING_X: list[int] = [q for q in range(19) if C[q][0] == -1]  # unknown at the outlet x = nx - 1
K_PAIRS: tuple[tuple[int, int], ...] = (
    (0, 0),
    (1, 1),
    (2, 2),
    (0, 1),
    (0, 2),
    (1, 2),
)  # K_ij = J_i J_j / rho


# --------------------------------------------------------------------------- #
# matrices
# --------------------------------------------------------------------------- #
def _equilibrium_matrix_np() -> np.ndarray:
    """``A`` (19,10): ``feq = A @ [rho; J; K]``, ``K_ij = J_i J_j / rho`` (fp64)."""
    from .gemm_collision import _matrices

    _, a = _matrices("D3Q19", "cpu", torch.float64)
    return a.numpy().copy()


def build_mats(tau: float, dtype=np.float32) -> tuple[np.ndarray, np.ndarray]:
    """``P`` (4,19): ``[rho, J] = P @ f``;  ``M`` (19,29): ``f_col = M @ [f; rho; J; K]`` (fp64 build).

    The exact algebraic form of ``f_col = f - (f - feq) / tau`` with the equilibrium above;
    *dtype* is the NumPy dtype of the result (fp32 by default, fp64 for fp64 runs)."""
    from .gemm_collision import _matrices

    p, _ = _matrices("D3Q19", "cpu", torch.float64)
    P = p.numpy()
    M = np.hstack([(1.0 - 1.0 / tau) * np.eye(19), _equilibrium_matrix_np() / tau])
    return P.astype(dtype), M.astype(dtype)


def _validate_tau(tau: float | torch.Tensor) -> None:
    """Reject relaxation times outside the physical, finite scalar contract.

    Validation reads a detached value only; the original tensor is returned to the
    caller unchanged so a valid 0-dim ``tau`` keeps its autograd connection.
    Non-materialized layouts and unsupported tensor dtypes fail at this contract
    boundary instead of leaking backend-specific exceptions from collision code.
    """
    if isinstance(tau, torch.Tensor):
        if tau.layout != torch.strided or tau.is_nested:
            raise ValueError("tau must be a dense strided tensor")
        if tau.device.type == "meta":
            raise ValueError("tau must be on a concrete device")
        if tau.is_quantized:
            raise ValueError("tau must be an unquantized real scalar or 0-dim tensor")
        if tau.ndim != 0:
            raise ValueError("tau must be a scalar or 0-dim tensor")
        if tau.dtype == torch.bool or tau.is_complex():
            raise ValueError("tau must be real-valued")
        value = tau.detach()
        try:
            finite = bool(torch.isfinite(value))
            above = bool(value > 0.5)
        except (RuntimeError, TypeError, NotImplementedError) as error:
            raise ValueError("tau must be a finite real scalar") from error
        if not finite or not above:
            raise ValueError("tau must be finite and greater than 0.5")
        return
    if isinstance(tau, bool) or not isinstance(tau, numbers.Real):
        raise ValueError("tau must be a real scalar or 0-dim tensor")
    value = float(tau)
    if not math.isfinite(value) or value <= 0.5:
        raise ValueError("tau must be finite and greater than 0.5")


def _validate_population(f: torch.Tensor) -> None:
    """Reject malformed D3Q19 population tensors before collision or geometry work."""
    if not isinstance(f, torch.Tensor):
        raise TypeError(f"f must be a torch.Tensor, got {type(f).__name__}")
    if f.layout != torch.strided or f.is_nested:
        raise ValueError("f must be a dense strided tensor")
    if f.device.type == "meta":
        raise ValueError("f must be on a concrete device")
    if f.ndim != 4:
        raise ValueError(f"f must have shape (19, nz, ny, nx); got {tuple(f.shape)}")
    if f.shape[0] != 19:
        raise ValueError(f"f must have 19 D3Q19 directions; got {f.shape[0]}")
    if any(size <= 0 for size in f.shape[1:]):
        raise ValueError(f"f spatial dimensions must be positive; got {tuple(f.shape)}")
    if not f.is_floating_point():
        raise ValueError(f"f must contain real floating-point populations; got {f.dtype}")


class _GeometryTypeError(TypeError, ValueError):
    """Non-tensor geometry error compatible with both public exception contracts."""


def _validate_mask(mask: torch.Tensor, f: torch.Tensor) -> None:
    """Validate the hard-solid mask contract without breaking autograd.

    A hard mask is geometry metadata, not a soft weight: it must be a dense
    strided boolean tensor with exactly the three spatial shape entries of ``f``
    on the same device.  In particular, floating NaN/Inf values must not be
    allowed to reach ``band_plan``, where a false ``solid > 0`` test can silently
    turn an invalid mask into an empty (identity) geometry.
    """
    if not isinstance(mask, torch.Tensor):
        raise _GeometryTypeError("mask must be a boolean torch.Tensor")
    if mask.dtype != torch.bool:
        raise ValueError("mask must have dtype torch.bool; mask must be boolean")
    if mask.layout != torch.strided or mask.is_nested:
        raise ValueError("mask must be a dense strided tensor")
    expected = tuple(f.shape[1:])
    if mask.ndim != 3 or tuple(mask.shape) != expected:
        raise ValueError(f"mask must have shape {expected}")
    if mask.device != f.device:
        raise ValueError("mask must be on the same device as f")


def _validate_fluid_weight_tensor(weight: torch.Tensor, f: torch.Tensor) -> None:
    """Validate the fluid-weight tensor contract before any dtype/device cast.

    A soft weight is real floating-point geometry data, not a hard mask.  In
    particular, casting a complex tensor to the state dtype silently discards
    its imaginary part, while boolean/integer tensors are silently accepted as
    0/1 weights.  A wrong-shaped all-ones field can also produce an empty band
    and turn the solid into an identity.  Reject these cases before the cast
    and before band planning; valid cross-dtype and non-contiguous tensors keep
    their existing behaviour.
    """
    if not isinstance(weight, torch.Tensor):
        raise TypeError(f"fluid weight must be a torch.Tensor, got {type(weight).__name__}")
    if weight.is_complex() or weight.dtype == torch.bool or not weight.is_floating_point():
        raise ValueError(f"fluid weight must be a real floating-point tensor, got {weight.dtype}")
    if weight.layout != torch.strided or weight.is_nested:
        raise ValueError("fluid weight must be a dense strided tensor")
    expected = tuple(f.shape[1:])
    if weight.ndim != 3 or tuple(weight.shape) != expected:
        raise ValueError(f"fluid weight must have shape {expected}; got {tuple(weight.shape)}")


def _validate_geometry_tensor(
    value: torch.Tensor,
    f: torch.Tensor,
    name: str,
    *,
    boolean: bool = False,
) -> None:
    """Validate a spatial geometry field before dtype conversion or broadcasting.

    Real fluid-weight fields delegate to the main-line validator so its dense,
    floating-point, exact-grid contract remains the single source of truth.
    The boolean form is retained for callers that need the generic geometry
    contract; hard masks continue to use the stronger dedicated validator.
    """
    if not boolean:
        _validate_fluid_weight_tensor(value, f)
        return
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(value).__name__}")
    if value.dtype != torch.bool:
        raise ValueError(f"{name} must be boolean, got {value.dtype}")
    expected = tuple(f.shape[1:])
    if value.ndim != 3 or tuple(value.shape) != expected:
        raise ValueError(
            f"{name} must have shape (nz, ny, nx) matching f {expected}, "
            f"got {tuple(value.shape)}"
        )


def moment_matrices(
    tau: float | torch.Tensor,
    *,
    dtype: torch.dtype = torch.float32,
    device: str | torch.device = "cpu",
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(P, M)`` on *device* / *dtype*; a 0-dim tensor *tau* keeps ``M`` (hence the step) graph-connected.

    ``tau`` must be a finite real scalar strictly greater than 0.5.
    """
    _validate_tau(tau)
    np_dtype = np.float64 if dtype == torch.float64 else np.float32
    P_np, M_np = build_mats(1.0, np_dtype)
    P = torch.from_numpy(P_np).to(dtype=dtype, device=device)
    if not isinstance(tau, torch.Tensor):
        return P, torch.from_numpy(
            M_np if float(tau) == 1.0 else build_mats(float(tau), np_dtype)[1]
        ).to(dtype=dtype, device=device)
    tau_t = tau.to(device=device, dtype=dtype).reshape(())
    eye = torch.eye(19, device=device, dtype=dtype)
    A = torch.from_numpy(_equilibrium_matrix_np()).to(dtype=dtype, device=device)
    return P, torch.cat([(1.0 - 1.0 / tau_t) * eye, A / tau_t], dim=1)


# --------------------------------------------------------------------------- #
# kernels (per tau / dtype / device constants)
# --------------------------------------------------------------------------- #
def _scalar(value, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    """Python float or 0-dim tensor -> *dtype/device* 0-dim tensor (graph kept)."""
    if isinstance(value, torch.Tensor):
        return value.to(device=device, dtype=dtype)
    return torch.tensor(value, dtype=dtype, device=device)


def equilibrium_plane(
    rho, ux, uy, uz, dtype: torch.dtype = torch.float32, device: str | torch.device = "cpu"
) -> torch.Tensor:
    """``feq`` of uniform 0-dim macroscopic fields as a ``(19, 1, 1, 1)`` plane — the production
    :func:`tensorlbm.d3q19.equilibrium3d` (bit-for-bit), graph-connected for tensor inputs."""
    return equilibrium3d(
        _scalar(rho, dtype, torch.device(device)),
        _scalar(ux, dtype, torch.device(device)),
        _scalar(uy, dtype, torch.device(device)),
        _scalar(uz, dtype, torch.device(device)),
        device,
    )


def inlet_plane(inlet: InletSpec, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    """Equilibrium inlet plane ``(19, 1, 1, 1)`` of *inlet* (graph-connected for tensor spec fields)."""
    inlet._validate()
    return equilibrium_plane(inlet.rho0, inlet.ux, inlet.uy, inlet.uz, dtype, device)


def _dir_sel(idx: list[int], device) -> torch.Tensor:
    """Boolean (19, 1, 1, 1) selector, True on *idx*."""
    sel = torch.zeros((19, 1, 1, 1), dtype=torch.bool, device=device)
    sel[idx, 0, 0, 0] = True
    return sel


@dataclass(frozen=True)
class GemmKernels:
    """Per-(tau, dtype, device) constants of the GEMM step."""

    P: torch.Tensor  # (4, 19)
    M: torch.Tensor  # (19, 29)
    c: torch.Tensor  # (19, 3) float lattice velocities (momentum-exchange force)
    opp: torch.Tensor  # (19,) int64 opposite-direction table
    flip_y: torch.Tensor  # (19,) int64 specular partners about y
    flip_z: torch.Tensor  # (19,) int64 specular partners about z
    sel_in_y_pos: torch.Tensor  # (19, 1, 1, 1) bool
    sel_in_y_neg: torch.Tensor
    sel_in_z_pos: torch.Tensor
    sel_in_z_neg: torch.Tensor
    sel_out: torch.Tensor  # outlet unknowns (c_x = -1)


@functools.lru_cache(maxsize=64)
def _kernels_cached(tau: float, dtype: torch.dtype, device: torch.device) -> GemmKernels:
    _validate_tau(tau)
    P, M = build_mats(tau, np.float64 if dtype == torch.float64 else np.float32)
    return GemmKernels(
        P=torch.from_numpy(P).to(dtype=dtype, device=device),
        M=torch.from_numpy(M).to(dtype=dtype, device=device),
        c=torch.tensor(C, dtype=dtype, device=device),
        opp=torch.tensor(OPP, device=device),
        flip_y=torch.tensor(FLIP_Y, device=device),
        flip_z=torch.tensor(FLIP_Z, device=device),
        sel_in_y_pos=_dir_sel(IN_Y_POS, device),
        sel_in_y_neg=_dir_sel(IN_Y_NEG, device),
        sel_in_z_pos=_dir_sel(IN_Z_POS, device),
        sel_in_z_neg=_dir_sel(IN_Z_NEG, device),
        sel_out=_dir_sel(OUTGOING_X, device),
    )


def kernels(
    tau: float | torch.Tensor,
    *,
    dtype: torch.dtype = torch.float32,
    device: str | torch.device = "cpu",
) -> GemmKernels:
    """Constants for finite *tau* > 0.5; a tensor *tau* yields a graph-connected ``M`` (no caching)."""
    if not isinstance(tau, torch.Tensor):
        _validate_tau(tau)
        return _kernels_cached(float(tau), dtype, torch.device(device))
    P, M = moment_matrices(tau, dtype=dtype, device=device)
    base = _kernels_cached(1.0, dtype, torch.device(device))
    rest = {f.name: getattr(base, f.name) for f in fields(base) if f.name not in ("P", "M")}
    return GemmKernels(P=P, M=M, **rest)


# --------------------------------------------------------------------------- #
# collision
# --------------------------------------------------------------------------- #
def collide_gemm(
    f: torch.Tensor,
    P: torch.Tensor,
    M: torch.Tensor,
    *,
    split: bool = False,
    backward_precision: str = "float64",
) -> torch.Tensor:
    """BGK collision of ``(19, nz, ny, nx)`` populations as GEMMs (functional, autograd-clean).

    ``[rho, J] = P @ f`` (4, N), ``K_ij = J_i J_j / rho`` (6, N).  Packed form (default):
    ``f_col = M @ [f; rho; J; K]`` — one (19x29)(29xN) GEMM, the least traffic under ``no_grad``
    (the executor).  Split form: ``f_col = (1 - 1/tau) f + (M[:, 19:23] @ [rho, J]) + (M[:, 23:] @ K)``
    — algebraically the same, but a backward then saves only the ten moments per cell instead of the
    packed 29-row operand, i.e. 40 instead of 116 B/cell/step of activation memory (the autograd path).
    """
    q = f.shape[0]
    f2 = f.reshape(q, -1)
    rho_j = _mm(P, f2, backward_precision)  # (4, N)
    jx, jy, jz = rho_j[1], rho_j[2], rho_j[3]
    k = torch.stack([jx * jx, jy * jy, jz * jz, jx * jy, jx * jz, jy * jz]) / rho_j[0]
    if split:
        f_col = (
            f2 * M[0, 0]
            + _mm(M[:, 19:23], rho_j, backward_precision)
            + _mm(M[:, 23:], k, backward_precision)
        )
    else:
        f_col = _mm(M, torch.cat([f2, rho_j, k]), backward_precision)
    return f_col.reshape(f.shape)


# --------------------------------------------------------------------------- #
# streaming (pull, periodic): out[x] = fp[x - c_q]
# --------------------------------------------------------------------------- #
def _ranges(n: int, s: int) -> list[tuple[tuple[slice, slice], bool]]:
    """(src, dst, is_wrap) pieces of ``dst[i] = src[i - s]`` with periodic wrap on an axis of length *n*."""
    if s == 0:
        return [((slice(0, n), slice(0, n)), False)]
    if s > 0:
        return [((slice(0, n - s), slice(s, n)), False), ((slice(n - s, n), slice(0, s)), True)]
    return [((slice(-s, n), slice(0, n + s)), False), ((slice(0, -s), slice(n + s, n)), True)]


def roll_into(dst, src, s0: int, s1: int, s2: int, wrap0: bool = True) -> None:
    """``dst = roll(src, (s0, s1, s2), dims=(0, 1, 2))`` without allocation.

    ``wrap0=False`` skips the axis-0 wrap piece (a neighbour slab's plane takes its place)."""
    n0, n1, n2 = src.shape
    for (a0, b0), w0 in _ranges(n0, s0):
        if w0 and not wrap0:
            continue
        for (a1, b1), _ in _ranges(n1, s1):
            for (a2, b2), _ in _ranges(n2, s2):
                dst[b0, b1, b2] = src[a0, a1, a2]


def stream_into(
    out: torch.Tensor,
    fp: torch.Tensor,
    hlo: torch.Tensor | None = None,
    hhi: torch.Tensor | None = None,
    *,
    dirs: range = range(19),
    mode: str = "slice",
) -> None:
    """Periodic pull streaming of *fp* into *out* (both ``(19, nz, ny, nx)``), no allocation.

    ``hlo`` / ``hhi`` are the neighbour slabs' boundary planes ``(19, ny, nx)`` that replace the
    axis-0 periodic wrap pieces (z-slab decomposition): a direction with ``c_z = +1`` takes its
    lowest plane from ``hlo`` (the previous slab's last plane), ``c_z = -1`` its top plane from
    ``hhi``.  Both ``None`` means the wrap is local (single process).  ``mode="roll"`` writes
    ``torch.roll`` results per direction instead of slice copies."""
    last = out.shape[1] - 1
    for d in dirs:
        sz, sy, sx = SHIFTS[d]
        if mode == "roll":
            if sz == 0 or hlo is None:
                out[d] = fp[d] if d == 0 else torch.roll(fp[d], (sz, sy, sx), (0, 1, 2))
            elif sz == 1:
                out[d] = torch.roll(fp[d], (1, sy, sx), (0, 1, 2))
                out[d][0] = torch.roll(hlo[d], (sy, sx), (0, 1))
            else:
                out[d] = torch.roll(fp[d], (-1, sy, sx), (0, 1, 2))
                out[d][last] = torch.roll(hhi[d], (sy, sx), (0, 1))
        elif sz == 0 or hlo is None:
            roll_into(out[d], fp[d], sz, sy, sx)
        elif sz == 1:
            roll_into(out[d], fp[d], 1, sy, sx, wrap0=False)
            roll_into(out[d][0:1], hlo[d].unsqueeze(0), 0, sy, sx)
        else:
            roll_into(out[d], fp[d], -1, sy, sx, wrap0=False)
            roll_into(out[d][last:], hhi[d].unsqueeze(0), 0, sy, sx)


def stream_(fp: torch.Tensor) -> torch.Tensor:
    """Functional periodic streaming for the autograd path: ``out[q] = roll(fp[q], shift_q)``.

    A pure permutation done as one pass of slice copies forward and one pass of the inverse copies
    backward (:class:`tensorlbm._lattice3d_primitives._StreamPermute`).  Writing ``out[q] = ...``
    into a fresh buffer would make every piece a ``CopySlices`` node whose backward clones the
    whole ``(19, nz, ny, nx)`` gradient -- 61 clones per step for :func:`stream_into`."""
    return stream_permute(fp, SHIFTS)


# --------------------------------------------------------------------------- #
# boundaries (production SUBOFF phase: walls y=0, y=ny-1, z=0, z=nz-1 -> inlet x=0 -> outlet x=nx-1)
# --------------------------------------------------------------------------- #
def _simple_closures(inlet, outlet, walls) -> bool:
    walls_ok = walls is None or (walls.method == "free-slip" and walls.overrides is None)
    inlet_ok = inlet is None or inlet.method == "equilibrium"
    outlet_ok = outlet is None or outlet.method == "copy"
    return walls_ok and inlet_ok and outlet_ok


def apply_boundaries_(
    f_str: torch.Tensor,
    *,
    inlet: InletSpec | None,
    outlet: OutletSpec | None,
    walls: WallSpec | None,
    k: GemmKernels,
    outlet_prev: torch.Tensor | None = None,
    close_z: tuple[bool, bool] = (True, True),
) -> torch.Tensor:
    """Boundary phase in place on the freshly streamed state; returns the state.

    The production SUBOFF closures (free-slip lateral walls, equilibrium inlet, copy outlet) are plane
    overwrites of *f_str* (traffic ~ planes only).  Any other spec goes through
    :func:`tensorlbm.autograd_path.apply_boundaries` unchanged (functional, single process).
    ``close_z`` tells which global z faces this tensor owns (z-slab executor)."""
    _validate_boundary_specs(inlet=inlet, outlet=outlet, walls=walls)
    if not _simple_closures(inlet, outlet, walls):
        if close_z != (True, True):
            raise ValueError(
                "slab mode supports only free-slip walls, equilibrium inlet, copy outlet"
            )
        return apply_boundaries(
            f_str, inlet=inlet, outlet=outlet, walls=walls, outlet_prev=outlet_prev
        )
    if walls is not None:
        pl = f_str[:, :, :1]
        f_str[:, :, :1] = torch.where(k.sel_in_y_pos, pl[k.flip_y], pl)
        pl = f_str[:, :, -1:]
        f_str[:, :, -1:] = torch.where(k.sel_in_y_neg, pl[k.flip_y], pl)
        if close_z[0]:
            pl = f_str[:, :1]
            f_str[:, :1] = torch.where(k.sel_in_z_pos, pl[k.flip_z], pl)
        if close_z[1]:
            pl = f_str[:, -1:]
            f_str[:, -1:] = torch.where(k.sel_in_z_neg, pl[k.flip_z], pl)
    if inlet is not None:
        f_str[..., :1] = inlet_plane(inlet, f_str.dtype, f_str.device)
    if outlet is not None:
        f_str[..., -1:] = torch.where(k.sel_out, f_str[..., -2:-1], f_str[..., -1:])
    return f_str


# --------------------------------------------------------------------------- #
# soft solid: band plan and kernels
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class BandPlan:
    """Where the soft operators act.

    ``bb`` is the bounding box (z, y, x slices) of the cells with ``s = 1 - w > 0`` and ``bb4`` the
    same with a leading population axis; ``w_bb`` / ``s_bb`` are the in-box weights (graph-connected
    when the weight is).  For the post-streaming mix of the autograd path every direction *q* needs the
    destination box ``dst[q]`` (``bb`` shifted by ``c_q``) and the source solid weight seen there,
    ``s_shift[q]``.  ``empty``: no solid cell anywhere (the soft operators are identities).  ``full``:
    some shifted box leaves the domain, the mix must use the full-field form.  ``shape`` records the
    source ``(nz, ny, nx)`` when built by :func:`band_plan`, so the differentiable step can reject a
    plan reused on another grid even when the local box shapes happen to match.  It remains optional
    for manually constructed plans.
    """

    bb: tuple[slice, slice, slice] | None
    bb4: tuple[slice, ...] | None
    w_bb: torch.Tensor | None  # (1, bz, by, bx)
    s_bb: torch.Tensor | None  # (bz, by, bx)
    dst: tuple[tuple[slice, slice, slice] | None, ...]
    s_shift: tuple[torch.Tensor | None, ...]
    shape: tuple[int, int, int] | None = None

    @property
    def empty(self) -> bool:
        return self.bb is None

    @property
    def full(self) -> bool:
        return self.bb is not None and self.dst[0] is None


def _validate_solid_weight(s: torch.Tensor) -> None:
    """Validate the public solid-weight input before geometry selection.

    ``band_plan`` uses ``s > 0`` to choose the bounding box.  Without this guard,
    non-finite or negative values can silently become an empty (identity) plan,
    while unsupported layouts leak backend-specific exceptions.  Validation is
    detached and keeps valid graph-connected weights unchanged.
    """
    if not isinstance(s, torch.Tensor):
        raise TypeError(f"s must be a torch.Tensor, got {type(s).__name__}")
    if s.layout != torch.strided or s.is_nested:
        raise ValueError("solid weight must be a dense strided tensor")
    if s.ndim != 3 or any(size <= 0 for size in s.shape):
        raise ValueError(
            f"solid weight must have shape (nz, ny, nx) with positive sizes; got {tuple(s.shape)}"
        )
    if s.dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
        raise ValueError("solid weight must contain real floating-point values")
    if s.device.type == "meta":
        raise ValueError("solid weight must be on a concrete device")
    value = s.detach()
    finite = torch.isfinite(value)
    tolerance = 1.0e-3
    in_range = (value >= -tolerance) & (value <= 1.0 + tolerance)
    if not bool((finite & in_range).all()):
        if not bool(finite.all()):
            raise ValueError("solid weight must contain only finite values")
        raise ValueError("solid weight must lie in [0, 1] within numerical tolerance")


def band_plan(s: torch.Tensor) -> BandPlan:
    """Plan of the soft operators for the solid-weight field *s* (nz, ny, nx); autograd-clean.

    Boxes are read off ``s.detach()`` (geometry constants of one step); the in-box weights ``w_bb`` /
    ``s_bb`` and the shifted ones stay graph-connected.  The shifted weights are rolls of the box grown
    by one cell on every side, not of the full field.  ``s`` must have positive spatial sizes and be a
    dense, real floating tensor with finite values in ``[0, 1]`` within numerical tolerance.
    """
    _validate_solid_weight(s)
    solid = s.detach() > 0.0
    nz, ny, nx = s.shape
    if not bool(solid.any()):
        return BandPlan(None, None, None, None, (None,) * 19, (None,) * 19, shape=tuple(s.shape))
    z_idx = solid.flatten(1).any(1).nonzero().flatten()
    y_idx = solid.any(2).any(0).nonzero().flatten()
    x_idx = solid.any(0).any(0).nonzero().flatten()
    lo = (int(z_idx[0]), int(y_idx[0]), int(x_idx[0]))
    hi = (int(z_idx[-1]) + 1, int(y_idx[-1]) + 1, int(x_idx[-1]) + 1)
    bb = tuple(slice(a, b) for a, b in zip(lo, hi, strict=True))
    n = (hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2])
    glo = (max(0, lo[0] - 1), max(0, lo[1] - 1), max(0, lo[2] - 1))
    ghi = (min(nz, hi[0] + 1), min(ny, hi[1] + 1), min(nx, hi[2] + 1))
    off = (lo[0] - glo[0], lo[1] - glo[1], lo[2] - glo[2])
    s_grown = s[(slice(glo[0], ghi[0]), slice(glo[1], ghi[1]), slice(glo[2], ghi[2]))]
    w = 1.0 - s
    boxes: list[tuple[slice, slice, slice] | None] = []
    shifts: list[torch.Tensor | None] = []
    for q in range(19):
        cx, cy, cz = C[q]
        dlo = (lo[0] + cz, lo[1] + cy, lo[2] + cx)
        dhi = (hi[0] + cz, hi[1] + cy, hi[2] + cx)
        inside = (
            0 <= dlo[0]
            and dhi[0] <= nz
            and 0 <= dlo[1]
            and dhi[1] <= ny
            and 0 <= dlo[2]
            and dhi[2] <= nx
        )
        if not inside:
            boxes.append(None)
            shifts.append(None)
            continue
        boxes.append(tuple(slice(a, b) for a, b in zip(dlo, dhi, strict=True)))
        rolled = torch.roll(s_grown, (cz, cy, cx), (0, 1, 2))
        shifts.append(
            rolled[
                (
                    slice(off[0] + cz, off[0] + cz + n[0]),
                    slice(off[1] + cy, off[1] + cy + n[1]),
                    slice(off[2] + cx, off[2] + cx + n[2]),
                )
            ]
        )
    if any(b is None for b in boxes):
        boxes, shifts = [None] * 19, [None] * 19  # type: ignore[assignment]
    return BandPlan(
        bb=bb,  # type: ignore[arg-type]
        bb4=(slice(None),) + bb,
        w_bb=w[bb].unsqueeze(0),
        s_bb=s[bb],
        dst=tuple(boxes),
        s_shift=tuple(shifts),
        shape=tuple(s.shape),
    )


def _validate_box(box, shape: tuple[int, int, int], name: str) -> tuple[tuple[int, int], ...]:
    """Validate one ``(z, y, x)`` slice box and return its explicit bounds."""
    if not isinstance(box, tuple) or len(box) != 3:
        raise TypeError(f"{name} must be a tuple of three slices")
    bounds = []
    for axis, (sl, n) in enumerate(zip(box, shape, strict=True)):
        if not isinstance(sl, slice):
            raise TypeError(f"{name}[{axis}] must be a slice")
        if sl.step not in (None, 1):
            raise ValueError(f"{name}[{axis}] must have step 1")
        start = 0 if sl.start is None else sl.start
        stop = n if sl.stop is None else sl.stop
        if type(start) is not int or type(stop) is not int:
            raise TypeError(f"{name}[{axis}] bounds must be integers")
        if start < 0 or stop > n or start >= stop:
            raise ValueError(f"{name}[{axis}] is outside the grid or empty")
        bounds.append((start, stop))
    return tuple(bounds)


_BAND_WEIGHT_RANGE_TOLERANCE = 1.0e-3


def _validate_band_weight(value: torch.Tensor, name: str) -> None:
    """Reject non-finite or non-physical weights stored in a precomputed band plan."""
    detached = value.detach()
    finite = torch.isfinite(detached)
    lower = -_BAND_WEIGHT_RANGE_TOLERANCE
    upper = 1.0 + _BAND_WEIGHT_RANGE_TOLERANCE
    in_range = (detached >= lower) & (detached <= upper)
    if not bool((finite & in_range).all()):
        if not bool(finite.all()):
            raise ValueError(f"{name} must contain only finite values")
        raise ValueError(f"{name} must lie in [0, 1] within numerical tolerance")


def _validate_band_plan(plan: BandPlan, f: torch.Tensor) -> None:
    """Fail closed when a precomputed plan is incompatible with the step state.

    The checks cover metadata and the numerical band payload, but never scan the full state field,
    so reusing a valid plan keeps its purpose: the geometry box is not recomputed on every step.
    """
    shape = tuple(f.shape[1:])
    if plan.shape is not None:
        if (
            not isinstance(plan.shape, tuple)
            or len(plan.shape) != 3
            or any(type(n) is not int for n in plan.shape)
        ):
            raise TypeError("band.shape must be a (nz, ny, nx) integer tuple")
        if plan.shape != shape:
            raise ValueError(f"band grid shape {plan.shape} does not match state grid {shape}")
    if not isinstance(plan.dst, tuple) or len(plan.dst) != 19:
        raise ValueError("band.dst must contain 19 boxes")
    if not isinstance(plan.s_shift, tuple) or len(plan.s_shift) != 19:
        raise ValueError("band.s_shift must contain 19 tensors or None entries")
    if plan.bb is None:
        if (
            plan.bb4 is not None
            or plan.w_bb is not None
            or plan.s_bb is not None
            or any(box is not None for box in plan.dst)
            or any(value is not None for value in plan.s_shift)
        ):
            raise ValueError("empty band plan must not carry boxes or weights")
        return

    bb = _validate_box(plan.bb, shape, "band.bb")
    box_shape = tuple(stop - start for start, stop in bb)
    if plan.bb4 != (slice(None),) + plan.bb:
        raise ValueError("band.bb4 must be (slice(None),) + band.bb")
    for name, value, expected in (
        ("band.w_bb", plan.w_bb, (1,) + box_shape),
        ("band.s_bb", plan.s_bb, box_shape),
    ):
        if not isinstance(value, torch.Tensor):
            raise TypeError(f"{name} must be a tensor")
        if tuple(value.shape) != expected:
            raise ValueError(f"{name} has shape {tuple(value.shape)}; expected {expected}")
        if value.dtype != f.dtype or value.device != f.device:
            raise ValueError(f"{name} must match the state dtype and device")
        _validate_band_weight(value, name)
    complement = plan.w_bb.detach() + plan.s_bb.detach().unsqueeze(0)
    if not bool(
        (torch.abs(complement - 1.0) <= _BAND_WEIGHT_RANGE_TOLERANCE).all()
    ):
        raise ValueError(
            "band.w_bb and band.s_bb must be complementary within numerical tolerance"
        )

    none_dst = [box is None for box in plan.dst]
    if any(none_dst) and not all(none_dst):
        raise ValueError("band.dst must be either 19 boxes or 19 None entries")
    if all(none_dst):
        if any(value is not None for value in plan.s_shift):
            raise ValueError("full band plan must not carry shifted weights")
        return

    for q, (box, shifted) in enumerate(zip(plan.dst, plan.s_shift, strict=True)):
        cx, cy, cz = C[q]
        shift = (cz, cy, cx)
        expected = tuple(
            slice(start + delta, stop + delta)
            for (start, stop), delta in zip(bb, shift, strict=True)
        )
        if box != expected:
            raise ValueError(
                f"band.dst[{q}] is not the bounding box shifted by lattice direction {q}"
            )
        _validate_box(box, shape, f"band.dst[{q}]")
        if not isinstance(shifted, torch.Tensor):
            raise TypeError(f"band.s_shift[{q}] must be a tensor")
        if tuple(shifted.shape) != box_shape:
            raise ValueError(
                f"band.s_shift[{q}] has shape {tuple(shifted.shape)}; expected {box_shape}"
            )
        if shifted.dtype != f.dtype or shifted.device != f.device:
            raise ValueError(f"band.s_shift[{q}] must match the state dtype and device")
        _validate_band_weight(shifted, f"band.s_shift[{q}]")


def soft_mix_into(fpost: torch.Tensor, f: torch.Tensor, plan: BandPlan) -> None:
    """Soft NoDynamics mix in place, before streaming: ``fpost = w fpost + s f`` on the band box."""
    bb4 = plan.bb4
    assert bb4 is not None and plan.w_bb is not None and plan.s_bb is not None
    fpost[bb4] = plan.w_bb * fpost[bb4] + plan.s_bb.unsqueeze(0) * f[bb4]


def soft_bounce_into(
    f_new: torch.Tensor, probe: torch.Tensor, plan: BandPlan, opp: torch.Tensor
) -> torch.Tensor:
    """Soft full-way bounce-back written into *f_new*: ``f_new = w probe + s probe[opp]`` on the band box.

    *f_new* equals *probe* outside the box (a clone of it, or the same buffer under ``no_grad``);
    the expressions read *probe* only, so a backward saves views of *probe*, never of the written
    tensor."""
    bb4 = plan.bb4
    assert bb4 is not None and plan.w_bb is not None and plan.s_bb is not None
    p = probe[bb4]
    f_new[bb4] = plan.w_bb * p + plan.s_bb.unsqueeze(0) * p[opp]
    return f_new


def band_momentum(probe: torch.Tensor, plan: BandPlan) -> torch.Tensor:
    """Per-direction momentum over the band: ``(19,)`` of ``sum_x s(x) f_q(x)``."""
    bb4 = plan.bb4
    assert bb4 is not None and plan.s_bb is not None
    return (probe[bb4] * plan.s_bb).sum(dim=(1, 2, 3))


def soft_force(probe: torch.Tensor, plan: BandPlan, c: torch.Tensor) -> torch.Tensor:
    """Ladd momentum-exchange force on the probe, band-restricted: ``F = 2 sum_x s sum_q c_q f_q``."""
    return 2.0 * torch.matmul(band_momentum(probe, plan), c)


# --------------------------------------------------------------------------- #
# the post-collision phase with a hand-written adjoint
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class _SoftStepSpec:
    """Constants of one :class:`_SoftStreamStep` call: the permutation tables of the periodic
    streaming, the band boxes, which closures are active, and the kernel tables."""

    tables: list
    dst: tuple
    bb: tuple | None
    bb4: tuple | None
    mix: bool
    full: bool
    bounce: bool
    inlet: InletSpec | None
    outlet: OutletSpec | None
    walls: WallSpec | None
    close_z: tuple[bool, bool]
    k: GemmKernels


def _wall_adjoint_(g: torch.Tensor, plane: tuple[slice, ...], sel: torch.Tensor, flip) -> None:
    """Adjoint, in place on the gradient *g*, of ``f[plane] = where(sel, f[plane][flip], f[plane])``.

    The free-slip wall is not a permutation: the known directions are read twice (they stay and are
    mirrored into the unknown ones), the unknown directions are never read.  Hence the known ones
    receive both gradients and the unknown ones none."""

    zero = torch.zeros((), dtype=g.dtype, device=g.device)
    keep = g[plane]
    g[plane] = torch.where(sel, zero, keep) + (keep * sel)[flip]


class _SoftStreamStep(torch.autograd.Function):
    """Streaming, band mix, closures and soft bounce-back of one step with a hand-written adjoint.

    The forward is the chain the step always ran, on one fresh buffer: the periodic pull streaming
    of the collided state (one pass of slice copies), the post-streaming band mix, the plane
    overwrites of the SUBOFF closures, the probe, and the bounce-back written into a clone of the
    probe.  Written as autograd ops, every in-place phase was a ``CopySlices`` node whose backward
    clones the whole ``(19, nz, ny, nx)`` gradient: 19 (mix) + 6 (closures) + 1 (bounce) clones per
    step, an order of magnitude more traffic than the streaming itself.  The adjoint here is one
    full-field pass to assemble the probe gradient (the clone's pass-through plus the bounce terms
    on the band box), plane-sized adjoints of the closures, one pass of the inverse permutation for
    the gradient of the collided state, and band-box-sized terms for the mix, the bounce and the
    weights.  Every term is a differentiable op, so double backward works.

    Inputs: ``f`` (step input), ``f_col`` (collided state), the band weights ``w_bb`` / ``s_bb``
    and the stacked shifted weights ``s_shift`` (``None`` without a band mix), the inlet plane
    (``None`` without an inlet) and the full weight ``w_full`` (``None`` unless the band reaches the
    domain edge).  Outputs: ``(f_new, probe)``, or just the probe without a bounce-back.
    """

    @staticmethod
    def forward(ctx, f, f_col, w_bb, s_bb, s_shift, inlet_plane, w_full, spec):
        ctx.set_materialize_grads(False)
        ctx.spec = spec
        out = torch.empty_like(f_col)
        if spec.full:
            _copy_pieces(out, w_full * f_col + (1.0 - w_full) * f, spec.tables)
        else:
            _copy_pieces(out, f_col, spec.tables)
            if spec.mix:
                d = f[spec.bb4] - f_col[spec.bb4]
                for q in range(19):
                    out[q][spec.dst[q]] += s_shift[q] * d[q]
        out = apply_boundaries_(
            out,
            inlet=spec.inlet,
            outlet=spec.outlet,
            walls=spec.walls,
            k=spec.k,
            close_z=spec.close_z,
        )
        # the probe is saved as well: the box values enter the weight gradients, and a saved
        # output keeps its history, so double backward sees that dependence
        ctx.save_for_backward(f, f_col, w_bb, s_bb, s_shift, inlet_plane, w_full, out)
        if not spec.bounce:
            return out
        p = out[spec.bb4]
        f_new = out.clone()
        f_new[spec.bb4] = w_bb * p + s_bb.unsqueeze(0) * p[spec.k.opp]
        return f_new, out

    @staticmethod
    def backward(ctx, g_new, g_probe=None):
        needs = ctx.needs_input_grad
        if not any(needs) or (g_new is None and g_probe is None):
            return (None,) * 8
        spec = ctx.spec
        if not spec.bounce:  # single output: its gradient arrives as the first argument
            g_probe, g_new = g_new, None
        f, f_col, w_bb, s_bb, s_shift, inlet_plane, w_full, out = ctx.saved_tensors
        bb4, k = spec.bb4, spec.k
        bounce = spec.bounce and g_new is not None
        closures = spec.inlet is not None or spec.outlet is not None or spec.walls is not None
        if bounce:
            # the probe gradient: the clone's pass-through, the external probe gradient, the bounce
            gnb = g_new[bb4]
            G = g_new.clone() if g_probe is None else g_new + g_probe
            gb = w_bb * gnb + s_bb.unsqueeze(0) * gnb[k.opp]
            if g_probe is not None:
                gb = gb + g_probe[bb4]
            G[bb4] = gb
        else:
            G = g_probe.clone() if closures else g_probe
        zero = torch.zeros((), dtype=G.dtype, device=G.device)
        if spec.outlet is not None:
            gl = G[..., -1:]
            G[..., -2:-1] += torch.where(k.sel_out, gl, zero)
            G[..., -1:] = torch.where(k.sel_out, zero, gl)
        g_inlet = None
        if spec.inlet is not None:
            if needs[5]:
                g_inlet = G[..., :1].sum(dim=(1, 2, 3), keepdim=True)
            G[..., :1] = 0
        if spec.walls is not None:
            if spec.close_z[1]:
                _wall_adjoint_(G, (slice(None), slice(-1, None)), k.sel_in_z_neg, k.flip_z)
            if spec.close_z[0]:
                _wall_adjoint_(G, (slice(None), slice(0, 1)), k.sel_in_z_pos, k.flip_z)
            _wall_adjoint_(G, (slice(None), slice(None), slice(-1, None)), k.sel_in_y_neg, k.flip_y)
            _wall_adjoint_(G, (slice(None), slice(None), slice(0, 1)), k.sel_in_y_pos, k.flip_y)
        gf = gcol = gw = gs = gss = gw_full = None
        if spec.full:
            if needs[0] or needs[1] or needs[6]:
                g_pre = stream_permute(G, INV_SHIFTS)
                if needs[6]:
                    gw_full = (g_pre * (f_col - f)).sum(dim=0)
                if needs[1]:
                    gcol = w_full * g_pre
                if needs[0]:
                    gf = (1.0 - w_full) * g_pre
        elif needs[1]:
            gcol = stream_permute(G, INV_SHIFTS)
        if spec.mix:
            gd = torch.stack([G[q][dst] for q, dst in enumerate(spec.dst)])
            gmix = s_shift * gd
            if gcol is not None:
                gcol[bb4] -= gmix
            if needs[0]:
                gf = torch.zeros_like(f)
                gf[bb4] += gmix
            if needs[4]:
                gss = (f[bb4] - f_col[bb4]) * gd
        if bounce:
            p = out[bb4]
            po = p[k.opp]
            if needs[2]:
                gw = (gnb * p).sum(dim=0, keepdim=True)
            if needs[3]:
                gs = (gnb * po).sum(dim=0)
        return gf, gcol, gw, gs, gss, g_inlet, gw_full, None


# --------------------------------------------------------------------------- #
# the differentiable GEMM step
# --------------------------------------------------------------------------- #
_MRT_RATE_KEYS = ("s_e", "s_eps", "s_q", "s_pi")
_CUMULANT_RATE_KEYS = ("omega_b", "omega_odd", "omega_even")


def _collision_rates(rates, allowed: tuple[str, ...], collision: str) -> dict:
    """Validate ``collision_rates`` for the MRT / cumulant collision options."""
    if rates is None:
        return {}
    if not isinstance(rates, dict):
        raise ValueError("collision_rates must be a dict")
    unknown = set(rates) - set(allowed)
    if unknown:
        raise ValueError(f"unknown {collision} collision_rates keys: {sorted(unknown)}")
    out = {}
    for key, value in rates.items():
        if isinstance(value, torch.Tensor):
            if value.ndim != 0:
                raise ValueError(f"{key} must be a scalar tensor or float")
            if value.dtype == torch.bool or value.is_complex():
                raise ValueError(f"{key} must be real-valued")
            if value.device.type == "meta" or value.layout != torch.strided:
                raise ValueError(f"{key} must be a materialized dense tensor")
            detached = value.detach()
            if not bool(torch.isfinite(detached).all()):
                raise ValueError(f"{key} must be finite")
            if not bool(((detached > 0.0) & (detached < 2.0)).all()):
                raise ValueError(f"{key} must be greater than 0 and less than 2")
        elif isinstance(value, bool) or not isinstance(value, numbers.Real):
            raise ValueError(f"{key} must be a scalar tensor or float")
        else:
            numeric = float(value)
            if not math.isfinite(numeric):
                raise ValueError(f"{key} must be finite")
            if not 0.0 < numeric < 2.0:
                raise ValueError(f"{key} must be greater than 0 and less than 2")
        out[key] = value
    return out


def _cumulant_sgs_coefficients(
    collision: str,
    C_s: float | torch.Tensor,
    C_w: float | torch.Tensor,
    C_v: float | torch.Tensor,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> dict[str, float | torch.Tensor]:
    """Validate optional cumulant SGS coefficients without detaching tensors."""
    names = ("C_s", "C_w", "C_v")
    values = (C_s, C_w, C_v)
    out: dict[str, float | torch.Tensor] = {}
    active_names: list[str] = []
    for name, value in zip(names, values, strict=True):
        if isinstance(value, torch.Tensor):
            if value.ndim != 0:
                raise ValueError(f"{name} must be a scalar or 0-dim tensor")
            if value.dtype == torch.bool or value.is_complex():
                raise ValueError(f"{name} must be real-valued")
            if value.device.type == "meta" or value.layout != torch.strided:
                raise ValueError(f"{name} must be a materialized dense tensor")
            detached = value.detach()
            if not bool(torch.isfinite(detached)):
                raise ValueError(f"{name} must be finite")
            if bool(detached < 0.0):
                raise ValueError(f"{name} must be non-negative")
            if bool(detached > 0.0):
                active_names.append(name)
            elif value.requires_grad:
                raise ValueError(f"learnable {name} must be greater than 0")
            out[name] = value.to(device=device, dtype=dtype)
        else:
            if isinstance(value, bool) or not isinstance(value, numbers.Real):
                raise ValueError(f"{name} must be a real scalar or 0-dim tensor")
            numeric = float(value)
            if not math.isfinite(numeric):
                raise ValueError(f"{name} must be finite")
            if numeric < 0.0:
                raise ValueError(f"{name} must be non-negative")
            if numeric > 0.0:
                active_names.append(name)
            out[name] = numeric
    if collision != "cumulant":
        if active_names:
            raise ValueError(
                f"{active_names[0]} is only accepted for collision='cumulant'"
            )
        return {}
    if len(active_names) > 1:
        raise ValueError(f"only one cumulant SGS coefficient may be active; got {active_names}")
    return out


_FLUID_WEIGHT_RANGE_TOLERANCE = 1.0e-3


def _validate_fluid_weight(weight: torch.Tensor) -> None:
    """Reject non-finite or materially out-of-range fluid weights before band planning.

    ``band_plan`` selects cells with ``1 - weight > 0``.  Without this guard a
    NaN or positive-infinity weight is silently treated as fluid, while a
    negative infinity can poison the whole field.  Values materially outside
    ``[0, 1]`` likewise describe no valid fluid/solid mixture.  A small
    tolerance preserves centered finite-difference probes that perturb hard
    zero/one boundary weights.  Validation reads a detached value only, so a
    valid weight keeps its autograd connection.
    """
    value = weight.detach()
    finite = torch.isfinite(value)
    lower = -_FLUID_WEIGHT_RANGE_TOLERANCE
    upper = 1.0 + _FLUID_WEIGHT_RANGE_TOLERANCE
    in_range = (value >= lower) & (value <= upper)
    if not bool((finite & in_range).all()):
        if not bool(finite.all()):
            raise ValueError("fluid weight must contain only finite values")
        raise ValueError("fluid weight must lie in [0, 1] within numerical tolerance")


def _collide_step(
    f: torch.Tensor,
    tau,
    k,
    *,
    collision: str,
    rates: dict,
    form: str,
    backward_precision: str,
) -> torch.Tensor:
    """Collision of :func:`differentiable_step_gemm` for the selected format."""
    if collision == "bgk":
        return collide_gemm(
            f, k.P, k.M, split=form == "split", backward_precision=backward_precision
        )
    if collision == "mrt":
        from .solver3d import collide_mrt3d_fused

        return collide_mrt3d_fused(f, tau, **rates)
    from .cumulant import collide_cumulant_d3q19

    return collide_cumulant_d3q19(f, tau, **rates)


def _post_stream_mix(
    out: torch.Tensor, f: torch.Tensor, f_col: torch.Tensor, plan: BandPlan
) -> None:
    """The pre-streaming ``w f_col + s f`` applied after the pull streaming, per direction, on the band.

    A destination cell *x* fed by the band cell ``x - c_q`` receives ``out += s(x - c_q) (f - f_col)``
    (= ``w f_col + s f`` streamed).  Every operand a backward saves is a view of *f*, *f_col* or of the
    plan's weights — never of the overwritten *out* — so the writes stay autograd-clean even when the
    weight carries gradients."""
    bb = plan.bb
    assert bb is not None
    for q in range(19):
        dst = plan.dst[q]
        if dst is None:
            continue
        out[q][dst] = out[q][dst] + plan.s_shift[q] * (f[q][bb] - f_col[q][bb])


def differentiable_step_gemm(
    f: torch.Tensor,
    tau: float | torch.Tensor = 0.9,
    mask: torch.Tensor | None = None,
    *,
    collide=None,
    return_probe: bool = False,
    inlet: InletSpec | None = None,
    outlet: OutletSpec | None = None,
    walls: WallSpec | None = None,
    outlet_prev: torch.Tensor | None = None,
    soft: SoftGeometry | None = None,
    weight: torch.Tensor | None = None,
    band: BandPlan | str = "auto",
    form: str = "split",
    backward_precision: str = "float64",
    collision: str = "bgk",
    collision_rates: dict[str, float | torch.Tensor] | None = None,
    C_s: float | torch.Tensor = 0.0,
    C_w: float | torch.Tensor = 0.0,
    C_v: float | torch.Tensor = 0.0,
    force: torch.Tensor | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """One autograd-clean D3Q19 BGK step in GEMM form — drop-in for :func:`tensorlbm.autograd_path.differentiable_step`.

    Same phase order and the same three soft operators as the production chain (collide → soft
    NoDynamics mix → periodic streaming → walls → inlet → outlet → probe → soft bounce-back).
    ``f`` must be a real floating-point tensor with direction-first shape
    ``(19, nz, ny, nx)`` and positive spatial dimensions.  ``tau`` must be a finite,
    materialized dense real scalar strictly greater than 0.5; a valid 0-dim tensor keeps
    its autograd connection.
    The solid is given either as a boolean *mask* (hard, ``s = mask``) or by its fluid weight
    ``w(x)``: ``weight`` directly (evaluate the SDF once per window and let the steps share it; a
    weight that requires grad keeps its gradient) or as a :class:`SoftGeometry` whose
    ``fluid_weight`` is then evaluated on every call as production does (with both, ``weight``
    wins).  Fluid weights must be finite and lie in ``[0, 1]`` within numerical tolerance.  With
    neither, the step is the plain periodic chain.  ``collide`` must be ``None``: select the
    built-in collision with ``collision``.
    ``band`` is a precomputed :class:`BandPlan` of the same solid weight and grid (``"auto"``
    derives it; the plan must carry gradients itself if the weight does).  A convective
    ``outlet_prev`` must be a finite, dense, real floating-point tensor on the state device with
    shape ``(19, nz, ny, 1)``.  A precomputed plan is
    checked for grid, box, shape, dtype, device and numerical-weight compatibility before use.
    ``form`` selects the collision GEMM form (:func:`collide_gemm`): ``"split"`` (default) keeps the activation memory of
    a backward at the ten
    moments per cell, ``"packed"`` is the single-GEMM form of the forward executor.

    ``collision`` selects the collision operator: ``"bgk"`` (default, unchanged GEMM path),
    ``"mrt"`` (:func:`tensorlbm.solver3d.collide_mrt3d_fused`, the single-GEMM relaxation matrix
    ``R = M^-1 diag(s) M``) or ``"cumulant"`` (:func:`tensorlbm.cumulant.collide_cumulant_d3q19`).
    The streaming, band / soft-solid and boundary phases are shared, so ``tau`` and any active 0-dim
    tensor rate in ``collision_rates`` (MRT: ``s_e``, ``s_eps``, ``s_q``, ``s_pi``; cumulant:
    ``omega_b``, ``omega_even``) stay graph-connected and receive gradients.  The cumulant
    ``omega_odd`` option is accepted for API compatibility but is currently inert.  ``C_s``,
    ``C_w`` and ``C_v`` enable the corresponding cumulant SGS closure; at most one may be active,
    and a positive 0-dim tensor coefficient keeps its autograd connection.  ``form`` applies to
    the BGK collision only (``"packed"`` with a non-BGK collision raises).  ``backward_precision``
    selects the BGK mixed-precision VJP; MRT and cumulant currently implement only the float64
    backward, so any other value raises instead of being silently ignored.

    ``force`` is an optional volumetric body force entering the BGK collision through the Guo
    second-order forcing of :mod:`tensorlbm.theme_adapp_1229_2056_93_forced_step`: a finite real
    tensor shaped ``(3,)`` / ``(3, 1, 1, 1)`` / ``(3, nz, ny, nx)`` (lattice units, per cell).
    The force-free call (``force=None``) is the unchanged path; ``force=0`` reproduces it bit for
    bit.  ``force`` stays graph-connected, so gradients with respect to a control force are exact.
    With the ``"mrt"`` / ``"cumulant"`` collisions a force raises.

    Returns the stepped distribution; with ``return_probe=True`` the pair ``(f_new, f_probe)`` where
    the probe is the post-stream / post-boundary / pre-bounce-back state — the sampling point for
    :func:`soft_force` (or :func:`tensorlbm.autograd_path.obstacle_force` with ``1 - w``, same value).
    """
    _validate_boundary_specs(inlet=inlet, outlet=outlet, walls=walls)
    _validate_population(f)
    if collide is not None:
        raise ValueError("pass collide=None; select the built-in operator with collision=")
    if mask is not None and (soft is not None or weight is not None):
        raise ValueError("pass either mask (hard solid) or a soft solid weight, not both")
    if mask is not None:
        _validate_mask(mask, f)
    if form not in ("split", "packed"):
        raise ValueError(f"form must be 'split' or 'packed', got {form!r}")
    if collision not in ("bgk", "mrt", "cumulant"):
        raise ValueError(f"collision must be 'bgk', 'mrt' or 'cumulant', got {collision!r}")
    if backward_precision not in ("float64", "float32", "bfloat16"):
        raise ValueError(
            "backward_precision must be 'float64', 'float32' or 'bfloat16', "
            f"got {backward_precision!r}"
        )
    if collision != "bgk" and backward_precision != "float64":
        raise ValueError(
            "backward_precision must be 'float64' for collision='mrt' or 'cumulant'; "
            "mixed precision is only implemented for the BGK GEMM collision"
        )
    if backward_precision != "float64" and f.dtype != torch.float64:
        raise ValueError("mixed backward_precision requires float64 populations")
    if collision == "bgk":
        if collision_rates is not None:
            raise ValueError(
                "collision_rates is only accepted for the 'mrt' and 'cumulant' collisions"
            )
        rates: dict = {}
    elif collision == "mrt":
        rates = _collision_rates(collision_rates, _MRT_RATE_KEYS, "MRT")
    else:
        rates = _collision_rates(collision_rates, _CUMULANT_RATE_KEYS, "cumulant")
    rates.update(
        _cumulant_sgs_coefficients(
            collision, C_s, C_w, C_v, device=f.device, dtype=f.dtype
        )
    )
    if collision != "bgk" and form == "packed":
        raise ValueError(
            "form='packed' selects the BGK GEMM form; use form='split' with collision="
        )
    if force is not None:
        if collision != "bgk":
            raise ValueError("force is supported only with the 'bgk' collision")
        from .theme_adapp_1229_2056_93_forced_step import collide_gemm_forced, validate_force

        force = validate_force(force, tuple(f.shape[1:]), f.dtype, f.device)
    # Validate geometry before collision or band planning.  The main-line
    # fluid-weight validator remains the single implementation of the real,
    # dense, exact-grid contract; this only moves it ahead of the kernel work.
    w = None
    if weight is not None:
        _validate_geometry_tensor(weight, f, "weight")
        w = weight.to(dtype=f.dtype, device=f.device)
        _validate_fluid_weight(w)
    elif soft is not None:
        w = soft.fluid_weight(f.shape[1], f.shape[2], f.shape[3], dtype=f.dtype, device=f.device)
        _validate_geometry_tensor(w, f, "fluid weight")
        _validate_fluid_weight(w)
    elif mask is not None:
        w = 1.0 - mask.to(dtype=f.dtype)
    k = kernels(tau, dtype=f.dtype, device=f.device)
    if force is None:
        f_col = _collide_step(
            f,
            tau,
            k,
            collision=collision,
            rates=rates,
            form=form,
            backward_precision=backward_precision,
        )
    else:
        f_col = collide_gemm_forced(
            f,
            k.P,
            k.M,
            force,
            tau,
            split=form == "split",
            backward_precision=backward_precision,
        )
    if isinstance(band, str):
        if band != "auto":
            raise ValueError(f"band must be 'auto' or a BandPlan, got {band!r}")
        plan = (
            BandPlan(None, None, None, None, (None,) * 19, (None,) * 19, shape=tuple(f.shape[1:]))
            if w is None
            else band_plan(1.0 - w)
        )
    elif isinstance(band, BandPlan):
        plan = band
        _validate_band_plan(plan, f)
    else:
        raise TypeError(f"band must be 'auto' or a BandPlan, got {type(band).__name__}")
    if outlet is not None and outlet.method == "convective" and outlet_prev is None:
        outlet_prev = f[..., -1:]  # the production step seeds the first step from its input
    if plan.empty and inlet is None and outlet is None and walls is None:
        probe = stream_(f_col)
        return (probe, probe) if return_probe else probe
    if not _simple_closures(inlet, outlet, walls):
        # closures outside the plane-overwrite family: the functional production boundary phase
        if plan.full:
            out = stream_(w * f_col + (1.0 - w) * f)
        else:
            out = stream_(f_col)
            if not plan.empty:
                _post_stream_mix(out, f, f_col, plan)
        out = apply_boundaries_(
            out, inlet=inlet, outlet=outlet, walls=walls, k=k, outlet_prev=outlet_prev
        )
        if plan.empty:
            return (out, out) if return_probe else out
        f_new = soft_bounce_into(out.clone(), out, plan, k.opp)
        return (f_new, out) if return_probe else f_new
    spec = _SoftStepSpec(
        tables=stream_shift_pieces_cached(tuple(f.shape[1:]), tuple(SHIFTS)),
        dst=plan.dst,
        bb=plan.bb,
        bb4=plan.bb4,
        mix=not plan.empty and not plan.full,
        full=plan.full,
        bounce=not plan.empty,
        inlet=inlet,
        outlet=outlet,
        walls=walls,
        close_z=(True, True),
        k=k,
    )
    outs = _SoftStreamStep.apply(
        f,
        f_col,
        plan.w_bb,
        plan.s_bb,
        torch.stack(plan.s_shift) if spec.mix else None,
        None if inlet is None else inlet_plane(inlet, f.dtype, f.device),
        w,
        spec,
    )
    if not spec.bounce:
        return (outs, outs) if return_probe else outs
    f_new, probe = outs
    return (f_new, probe) if return_probe else f_new
