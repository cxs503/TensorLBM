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
* :func:`collide_gemm`, :func:`stream_into`, :func:`apply_boundaries_`, :func:`soft_mix_into`,
  :func:`soft_bounce_into`, :func:`band_momentum` — the in-place kernels of the forward-only NUMA-sharded
  executor of :mod:`tensorlbm.suboff_fast_cpu`, which runs them under ``no_grad`` on preallocated
  buffers (no clone, no allocation per step).

Against the production chain the only differences are floating-point re-association (GEMM summation
order, ``f_col + s (f - f_col)`` for ``w f_col + s f``): ~1e-7 relative per step, force ~1e-6.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass, fields

import numpy as np
import torch

from .autograd_path import InletSpec, OutletSpec, WallSpec, apply_boundaries
from .d3q19 import C as C3D
from .d3q19 import equilibrium3d
from .soft_geometry import SoftGeometry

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
    A = np.zeros((19, 10))
    for q, (cx, cy, cz) in enumerate(C):
        A[q, 0] = 1.0
        A[q, 1:4] = 3.0 * np.array([cx, cy, cz], dtype=np.float64)
        A[q, 4] = 4.5 * cx * cx - 1.5
        A[q, 5] = 4.5 * cy * cy - 1.5
        A[q, 6] = 4.5 * cz * cz - 1.5
        A[q, 7] = 9.0 * cx * cy
        A[q, 8] = 9.0 * cx * cz
        A[q, 9] = 9.0 * cy * cz
        A[q] *= W[q]
    return A


def build_mats(tau: float, dtype=np.float32) -> tuple[np.ndarray, np.ndarray]:
    """``P`` (4,19): ``[rho, J] = P @ f``;  ``M`` (19,29): ``f_col = M @ [f; rho; J; K]`` (fp64 build).

    The exact algebraic form of ``f_col = f - (f - feq) / tau`` with the equilibrium above;
    *dtype* is the NumPy dtype of the result (fp32 by default, fp64 for fp64 runs)."""
    P = np.vstack([np.ones((1, 19)), np.array(C, dtype=np.float64).T])
    M = np.hstack([(1.0 - 1.0 / tau) * np.eye(19), _equilibrium_matrix_np() / tau])
    return P.astype(dtype), M.astype(dtype)


def moment_matrices(
    tau: float | torch.Tensor,
    *,
    dtype: torch.dtype = torch.float32,
    device: str | torch.device = "cpu",
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(P, M)`` on *device* / *dtype*; a 0-dim tensor *tau* keeps ``M`` (hence the step) graph-connected."""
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
    """Constants for *tau*; a tensor *tau* yields a graph-connected ``M`` (no caching)."""
    if not isinstance(tau, torch.Tensor):
        return _kernels_cached(float(tau), dtype, torch.device(device))
    P, M = moment_matrices(tau, dtype=dtype, device=device)
    base = _kernels_cached(1.0, dtype, torch.device(device))
    rest = {f.name: getattr(base, f.name) for f in fields(base) if f.name not in ("P", "M")}
    return GemmKernels(P=P, M=M, **rest)


# --------------------------------------------------------------------------- #
# collision
# --------------------------------------------------------------------------- #
def collide_gemm(
    f: torch.Tensor, P: torch.Tensor, M: torch.Tensor, *, split: bool = False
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
    rho_j = torch.mm(P, f2)  # (4, N)
    jx, jy, jz = rho_j[1], rho_j[2], rho_j[3]
    k = torch.stack([jx * jx, jy * jy, jz * jz, jx * jy, jx * jz, jy * jz]) / rho_j[0]
    if split:
        f_col = f2 * M[0, 0] + torch.mm(M[:, 19:23], rho_j) + torch.mm(M[:, 23:], k)
    else:
        f_col = torch.mm(M, torch.cat([f2, rho_j, k]))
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
    """Functional periodic streaming for the autograd path: a fresh buffer filled from *fp* by slice
    copies (each ``out[q] = fp[q][shifted]`` is a ``CopySlices`` node that routes the gradient per
    cell and saves nothing; traffic one read + one write of the field)."""
    out = torch.empty_like(fp)
    stream_into(out, fp, dirs=range(19))
    return out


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
    some shifted box leaves the domain, the mix must use the full-field form.
    """

    bb: tuple[slice, slice, slice] | None
    bb4: tuple[slice, ...] | None
    w_bb: torch.Tensor | None  # (1, bz, by, bx)
    s_bb: torch.Tensor | None  # (bz, by, bx)
    dst: tuple[tuple[slice, slice, slice] | None, ...]
    s_shift: tuple[torch.Tensor | None, ...]

    @property
    def empty(self) -> bool:
        return self.bb is None

    @property
    def full(self) -> bool:
        return self.bb is not None and self.dst[0] is None


def band_plan(s: torch.Tensor) -> BandPlan:
    """Plan of the soft operators for the solid-weight field *s* (nz, ny, nx); autograd-clean.

    Boxes are read off ``s.detach()`` (geometry constants of one step); the in-box weights ``w_bb`` /
    ``s_bb`` and the shifted ones stay graph-connected.  The shifted weights are rolls of the box grown
    by one cell on every side, not of the full field."""
    solid = s.detach() > 0.0
    nz, ny, nx = s.shape
    if not bool(solid.any()):
        return BandPlan(None, None, None, None, (None,) * 19, (None,) * 19)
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
    )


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
# the differentiable GEMM step
# --------------------------------------------------------------------------- #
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
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """One autograd-clean D3Q19 BGK step in GEMM form — drop-in for :func:`tensorlbm.autograd_path.differentiable_step`.

    Same phase order and the same three soft operators as the production chain (collide → soft
    NoDynamics mix → periodic streaming → walls → inlet → outlet → probe → soft bounce-back).
    The solid is given either as a boolean *mask* (hard, ``s = mask``) or by its fluid weight
    ``w(x)``: ``weight`` directly (evaluate the SDF once per window and let the steps share it; a
    weight that requires grad keeps its gradient) or as a :class:`SoftGeometry` whose
    ``fluid_weight`` is then evaluated on every call as production does (with both, ``weight``
    wins).  With neither, the step is the plain periodic chain.  ``collide`` must be ``None``: the
    collision *is* the GEMM (BGK only).
    ``band`` is a precomputed :class:`BandPlan` of the same solid weight (``"auto"`` derives it; the
    plan must carry gradients itself if the weight does).  ``form`` selects the collision GEMM form
    (:func:`collide_gemm`): ``"split"`` (default) keeps the activation memory of a backward at the ten
    moments per cell, ``"packed"`` is the single-GEMM form of the forward executor.

    Returns the stepped distribution; with ``return_probe=True`` the pair ``(f_new, f_probe)`` where
    the probe is the post-stream / post-boundary / pre-bounce-back state — the sampling point for
    :func:`soft_force` (or :func:`tensorlbm.autograd_path.obstacle_force` with ``1 - w``, same value).
    """
    if collide is not None:
        raise ValueError("the GEMM step is BGK; pass collide=None")
    if mask is not None and (soft is not None or weight is not None):
        raise ValueError("pass either mask (hard solid) or a soft solid weight, not both")
    if form not in ("split", "packed"):
        raise ValueError(f"form must be 'split' or 'packed', got {form!r}")
    k = kernels(tau, dtype=f.dtype, device=f.device)
    f_col = collide_gemm(f, k.P, k.M, split=form == "split")
    w = None
    if weight is not None:
        w = weight.to(dtype=f.dtype, device=f.device)
    elif soft is not None:
        w = soft.fluid_weight(f.shape[1], f.shape[2], f.shape[3], dtype=f.dtype, device=f.device)
    elif mask is not None:
        w = 1.0 - mask.to(dtype=f.dtype)
    plan = (
        BandPlan(None, None, None, None, (None,) * 19, (None,) * 19)
        if w is None
        else (band_plan(1.0 - w) if band == "auto" else band)
    )
    if plan.empty:
        out = stream_(f_col)
    elif plan.full:
        # the band reaches the domain edge: the production order on the full field
        out = stream_(w * f_col + (1.0 - w) * f)
    else:
        out = stream_(f_col)
        _post_stream_mix(out, f, f_col, plan)
    if outlet is not None and outlet.method == "convective" and outlet_prev is None:
        outlet_prev = f[..., -1:]  # the production step seeds the first step from its input
    out = apply_boundaries_(
        out, inlet=inlet, outlet=outlet, walls=walls, k=k, outlet_prev=outlet_prev
    )
    probe = out
    if plan.empty:
        return (probe, probe) if return_probe else probe
    f_new = soft_bounce_into(probe.clone(), probe, plan, k.opp)
    return (f_new, probe) if return_probe else f_new
