"""Fused push-pull (single-pass stream + collide) D3Q19 BGK stepper.

Anchor
------
``XVAL-LBM-FUSED-PUSH-PULL-AA-PATTERN``.  The 2-D delivery lives in
:mod:`tensorlbm.fused_push_pull` (transliteration of the chapter-13 GPU kernel
``gpu_stream_collide_save`` of ``lbm-principles-practice/code``, MIT).  The
pattern itself is dimension independent: *pull* the shifted neighbours of the
post-collision field, rebuild the moments from those pulled values, relax, and
write the next buffer -- so no array ever holds "streamed but not yet collided"
populations.  This module is that step for **D3Q19**, which is the lattice the
3-D solver of this repository uses (:mod:`tensorlbm.solver3d`).

Method (read off the upstream source, not paraphrased)
-----------------------------------------------------
``chapter13/gpu/LBM.cu:172-252`` in one kernel launch per step:

1. ``ft_d = f[fieldn(x - c_dx, y - c_dy, d)]`` for the eight moving directions
   (periodic wrap by ``%NX`` / ``%NY``) -- i.e. a *pull*, never a push, which is
   what makes the step safe without a temporary copy;
2. ``rho``, ``u`` from those numbers only (``LBM.cu:203-216``);
3. relax and write 1..8 into the *other* buffer, rest direction in place
   (``LBM.cu:218-252``); ``main.cu`` swaps the pointers.

Transliteration here (per step, periodic, no forcing, no walls -- upstream
chapter 13 has exactly that scope)::

    ft[q]  = roll(f[q], (c_qz, c_qy, c_qx))       # pull, out[i] = f[i - c_q]
    rho, u = macroscopic3d(ft)                    # moments of the pulled set
    feq    = equilibrium3d(rho, ux, uy, uz)
    f'     = ft - (ft - feq) / tau                # BGK relax -> next buffer

so the step is ``C . S`` (collide after streaming), whereas the textbook AB
pattern of :func:`tensorlbm.solver3d.stream3d` + :func:`collide_bgk3d` is
``S . C``.  The two are the *same* update written in a different order; the raw
states differ by one collision operator (O(Ma)) and the exact relation, from the
same initial field, is ``f_fused == collide_bgk3d(stream3d(f))`` to round-off --
pinned in ``tests/test_fused_push_pull3d.py`` and in the referee
``benchmarks/verified/fused_push_pull_aa_pattern_3d/``.

Storage
-------
The fused step materialises the pulled set (one ``19 N`` temporary) and writes
one ``19 N`` output; no persistent *streamed* field exists and the A-A style
ping-pong of the 2-D module (two 8-direction buffers) is not needed, because the
pull reads the old buffer and writes the new one in the same pass.  For a strict
single-buffer (A-A) execution the pull must be completed before any write, which
is exactly what the vectorised roll/gather gives; see
:mod:`tensorlbm.aa_pattern` for the parity-tracking hazard of an in-place
sequential kernel.
"""

from __future__ import annotations

import torch

from .d3q19 import C, equilibrium3d, macroscopic3d
from .input_contract import check_relaxation_time

__all__ = [
    "pull3d",
    "fused_push_pull_step3d",
    "FusedPushPull3DStepper",
]


def pull3d(f: torch.Tensor) -> torch.Tensor:
    """Pull the periodic shifted neighbours: ``out[q](x) = f[q](x - c_q)``.

    ``f`` is ``(19, nz, ny, nx)``; direction order of :data:`tensorlbm.d3q19.C`.
    This is the streaming permutation of the *pull* formulation -- identical to
    :func:`tensorlbm.solver3d.stream3d_gather` (itself documented bit-identical
    to ``stream3d_cat``), kept local so the fused step does not depend on the
    stream-mode cache.
    """
    if f.dim() != 4 or f.shape[0] != 19:
        raise ValueError(f"expected (19, nz, ny, nx) populations, got {tuple(f.shape)}")
    out = torch.empty_like(f)
    for q, (cx, cy, cz) in enumerate(C.tolist()):
        if cx == 0 and cy == 0 and cz == 0:
            out[q] = f[q]
        else:
            out[q] = torch.roll(f[q], shifts=(cz, cy, cx), dims=(0, 1, 2))
    return out


def fused_push_pull_step3d(f: torch.Tensor, tau: float) -> torch.Tensor:
    """One fused push-pull D3Q19 BGK step on a periodic cube.

    Parameters
    ----------
    f:
        Populations ``(19, nz, ny, nx)``, float32 or float64.
    tau:
        BGK relaxation time, finite and ``> 0.5`` (validated before any work,
        like :func:`tensorlbm.solver3d.collide_bgk3d`).

    Returns
    -------
    torch.Tensor
        Populations at ``t+1``, same shape/dtype/device.

    Notes
    -----
    Semantics are ``C . S`` (stream then collide).  Against the repo AB path
    ``stream3d(collide_bgk3d(f))`` the state offset is one collision operator;
    the exact identity is ``fused(f) == collide_bgk3d(stream3d(f))``.
    """
    tau = check_relaxation_time(tau, where="fused_push_pull_step3d")
    ft = pull3d(f)
    rho, ux, uy, uz = macroscopic3d(ft)
    feq = equilibrium3d(rho, ux, uy, uz, out=None)
    return ft - (ft - feq) / tau


class FusedPushPull3DStepper:
    """Stateful fused push-pull D3Q19 stepper (pointer swap, no streamed field).

    Parameters
    ----------
    f:
        Initial populations ``(19, nz, ny, nx)``.
    tau:
        BGK relaxation time ``> 0.5``.
    keep_momenta:
        Store ``rho/ux/uy/uz`` of the last step in ``self.rho`` etc.  (the
        upstream ``save=True`` branch); ``False`` reproduces the upstream
        ``save=False`` bandwidth saving.
    """

    n_persistent_fields_upstream: int = 38  # A-A ping-pong of two 19-direction fields

    def __init__(self, f: torch.Tensor, tau: float, *, keep_momenta: bool = True):
        self.tau = check_relaxation_time(tau, where="FusedPushPull3DStepper")
        if f.dim() != 4 or f.shape[0] != 19:
            raise ValueError(f"expected (19, nz, ny, nx) populations, got {tuple(f.shape)}")
        self.f = f
        self.keep_momenta = bool(keep_momenta)
        self.rho = self.ux = self.uy = self.uz = None
        self.time = 0

    def step(self) -> dict[str, float]:
        ft = pull3d(self.f)
        rho, ux, uy, uz = macroscopic3d(ft)
        feq = equilibrium3d(rho, ux, uy, uz)
        self.f = ft - (ft - feq) / self.tau
        self.time += 1
        if self.keep_momenta:
            self.rho, self.ux, self.uy, self.uz = rho, ux, uy, uz
        return {
            "mass": float(rho.sum()),
            "momentum_x": float((rho * ux).sum()),
            "momentum_y": float((rho * uy).sum()),
            "momentum_z": float((rho * uz).sum()),
        }

    def run(self, nsteps: int) -> list[dict[str, float]]:
        return [self.step() for _ in range(int(nsteps))]
