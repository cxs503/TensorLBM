"""Mixed-precision D3Q19 MRT GEMM collision (task theme-siteadapt-1231-1944-01).

Why this module exists
----------------------
The production SUBOFF fast path (T16 lane) routes the D3Q19 MRT collision through
the common GEMM module.  Whether a mixed-precision (low-precision GEMM operand)
variant of that path is numerically safe depends on an explicit error bound.
``tensorlbm.gemm_collision`` already ships a mixed-precision *BGK* variant
(``collide_bgk_gemm_mixed``) but no mixed-precision *MRT* variant, so the MRT
fast path had no documented bound.

This module adds :func:`collide_mrt_gemm_mixed`, following the exact pattern of
``collide_bgk_gemm_mixed``:

* the population state stays FP32;
* the moment GEMMs (``M @ f``, ``M @ feq``) and the relaxation stay FP32;
* only the reconstruction GEMM (``M_inv @ m_star``) uses low-precision
  (BF16/FP16) operands, and its output is promoted back to FP32.

Accumulator precision is backend-dependent; this function does not promise FP32
accumulation or conservation parity.  It is an explicit opt-in experimental
route, never selected automatically.
"""

from __future__ import annotations

import torch

from .gemm_collision import _matmul, _mrt_matrices_d3q19

__all__ = ["collide_mrt_gemm_mixed"]


def collide_mrt_gemm_mixed(
    f: torch.Tensor,
    tau: float,
    *,
    s_e: float = 1.19,
    s_eps: float = 1.4,
    s_q: float = 1.2,
    s_pi: float = None,
    gemm_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Experimental FP32-state D3Q19 MRT collision with a low-precision
    reconstruction GEMM.

    Mirrors :func:`tensorlbm.gemm_collision.collide_bgk_gemm_mixed`: only the
    reconstruction GEMM (``M_inv @ m_star``) uses low-precision operands; its
    output is promoted to FP32.  The moment GEMMs and the relaxation remain in
    FP32.  The result is algebraically the same MRT collision as
    :func:`tensorlbm.gemm_collision.collide_mrt_gemm` up to the low-precision
    rounding of the reconstruction step.

    Parameters
    ----------
    f:
        Direction-first D3Q19 populations, shape ``(19, ...)``, FP32.
    tau:
        Constant scalar relaxation time, must satisfy ``tau > 0.5``.
    s_e, s_eps, s_q, s_pi:
        MRT relaxation rates, same defaults/ordering as ``collide_mrt_gemm``.
    gemm_dtype:
        Low-precision GEMM operand dtype; BF16 or FP16.

    Raises
    ------
    ValueError
        If the state is not FP32, the GEMM dtype is not BF16/FP16, ``tau`` is
        not a constant scalar ``> 0.5``, or the population shape is not
        direction-first D3Q19.
    """
    if f.dtype != torch.float32 or gemm_dtype not in (torch.bfloat16, torch.float16):
        raise ValueError("requires FP32 state and BF16 or FP16 GEMM operands")
    if isinstance(tau, torch.Tensor) or not 0.5 < tau < float("inf"):
        raise ValueError("requires constant scalar tau > 0.5")
    if s_pi is None:
        s_pi = s_e
    if f.ndim < 1 or f.shape[0] != 19:
        raise ValueError("expected direction-first D3Q19 populations (19, ...)")

    device = str(f.device)
    # FP32 moment matrices for the moment GEMMs and the relaxation.
    M, _ = _mrt_matrices_d3q19(device, torch.float32)
    # Low-precision inverse for the reconstruction GEMM only.
    _, M_inv_lp = _mrt_matrices_d3q19(device, gemm_dtype)

    from .d3q19 import equilibrium3d, macroscopic3d
    from .solver3d import _mrt3d_s_vec

    rho, ux, uy, uz = macroscopic3d(f)
    feq = equilibrium3d(rho, ux, uy, uz)

    f_flat = f.reshape(19, -1)
    feq_flat = feq.reshape(19, -1)
    m = _matmul(M, f_flat)
    m_eq = _matmul(M, feq_flat)

    s_vec = _mrt3d_s_vec(
        s_e,
        s_eps,
        s_q,
        s_pi,
        1.0 / tau,
        dtype=torch.float32,
        device=f.device,
    )

    m_star = m - s_vec.unsqueeze(1) * (m - m_eq)

    # Low-precision reconstruction GEMM, promoted back to FP32.
    f_col = _matmul(M_inv_lp, m_star.to(gemm_dtype)).float().reshape_as(f)
    return f_col
