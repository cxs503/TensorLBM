"""Common two-GEMM BGK backend for direction-first D2Q9/D3Q19/D3Q27.

No implicit mixed precision. Streaming and boundary handling remain separate.
"""

import math
import numbers
import os
from functools import lru_cache

import torch

from .linalg_safe import inverse_f64


def _validate_finite_rate(name: str, value, *, lower_bound: float) -> None:
    """Validate a finite real scalar physical rate without detaching its graph."""
    if isinstance(value, torch.Tensor):
        if value.ndim != 0:
            raise ValueError(f"{name} must be a real scalar")
        if value.dtype == torch.bool or value.is_complex():
            raise ValueError(f"{name} must be a real scalar")
        detached = value.detach()
        if not bool(torch.isfinite(detached)) or not bool(detached > lower_bound):
            raise ValueError(f"{name} must be finite and greater than {lower_bound}")
        return
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ValueError(f"{name} must be a real scalar")
    numeric = float(value)
    if not math.isfinite(numeric) or numeric <= lower_bound:
        raise ValueError(f"{name} must be finite and greater than {lower_bound}")


def _sme_f64_enabled() -> bool:
    return os.environ.get("TENSORLBM_SME_F64_GEMM", "0").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def _matmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Common CPU FP64 dispatch; the default remains exactly ``torch.matmul``."""
    if (
        _sme_f64_enabled()
        and a.dtype == torch.float64
        and b.dtype == torch.float64
        and a.device.type == "cpu"
        and b.device.type == "cpu"
    ):
        from .kernels.sme_f64_gemm import sme_f64_mm

        return sme_f64_mm(a, b)
    return torch.matmul(a, b)


@lru_cache(maxsize=64)
def _matrices(lattice: str, device: str, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    if lattice == "D2Q9":
        from .d2q9 import C

        # Derive exact rational weights from canonical directions.
        norm = C.square().sum(1)
        # Construct in binary64 rather than promoting rounded float32 weights.
        w = torch.tensor(
            [4 / 9 if n == 0 else 1 / 9 if n == 1 else 1 / 36 for n in norm.tolist()],
            dtype=torch.float64,
        )
    elif lattice == "D3Q19":
        from .d3q19 import W_EXACT64 as w
        from .d3q19 import C
    elif lattice == "D3Q27":
        from .d3q27 import W_EXACT64 as w
        from .d3q27 import C
    else:
        raise ValueError("unsupported lattice")
    c = C.to(device="cpu", dtype=torch.float64)
    w = w.to(device="cpu", dtype=torch.float64)
    q, d = c.shape
    p = torch.cat((torch.ones((1, q), device="cpu", dtype=torch.float64), c.T), 0)
    cols = [torch.ones_like(w)] + [3 * c[:, i] for i in range(d)]
    cols += [4.5 * c[:, i].square() - 1.5 for i in range(d)]
    cols += [9 * c[:, i] * c[:, j] for i in range(d) for j in range(i + 1, d)]
    return p.to(device=device, dtype=dtype), (w[:, None] * torch.stack(cols, dim=1)).to(
        device=device, dtype=dtype
    )


def collide_bgk_gemm(f: torch.Tensor, tau, *, lattice: str):
    """Two GEMMs plus nonlinear moments; scalar or spatial tau, differentiable."""
    if not f.is_floating_point():
        raise ValueError("floating populations required")
    p, a = _matrices(lattice, str(f.device), f.dtype)
    q, d = p.shape[1], p.shape[0] - 1
    if f.ndim != d + 1 or f.shape[0] != q:
        raise ValueError("expected direction-first lattice populations")
    if isinstance(tau, torch.Tensor):
        if tau.ndim and tau.shape != f.shape[1:]:
            raise ValueError("invalid tau field")
        if not bool(torch.isfinite(tau).all() and (tau > 0.5).all()):
            raise ValueError("tau must exceed 0.5")
    elif not 0.5 < tau < float("inf"):
        raise ValueError("tau must exceed 0.5")
    m = _matmul(p, f.reshape(q, -1))
    rho, j = m[0], m[1:]
    u = j / rho.clamp_min(1e-12)
    features = [rho, *j, *[j[i] * u[i] for i in range(d)]]
    features += [j[i] * u[k] for i in range(d) for k in range(i + 1, d)]
    feq = _matmul(a, torch.stack(features)).reshape_as(f)
    return f - (f - feq) / tau


@lru_cache(maxsize=64)
def _fused_matrix(lattice: str, device: str, dtype: torch.dtype, tau: float):
    """Constant relaxation matrix, formed in FP64 before runtime cast."""
    p, a = _matrices(lattice, "cpu", torch.float64)
    q = p.shape[1]
    omega = 1.0 / tau
    matrix = torch.cat(((1 - omega) * torch.eye(q, dtype=torch.float64), omega * a), dim=1)
    return matrix.to(device=device, dtype=dtype)


def collide_bgk_gemm_fused(f: torch.Tensor, tau: float, *, lattice: str):
    """Two GEMMs with relaxation folded into the second matrix.

    Constant scalar tau only. Differentiable with respect to populations,
    not tau. Explicit opt-in; larger feature workspace than unfused BGK.
    """
    if isinstance(tau, torch.Tensor) or not 0.5 < tau < float("inf"):
        raise ValueError("fused backend requires constant scalar tau > 0.5")
    if not f.is_floating_point():
        raise ValueError("floating populations required")
    p, _ = _matrices(lattice, str(f.device), f.dtype)
    q, d = p.shape[1], p.shape[0] - 1
    if f.ndim != d + 1 or f.shape[0] != q:
        raise ValueError("expected direction-first lattice populations")
    flat = f.reshape(q, -1)
    m = _matmul(p, flat)
    rho, j = m[0], m[1:]
    u = j / rho.clamp_min(1e-12)
    features = [rho, *j, *[j[i] * u[i] for i in range(d)]]
    features += [j[i] * u[k] for i in range(d) for k in range(i + 1, d)]
    matrix = _fused_matrix(lattice, str(f.device), f.dtype, float(tau))
    return _matmul(matrix, torch.cat((flat, torch.stack(features)), dim=0)).reshape_as(f)


@lru_cache(maxsize=64)
def _hermite_matrices(lattice: str, device: str, dtype: torch.dtype):
    p, a = _matrices(lattice, "cpu", torch.float64)
    c, w = p[1:].T, a[:, 0]
    d = c.shape[1]
    pairs = [(i, i) for i in range(d)] + [(i, j) for i in range(d) for j in range(i + 1, d)]
    h = torch.stack([c[:, i] * c[:, j] for i, j in pairs])
    b = torch.stack(
        [(c[:, i] * c[:, j] - 1 / 3) if i == j else 2 * c[:, i] * c[:, j] for i, j in pairs], dim=1
    )
    b = 4.5 * w[:, None] * b
    return h.to(device=device, dtype=dtype), b.to(device=device, dtype=dtype)


def regularized_relax_gemm(f, feq, tau, *, lattice: str):
    """Two GEMMs for second-order non-equilibrium Hermite projection.

    Explicit opt-in; equilibrium is supplied by the caller. Uses exact
    rational lattice weights, not legacy rounded FP32 weight tables.
    """
    h, b = _hermite_matrices(lattice, str(f.device), f.dtype)
    q = h.shape[1]
    if f.shape != feq.shape or f.shape[0] != q:
        raise ValueError("incompatible populations")
    stress = _matmul(h, (f - feq).reshape(q, -1))
    projected = _matmul(b, stress).reshape_as(f)
    return feq + (1 - 1 / tau) * projected


@lru_cache(maxsize=64)
def _opposite_matrix(lattice: str, device: str, dtype: torch.dtype):
    p, _ = _matrices(lattice, "cpu", torch.float64)
    c = p[1:].T
    opposite = (c[:, None, :] == -c[None, :, :]).all(-1)
    return opposite.to(device=device, dtype=dtype)


def trt_relax_gemm(f, feq, tau_plus, lambda_trt=3 / 16, *, lattice: str):
    """Dense GEMM form of TRT relaxation, for comparison with sparse direct TRT.

    Spatially uniform scalar rates only. Tensor scalar rates retain gradients.
    Dense multiplication is not assumed faster than opposite-index gathers.
    """
    _validate_finite_rate("tau_plus", tau_plus, lower_bound=0.5)
    _validate_finite_rate("lambda_trt", lambda_trt, lower_bound=0.0)
    opp = _opposite_matrix(lattice, str(f.device), f.dtype)
    q = opp.shape[0]
    if f.shape != feq.shape or f.shape[0] != q:
        raise ValueError("incompatible populations")
    sp = 1 / tau_plus
    sm = 1 / (0.5 + lambda_trt / (tau_plus - 0.5))
    eye = torch.eye(q, device=f.device, dtype=f.dtype)
    r = 0.5 * (sp + sm) * eye + 0.5 * (sp - sm) * opp
    return (f.reshape(q, -1) - _matmul(r, (f - feq).reshape(q, -1))).reshape_as(f)


def collide_bgk_gemm_mixed(
    f: torch.Tensor, tau: float, *, lattice: str, gemm_dtype: torch.dtype = torch.bfloat16
):
    """Experimental FP32 state/moments with low-precision equilibrium GEMM.

    Only the second GEMM uses low-precision operands. Its output is promoted
    to FP32 before relaxation. Accumulator precision is backend-dependent;
    this function does not promise FP32 accumulation or conservation parity.
    """
    if f.dtype != torch.float32 or gemm_dtype not in (torch.bfloat16, torch.float16):
        raise ValueError("requires FP32 state and BF16 or FP16 GEMM operands")
    if isinstance(tau, torch.Tensor) or not 0.5 < tau < float("inf"):
        raise ValueError("requires constant scalar tau > 0.5")
    p, _ = _matrices(lattice, str(f.device), torch.float32)
    _, a = _matrices(lattice, str(f.device), gemm_dtype)
    q, d = p.shape[1], p.shape[0] - 1
    if f.ndim != d + 1 or f.shape[0] != q:
        raise ValueError("expected direction-first lattice populations")
    m = _matmul(p, f.reshape(q, -1))
    rho, j = m[0], m[1:]
    u = j / rho.clamp_min(1e-12)
    features = [rho, *j, *[j[i] * u[i] for i in range(d)]]
    features += [j[i] * u[k] for i in range(d) for k in range(i + 1, d)]
    feq = _matmul(a, torch.stack(features).to(gemm_dtype)).float().reshape_as(f)
    return f - (f - feq) / tau


@lru_cache(maxsize=64)
def _conservation_matrices(lattice, device, dtype):
    p, a = _matrices(lattice, "cpu", torch.float64)
    w = a[:, 0]
    k = w[:, None] * p.T
    # This cache is built lazily at runtime, so it must use the same verified
    # no-LAPACK fallback as the module-level moment matrices.  Calling
    # ``torch.linalg.inv`` directly here makes the conservative mixed-precision
    # route fail on wheels without LAPACK even though the rest of the package
    # imports and runs.
    moment_inverse = inverse_f64(_matmul(p, k).numpy())
    k = _matmul(k, torch.from_numpy(moment_inverse))
    return p.to(device=device, dtype=dtype), k.to(device=device, dtype=dtype)


def restore_collision_moments(f, candidate, *, lattice):
    """Weighted projection restoring local mass and momentum, not positivity."""
    if f.shape != candidate.shape or f.dtype != candidate.dtype or f.device != candidate.device:
        raise ValueError("incompatible collision states")
    p, k = _conservation_matrices(lattice, str(f.device), f.dtype)
    q = p.shape[1]
    if f.shape[0] != q:
        raise ValueError("invalid lattice")
    residual = _matmul(p, (f - candidate).reshape(q, -1))
    return candidate + _matmul(k, residual).reshape_as(f)


def collide_bgk_gemm_mixed_conservative(f, tau, *, lattice, gemm_dtype=torch.bfloat16):
    """Experimental unforced BGK with FP32 conservation correction."""
    candidate = collide_bgk_gemm_mixed(f, tau, lattice=lattice, gemm_dtype=gemm_dtype)
    return restore_collision_moments(f, candidate, lattice=lattice)


def collide_bgk_gemm_split(f: torch.Tensor, tau, *, lattice: str):
    """Split linear/quadratic GEMMs without packing the Q population rows.

    Scalar tau (including differentiable scalar tensors). Uses the same
    density floor as the canonical equilibrium, and preserves rho factors
    even when the floor is active. Explicit opt-in.
    """
    if f.dtype not in (torch.float32, torch.float64):
        raise ValueError("split BGK requires FP32 or FP64")
    if isinstance(tau, torch.Tensor) and tau.ndim != 0:
        raise ValueError("split BGK requires scalar tau")
    if not bool(tau > 0.5) or not bool(tau < float("inf")):
        raise ValueError("invalid tau")
    p, a = _matrices(lattice, str(f.device), f.dtype)
    q, d = p.shape[1], p.shape[0] - 1
    if f.ndim != d + 1 or f.shape[0] != q:
        raise ValueError("expected direction-first populations")
    flat = f.reshape(q, -1)
    m = _matmul(p, flat)
    rho, j = m[0], m[1:]
    u = j / rho.clamp_min(1e-12)
    linear = torch.cat((rho[None], rho[None] * u), dim=0)
    quadratic = torch.stack(
        [rho * u[i] * u[i] for i in range(d)]
        + [rho * u[i] * u[k] for i in range(d) for k in range(i + 1, d)]
    )
    eq = _matmul(a[:, : d + 1], linear) + _matmul(a[:, d + 1 :], quadratic)
    return (flat + (eq - flat) / tau).reshape_as(f)


def collide_bgk_backend(
    f, tau, *, lattice: str, backend: str = "direct", gemm_dtype: torch.dtype = torch.bfloat16
):
    """Explicit common dispatch; never silently select experimental precision.

    No automatic performance selection until hardware evidence is available.
    Unsupported backend/rate combinations fail rather than silently fallback.
    """
    if backend == "direct":
        if lattice == "D2Q9":
            from .solver import collide_bgk
        elif lattice == "D3Q19":
            from .solver3d import collide_bgk3d as collide_bgk
        elif lattice == "D3Q27":
            from .d3q27 import collide_bgk27 as collide_bgk
        else:
            raise ValueError("unsupported lattice")
        return collide_bgk(f, tau)
    routes = {
        "gemm": collide_bgk_gemm,
        "packed": collide_bgk_gemm_fused,
        "split": collide_bgk_gemm_split,
        "mixed": collide_bgk_gemm_mixed,
        "mixed_conservative": collide_bgk_gemm_mixed_conservative,
    }
    if backend not in routes:
        raise ValueError("unsupported BGK backend")
    if backend in ("mixed", "mixed_conservative"):
        return routes[backend](f, tau, lattice=lattice, gemm_dtype=gemm_dtype)
    return routes[backend](f, tau, lattice=lattice)


# --------------------------------------------------------------------------- #
# MRT & Cumulant GEMM kernels
# --------------------------------------------------------------------------- #


@lru_cache(maxsize=64)
def _mrt_matrices_d3q19(device: str, dtype: torch.dtype):
    """MRT moment matrix and inverse for D3Q19."""
    from .solver3d import _get_d3q19_mrt_matrices

    dev = torch.device(device)
    return _get_d3q19_mrt_matrices(dev, dtype)


def collide_mrt_gemm(
    f: torch.Tensor,
    tau: float,
    s_e: float = 1.19,
    s_eps: float = 1.4,
    s_q: float = 1.2,
    s_pi: float = None,
) -> torch.Tensor:
    """MRT collision for D3Q19 in GEMM form (differentiable).

    Algebraically identical to :func:`solver3d.collide_mrt3d`.
    Uses ``M @ f``, ``M @ feq``, scaling, ``M_inv @ ·``.
    """
    _validate_finite_rate("tau", tau, lower_bound=0.5)
    if s_pi is None:
        s_pi = s_e
    device = str(f.device)
    M, M_inv = _mrt_matrices_d3q19(device, f.dtype)

    # Macroscopic & equilibrium
    from .d3q19 import equilibrium3d, macroscopic3d

    rho, ux, uy, uz = macroscopic3d(f)
    feq = equilibrium3d(rho, ux, uy, uz)

    # Moments
    f_flat = f.reshape(19, -1)
    feq_flat = feq.reshape(19, -1)
    m = _matmul(M, f_flat)
    m_eq = _matmul(M, feq_flat)

    # Keep the rate vector graph-connected and, critically, in the same moment
    # order as the eager kernel: shear moments 9-13 use s_nu, third-order
    # moments 14-15 use s_pi, and 16-18 use one.  Duplicating that ordering here
    # previously put s_pi on 9-10 and s_nu on 14-18, silently changing both the
    # forward collision and its derivatives whenever s_nu != s_pi.
    from .solver3d import _mrt3d_s_vec

    s_vec = _mrt3d_s_vec(
        s_e,
        s_eps,
        s_q,
        s_pi,
        1.0 / tau,
        dtype=f.dtype,
        device=f.device,
    )

    # Relax
    m_star = m - s_vec.unsqueeze(1) * (m - m_eq)

    # Reconstruct
    f_col = _matmul(M_inv, m_star).reshape_as(f)
    return f_col


def collide_cumulant_gemm(
    f: torch.Tensor,
    tau: float,
    C_s: float = 0.1,
) -> torch.Tensor:
    """Cumulant collision for D3Q19 in GEMM form (differentiable).

    Algebraically identical to :func:`collision_d3q19_advanced.collide_cumulant_d3q19`.
    Uses weighted Hermite moments.
    """
    from .collision_d3q19_advanced import _reconstruct_weighted_hermite, _weighted_hermite_moments
    from .d3q19 import equilibrium3d, macroscopic3d

    rho, ux, uy, uz = macroscopic3d(f)
    feq = equilibrium3d(rho, ux, uy, uz)
    f_neq = f - feq

    # Weighted Hermite moments
    pi_xx, pi_yy, pi_zz, pi_xy, pi_xz, pi_yz = _weighted_hermite_moments(f_neq)

    # Relax
    omega = 1.0 / tau
    pi_xx_s = (1.0 - omega) * pi_xx
    pi_yy_s = (1.0 - omega) * pi_yy
    pi_zz_s = (1.0 - omega) * pi_zz
    pi_xy_s = (1.0 - omega) * pi_xy
    pi_xz_s = (1.0 - omega) * pi_xz
    pi_yz_s = (1.0 - omega) * pi_yz

    # Reconstruct
    f_neq_s = _reconstruct_weighted_hermite(pi_xx_s, pi_yy_s, pi_zz_s, pi_xy_s, pi_xz_s, pi_yz_s)
    return feq + f_neq_s
