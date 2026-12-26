"""Common collision arithmetic independent of lattice dimension."""

import torch


def trt_relax(
    f: torch.Tensor,
    feq: torch.Tensor,
    opposite: torch.Tensor,
    tau_plus: float | torch.Tensor,
    lambda_trt: float,
) -> torch.Tensor:
    """Relax symmetric and antisymmetric populations along direction axis 0."""
    tau_minus = 0.5 + lambda_trt / (tau_plus - 0.5)
    opp = opposite.to(f.device)
    # Finish the even update before building the odd branch. Interleaving
    # the two changes the accumulation order of the shared f and feq VJPs.
    f_plus = 0.5 * (f + f[opp])
    feq_plus = 0.5 * (feq + feq[opp])
    after_even = f - (f_plus - feq_plus) / tau_plus
    f_minus = 0.5 * (f - f[opp])
    feq_minus = 0.5 * (feq - feq[opp])
    return after_even - (f_minus - feq_minus) / tau_minus


def regularized_relax(
    f: torch.Tensor,
    feq: torch.Tensor,
    c: torch.Tensor,
    w: torch.Tensor,
    tau: float | torch.Tensor,
) -> torch.Tensor:
    """Second-order Hermite projection, preserving diagonal-first summation."""
    q, dim = c.shape
    shape = (q,) + (1,) * dim
    axes = [c[:, a].view(shape) for a in range(dim)]
    fneq = f - feq
    pairs = [(a, a) for a in range(dim)] + [(a, b) for a in range(dim) for b in range(a + 1, dim)]
    terms = []
    for a, b in pairs:
        product = axes[a] * axes[b]
        pi = (product * fneq).sum(dim=0)
        terms.append((product - 1.0 / 3.0) * pi if a == b else 2.0 * product * pi)
    projection = terms[0]
    for term in terms[1:]:
        projection = projection + term
    return feq + (1.0 - 1.0 / tau) * ((9.0 / 2.0) * w.view(shape) * projection)


def mrt_relax(
    f: torch.Tensor,
    feq: torch.Tensor,
    matrix: torch.Tensor,
    matrix_inv: torch.Tensor,
    rates: torch.Tensor,
) -> torch.Tensor:
    """Moment-space relaxation; rates are (Q, 1) or (Q, N)."""
    q = matrix.shape[0]
    moments = matrix @ f.reshape(q, -1)
    moments_eq = matrix @ feq.reshape(q, -1)
    moments_star = moments - rates * (moments - moments_eq)
    return (matrix_inv @ moments_star).reshape(f.shape)


def mrt_relaxation_matrix(
    matrix: torch.Tensor, matrix_inv: torch.Tensor, rates: torch.Tensor
) -> torch.Tensor:
    """Build R = M^-1 diag(s) M for spatially uniform relaxation rates.

    Retains autograd for rates; callers may cache only constant matrices.
    """
    q = matrix.shape[0]
    if matrix.shape != (q, q) or matrix_inv.shape != (q, q):
        raise ValueError("expected square moment matrices")
    if rates.shape not in ((q,), (q, 1)):
        raise ValueError("fused MRT requires spatially uniform rates")
    return matrix_inv @ (rates.reshape(q, 1) * matrix)


def mrt_relax_fused(f: torch.Tensor, feq: torch.Tensor, relaxation: torch.Tensor) -> torch.Tensor:
    """Apply one GEMM to the non-equilibrium populations."""
    q = f.shape[0]
    if feq.shape != f.shape or relaxation.shape != (q, q):
        raise ValueError("incompatible MRT shapes")
    return (f.reshape(q, -1) - relaxation @ (f - feq).reshape(q, -1)).reshape_as(f)
