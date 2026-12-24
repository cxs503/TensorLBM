"""Common collision arithmetic independent of lattice dimension."""
import torch


def trt_relax(f, feq, opposite, tau_plus, lambda_trt):
    """Relax symmetric and antisymmetric populations along direction axis 0."""
    tau_minus = 0.5 + lambda_trt / (tau_plus - 0.5)
    opp = opposite.to(f.device)
    f_plus = 0.5 * (f + f[opp])
    f_minus = 0.5 * (f - f[opp])
    feq_plus = 0.5 * (feq + feq[opp])
    feq_minus = 0.5 * (feq - feq[opp])
    return f - (f_plus - feq_plus) / tau_plus - (f_minus - feq_minus) / tau_minus
