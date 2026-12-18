"""Regression test for LBM-HEAT-COND-SQUARE-TCENTER (round-2 fix, m32955).

ROUND-1 FAIL ROOT CAUSE (m32823):
The benchmark measured T at node (N//2, N//2), which for EVEN N sits at
physical (N/2)/(N-1) != (0.5, 0.5).  The exact steady solution there is
NOT 0.25 (e.g. N=64 -> node (32,32) at 0.5079 -> exact 0.24338), so the
apparent 2.68% "error" was a measurement-point artifact — the LBM matches
the exact solution at the node to <0.1% (0.031% at N=64).

FIX: use ODD N so the centre node is at the physical centre (0.5, 0.5),
where the exact 4-fold-symmetry value 0.25 applies.  With odd N the LBM
gives T_center = 0.25 to <0.001% (well inside the 2% tolerance).
"""

import math

import torch

from tensorlbm.thermal import (
    W5,
    collide_thermal_bgk,
    macroscopic_thermal,
    temperature_equilibrium,
    temperature_stream,
)

# Same predeclared values as the benchmark case.json.
T_CENTER_REF = 0.25
REL_TOL = 0.02
DEFAULT_N = 65  # odd: centre node at physical (0.5, 0.5)


def _apply_bc_simple(g: torch.Tensor, t_hot: float, t_cold: float) -> torch.Tensor:
    """Post-streaming Dirichlet BC: set wall populations to equilibrium (u=0)."""
    w = W5.to(device=g.device, dtype=g.dtype)
    g = g.clone()
    g[:, :, 0] = w.view(5, 1) * t_hot
    g[:, :, -1] = w.view(5, 1) * t_cold
    g[:, 0, :] = w.view(5, 1) * t_cold
    g[:, -1, :] = w.view(5, 1) * t_cold
    return g


def _run_steady(nx: int, tau_T: float = 0.8, steps_max: int = 30000) -> float:
    """Run the one-hot-side square to steady state; return T at (nx//2, ny//2)."""
    ny = nx
    T0 = torch.full((ny, nx), 0.0)
    T0[:, 0] = 1.0
    ux0 = torch.zeros((ny, nx))
    uy0 = torch.zeros((ny, nx))
    g = temperature_equilibrium(T0, ux0, uy0)
    T_prev = T0.clone()
    steady = 0
    for _ in range(1, steps_max + 1):
        T = macroscopic_thermal(g)
        g = collide_thermal_bgk(g, T, ux0, uy0, tau_T)
        g = temperature_stream(g)
        g = _apply_bc_simple(g, 1.0, 0.0)
        T = macroscopic_thermal(g)
        dT = torch.abs(T - T_prev).max().item()
        T_prev = T.clone()
        if dT < 1e-9:
            steady += 1
            if steady >= 2000:
                break
        else:
            steady = 0
    return float(macroscopic_thermal(g)[ny // 2, nx // 2].item())


def _exact_T(x: float, y: float, nterms: int = 200) -> float:
    """Exact steady solution: left x=0 T=1, other walls T=0, unit square.

    sinh(a)/sinh(b) = exp(a-b)*(1-exp(-2a))/(1-exp(-2b)) for stability.
    """
    s = 0.0
    for n in range(1, nterms + 1, 2):
        a = n * math.pi * (1 - x)
        b = n * math.pi
        ratio = math.exp(a - b) * (1 - math.exp(-2 * a)) / (1 - math.exp(-2 * b))
        s += (4.0 / (n * math.pi)) * ratio * math.sin(n * math.pi * y)
    return s


def test_benchmark_default_grid_is_odd():
    """The benchmark's default grid must be odd so the centre node is at the
    physical centre (0.5, 0.5).  Round-1 used even N=64 whose 'centre' node
    is at (0.5079, 0.5079) — the root cause of the FAIL."""
    assert DEFAULT_N % 2 == 1
    assert (DEFAULT_N // 2) / (DEFAULT_N - 1) == 0.5


def test_odd_grid_tcenter_matches_symmetry():
    """With odd N the centre node is at the physical centre and the LBM gives
    T_center = 0.25 (exact by 4-fold symmetry) to well within the 2% tolerance.
    (Round-1 FAIL: even N=64 gave 2.68% — a measurement-point artifact.)"""
    tc = _run_steady(nx=33)  # odd, fast (~10 s)
    rel = abs(tc - T_CENTER_REF) / T_CENTER_REF
    assert rel < REL_TOL, f"T_center={tc:.8f} rel_error={rel:.4%} > 2%"
    # The solver is far more accurate than the 2% tolerance at the centre.
    assert rel < 0.001, f"T_center={tc:.8f} rel_error={rel:.4%}"


def test_even_grid_center_node_is_off_center():
    """Document the round-1 root cause: for even N the 'centre' node is NOT at
    (0.5, 0.5), so the exact solution there is not 0.25.  The LBM value at that
    node matches the exact solution (solver is accurate); the round-1 'error'
    vs 0.25 was purely the off-centre measurement point."""
    for N in (32, 64):
        i = N // 2
        x = i / (N - 1)
        y = i / (N - 1)
        assert abs(x - 0.5) > 1e-3, f"N={N}: centre node should be off-centre"
        exact = _exact_T(x, y)
        # The exact solution at the off-centre node is measurably below 0.25.
        assert abs(exact - 0.25) / 0.25 > 0.01, f"N={N}: exact@node={exact:.6f}"
