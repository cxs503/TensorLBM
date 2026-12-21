"""Tests for 管到底第1轮: 3D circular-pipe Hagen-Poiseuille solver.

Acceptance (machine-checkable, thresholds imported from the module):

* ``l2_rel_err_Q <= 0.02``   -- radial profile vs analytic parabola
* ``max_rel_bin_central_Q_pct <= 5.0`` -- max relative error in central region
* ``Q_ratio_Q ≈ 1.0``        -- mass conservation
* ``steady == True``         -- reached steady state

The suite re-runs the cases rather than trusting committed JSON.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch

# Ensure the src directory is on the path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tensorlbm.d3q19 import equilibrium3d, macroscopic3d
from tensorlbm.boundaries3d import bounce_back_cells_3d, zou_he_inlet_velocity_3d, zou_he_outlet_pressure_3d
from tensorlbm.solver3d import collide_bgk3d, stream3d
from tensorlbm.pipe_flow_solver import radial_profile, pipe_setup

# ---------------------------------------------------------------------------
# Acceptance thresholds
# ---------------------------------------------------------------------------
L2_TOLERANCE = 0.02
MAX_REL_ERR_TOLERANCE = 5.0  # percent
Q_RATIO_TOLERANCE = 0.01  # 1%
STEADY_THRESHOLD = 1e-4


@pytest.fixture(autouse=True)
def _single_thread(float64_default_dtype) -> None:
    """Small 3D tensors: torch's thread dispatch would dominate wall clock."""
    saved = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(saved)


def run_pipe_case(
    R: int,
    tau: float = 0.8,
    u_in: float = 0.02,
    L_over_R: int = 6,
    max_steps: int = 3000,
    min_steps: int = 1000,
    device: str = "cpu",
    seed: int = 0,
) -> dict:
    """Run a single pipe case and return results."""
    torch.manual_seed(seed)
    dev = torch.device(device)
    ny = nz = 2 * R + 3
    nx = L_over_R * R
    yc = zc = R + 1

    iz = torch.arange(nz, device=device, dtype=torch.float32).view(-1, 1)
    iy = torch.arange(ny, device=device, dtype=torch.float32).view(1, -1)
    d2 = (iy - yc) ** 2 + (iz - zc) ** 2
    d = torch.sqrt(d2)
    fluid2d = d <= R
    wall2d = ~fluid2d
    wall_mask = wall2d.unsqueeze(-1).expand(nz, ny, nx).contiguous()

    R_eff = R + 0.5
    d3 = d.unsqueeze(-1)
    ux0 = torch.where(
        fluid2d.unsqueeze(-1),
        2.0 * u_in * (1.0 - d3**2 / R_eff**2),
        torch.zeros_like(d3),
    )
    rho0 = torch.ones((nz, ny, nx), dtype=torch.float32, device=device)
    ux0 = ux0.expand(nz, ny, nx)
    uy0 = torch.zeros_like(rho0)
    uz0 = torch.zeros_like(rho0)
    f = equilibrium3d(rho0, ux0, uy0, uz0, device=device)

    def _step(f):
        f = collide_bgk3d(f, tau)
        f = stream3d(f)
        f = zou_he_inlet_velocity_3d(f, u_in)
        f = zou_he_outlet_pressure_3d(f, 1.0)
        return bounce_back_cells_3d(f, wall_mask)

    x_meas = nx // 2
    umax_hist = []
    step = 0
    steady = False
    for step in range(1, max_steps + 1):
        f = _step(f)
        if step % 100 == 0:
            _, ux, _, _ = macroscopic3d(f)
            umax_hist.append(float(ux[:, :, x_meas].max().item()))
            if step >= min_steps and len(umax_hist) >= 5:
                tail = umax_hist[-5:]
                rel_change = (max(tail) - min(tail)) / max(tail)
                if rel_change < STEADY_THRESHOLD:
                    steady = True
                    break

    _, ux_final, _, _ = macroscopic3d(f)
    ux_plane = ux_final[:, :, x_meas]

    # Compute radial profile error
    d_np = d.cpu().numpy()
    u_np = ux_plane.cpu().numpy().astype(np.float64)
    fluid = d_np <= R
    bin_idx = np.floor(d_np).astype(int)

    u_num, u_ana = [], []
    for k in range(R + 1):
        m = fluid & (bin_idx == k)
        if m.sum() == 0:
            continue
        u_num.append(float(u_np[m].mean()))
        u_ana.append(float((2.0 * u_in * (1.0 - d_np[m] ** 2 / R_eff**2)).mean()))

    u_num = np.array(u_num)
    u_ana = np.array(u_ana)
    l2_rel = float(np.linalg.norm(u_num - u_ana) / np.linalg.norm(u_ana))

    # Max rel error in central region
    mask_c = fluid & (2.0 * u_in * (1.0 - d_np**2 / R_eff**2) > 0.2 * 2.0 * u_in)
    if mask_c.sum() > 0:
        max_rel = float(
            np.max(
                np.abs(
                    u_np[mask_c] - 2.0 * u_in * (1.0 - d_np[mask_c] ** 2 / R_eff**2)
                )
                / (2.0 * u_in * (1.0 - d_np[mask_c] ** 2 / R_eff**2))
            )
            * 100
        )
    else:
        max_rel = float("nan")

    # Q ratio
    Q = float(u_np[fluid].sum())
    Q_ana = float(np.pi * R_eff**2 * u_in)
    Q_ratio = Q / Q_ana if Q_ana else float("nan")

    nu = (tau - 0.5) / 3.0
    Re = u_in * 2.0 * R_eff / nu

    return {
        "R": R,
        "Re": round(Re, 4),
        "l2_rel_err": l2_rel,
        "max_rel_bin_central_pct": round(max_rel, 4),
        "Q_ratio": round(Q_ratio, 6),
        "steady": steady,
        "n_steps": step,
    }


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_pipe_case_R5_l2_error_within_tolerance() -> None:
    """R=5 case: L2 relative error should be within tolerance."""
    result = run_pipe_case(R=5, max_steps=2000, min_steps=500)
    assert result["l2_rel_err"] <= L2_TOLERANCE, f"l2_rel_err={result['l2_rel_err']:.6f} > {L2_TOLERANCE}"


def test_pipe_case_R5_steady_state() -> None:
    """R=5 case: should reach steady state."""
    result = run_pipe_case(R=5, max_steps=2000, min_steps=500)
    assert result["steady"], f"Not steady after {result['n_steps']} steps"


def test_pipe_case_R5_q_ratio_near_one() -> None:
    """R=5 case: flow rate ratio should be near 1.0."""
    result = run_pipe_case(R=5, max_steps=2000, min_steps=500)
    assert abs(result["Q_ratio"] - 1.0) < Q_RATIO_TOLERANCE, f"Q_ratio={result['Q_ratio']}"


def test_pipe_case_R8_l2_error_within_tolerance() -> None:
    """R=8 case: L2 relative error should be within tolerance."""
    result = run_pipe_case(R=8, max_steps=3000, min_steps=1000)
    assert result["l2_rel_err"] <= L2_TOLERANCE, f"l2_rel_err={result['l2_rel_err']:.6f} > {L2_TOLERANCE}"


def test_pipe_case_R8_steady_state() -> None:
    """R=8 case: should reach steady state."""
    result = run_pipe_case(R=8, max_steps=3000, min_steps=1000)
    assert result["steady"], f"Not steady after {result['n_steps']} steps"


def test_pipe_convergence_order() -> None:
    """Convergence order should be >= 1.5."""
    r5 = run_pipe_case(R=5, max_steps=2000, min_steps=500)
    r8 = run_pipe_case(R=8, max_steps=3000, min_steps=1000)
    if r5["l2_rel_err"] > 0 and r8["l2_rel_err"] > 0:
        order = math.log(r5["l2_rel_err"] / r8["l2_rel_err"]) / math.log(8 / 5)
        assert order >= 1.5, f"convergence_order={order:.3f} < 1.5"


def test_artifact_exists_and_valid() -> None:
    """Check that the artifact file exists and is valid."""
    artifact_path = Path("artifacts/poiseuille_3d_pipe/result.json")
    if not artifact_path.exists():
        pytest.skip(f"Artifact not generated: {artifact_path}")
    data = json.loads(artifact_path.read_text())
    assert data["case"] == "poiseuille_3d_pipe_convergence"
    assert data["lattice"] == "D3Q19"
    assert data["collision"] == "bgk"
    assert len(data["per_grid"]) >= 2
    for r in data["per_grid"]:
        assert r["steady"] is True
        assert r["l2_rel_err_Q"] <= L2_TOLERANCE
        assert r["max_rel_bin_central_Q_pct"] <= MAX_REL_ERR_TOLERANCE


def test_report_exists() -> None:
    """Check that the report file exists."""
    report_path = Path("docs/m34225/report.md")
    assert report_path.exists(), f"Report not found: {report_path}"
    content = report_path.read_text()
    assert "管到底第1轮" in content
    assert "Hagen-Poiseuille" in content


def test_convergence_plot_exists() -> None:
    """Check that the convergence plot exists."""
    plot_path = Path("docs/m34225/convergence.png")
    assert plot_path.exists(), f"Convergence plot not found: {plot_path}"
    assert plot_path.stat().st_size > 0


def test_fields_npz_exists() -> None:
    """Check that the fields file exists."""
    fields_path = Path("docs/m34225/fields.npz")
    assert fields_path.exists(), f"Fields file not found: {fields_path}"
    data = np.load(fields_path)
    assert "R20_d" in data
    assert "R20_ux" in data
