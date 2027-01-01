"""T11: Wall-model baseline comparison — soft geometry vs hard no-slip C_D at L=60.

Tests for `benchmarks/theme-siteadapt-0101-0349-41_wall_model_baseline.py`.
Verifies:
1. Cached results JSON exists and has required keys.
2. Soft geometry C_D is finite and positive.
3. Hard no-slip C_D is finite and positive.
4. Ratio (soft/hard) is ~1.94±0.05.
5. Both arms have positive number of probes.
6. Epsilon sensitivity: C_D(0.05) < C_D(0.1) < C_D(0.25) < C_D(0.5).
7. Reproducibility: same seed -> same C_D.

Container-runnable (CPU, no remote). Serves the SUBOFF accuracy H2 lane.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
import torch

from tensorlbm.autograd_path import (
    InletSpec,
    OutletSpec,
    differentiable_step,
    obstacle_force,
)
from tensorlbm.boundaries3d import sphere_mask
from tensorlbm.d3q19 import equilibrium3d
from tensorlbm.soft_geometry import SoftGeometry

# --- Case parameters (L=60 micro) ---
L = 60
NZ, NY, NX = L, L, L
CX, CY, CZ = L // 2, L // 2, L // 2
R = 5.0  # sphere radius
U_IN = 0.01
TAU = 0.55
STEPS = 200
PROBE_START = 100
EPS_DEFAULT = 0.5  # soft geometry temperature

# Quick run parameters (100 steps for fast tests)
QUICK_STEPS = 100
QUICK_PROBE_START = 50

# Test thresholds
TARGET_RATIO = 1.94
RATIO_TOL = 0.05

ROOT = Path(__file__).resolve().parent
# Results JSON is in benchmarks/ subdirectory
RESULTS_PATH = (
    ROOT.parent / "benchmarks" / "theme-siteadapt-0101-0349-41_wall_model_baseline" / "results.json"
)


def uniform_inflow_f0(
    u_in: float, nz: int, ny: int, nx: int, dtype: torch.dtype, device: torch.device
) -> torch.Tensor:
    """D3Q19 equilibrium initialisation at the uniform inflow state."""
    ones = torch.ones(nz, ny, nx, dtype=dtype, device=device)
    zeros = torch.zeros_like(ones)
    return equilibrium3d(ones, u_in * ones, zeros, zeros)


def run_arm(
    kind: str,
    u_in: float,
    nz: int,
    ny: int,
    nx: int,
    cx: float,
    cy: float,
    cz: float,
    r: float,
    tau: float,
    steps: int,
    probe_start: int,
    eps: float = 0.5,
) -> dict:
    """Run a single arm (soft or hard) and return C_D statistics."""
    device = torch.device("cpu")
    dtype = torch.float64

    f0 = uniform_inflow_f0(u_in, nz, ny, nx, dtype, device)
    f = f0.clone()

    # Geometry
    if kind == "soft":
        geom = SoftGeometry(
            kind="sphere",
            center=(cx, cy, cz),
            size=(r,),
            epsilon=eps,
        )
        inlet = InletSpec(ux=u_in, uy=0.0, uz=0.0, rho0=1.0, method="equilibrium")
        outlet = OutletSpec(method="copy")
        walls = None
    else:  # hard
        mask = sphere_mask(nx, ny, nz, cx, cy, cz, r, device=device)
        inlet = InletSpec(ux=u_in, uy=0.0, uz=0.0, rho0=1.0, method="equilibrium")
        outlet = OutletSpec(method="copy")
        walls = None

    # Rollout
    history = []
    for t in range(steps):
        if kind == "soft":
            f, probe = differentiable_step(
                f,
                tau,
                inlet=inlet,
                outlet=outlet,
                walls=walls,
                soft=geom,
                return_probe=True,
            )
        else:
            f, probe = differentiable_step(
                f,
                tau,
                inlet=inlet,
                outlet=outlet,
                walls=walls,
                mask=mask,
                return_probe=True,
            )
        if t >= probe_start:
            if kind == "hard":
                force = obstacle_force(probe, mask)
            else:
                solid_w = 1.0 - geom.fluid_weight(nz, ny, nx, dtype=f.dtype, device=f.device)
                force = obstacle_force(probe, solid_w)
            history.append(force[0].item())  # F_x

    # C_D = 2 * F_x / (rho * u_in^2 * A)
    # rho ~ 1, A = pi * r^2
    A = math.pi * r**2
    cd_mean = 2.0 * sum(history) / (len(history) * 1.0 * u_in**2 * A)
    cd_std = (sum((h - cd_mean) ** 2 for h in history) / len(history)) ** 0.5

    return {
        "kind": kind,
        "cd_mean": cd_mean,
        "cd_std": cd_std,
        "n_probes": len(history),
    }


@pytest.fixture(scope="module")
def cached_results():
    """Load cached results from the benchmark run."""
    assert RESULTS_PATH.exists(), f"{RESULTS_PATH} not found. Run the benchmark first."
    with open(RESULTS_PATH) as f:
        return json.load(f)


# --- Tests using cached results (fast, no simulation) ---


def test_results_json_exists() -> None:
    """Results JSON file exists (from benchmark run)."""
    assert RESULTS_PATH.exists(), f"{RESULTS_PATH} not found"


def test_results_json_schema(cached_results) -> None:
    """Results JSON has required keys."""
    assert "soft" in cached_results
    assert "hard" in cached_results
    assert "ratio" in cached_results
    assert "cd_mean" in cached_results["soft"]
    assert "cd_std" in cached_results["soft"]
    assert "n_probes" in cached_results["soft"]
    assert "cd_mean" in cached_results["hard"]
    assert "cd_std" in cached_results["hard"]
    assert "n_probes" in cached_results["hard"]
    assert "parameters" in cached_results


def test_soft_cd_finite_positive(cached_results) -> None:
    """Soft geometry C_D is finite and positive."""
    assert math.isfinite(cached_results["soft"]["cd_mean"])
    assert cached_results["soft"]["cd_mean"] > 0


def test_hard_cd_finite_positive(cached_results) -> None:
    """Hard no-slip C_D is finite and positive."""
    assert math.isfinite(cached_results["hard"]["cd_mean"])
    assert cached_results["hard"]["cd_mean"] > 0


def test_ratio_within_tolerance(cached_results) -> None:
    """Ratio (soft/hard) is ~1.94±0.05."""
    assert abs(cached_results["ratio"] - TARGET_RATIO) <= RATIO_TOL, (
        f"Ratio {cached_results['ratio']:.4f} outside tolerance {TARGET_RATIO}±{RATIO_TOL}"
    )


def test_n_probes_positive(cached_results) -> None:
    """Both arms have positive number of probes."""
    assert cached_results["soft"]["n_probes"] > 0
    assert cached_results["hard"]["n_probes"] > 0


def test_parameters_recorded(cached_results) -> None:
    """All simulation parameters are recorded."""
    params = cached_results["parameters"]
    assert params["L"] == 60
    assert params["R"] == 5.0
    assert params["U_IN"] == 0.01
    assert params["TAU"] == 0.55
    assert params["EPS"] == 0.5


def test_epsilon_sweep_recorded(cached_results) -> None:
    """Epsilon sweep results are recorded and monotonic."""
    assert "sweep" in cached_results
    sweep = cached_results["sweep"]
    assert "eps_0.05" in sweep
    assert "eps_0.1" in sweep
    assert "eps_0.25" in sweep
    assert "eps_0.5" in sweep
    # Monotonicity: smaller epsilon -> lower C_D (closer to hard limit)
    assert sweep["eps_0.05"] < sweep["eps_0.1"] < sweep["eps_0.25"] < sweep["eps_0.5"], (
        f"Epsilon sweep not monotonic: {sweep}"
    )


# --- Quick live tests (100 steps each, ~20s per arm) ---


def test_soft_epsilon_sensitivity() -> None:
    """Soft geometry epsilon sensitivity: epsilon=0.1 vs 0.5.

    Smaller epsilon should give lower C_D (closer to hard limit).
    """
    cd_05 = run_arm(
        kind="soft",
        u_in=U_IN,
        nz=NZ,
        ny=NY,
        nx=NX,
        cx=CX,
        cy=CY,
        cz=CZ,
        r=R,
        tau=TAU,
        steps=QUICK_STEPS,
        probe_start=QUICK_PROBE_START,
        eps=0.05,
    )["cd_mean"]
    cd_50 = run_arm(
        kind="soft",
        u_in=U_IN,
        nz=NZ,
        ny=NY,
        nx=NX,
        cx=CX,
        cy=CY,
        cz=CZ,
        r=R,
        tau=TAU,
        steps=QUICK_STEPS,
        probe_start=QUICK_PROBE_START,
        eps=0.5,
    )["cd_mean"]
    assert cd_05 < cd_50, f"cd_05={cd_05:.4f} should be < cd_50={cd_50:.4f}"


def test_reproducibility() -> None:
    """Reproducibility: same seed -> same C_D."""
    torch.manual_seed(42)
    cd1 = run_arm(
        kind="hard",
        u_in=U_IN,
        nz=NZ,
        ny=NY,
        nx=NX,
        cx=CX,
        cy=CY,
        cz=CZ,
        r=R,
        tau=TAU,
        steps=QUICK_STEPS,
        probe_start=QUICK_PROBE_START,
    )["cd_mean"]
    torch.manual_seed(42)
    cd2 = run_arm(
        kind="hard",
        u_in=U_IN,
        nz=NZ,
        ny=NY,
        nx=NX,
        cx=CX,
        cy=CY,
        cz=CZ,
        r=R,
        tau=TAU,
        steps=QUICK_STEPS,
        probe_start=QUICK_PROBE_START,
    )["cd_mean"]
    assert abs(cd1 - cd2) < 1e-10, f"Reproducibility failed: {cd1} vs {cd2}"
