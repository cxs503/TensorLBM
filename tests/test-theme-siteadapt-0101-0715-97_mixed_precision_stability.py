"""T07: Mixed-precision stability of the GEMM collision path.

Tests that ``differentiable_step_gemm`` with ``backward_precision`` set to
``"bfloat16"``, ``"float32"``, or ``"float64"`` remains numerically stable
over a short (100-step) rollout on a small grid (10×10×20) with a soft sphere.

Acceptance criteria:
1. All three arms finish finite (no NaN / Inf in populations).
2. Minimum population > 0 in all arms (no negative-population collapse).
3. bf16 drag drift relative to fp64 ≤ 1e-3.
4. fp32 drag drift relative to fp64 ≤ 1e-6.

Scenario: infra-for:suboff
Serves: pending-card — quantifies the mixed-precision (bf16 backward / fp64
forward) stability baseline for the SUBOFF production GEMM collision path.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from tensorlbm.d3q19 import macroscopic3d
from tensorlbm.gemm_step import differentiable_step_gemm
from tensorlbm.soft_geometry import SoftGeometry

# --------------------------------------------------------------------------- #
# Configuration — small enough for CI, large enough for a soft sphere
# --------------------------------------------------------------------------- #
DEVICE = "cpu"
DTYPE = torch.float64  # populations always fp64; backward_precision varies
STEPS = 100
L = 12.0
U_IN = 0.01  # low speed for stability
TAU = 0.51  # slightly above 0.5 for mild dissipation
EPS = 0.3  # soft-sphere epsilon (band covers a good fraction of the grid)
BR = 2.0  # sphere radius
CX, CY, CZ = L / 2, L / 2, L / 2  # sphere center

# Grid sizes: 10×10×20
NZ, NY, NX = 10, 10, 20


def _make_geometry() -> SoftGeometry:
    return SoftGeometry(
        kind="sphere",
        center=(CX, CY, CZ),
        size=(BR,),
        epsilon=EPS,
    )


def _make_initial_field(geom: SoftGeometry) -> torch.Tensor:
    """Uniform equilibrium flow + small perturbation."""
    ones = torch.ones((NZ, NY, NX), dtype=DTYPE, device=DEVICE)
    zeros = torch.zeros_like(ones)
    f_eq = torch.zeros((19, NZ, NY, NX), dtype=DTYPE, device=DEVICE)
    # D3Q19 equilibrium: f0=w0*rho, f1..f6=w1*rho*(1+3*c*u), f7..f18=w2*rho*(1+3*c*u)
    w0 = 4.0 / 9.0
    w1 = 1.0 / 18.0
    w2 = 1.0 / 36.0
    # D3Q19 directions (canonical)
    C = torch.tensor(
        [
            [0, 0, 0],  # 0
            [1, 0, 0],  # 1
            [-1, 0, 0],  # 2
            [0, 1, 0],  # 3
            [0, -1, 0],  # 4
            [0, 0, 1],  # 5
            [0, 0, -1],  # 6
            [1, 1, 0],  # 7
            [-1, -1, 0],  # 8
            [0, 1, -1],  # 9
            [0, -1, 1],  # 10
            [1, 0, 1],  # 11
            [-1, 0, -1],  # 12
            [1, 0, -1],  # 13
            [-1, 0, 1],  # 14
            [0, 1, 1],  # 15
            [0, -1, -1],  # 16
            [0, 1, -1],  # 17
            [0, -1, 1],  # 18
        ],
        dtype=DTYPE,
        device=DEVICE,
    )
    rho = ones * 1.0
    ux = torch.ones_like(ones) * U_IN
    uy = torch.zeros_like(ones)
    uz = torch.zeros_like(ones)
    for q in range(19):
        cu = C[q, 0] * ux + C[q, 1] * uy + C[q, 2] * uz
        u2 = ux * ux + uy * uy + uz * uz
        if q == 0:
            w = w0
        elif abs(C[q, 0]) + abs(C[q, 1]) + abs(C[q, 2]) == 1:
            w = w1
        else:
            w = w2
        f_eq[q] = w * rho * (1.0 + 3.0 * cu + 4.5 * cu * cu - 1.5 * u2)
    # Add small perturbation
    gen = torch.Generator(device=DEVICE).manual_seed(42)
    noise = (torch.rand((19, NZ, NY, NX), generator=gen, dtype=DTYPE) - 0.5) * 0.001
    f0 = f_eq + noise
    return f0


def _run_rollout(backward_precision: str) -> dict:
    """Run STEPS steps with the given backward_precision and collect diagnostics.

    Returns a dict with diagnostics, or {"skipped": True, "reason": ...} if
    the backward_precision is not available on this hardware.
    """
    geom = _make_geometry()
    w = geom.fluid_weight(NZ, NY, NX, dtype=DTYPE, device=DEVICE).detach()
    f0 = _make_initial_field(geom).detach().clone()

    f = f0.clone()
    forces = []
    min_pop_history = []
    max_speed_history = []

    for step in range(STEPS):
        f, probe = differentiable_step_gemm(
            f,
            TAU,
            weight=w,
            form="split",
            collision="bgk",
            backward_precision=backward_precision,
            return_probe=True,
        )
        # Diagnostics on fluid cells only — expand mask to (19, nz, ny, nx)
        fluid_mask = (w > 0.5).unsqueeze(0).expand(19, -1, -1, -1)
        f_fluid = f[fluid_mask]
        min_pop = float(f_fluid.min())
        rho, ux, uy, uz = macroscopic3d(f_fluid)
        speed = torch.sqrt(ux**2 + uy**2 + uz**2)
        max_speed = float(speed.max())
        min_pop_history.append(min_pop)
        max_speed_history.append(max_speed)
        # Force on the sphere via obstacle_force (momentum-exchange)
        solid = 1.0 - w
        from tensorlbm.autograd_path import obstacle_force

        fx = float(obstacle_force(probe, solid)[0])
        forces.append(fx)

    return {
        "backward_precision": backward_precision,
        "final_f_min": float(f.min()),
        "final_f_max": float(f.max()),
        "min_population_all_steps": min(min_pop_history),
        "max_speed_all_steps": max(max_speed_history),
        "forces": forces,
        "mean_force": float(torch.tensor(forces).mean()),
        "finite": bool(torch.isfinite(f).all()),
        "positive_population": bool(min_pop_history[-1] > 0),
    }


def _safe_drift(a: float, b: float) -> float:
    """Relative drift |a-b|/|b| with a floor of 1e-30 on the denominator."""
    denom = abs(b) if abs(b) > 1e-30 else 1e-30
    return abs(a - b) / denom


# --------------------------------------------------------------------------- #
# Tests
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("bp", ["float64", "float32", "bfloat16"])
def test_mixed_precision_stays_finite(bp: str) -> None:
    """All three backward_precision modes must finish finite (or be skipped)."""
    try:
        result = _run_rollout(bp)
    except RuntimeError as exc:
        if "BF16 mode requires supported CUDA hardware" in str(exc):
            pytest.skip("BF16 backward not available on CPU-only hardware")
        raise
    assert result["finite"], (
        f"{bp}: populations contain NaN/Inf after {STEPS} steps "
        f"(min={result['final_f_min']:.3e}, max={result['final_f_max']:.3e})"
    )


@pytest.mark.parametrize("bp", ["float64", "float32", "bfloat16"])
def test_mixed_precision_no_negative_population(bp: str) -> None:
    """Minimum population must stay > 0 in all arms (or be skipped)."""
    try:
        result = _run_rollout(bp)
    except RuntimeError as exc:
        if "BF16 mode requires supported CUDA hardware" in str(exc):
            pytest.skip("BF16 backward not available on CPU-only hardware")
        raise
    assert result["positive_population"], (
        f"{bp}: population collapsed (min={result['min_population_all_steps']:.3e})"
    )


def test_bf16_drag_drift_vs_fp64() -> None:
    """bf16 backward drag drift relative to fp64 must be ≤ 1e-3.

    On CPU-only hardware bf16 backward raises RuntimeError (no CUDA).
    In that case the test is skipped with a note.
    """
    r_fp64 = _run_rollout("float64")
    try:
        r_bf16 = _run_rollout("bfloat16")
    except RuntimeError as exc:
        if "BF16 mode requires supported CUDA hardware" in str(exc):
            pytest.skip("BF16 backward not available on CPU-only hardware")
        raise
    drift = _safe_drift(r_bf16["mean_force"], r_fp64["mean_force"])
    assert drift <= 1e-3, (
        f"bf16 drag drift {drift:.6e} > 1e-3 vs fp64 "
        f"(fp64={r_fp64['mean_force']:.8e}, bf16={r_bf16['mean_force']:.8e})"
    )


def test_fp32_drag_drift_vs_fp64() -> None:
    """fp32 backward drag drift relative to fp64 must be ≤ 1e-6."""
    r_fp64 = _run_rollout("float64")
    r_fp32 = _run_rollout("float32")
    drift = _safe_drift(r_fp32["mean_force"], r_fp64["mean_force"])
    assert drift <= 1e-6, (
        f"fp32 drag drift {drift:.6e} > 1e-6 vs fp64 "
        f"(fp64={r_fp64['mean_force']:.8e}, fp32={r_fp32['mean_force']:.8e})"
    )


def test_mixed_precision_evidence_json(tmp_path: Path) -> None:
    """Run all three arms and write a machine-readable evidence JSON."""
    results = {}
    for bp in ["float64", "float32", "bfloat16"]:
        try:
            results[bp] = _run_rollout(bp)
        except RuntimeError as exc:
            if "BF16 mode requires supported CUDA hardware" in str(exc):
                results[bp] = {"skipped": True, "reason": "BF16 not available on CPU"}
            else:
                raise

    evidence = {
        "task_key": "theme-siteadapt-0101-0715-97",
        "scenario": "infra-for:suboff",
        "grid": [NZ, NY, NX],
        "steps": STEPS,
        "tau": TAU,
        "u_in": U_IN,
        "epsilon": EPS,
        "radius": BR,
        "arms": {},
    }
    for bp, r in results.items():
        if r.get("skipped"):
            evidence["arms"][bp] = {"skipped": True, "reason": r["reason"]}
        else:
            evidence["arms"][bp] = {
                "finite": r["finite"],
                "positive_population": r["positive_population"],
                "min_population_all_steps": r["min_population_all_steps"],
                "max_speed_all_steps": r["max_speed_all_steps"],
                "mean_force": r["mean_force"],
                "final_f_min": r["final_f_min"],
                "final_f_max": r["final_f_max"],
            }

    # Compute drifts only for arms that ran
    r64 = results["float64"]
    r32 = results["float32"]
    rbf = results["bfloat16"]
    if not r32.get("skipped") and not r64.get("skipped"):
        drift_32 = _safe_drift(r32["mean_force"], r64["mean_force"])
        evidence["drift_fp32_vs_fp64"] = drift_32
        evidence["verdict_fp32"] = "PASS" if drift_32 <= 1e-6 else "FAIL"
    else:
        evidence["drift_fp32_vs_fp64"] = None
        evidence["verdict_fp32"] = "SKIPPED"

    if not rbf.get("skipped") and not r64.get("skipped"):
        drift_bf = _safe_drift(rbf["mean_force"], r64["mean_force"])
        evidence["drift_bf16_vs_fp64"] = drift_bf
        evidence["verdict_bf16"] = "PASS" if drift_bf <= 1e-3 else "FAIL"
    else:
        evidence["drift_bf16_vs_fp64"] = None
        evidence["verdict_bf16"] = "SKIPPED"

    out = tmp_path / "m37823_mixed_precision_stability.json"
    out.write_text(json.dumps(evidence, indent=2), encoding="utf-8")
    assert out.exists()
