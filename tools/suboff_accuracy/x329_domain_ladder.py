"""X329 — Domain-size ladder (H4 supplement / R10 quantification).

Executes the minimal runnable subset of the H4 domain ladder (sah4_domain_*)
that was BLOCKED and never run: 3-arm single-variable comparison of SUBOFF
bare-hull D3Q19 MRT at L=20, Re=1000 (container micro-run).

Arm definitions (all share same hull, Re, u_in, eps, rho0, init, seed, BC):
  arm4L: nx=80  (4L)
  arm6L: nx=120 (6L, baseline, same grid as X315)
  arm8L: nx=160 (8L)
ny=nz=42 (2.1D) fixed. Only the streamwise domain length (nx) varies.

BC = production baseline: zouhe inlet + zouhe outlet + bounce-back walls.

Compares tail-window (last 50% steps) time-averaged fx relative to baseline (6L).
Protocol §4 stationarity checks applied to each arm.

NOTE: L=20 / 100 steps << 2*FTT, so each arm is expected to be non-stationary.
C_T here is a DIAGNOSTIC value used only for inter-arm relative sensitivity,
NOT a valid drag and NOT compared to the main anchor 0.003142.
"""

from __future__ import annotations

import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

from tensorlbm.boundary.boundaries3d import (
    bounce_back_cells_3d,
    make_channel_wall_mask_3d,
    zou_he_inlet_velocity_3d,
    zou_he_outlet_pressure_3d,
)
from tensorlbm.d3q19 import equilibrium3d, macroscopic3d
from tensorlbm.obstacles import compute_obstacle_forces_3d
from tensorlbm.solver import advance_populations
from tensorlbm.solver3d import collide_mrt3d, correct_mass3d, stream3d
from tensorlbm.suboff_cad import SuboffHullType, build_suboff_mask
from tensorlbm.suboff_resistance import _voxel_wetted_area


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class DomainLadderConfig:
    """Configuration for the X329 domain-size ladder (container micro-run)."""

    # Grid: L=20 hull fixed; nx varies (4L/6L/8L); ny=nz=42 (2.1D) fixed
    nx: int = 120
    ny: int = 42
    nz: int = 42
    n_steps: int = 100
    warmup: int = 30
    u_in: float = 0.06
    re: float = 1000.0
    eps: float = 0.5
    rho0: float = 1.0
    hull_length: float = 20.0
    device: str = "cpu"
    seed: int = 42
    arm: str = "arm6L"

    @property
    def nu(self) -> float:
        return self.u_in * self.hull_length / self.re

    @property
    def tau(self) -> float:
        return 3.0 * self.nu + 0.5

    @property
    def cx(self) -> float:
        # Hull centered in the transverse/vertical; streamwise start fixed so
        # the hull sits at the same absolute position across arms (only the
        # downstream domain length changes).
        return 2.0 * self.hull_length

    @property
    def cy(self) -> float:
        return self.ny / 2.0

    @property
    def cz(self) -> float:
        return self.nz / 2.0


# ---------------------------------------------------------------------------
# Boundary conditions (production baseline, same as X315 arm0)
# ---------------------------------------------------------------------------

def apply_baseline_bc(f, u_in, wall_mask, solid):
    """Baseline: zouhe inlet + zouhe outlet + bounce-back walls."""
    f = zou_he_inlet_velocity_3d(f, u_in)
    f = zou_he_outlet_pressure_3d(f)
    f = bounce_back_cells_3d(f, wall_mask)
    f = bounce_back_cells_3d(f, solid)
    return f


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

def run_domain_arm(config: DomainLadderConfig) -> dict[str, Any]:
    """Run one domain-size arm and collect force/Ct time series."""
    device = torch.device(config.device)
    torch.manual_seed(config.seed)

    # Build geometry (hull fixed; only nx varies)
    solid, _stats = build_suboff_mask(
        hull_type=SuboffHullType.BARE_HULL,
        nx=config.nx, ny=config.ny, nz=config.nz,
        cx=config.cx, cy=config.cy, cz=config.cz,
        length=config.hull_length, device=str(device),
    )
    solid = solid.to(device)
    wall_mask = make_channel_wall_mask_3d(config.nz, config.ny, config.nx, solid, device=device)

    # Wetted area and dynamic pressure
    wetted_area = _voxel_wetted_area(solid, 1.0)
    dynamic_pressure = 0.5 * config.rho0 * config.u_in**2 * wetted_area

    # Initialize populations
    rho0 = torch.ones((config.nz, config.ny, config.nx), device=device)
    ux0 = torch.full_like(rho0, config.u_in)
    uy0 = torch.zeros_like(rho0)
    uz0 = torch.zeros_like(rho0)
    ux0[solid] = 0.0
    f = equilibrium3d(rho0, ux0, uy0, uz0)
    initial_mass = float(f.sum().item())

    tau = config.tau

    # Solver loop
    force_series: list[dict[str, Any]] = []
    ct_series: list[dict[str, Any]] = []

    for step in range(1, config.n_steps + 1):
        f = advance_populations(
            f,
            collision=lambda populations: collide_mrt3d(populations, tau=tau),
            streaming=stream3d,
        )

        # Force measurement (before BC)
        fx_t, fy_t, fz_t = compute_obstacle_forces_3d(f, solid)
        fx = float(fx_t.item())
        fy = float(fy_t.item())
        fz = float(fz_t.item())

        # Apply BC
        f = apply_baseline_bc(f, config.u_in, wall_mask, solid)

        # Mass correction every 10 steps
        if step % 10 == 0:
            f = correct_mass3d(f, initial_mass)

        force_series.append({"step": step, "fx": fx, "fy": fy, "fz": fz})
        ct = fx / dynamic_pressure if dynamic_pressure > 0 else 0.0
        ct_series.append({"step": step, "ct": ct})

    # Stationarity analysis (protocol §4)
    post_warmup = [s for s in force_series if s["step"] > config.warmup]
    if len(post_warmup) >= 2:
        half = len(post_warmup) // 2
        first_half_fx = [s["fx"] for s in post_warmup[:half]]
        second_half_fx = [s["fx"] for s in post_warmup[half:]]
        mean_first = sum(first_half_fx) / len(first_half_fx)
        mean_second = sum(second_half_fx) / len(second_half_fx)
        split_diff = abs(mean_second - mean_first) / abs(mean_first) if mean_first != 0 else float("inf")

        # Trend check
        n = len(post_warmup)
        x_mean = (n - 1) / 2.0
        y_mean = sum(s["fx"] for s in post_warmup) / n
        num = sum((i - x_mean) * (post_warmup[i]["fx"] - y_mean) for i in range(n))
        den = sum((i - x_mean) ** 2 for i in range(n))
        slope = num / den if den != 0 else 0.0
        trend = abs(slope) * n

        stationary = split_diff <= 0.02 and trend <= 0.01
    else:
        stationary = False
        split_diff = float("inf")
        trend = float("inf")

    # 95% CI (block averaging)
    ftt_steps = config.hull_length / config.u_in
    block_size = max(int(ftt_steps), 1)
    blocks = [post_warmup[i:i+block_size] for i in range(0, len(post_warmup), block_size)]
    block_means = [sum(s["fx"] for s in b) / len(b) for b in blocks if b]
    if len(block_means) >= 8:
        mean_ct = sum(s["fx"] for s in post_warmup) / len(post_warmup) / dynamic_pressure
        var_ct = sum((s["fx"] / dynamic_pressure - mean_ct) ** 2 for s in post_warmup) / (len(post_warmup) - 1)
        se_ct = (var_ct / len(block_means)) ** 0.5
        ci95_pct = 1.96 * se_ct / abs(mean_ct) * 100 if mean_ct != 0 else float("inf")
    else:
        ci95_pct = float("inf")

    return {
        "arm": config.arm,
        "nx": config.nx, "ny": config.ny, "nz": config.nz,
        "n_steps": config.n_steps, "warmup": config.warmup,
        "u_in": config.u_in, "re": config.re, "tau": tau,
        "wetted_area": wetted_area, "dynamic_pressure": dynamic_pressure,
        "force_time_series": force_series,
        "ct_time_series": ct_series,
        "stationary": stationary,
        "split_diff_pct": split_diff * 100,
        "trend_pct": trend * 100,
        "ci95_pct": ci95_pct,
        "n_blocks": len(block_means),
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    """Run all 3 domain-size arms and produce comparison artifact."""
    arms = [
        ("arm4L", 80),
        ("arm6L", 120),
        ("arm8L", 160),
    ]
    results = {}

    for arm, nx in arms:
        print(f"Running arm: {arm} (nx={nx}) ...", flush=True)
        t0 = time.time()
        config = DomainLadderConfig(nx=nx, arm=arm)
        result = run_domain_arm(config)
        wall_s = time.time() - t0
        result["wall_s"] = wall_s
        results[arm] = result
        print(f"  done in {wall_s:.2f}s, stationary={result['stationary']}, "
              f"split_diff={result['split_diff_pct']:.2f}%, trend={result['trend_pct']:.2f}%",
              flush=True)

    # Compute relative differences vs baseline (arm6L, tail window)
    baseline_arm = "arm6L"
    baseline_tail = [s for s in results[baseline_arm]["force_time_series"] if s["step"] > 30]
    baseline_tail_mean_fx = sum(s["fx"] for s in baseline_tail) / len(baseline_tail)
    baseline_tail_mean_ct = (baseline_tail_mean_fx /
                             results[baseline_arm]["dynamic_pressure"])

    comparison = {}
    for arm, _nx in arms:
        if arm == baseline_arm:
            continue
        arm_tail = [s for s in results[arm]["force_time_series"] if s["step"] > 30]
        arm_tail_mean_fx = sum(s["fx"] for s in arm_tail) / len(arm_tail)
        arm_tail_mean_ct = arm_tail_mean_fx / results[arm]["dynamic_pressure"]
        rel_diff = (abs(arm_tail_mean_fx - baseline_tail_mean_fx) / abs(baseline_tail_mean_fx)
                    if baseline_tail_mean_fx != 0 else float("inf"))

        comparison[arm] = {
            "arm_tail_mean_fx": arm_tail_mean_fx,
            "arm_tail_mean_ct": arm_tail_mean_ct,
            "baseline_tail_mean_fx": baseline_tail_mean_fx,
            "baseline_tail_mean_ct": baseline_tail_mean_ct,
            "rel_diff_pct": rel_diff * 100,
            "stationary": results[arm]["stationary"],
            "split_diff_pct": results[arm]["split_diff_pct"],
            "trend_pct": results[arm]["trend_pct"],
            "ci95_pct": results[arm]["ci95_pct"],
        }

    # Monotonicity + range check (falsification condition)
    ct_by_arm = {
        "arm4L": results["arm4L"]["ct_time_series"],
        "arm6L": results["arm6L"]["ct_time_series"],
        "arm8L": results["arm8L"]["ct_time_series"],
    }
    tail_ct = {}
    for arm in ("arm4L", "arm6L", "arm8L"):
        tail = [s["ct"] for s in ct_by_arm[arm] if s["step"] > 30]
        tail_ct[arm] = sum(tail) / len(tail) if tail else float("nan")

    ct_vals = [tail_ct["arm4L"], tail_ct["arm6L"], tail_ct["arm8L"]]
    monotonic_decreasing = ct_vals[0] > ct_vals[1] > ct_vals[2]
    monotonic_increasing = ct_vals[0] < ct_vals[1] < ct_vals[2]
    finite = [v for v in ct_vals if v == v and v not in (float("inf"), float("-inf"))]
    if finite:
        ct_range_rel = (max(finite) - min(finite)) / (sum(finite) / len(finite))
    else:
        ct_range_rel = float("inf")
    falsified = (not monotonic_decreasing and not monotonic_increasing) and ct_range_rel < 0.005

    # Build final artifact
    artifact = {
        "lane": "X329",
        "target": "H4 (BLOCKED domain ladder) / SP1 error budget R10 (domain size / blockage / far-field)",
        "schema": "x329-domain-size-ladder-r1",
        "config": {
            "ny": 42, "nz": 42,
            "n_steps": 100, "warmup": 30,
            "u_in": 0.06, "re": 1000.0,
            "eps": 0.5, "rho0": 1.0,
            "hull_length": 20.0,
            "seed": 42,
            "bc": "zouhe inlet + zouhe outlet + bounce-back walls (production baseline)",
            "arms": {"arm4L": 80, "arm6L": 120, "arm8L": 160},
        },
        "per_arm": {k: {kk: vv for kk, vv in v.items() if kk not in ("force_time_series", "ct_time_series")}
                    for k, v in results.items()},
        "tail_window_ct": tail_ct,
        "comparison_vs_baseline_arm6L": comparison,
        "monotonicity": {
            "ct_arm4L": tail_ct["arm4L"],
            "ct_arm6L": tail_ct["arm6L"],
            "ct_arm8L": tail_ct["arm8L"],
            "monotonic_decreasing": monotonic_decreasing,
            "monotonic_increasing": monotonic_increasing,
            "ct_range_rel_to_mean": ct_range_rel,
        },
        "falsification": {
            "falsified": falsified,
            "condition": "no monotonic trend AND (max-min)/mean < 0.5% => domain size is NOT an error source",
        },
        "total_wall_s": sum(r["wall_s"] for r in results.values()),
        "stationarity_note": ("L=20/100 steps << 2*FTT; all arms expected non-stationary. "
                               "C_T is a diagnostic value for inter-arm relative sensitivity only, "
                               "NOT a valid drag, NOT compared to the main anchor 0.003142."),
    }

    # Save
    output_dir = Path(__file__).parent.parent.parent / "docs" / "suboff_accuracy"
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "X329_domain_ladder.json"
    with open(json_path, "w") as fh:
        json.dump(artifact, fh, ensure_ascii=False, indent=2)
    print(f"\nArtifact written: {json_path}", flush=True)
    print(f"Total wall: {artifact['total_wall_s']:.2f}s", flush=True)
    print(f"Tail-window C_T: 4L={tail_ct['arm4L']:.6f} 6L={tail_ct['arm6L']:.6f} 8L={tail_ct['arm8L']:.6f}", flush=True)
    print(f"Monotonic decreasing: {monotonic_decreasing}; range/mean={ct_range_rel*100:.3f}%; falsified={falsified}", flush=True)


if __name__ == "__main__":
    main()
