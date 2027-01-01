"""X315 — Boundary Condition Variant Sensitivity Audit (Q4).

Executes the unexecuted X297 audit: 4-arm single-variant comparison of
SUBOFF bare-hull D3Q19 BGK at L=20, Re=1000 (container micro-run).

Arm definitions (all share same grid, Re, u_in, eps, rho0, init, seed):
  arm0_baseline: zouhe inlet + zouhe outlet + bounce-back walls (production)
  arm1_eq_inlet: equilibrium inlet + zouhe outlet + bounce-back walls
  arm2_conv_outlet: zouhe inlet + zero-gradient outlet + bounce-back walls
  arm3_freeslip_walls: zouhe inlet + zouhe outlet + free-slip walls

Compares tail-window (last 50% steps) time-averaged fx relative to baseline.

Protocol §4 stationarity checks applied to each arm.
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
    free_slip_cells_3d,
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
class BcVariantConfig:
    """Configuration for the X315 BC sensitivity study (container micro-run)."""

    # Grid: L=20 → nx=120 (6L), ny=nz=42 (2.1L)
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
    bc_variant: str = "baseline"

    @property
    def nu(self) -> float:
        return self.u_in * self.hull_length / self.re

    @property
    def tau(self) -> float:
        return 3.0 * self.nu + 0.5

    @property
    def cx(self) -> float:
        return 2.0 * self.hull_length

    @property
    def cy(self) -> float:
        return self.ny / 2.0

    @property
    def cz(self) -> float:
        return self.nz / 2.0


# ---------------------------------------------------------------------------
# Boundary condition variants
# ---------------------------------------------------------------------------

def apply_baseline_bc(f, u_in, wall_mask, solid):
    """Baseline: zouhe inlet + zouhe outlet + bounce-back walls."""
    f = zou_he_inlet_velocity_3d(f, u_in)
    f = zou_he_outlet_pressure_3d(f)
    f = bounce_back_cells_3d(f, wall_mask)
    f = bounce_back_cells_3d(f, solid)
    return f


def apply_eq_inlet_bc(f, u_in, wall_mask, solid):
    """Equilibrium inlet + zouhe outlet + bounce-back walls."""
    rho, ux, uy, uz = macroscopic3d(f)
    ux[:, :, 0] = u_in
    uy[:, :, 0] = 0.0
    uz[:, :, 0] = 0.0
    rho[:, :, 0] = rho[:, :, 1]
    feq_in = equilibrium3d(rho[:, :, 0:1], ux[:, :, 0:1], uy[:, :, 0:1], uz[:, :, 0:1])
    f[:, :, :, 0] = feq_in[:, :, :, 0]
    f = zou_he_outlet_pressure_3d(f)
    f = bounce_back_cells_3d(f, wall_mask)
    f = bounce_back_cells_3d(f, solid)
    return f


def apply_conv_outlet_bc(f, u_in, wall_mask, solid):
    """Zouhe inlet + zero-gradient outlet + bounce-back walls."""
    f = zou_he_inlet_velocity_3d(f, u_in)
    f[:, :, :, -1] = f[:, :, :, -2]
    f = bounce_back_cells_3d(f, wall_mask)
    f = bounce_back_cells_3d(f, solid)
    return f


def apply_freeslip_walls_bc(f, u_in, wall_mask, solid):
    """Zouhe inlet + zouhe outlet + free-slip walls."""
    f = zou_he_inlet_velocity_3d(f, u_in)
    f = zou_he_outlet_pressure_3d(f)
    f = free_slip_cells_3d(f, wall_mask, axis=1)
    f = free_slip_cells_3d(f, wall_mask, axis=2)
    f = bounce_back_cells_3d(f, solid)
    return f


_BC_MAP = {
    "baseline": apply_baseline_bc,
    "eq_inlet": apply_eq_inlet_bc,
    "conv_outlet": apply_conv_outlet_bc,
    "freeslip_walls": apply_freeslip_walls_bc,
}


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

def run_bc_variant(config: BcVariantConfig) -> dict[str, Any]:
    """Run one BC variant and collect force/Ct time series."""
    device = torch.device(config.device)
    torch.manual_seed(config.seed)

    # Build geometry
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
    bc_fn = _BC_MAP[config.bc_variant]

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
        f = bc_fn(f, config.u_in, wall_mask, solid)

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
        "bc_variant": config.bc_variant,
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
    """Run all 4 BC variants and produce comparison artifact."""
    variants = ["baseline", "eq_inlet", "conv_outlet", "freeslip_walls"]
    results = {}

    for variant in variants:
        print(f"Running arm: {variant} ...", flush=True)
        t0 = time.time()
        config = BcVariantConfig(bc_variant=variant)
        result = run_bc_variant(config)
        wall_s = time.time() - t0
        result["wall_s"] = wall_s
        results[variant] = result
        print(f"  done in {wall_s:.2f}s, stationary={result['stationary']}, "
              f"split_diff={result['split_diff_pct']:.2f}%, trend={result['trend_pct']:.2f}%",
              flush=True)

    # Compute relative differences vs baseline (tail window)
    baseline_tail = [s for s in results["baseline"]["force_time_series"] if s["step"] > 30]
    baseline_tail_mean_fx = sum(s["fx"] for s in baseline_tail) / len(baseline_tail)

    comparison = {}
    for variant in variants[1:]:
        arm_tail = [s for s in results[variant]["force_time_series"] if s["step"] > 30]
        arm_tail_mean_fx = sum(s["fx"] for s in arm_tail) / len(arm_tail)
        rel_diff = abs(arm_tail_mean_fx - baseline_tail_mean_fx) / abs(baseline_tail_mean_fx) if baseline_tail_mean_fx != 0 else float("inf")

        comparison[variant] = {
            "arm_tail_mean_fx": arm_tail_mean_fx,
            "baseline_tail_mean_fx": baseline_tail_mean_fx,
            "rel_diff_pct": rel_diff * 100,
            "stationary": results[variant]["stationary"],
            "split_diff_pct": results[variant]["split_diff_pct"],
            "trend_pct": results[variant]["trend_pct"],
            "ci95_pct": results[variant]["ci95_pct"],
            "falsified": rel_diff >= 0.05 or results[variant]["trend_pct"] >= 1.0,
        }

    # Build final artifact
    artifact = {
        "lane": "X315",
        "target": "X297 (unexecuted audit of H4/sah4_bc)",
        "schema": "x315-bc-variant-sensitivity-r1",
        "config": {
            "nx": 120, "ny": 42, "nz": 42,
            "n_steps": 100, "warmup": 30,
            "u_in": 0.06, "re": 1000.0,
            "eps": 0.5, "rho0": 1.0,
            "hull_length": 20.0,
            "seed": 42,
        },
        "per_arm": {k: {kk: vv for kk, vv in v.items() if kk not in ("force_time_series", "ct_time_series")}
                     for k, v in results.items()},
        "comparison": comparison,
        "total_wall_s": sum(r["wall_s"] for r in results.values()),
        "falsification_summary": {
            "any_falsified": any(c["falsified"] for c in comparison.values()),
            "falsified_arms": [k for k, v in comparison.items() if v["falsified"]],
            "non_falsified_arms": [k for k, v in comparison.items() if not v["falsified"]],
        },
    }

    # Save
    output_dir = Path(__file__).parent.parent.parent / "docs" / "suboff_accuracy"
    output_dir.mkdir(parents=True, exist_ok=True)

    json_path = output_dir / "X315_bc_variant_sensitivity.json"
    json_path.write_text(json.dumps(artifact, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\nResults saved to {json_path}")
    print(f"Total wall time: {artifact['total_wall_s']:.2f}s")
    print(f"Falsification: {artifact['falsification_summary']}")

    print("\n--- Comparison vs baseline (tail window mean fx) ---")
    for variant, comp in comparison.items():
        print(f"  {variant:20s}: rel_diff={comp['rel_diff_pct']:6.2f}%, "
              f"stationary={comp['stationary']}, falsified={comp['falsified']}")

    return artifact


if __name__ == "__main__":
    main()
