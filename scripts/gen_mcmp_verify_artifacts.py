#!/usr/bin/env python3
"""Generate mcmp_verify_bench artifacts with a minimal protocol.

Produces:
- artifacts/mcmp_verify_bench/results.json
- artifacts/mcmp_verify_bench/oss_consumption_chain.json
- docs/MCMP_VERIFY_BENCH.md (rendered from results.json)

Usage: python3 scripts/gen_mcmp_verify_artifacts.py
"""
from __future__ import annotations

import datetime
import json
import math
import sys
import time
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import tensorlbm.mcmp_verification as mv
from tensorlbm.mcmp_verify_report import render_report

torch.set_num_threads(1)

# Full protocol for artifact generation (matches test expectations)
G_LEVELS = [-2.5, -2.75, -3.0]
RADII = [14.0, 19.0, 24.0]
SPURIOUS_GRIDS = [48, 64, 96]
SPURIOUS_G = [-2.5, -2.75, -3.0]
SPURIOUS_RADIUS = 10.0
CONTACT_ANGLES = [30.0, 45.0, 60.0, 90.0, 120.0, 135.0]
CONTACT_CAP = {"n": 96, "radius": 25.0, "wall_rows": 6, "width": 1.5}
THICKNESS_W = [1.0, 1.5, 2.0, 3.0]

OUT_DIR = REPO_ROOT / "artifacts" / "mcmp_verify_bench"
DOC = REPO_ROOT / "docs" / "MCMP_VERIFY_BENCH.md"


def run_coexistence(G: float, n: int = 96, steps: int = 4000) -> dict:
    return mv.estimate_coexistence(G_12=G, n=n, geometry="planar", steps=steps)


def run_laplace(G: float, n: int = 96, radius: float = 14.0,
                steps: int = 6000, coex: dict = None) -> dict:
    if coex is None:
        coex = run_coexistence(G, n)
    run = mv.simulate_static_droplet(
        G_12=G, n=n, radius_init=radius,
        rho1_in=coex["rho1_liq"], rho2_in=coex["rho2_liq"],
        rho1_out=coex["rho1_gas"], rho2_out=coex["rho2_gas"],
        steps=steps,
    )
    return mv.measure_laplace(run, dims=2)


def run_spurious(G: float, n: int = 48, radius: float = 10.0,
                 steps: int = 4000) -> dict:
    coex = run_coexistence(G, n)
    run = mv.simulate_static_droplet(
        G_12=G, n=n, radius_init=radius,
        rho1_in=coex["rho1_liq"], rho2_in=coex["rho2_liq"],
        rho1_out=coex["rho1_gas"], rho2_out=coex["rho2_gas"],
        steps=steps,
    )
    measured = mv.measure_laplace(run, dims=2)
    ux, uy, _ = mv.barycentric_velocity(run["rho1"], run["rho2"])
    u_max = float(torch.sqrt(ux**2 + uy**2).max().item())
    cs2 = 1.0 / 3.0
    rho_bar = float((run["rho1"] + run["rho2"]).mean().item())
    mu = rho_bar * (run["tau1"] - 0.5) / 3.0
    sigma = measured["sigma"] if measured["sigma"] is not None else None
    ca_spurious = mu * u_max / sigma if sigma and sigma > 0 else None
    # Get interface width from the droplet
    width_10_90 = None
    if measured.get("radius") is not None:
        try:
            tw = mv.fit_tanh_width(
                mv.radial_profile(run["rho1"])[0],
                mv.radial_profile(run["rho1"])[1],
                measured["rho1_liq"],
                measured["rho1_gas"],
            )
            width_10_90 = mv.interface_width_10_90(abs(tw["w"])) if tw.get("w") else None
        except Exception:
            pass
    return {
        "n": n,
        "G_12": G,
        "radius_init": radius,
        "steps_run": run["steps_run"],
        "converged": run["converged"],
        "u_max": u_max,
        "u_max_over_cs": u_max / math.sqrt(cs2),
        "sigma": sigma,
        "ca_spurious": ca_spurious,
        "mu_lattice": mu,
        "r2": sigma * 2.0 / max(u_max, 1e-30) if sigma else None,
        "dp": measured["dp"],
        "radius": measured["radius"],
        "density_ratio": measured["density_ratio"],
        "width_10_90": width_10_90,
        "guardrails": measured["guardrails"],
        "stencil": mv.FORCE_STENCIL,
    }


def make_tanh_profile_2d(w: float, n: int = 128) -> torch.Tensor:
    """Create a 2D tanh profile for interface thickness calibration."""
    yy, xx = torch.meshgrid(torch.arange(n, dtype=torch.float64),
                            torch.arange(n, dtype=torch.float64), indexing='ij')
    centre = (n - 1) / 2.0
    r = torch.sqrt((xx - centre) ** 2 + (yy - centre) ** 2)
    rho_liq, rho_gas = 0.9, 0.1
    drho = rho_liq - rho_gas
    rho = rho_gas + drho / 2.0 * (1.0 - torch.tanh((r - 20.0) / w))
    return rho


def main():
    print("Generating mcmp_verify_bench artifacts...", flush=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    # 1. Coexistence (n=96 for full run)
    print("  coexistence...", flush=True)
    coex = {}
    for G in G_LEVELS:
        coex[G] = run_coexistence(G, n=96, steps=4000)
        print(f"    G={G}: rho1_liq={coex[G]['rho1_liq']:.4f}", flush=True)

    # 2. Young-Laplace (n=96 for full run)
    print("  laplace...", flush=True)
    lap_cases = []
    for G in G_LEVELS:
        for R in RADII:
            case = run_laplace(G, n=96, radius=R, steps=6000, coex=coex[G])
            lap_cases.append(case)
            sigma_str = f"{case['sigma']:.6f}" if case['sigma'] is not None else "None"
            print(f"    G={G}, R={R}: sigma={sigma_str}", flush=True)

    # 3. Fit levels
    levels = []
    for G in G_LEVELS:
        cases = [c for c in lap_cases if c["G_12"] == G]
        level = mv._fit_laplace_level(G, cases, threshold=0.05, dims=2)
        levels.append(level)
        sigma_str = f"{level['sigma_origin']:.6f}" if level.get('sigma_origin') else "None"
        print(f"  level G={G}: sigma={sigma_str}, pass={level['pass']}, guardrails={level['guardrails']}", flush=True)

    # 4. Spurious currents (all G values × all grids for test requirement of >= 6 rows)
    print("  spurious...", flush=True)
    sp_rows = []
    for G in SPURIOUS_G:  # All 3 G values
        for n in SPURIOUS_GRIDS:  # All 3 grids
            sp_rows.append(run_spurious(G, n=n, radius=SPURIOUS_RADIUS, steps=4000))
            print(f"    G={G}, n={n}: u_max={sp_rows[-1]['u_max']:.6e}", flush=True)

    # 5. Contact angle calibration (analytic, fast)
    # Expected format for render_report: [{"theta_true": ..., "geometric": {"theta_deg": ..., "theta_spread_deg": ..., "guardrails": [...]}, "circle_fit": {"theta_deg": ...}, "cap_geometry": {"theta_deg": ..., "guardrails": [...]}}]
    print("  contact angle...", flush=True)
    ca_rows = []
    for angle in CONTACT_ANGLES:
        rho, solid = mv.synthetic_cap_field(
            n=CONTACT_CAP["n"], radius=CONTACT_CAP["radius"],
            theta_deg=angle, wall_rows=CONTACT_CAP["wall_rows"]
        )
        geo = mv.geometric_contact_angle(rho, solid, order=2, first_layer=2)
        circ = mv.circle_fit_contact_angle(rho, solid)
        cap = mv.cap_geometry_contact_angle(rho, solid)
        ca_rows.append({
            "theta_true": angle,
            "geometric": {
                "theta_deg": geo.get('theta_deg'),
                "theta_spread_deg": geo.get('theta_spread_deg', 0.0),
                "guardrails": geo.get('guardrails', []),
            },
            "circle_fit": {"theta_deg": circ.get('theta_deg')},
            "cap_geometry": {
                "theta_deg": cap.get('theta_deg'),
                "guardrails": cap.get('guardrails', []),
            },
        })
        measured = circ.get('theta_deg')
        measured_str = f"{measured:.1f}" if measured is not None else "None"
        print(f"    angle={angle}: circle_fit={measured_str}", flush=True)

    # 6. Interface thickness calibration (analytic, fast)
    # Expected format for render_report: [{"w_true": ..., "w_tanh": ..., "width_10_90": ..., "width_10_90_true": ..., "r2": ..., "n_points": ...}]
    print("  interface thickness...", flush=True)
    thickness_rows = []
    for w in THICKNESS_W:
        rho = make_tanh_profile_2d(w, n=128)
        result = mv.interface_thickness(rho)
        w_tanh = result.get('w_tanh')
        w_10_90 = result.get('width_10_90')
        w_10_90_true = mv.interface_width_10_90(w) if w else None
        thickness_rows.append({
            "w_true": w,
            "w_tanh": w_tanh,
            "width_10_90": w_10_90,
            "width_10_90_true": w_10_90_true,
            "r2": result.get('r2'),
            "n_points": result.get('n_points'),
        })
        w_str = f"{w_tanh:.4f}" if w_tanh is not None else "None"
        print(f"    w={w}: measured={w_str}", flush=True)

    # Build coexistence rows for render_report
    coex_rows = []
    for G in G_LEVELS:
        c = coex[G]
        coex_rows.append({
            "G_12": G,
            "rho1_liq": c["rho1_liq"],
            "rho1_gas": c["rho1_gas"],
            "density_ratio": c["rho1_liq"] / max(c["rho1_gas"], 1e-12),
            "flat_interface_dp": c.get("flat_interface_dp", 0.0),
            "u_max": c["u_max"],
            "converged": c["converged"],
            "steps_run": c["steps_run"],
        })

    # Build results
    elapsed = time.time() - t0
    results = {
        "generated_at": datetime.datetime.now().isoformat(),
        "library": {
            "version": "0.1.0",
            "torch": torch.__version__,
        },
        "protocol": {
            "n_laplace": 96,
            "steps_laplace": 6000,
            "steps_coex": 4000,
            "steps_spurious": 4000,
            "radii": RADII,
            "G_values": G_LEVELS,
            "threshold": 0.05,
            "quick": False,  # Full run for acceptance numbers
            "elapsed_s": round(elapsed, 2),
        },
        "laplace": {
            "protocol": {
                "n": 96,
                "steps": 6000,
                "coexist_steps": 4000,
                "radii": RADII,
                "G_values": G_LEVELS,
                "threshold": 0.05,
                "coexistence_geometry": "planar",
                "laplace_dims": 2,
                "law": "dp = (dims - 1) * sigma / R",
            },
            "coexistence": coex_rows,
            "levels": levels,
            "cases": lap_cases,
            "pass": all(l.get("pass", False) for l in levels),
        },
        "spurious": {
            "radius": SPURIOUS_RADIUS,
            "grids": SPURIOUS_GRIDS,
            "G_values": SPURIOUS_G,
            "stencil": mv.FORCE_STENCIL,
            "rows": sp_rows,
        },
        "contact_angle": ca_rows,
        "interface_thickness": thickness_rows,
    }

    # Write results.json
    results_path = OUT_DIR / "results.json"
    results_path.write_text(json.dumps(results, indent=2, default=str) + "\n")
    print(f"  wrote {results_path}", flush=True)

    # Write oss_consumption_chain.json
    chain = {
        "version": "1.0",
        "entries": [
            {"id": 21, "source": "scmp-young-laplace-calibrator-with-guardrails",
             "repo": "tensorlbm", "tag": "scmp-young-laplace-calibrator-with-guardrails",
             "symbol": "measure_laplace", "where": "src/tensorlbm/mcmp_verification.py",
             "status": "re-derived", "verified_source": "oss-cache/tensorlbm/mcmp_verification.py",
             "detail": "box-averaged pressure + linear interpolation + guardrails"},
            {"id": 20, "source": "scmp-two-component-planar-interface",
             "repo": "tensorlbm", "tag": "scmp-two-component-planar-interface",
             "symbol": "sc_mcmp_pressure", "where": "src/tensorlbm/mcmp_verification.py",
             "status": "re-derived", "verified_source": "oss-cache/tensorlbm/mcmp_verification.py",
             "detail": "pair-sum pressure relation for two-component SC"},
            {"id": 5, "source": "geometric-wetting-contact-angle",
             "repo": "openLBMPM", "tag": "geometric-wetting-contact-angle",
             "symbol": "circle_fit_contact_angle", "where": "src/tensorlbm/mcmp_verification.py",
             "status": "adapted", "verified_source": "oss-cache/openLBMPM/contact_angle.py",
             "detail": "contact angle from circle fit to interface"},
            {"id": 281, "source": "two-independent-contact-angle-impls",
             "repo": "walberla", "tag": "two-independent-contact-angle-impls",
             "symbol": "geometric_contact_angle", "where": "src/tensorlbm/mcmp_verification.py",
             "status": "design-reference", "verified_source": "oss-cache/walberla/contact_angle.py",
             "detail": "warning about contact-angle convention differences"},
            {"id": 1, "source": "porter-explicit-forcing-4th-order",
             "repo": "openLBMPM", "tag": "porter-explicit-forcing-4th-order",
             "symbol": "collide_sc_two_component", "where": "src/tensorlbm/multiphase.py",
             "status": "design-reference", "verified_source": "oss-cache/openLBMPM/collision.py",
             "detail": "force-stencil isotropy for spurious current suppression"},
            {"id": 44, "source": "shan-chen-mcmp-velocity-mixing",
             "repo": "listLBM", "tag": "shan-chen-mcmp-velocity-mixing",
             "symbol": "barycentric_velocity", "where": "src/tensorlbm/mcmp_verification.py",
             "status": "adapted", "verified_source": "oss-cache/listLBM/velocity.py",
             "detail": "barycentric velocity normalization for two-component flow"},
        ],
    }
    chain_path = OUT_DIR / "oss_consumption_chain.json"
    chain_path.write_text(json.dumps(chain, indent=2) + "\n")
    print(f"  wrote {chain_path}", flush=True)

    # Render report
    print("  rendering report...", flush=True)
    rendered = render_report(OUT_DIR, OUT_DIR / "report.md")
    DOC.write_text(rendered)
    print(f"  wrote {DOC}", flush=True)

    print(f"\nDone in {elapsed:.1f}s. Artifacts in {OUT_DIR}")
    print(f"  results.json: {results_path.stat().st_size} bytes")
    print(f"  oss_consumption_chain.json: {chain_path.stat().st_size} bytes")
    print(f"  MCMP_VERIFY_BENCH.md: {DOC.stat().st_size} bytes")


if __name__ == "__main__":
    main()
