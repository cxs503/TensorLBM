"""T1 benchmark: Re × mesh ladder + force correction ablation for NEBB Poiseuille 2D.

Physics
-------
Body-force-driven plane channel (D2Q9 BGK, periodic in x, no-slip top/bottom).
Steady solution: u_x(y) = Gx/(2ν) · y · (H - y), H = ny - 1.

Arms
----
1. Re ladder × mesh ladder (force correction ON): 3 Re × 3 ny = 9 cases
2. Force correction ablation (ny=20, Re=100): 
   - force_corrected_nebb (with correction) vs halfway_bounce_back (without)
   - Each compared against its appropriate reference (offset 0 vs 0.5)
3. Conservation check: mass drift + momentum residual for all cases

Reference values (independent computation)
------------------------------------------
All reference values computed from closed-form Hagen-Poiseuille:
  u_max = Gx * H^2 / (8 * nu)
  Q     = Gx * H^3 / (12 * nu)
  du/dy|_wall = Gx * H / (2 * nu)

Usage
-----
    PYTHONPATH=src python3 benchmarks/LBM-NEBB-POISEUILLE-2D/t1_re_mesh/run.py \
        --out runs/t1_nebb_poiseuille
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))

from tensorlbm.nebb_bodyforce import (
    BodyForceChannel,
    ChannelConfig,
)


# --------------------------------------------------------------------------- #
# Reference computation (independent, closed-form)
# --------------------------------------------------------------------------- #
def compute_reference(ny: int, gx: float, nu: float, wall_offset: float = 0.0) -> dict:
    """Compute all reference quantities from closed-form Hagen-Poiseuille.

    wall_offset: distance of no-slip surface outside first/last node centre.
    0 = on boundary nodes (NEBB convention), 0.5 = half cell outside (halfway BB).
    """
    H = (ny - 1) + 2.0 * wall_offset  # effective channel height
    y = np.arange(ny, dtype=np.float64) + wall_offset

    # Full profile (including wall nodes)
    profile = gx / (2.0 * nu) * y * (H - y)

    # Centerline velocity (at y = H/2, which is index ny//2)
    center_idx = ny // 2
    u_max_ref = float(profile[center_idx])

    # Volumetric flow rate (trapezoidal integration over all y)
    Q_ref = float(np.trapezoid(profile, dx=1.0))

    # Wall shear rate (analytical derivative at wall)
    du_dy_wall = float(gx * H / (2.0 * nu))

    # Reynolds number based on H and u_max
    Re_ref = float(u_max_ref * H / nu)

    return {
        "H": H,
        "profile": profile.tolist(),
        "u_max": u_max_ref,
        "Q": Q_ref,
        "du_dy_wall": du_dy_wall,
        "Re": Re_ref,
        "center_idx": center_idx,
        "wall_offset": wall_offset,
    }


# --------------------------------------------------------------------------- #
# Single case runner
# --------------------------------------------------------------------------- #
def run_case(
    ny: int,
    gx: float,
    nu: float,
    nx: int = 8,
    scheme: str = "guo",
    wall: str = "force_corrected_nebb",
    steps: int = 500000,
    steady_tol: float = 1e-13,
    check_every: int = 200,
) -> dict:
    """Run one NEBB Poiseuille case and return results."""
    cfg = ChannelConfig(
        nx=nx,
        ny=ny,
        nu=nu,
        gx=gx,
        gy=0.0,
        scheme=scheme,
        wall=wall,
        init="force_shifted",
        steps=steps,
        steady_tol=steady_tol,
        check_every=check_every,
    )

    t0 = time.perf_counter()
    res = BodyForceChannel(cfg).run()
    elapsed = time.perf_counter() - t0

    # Get corrected profile (averaged over x)
    profile = res.profile  # shape (ny,)

    # Determine wall offset based on wall type
    if wall == "halfway_bounce_back":
        wall_offset = 0.5
    else:
        wall_offset = 0.0

    # Compute reference
    ref = compute_reference(ny, gx, nu, wall_offset=wall_offset)

    # Extract key quantities
    center_idx = ref["center_idx"]
    u_max_got = float(profile[center_idx])

    # Volumetric flow rate (trapezoidal integration)
    Q_got = float(np.trapezoid(profile, dx=1.0))

    # Wall shear rate (finite difference at wall)
    # du/dy at y=0: (profile[1] - profile[0]) / 1.0
    # du/dy at y=H: (profile[-1] - profile[-2]) / 1.0
    du_dy_wall_bottom = float((profile[1] - profile[0]) / 1.0)
    du_dy_wall_top = float((profile[-1] - profile[-2]) / 1.0)
    du_dy_wall_got = float(abs(du_dy_wall_bottom) + abs(du_dy_wall_top)) / 2.0

    # Relative errors
    u_max_rel_err = (
        abs(u_max_got - ref["u_max"]) / abs(ref["u_max"]) if ref["u_max"] != 0 else float("inf")
    )
    Q_rel_err = abs(Q_got - ref["Q"]) / abs(ref["Q"]) if ref["Q"] != 0 else float("inf")
    du_dy_wall_rel_err = (
        abs(du_dy_wall_got - ref["du_dy_wall"]) / abs(ref["du_dy_wall"])
        if ref["du_dy_wall"] != 0
        else float("inf")
    )

    # Conservation checks
    mass_drift = res.mass_drift
    _momentum_residual = res.steady_residual

    # Profile comparison (interior points only, excluding walls)
    interior = slice(1, -1)
    profile_err = float(
        np.max(np.abs(profile[interior] - ref["profile"][interior]))
        / max(np.abs(ref["profile"][interior]).max(), 1e-30)
    )

    return {
        "config": {
            "nx": nx,
            "ny": ny,
            "nu": nu,
            "gx": gx,
            "scheme": scheme,
            "wall": wall,
            "steps": steps,
            "steady_tol": steady_tol,
            "check_every": check_every,
            "wall_offset": wall_offset,
        },
        "elapsed_s": elapsed,
        "steps_used": res.steps_used,
        "steady_residual": res.steady_residual,
        "mass_drift": mass_drift,
        "mass_initial": res.mass_initial,
        "mass_final": res.mass_final,
        "u_max_got": u_max_got,
        "u_max_ref": ref["u_max"],
        "u_max_rel_err": u_max_rel_err,
        "Q_got": Q_got,
        "Q_ref": ref["Q"],
        "Q_rel_err": Q_rel_err,
        "du_dy_wall_got": du_dy_wall_got,
        "du_dy_wall_ref": ref["du_dy_wall"],
        "du_dy_wall_rel_err": du_dy_wall_rel_err,
        "Re_got": float(u_max_got * ref["H"] / nu),
        "Re_ref": ref["Re"],
        "profile_err_interior": profile_err,
        "profile_ux": profile.tolist(),
        "profile_ux_ref": ref["profile"],
        "wall_velocity_raw": res.wall_velocity_raw,
        "wall_velocity_corrected": res.wall_velocity_corrected,
    }


# --------------------------------------------------------------------------- #
# Main benchmark driver
# --------------------------------------------------------------------------- #
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="runs/t1_nebb_poiseuille")
    ap.add_argument("--gx", type=float, default=1e-3)
    ap.add_argument("--nu", type=float, default=0.2)
    ap.add_argument("--nx", type=int, default=8)
    ap.add_argument("--re-ladder", type=int, nargs="+", default=[50, 100, 200])
    ap.add_argument("--mesh-ladder", type=int, nargs="+", default=[10, 20, 40])
    ap.add_argument("--max-steps", type=int, default=500000)
    ap.add_argument("--steady-tol", type=float, default=1e-13)
    ap.add_argument("--check-every", type=int, default=200)
    args = ap.parse_args(argv)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # Load case.json for reference
    case_path = Path(__file__).parent / "case.json"
    if case_path.exists():
        case = json.loads(case_path.read_text())
    else:
        case = {}

    results = {
        "code": "TENSORLBM-NEBB-POISEUILLE-2D-T1",
        "title": "Force-corrected NEBB body-force driven 2D Poiseuille: Re × mesh ladder + force correction ablation",
        "physics": "Body-force-driven plane channel (D2Q9 BGK, periodic x, no-slip y walls)",
        "reference": "closed-form Hagen-Poiseuille: u_x(y) = Gx/(2ν) · y · (H - y), H = ny - 1",
        "params": {
            "nu": args.nu,
            "nx": args.nx,
            "re_ladder": list(args.re_ladder),
            "mesh_ladder_ny": list(args.mesh_ladder),
            "max_steps": args.max_steps,
            "steady_tol": args.steady_tol,
            "check_every": args.check_every,
        },
        "arms": {},
        "conservation_summary": {},
        "ablation_summary": {},
        "verdict": {},
    }

    # ---- Arm 1: Re × mesh ladder (force_corrected_nebb) ----
    print("=" * 80)
    print("ARM 1: Re × mesh ladder (force_corrected_nebb, wall_offset=0)")
    print("=" * 80)

    for re_target in args.re_ladder:
        for ny in args.mesh_ladder:
            H = ny - 1
            # Compute Gx to achieve target Re: Re = Gx * H^3 / (8 * nu^2)
            gx = re_target * 8.0 * args.nu**2 / (H**3)

            key = f"re{re_target}_ny{ny}"
            print(f"\n[{key}] Re={re_target}, ny={ny}, H={H}, gx={gx:.6e}")

            try:
                res = run_case(
                    ny=ny,
                    gx=gx,
                    nu=args.nu,
                    nx=args.nx,
                    scheme="guo",
                    wall="force_corrected_nebb",
                    steps=args.max_steps,
                    steady_tol=args.steady_tol,
                    check_every=args.check_every,
                )
                results["arms"][key] = res
                print(
                    f"  u_max: got={res['u_max_got']:.8f}, ref={res['u_max_ref']:.8f}, "
                    f"err={res['u_max_rel_err']:.6e}"
                )
                print(
                    f"  Q: got={res['Q_got']:.8f}, ref={res['Q_ref']:.8f}, "
                    f"err={res['Q_rel_err']:.6e}"
                )
                print(
                    f"  du/dy_wall: got={res['du_dy_wall_got']:.8f}, ref={res['du_dy_wall_ref']:.8f}, "
                    f"err={res['du_dy_wall_rel_err']:.6e}"
                )
                print(f"  mass_drift={res['mass_drift']:.3e}, steps={res['steps_used']}")
            except Exception as e:
                print(f"  ERROR: {e}")
                import traceback

                traceback.print_exc()
                results["arms"][key] = {"error": str(e)}

    # ---- Arm 2: Force correction ablation (ny=20, Re=100) ----
    print("\n" + "=" * 80)
    print("ARM 2: Force correction ablation (ny=20, Re=100)")
    print("=" * 80)

    ny_abl = 20
    re_abl = 100
    H_abl = ny_abl - 1
    gx_abl = re_abl * 8.0 * args.nu**2 / (H_abl**3)

    # With force correction (force_corrected_nebb, wall_offset=0)
    key_corr = f"abl_corr_re{re_abl}_ny{ny_abl}"
    print(f"\n[{key_corr}] force_corrected_nebb (wall_offset=0)")
    res_corr = run_case(
        ny=ny_abl,
        gx=gx_abl,
        nu=args.nu,
        nx=args.nx,
        scheme="guo",
        wall="force_corrected_nebb",
        steps=args.max_steps,
        steady_tol=args.steady_tol,
        check_every=args.check_every,
    )
    results["arms"][key_corr] = res_corr

    # Without force correction (halfway_bounce_back, wall_offset=0.5)
    key_nocorr = f"abl_nocorr_re{re_abl}_ny{ny_abl}"
    print(f"\n[{key_nocorr}] halfway_bounce_back (wall_offset=0.5)")
    res_nocorr = run_case(
        ny=ny_abl,
        gx=gx_abl,
        nu=args.nu,
        nx=args.nx,
        scheme="guo",
        wall="halfway_bounce_back",
        steps=args.max_steps,
        steady_tol=args.steady_tol,
        check_every=args.check_every,
    )
    results["arms"][key_nocorr] = res_nocorr

    # Ablation summary
    results["ablation_summary"] = {
        "ny": ny_abl,
        "re": re_abl,
        "gx": gx_abl,
        "with_correction": {
            "wall": "force_corrected_nebb",
            "wall_offset": 0.0,
            "u_max_rel_err": res_corr["u_max_rel_err"],
            "Q_rel_err": res_corr["Q_rel_err"],
            "du_dy_wall_rel_err": res_corr["du_dy_wall_rel_err"],
        },
        "without_correction": {
            "wall": "halfway_bounce_back",
            "wall_offset": 0.5,
            "u_max_rel_err": res_nocorr["u_max_rel_err"],
            "Q_rel_err": res_nocorr["Q_rel_err"],
            "du_dy_wall_rel_err": res_nocorr["du_dy_wall_rel_err"],
        },
        "error_reduction_ratio": {
            "u_max": res_nocorr["u_max_rel_err"] / res_corr["u_max_rel_err"]
            if res_corr["u_max_rel_err"] > 0
            else float("inf"),
            "Q": res_nocorr["Q_rel_err"] / res_corr["Q_rel_err"]
            if res_corr["Q_rel_err"] > 0
            else float("inf"),
            "du_dy_wall": res_nocorr["du_dy_wall_rel_err"] / res_corr["du_dy_wall_rel_err"]
            if res_corr["du_dy_wall_rel_err"] > 0
            else float("inf"),
        },
    }
    print(
        f"\nAblation: u_max err reduction = "
        f"{results['ablation_summary']['error_reduction_ratio']['u_max']:.2f}x"
    )

    # ---- Conservation summary ----
    print("\n" + "=" * 80)
    print("CONSERVATION SUMMARY")
    print("=" * 80)

    conservation = {
        "mass_drift_all": {},
        "momentum_residual_all": {},
        "mass_pass": {},
        "momentum_pass": {},
    }

    for key, arm in results["arms"].items():
        if "error" in arm:
            continue
        md = arm["mass_drift"]
        mr = arm["steady_residual"]
        conservation["mass_drift_all"][key] = md
        conservation["momentum_residual_all"][key] = mr
        conservation["mass_pass"][key] = bool(abs(md) < 1e-10)
        conservation["momentum_pass"][key] = bool(mr < 1e-10)
        print(
            f"  {key}: mass_drift={md:.3e} ({'PASS' if conservation['mass_pass'][key] else 'FAIL'}), "
            f"momentum_res={mr:.3e} ({'PASS' if conservation['momentum_pass'][key] else 'FAIL'})"
        )

    results["conservation_summary"] = conservation

    # ---- Verdict ----
    print("\n" + "=" * 80)
    print("VERDICT")
    print("=" * 80)

    # Find finest grid case (largest ny in Arm 1)
    finest_ny = max(args.mesh_ladder)
    finest_key = None
    for key in results["arms"]:
        if (
            f"ny{finest_ny}" in key
            and "abl" not in key
            and "error" not in results["arms"].get(key, {})
        ):
            finest_key = key
            break

    if finest_key and "error" not in results["arms"][finest_key]:
        finest = results["arms"][finest_key]
        thresholds = case.get("tolerance", {})

        u_max_pass = finest["u_max_rel_err"] < thresholds.get("center_velocity_rel_err", 0.03)
        Q_pass = finest["Q_rel_err"] < thresholds.get("flow_rate_rel_err", 0.03)
        shear_pass = finest["du_dy_wall_rel_err"] < thresholds.get("wall_shear_rel_err", 0.05)
        mass_pass = abs(finest["mass_drift"]) < thresholds.get("mass_drift", 1e-10)
        mom_pass = finest["steady_residual"] < thresholds.get("momentum_residual", 1e-10)

        # Force correction check: with_correction error should be much smaller than without
        if key_corr in results["arms"] and key_nocorr in results["arms"]:
            corr_err = results["arms"][key_corr]["u_max_rel_err"]
            nocorr_err = results["arms"][key_nocorr]["u_max_rel_err"]
            # Force correction should reduce error significantly
            # For NEBB, the correction is O(Δy^2), so error reduction should be substantial
            force_corr_pass = corr_err < nocorr_err * 0.5 if nocorr_err > 0 else (corr_err < 0.01)
        else:
            force_corr_pass = False

        verdict = {
            "finest_grid": finest_key,
            "u_max_rel_err": finest["u_max_rel_err"],
            "u_max_pass": u_max_pass,
            "Q_rel_err": finest["Q_rel_err"],
            "Q_pass": Q_pass,
            "du_dy_wall_rel_err": finest["du_dy_wall_rel_err"],
            "shear_pass": shear_pass,
            "mass_drift": finest["mass_drift"],
            "mass_pass": mass_pass,
            "momentum_residual": finest["steady_residual"],
            "momentum_pass": mom_pass,
            "force_correction_pass": force_corr_pass,
            "overall_pass": bool(u_max_pass and Q_pass and mass_pass and mom_pass),
        }
        results["verdict"] = verdict

        print(f"Finest grid: {finest_key}")
        print(
            f"  u_max rel err: {finest['u_max_rel_err']:.6e} ({'PASS' if u_max_pass else 'FAIL'})"
        )
        print(f"  Q rel err: {finest['Q_rel_err']:.6e} ({'PASS' if Q_pass else 'FAIL'})")
        print(
            f"  du/dy_wall rel err: {finest['du_dy_wall_rel_err']:.6e} ({'PASS' if shear_pass else 'FAIL'})"
        )
        print(f"  mass drift: {finest['mass_drift']:.3e} ({'PASS' if mass_pass else 'FAIL'})")
        print(
            f"  momentum residual: {finest['steady_residual']:.3e} ({'PASS' if mom_pass else 'FAIL'})"
        )
        print(f"  force correction: {'PASS' if force_corr_pass else 'FAIL'}")
        print(f"\nOVERALL: {'PASS' if verdict['overall_pass'] else 'FAIL'}")
    else:
        results["verdict"] = {"error": "No finest grid case available"}
        print("FAIL: No finest grid case available")

    # ---- Write results ----
    results_path = out / "results.json"
    results_path.write_text(json.dumps(results, indent=2))
    print(f"\nResults written to {results_path}")

    # ---- Write verdict ----
    verdict_path = out / "verdict.json"
    verdict_data = {
        "code": "TENSORLBM-NEBB-POISEUILLE-2D-T1",
        "mission": "m35888",
        "verdict": results["verdict"],
        "summary": "PASS" if results["verdict"].get("overall_pass") else "FAIL",
    }
    verdict_path.write_text(json.dumps(verdict_data, indent=2))
    print(f"Verdict written to {verdict_path}")

    return 0 if results["verdict"].get("overall_pass") else 1


if __name__ == "__main__":
    sys.exit(main())
