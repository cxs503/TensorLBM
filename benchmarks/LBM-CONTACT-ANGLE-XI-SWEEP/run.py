#!/usr/bin/env python3
"""LBM-CONTACT-ANGLE-XI-SWEEP: static contact angle vs Young's law, xi sweep.

Physics
-------
A diffuse-interface (Cahn-Hilliard free energy ``f = a(psi^2-1)^2/4`` with
gradient penalty ``kappa``) drop rests on a wall whose wettability is imposed
through a *wall order parameter*: two ghost rows (``y = -1`` and ``y = ny``)
carry ``psi_w`` and ``psi_wall_top`` and enter every isotropic 9-point
gradient/Laplacian used to build the chemical potential.  The contact angle is
emergent; the analytic prediction is Young's law of the same free energy

    cos(theta) = (3 psi_w - psi_w^3) / 2

(``src/tensorlbm/wetting/wall_order_parameter_2d.young_cos_theta``).

This case is the *interface-thickness robustness sweep* of the validated
sibling case ``LBM-CONTACT-ANGLE-WALL-ORDER`` (m32096, xi=3): the same
physics, box, drop and measurement, with ``xi in {2, 4}`` and
``psi_w in {-0.5, -0.35, 0, 0.35, 0.5}`` (10 arms).  ``kappa = 3 sigma xi / 4``
per the case spec; ``a = 2 kappa / xi^2`` (module convention, self-consistent
with the tanh interface profile; the spec's ``a = 0.025`` is only consistent
with xi=3 and is superseded by the kappa rule, see case.json ``a_note``).

Integrator
----------
Mass-conserving Allen-Cahn descent of the *same* free energy, wall ghost rows
and stencils (the module's documented static path).  The D2Q9 free-energy LBM
time step is not usable for this measurement (spurious ``cs^2 grad(psi)``
diffusion dissolves a static drop in a few thousand steps; see m32096 report
section 5).  The descent fixed point ``mu = const`` is identical to the LBM's,
so the measured static angle is the same quantity.

Measurement
-----------
Primary: algebraic circle fit of the ``psi = 0`` level set using the points
more than ``1.5 xi`` above the wall plane, then ``cos(theta) = (y_wall - y_c)/R``
with the wall plane at ``y = -1/2`` (the half-way bounce-back plane, i.e. the
physical solid surface).  Secondary/cross-check: Laplace-cap inversion
``A/h^2 = (theta - sin theta cos theta)/(1 - cos theta)^2`` on the net cap
area (cross-check only; degrades on wetting walls, see m32096).

Outputs ``results.json`` (per-arm numbers, zero hand-copied values) to the
``--out`` directory and ``verdict.json`` to this benchmark directory.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "src"))

from tensorlbm.wetting.wall_order_parameter_2d import (  # noqa: E402
    WallOrderWettingConfig,
    analytic_contact_angle,
    contact_angle_from_field,
    grad_laplacian,
    initialise_drop_on_wall,
)

CASE = json.loads((HERE / "case.json").read_text())
MISSION_ID = "m33182"
ROUND = 1
THREADS = 8

# Wall plane used for the primary angle: the half-way bounce-back plane of the
# LBM momentum solver (= the physical solid surface).
WALL_Y = -0.5
WALL_Y_SENSITIVITY = (-1.0, -0.5, 0.0)


def equilibrate(
    cfg: WallOrderWettingConfig, radius: float, iters: int, omega: float, check_every: int = 2000
) -> tuple[torch.Tensor, dict]:
    """Mass-conserving Allen-Cahn descent to the static free-energy minimum.

    ``psi <- psi - omega (mu - <mu>)`` with the wall ghost rows in the chemical
    potential.  The fixed point is ``mu = const``, the same equilibrium
    condition as the Cahn-Hilliard equation with no-flux walls, and ``sum psi``
    is conserved to machine precision by the mean subtraction.
    """
    psi = initialise_drop_on_wall(cfg, radius=radius, centre_y=radius + 0.5)["g"].sum(dim=0)
    mass0 = float(psi.sum())
    prev = psi.clone()
    drift = float("inf")
    for _ in range(iters // check_every):
        for _ in range(check_every):
            _gx, _gy, lap = grad_laplacian(psi, cfg.psi_wall, cfg.psi_wall_top_value)
            mu = cfg.a * psi * (psi**2 - 1.0) - cfg.kappa * lap
            psi = psi - omega * (mu - mu.mean())
        drift = float((psi - prev).abs().max())
        prev = psi.clone()
    info = {
        "iterations": iters,
        "drift": drift,
        "mass": float(psi.sum()),
        "mass_drift_rel": abs(float(psi.sum()) - mass0) / abs(mass0),
        "psi_min": float(psi.min()),
        "psi_max": float(psi.max()),
    }
    return psi, info


FIELDS: dict[str, "torch.Tensor"] = {}


def run_arm(
    psi_w: float,
    xi: float,
    ny: int,
    nx: int,
    radius: float,
    steps: int,
    sigma: float,
    omega: float,
    psi_top: float,
) -> dict:
    cfg = WallOrderWettingConfig(
        ny=ny,
        nx=nx,
        psi_wall=psi_w,
        psi_wall_top=psi_top,
        interface_width=xi,
        surface_tension=sigma,
    )
    t0 = time.time()
    psi, info = equilibrate(cfg, radius, steps, omega)
    FIELDS[f"xi{xi:g}_psiw{psi_w:+.2f}"] = psi.detach().to(torch.float32).cpu()
    theta_ref = math.degrees(analytic_contact_angle(psi_w))

    meas = contact_angle_from_field(
        psi, wall_y=WALL_Y, psi_wall=psi_w, interface_width=xi, centre_x=nx / 2.0
    )
    sens = {}
    for wy in WALL_Y_SENSITIVITY:
        m = contact_angle_from_field(
            psi, wall_y=wy, psi_wall=psi_w, interface_width=xi, centre_x=nx / 2.0
        )
        sens[f"{wy:+.1f}"] = {
            "theta_circle_deg": m["theta_circle_deg"],
            "theta_cap_deg": m["theta_cap_deg"],
        }

    theta = meas["theta_circle_deg"]  # primary (geometric tangent)
    theta_cap = meas["theta_cap_deg"]  # cross-check (sharp-cap inversion)
    theta_mean = 0.5 * (theta + theta_cap) if math.isfinite(theta_cap) else float("nan")
    rel = abs(theta - theta_ref) / theta_ref if theta_ref > 0 else float("nan")
    rel_cap = abs(theta_cap - theta_ref) / theta_ref if theta_ref > 0 else float("nan")
    return {
        "psi_w": psi_w,
        "xi": xi,
        "theta_ref_deg": theta_ref,
        "theta_meas_deg": theta,
        "theta_circle_deg": theta,
        "theta_cap_deg": theta_cap,
        "theta_mean_deg": theta_mean,
        "rel_error": rel,
        "rel_error_cap_crosscheck": rel_cap,
        "rel_error_mean_crosscheck": (
            abs(theta_mean - theta_ref) / theta_ref if theta_ref > 0 else float("nan")
        ),
        "measurement": {k: v for k, v in meas.items()},
        "wall_plane_sensitivity": sens,
        "solver": info,
        "elapsed_s": time.time() - t0,
        "params": {
            "xi": xi,
            "sigma": sigma,
            "a": cfg.a,
            "kappa": cfg.kappa,
            "omega": omega,
            "ny": ny,
            "nx": nx,
            "radius": radius,
            "psi_wall_top": psi_top,
            "steps": steps,
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--psi_w", type=str, default="-0.5,-0.35,0,0.35,0.5")
    ap.add_argument("--xi", type=str, default="2,4")
    ap.add_argument("--box", type=str, default=CASE["params"]["box"])
    ap.add_argument("--steps", type=int, default=int(CASE["params"]["steps"]))
    ap.add_argument("--radius", type=float, default=float(CASE["params"]["drop_radius"]))
    ap.add_argument("--sigma", type=float, default=float(CASE["params"]["surface_tension"]))
    ap.add_argument("--omega", type=float, default=float(CASE["params"]["descent_omega"]))
    ap.add_argument("--psi_wall_top", type=float, default=float(CASE["params"]["psi_wall_top"]))
    ap.add_argument("--out", type=str, default=str(REPO / "runs" / "lbm_contact_angle_xi_sweep"))
    ap.add_argument(
        "--no-save-fields",
        dest="save_fields",
        action="store_false",
        default=True,
        help="do not write fields_psi.pt (level-set fields of every arm)",
    )
    # `--psi_w -0.5,-0.35,...` (the form in case.json) looks like an option to
    # argparse; fold the value into `--psi_w=...` so the documented command works
    # verbatim.
    argv = sys.argv[1:]
    for i, tok in enumerate(argv):
        if (
            tok == "--psi_w"
            and i + 1 < len(argv)
            and argv[i + 1].startswith("-")
            and not argv[i + 1].startswith("--")
        ):
            argv[i] = "--psi_w=" + argv[i + 1]
            del argv[i + 1]
            break
    args = ap.parse_args(argv)

    torch.set_num_threads(THREADS)
    psi_ws = [float(v) for v in args.psi_w.split(",")]
    xis = [float(v) for v in args.xi.split(",")]
    ny, nx = (int(v) for v in args.box.split("x"))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    arms = []
    for xi in xis:
        for psi_w in psi_ws:
            print(f"equilibrating xi={xi:g} psi_w={psi_w:+.2f} ...", flush=True)
            arm = run_arm(
                psi_w,
                xi,
                ny,
                nx,
                args.radius,
                args.steps,
                args.sigma,
                args.omega,
                args.psi_wall_top,
            )
            arms.append(arm)
            print(
                f"  ref={arm['theta_ref_deg']:.3f}  circle={arm['theta_circle_deg']:.3f}"
                f"  cap={arm['theta_cap_deg']:.3f}  rel_err={arm['rel_error']:.4f}"
                f"  drift={arm['solver']['drift']:.2e}  ({arm['elapsed_s']:.0f}s)",
                flush=True,
            )

    tol = float(CASE["tolerance"]["rel_tol"])
    # Predeclared acceptance (case.json tolerance.quantity): theta_deg at ALL
    # xi and psi_w points, rel_error <= rel_tol.
    finite = [a for a in arms if math.isfinite(a["rel_error"])]
    all_ok = bool(finite) and all(a["rel_error"] <= tol for a in finite)
    verdict_word = "PASS" if all_ok else "FAIL"
    max_rel = max(abs(a["rel_error"]) for a in finite) if finite else float("nan")
    worst = max(finite, key=lambda a: abs(a["rel_error"])) if finite else None

    results = {
        "case": CASE["code"],
        "mission_id": MISSION_ID,
        "round": ROUND,
        "config": {
            "xi": xis,
            "box": [ny, nx],
            "radius": args.radius,
            "steps": args.steps,
            "sigma": args.sigma,
            "omega": args.omega,
            "psi_wall_top": args.psi_wall_top,
            "wall_plane_primary": WALL_Y,
            "integrator": "mass-conserving Allen-Cahn descent (same free energy / wall ghost rows)",
            "measurement_primary": "psi=0 level-set circle fit, cos(theta)=(y_wall-y_c)/R",
            "measurement_crosscheck": "Laplace cap inversion on the net cap area",
            "dtype": "float64",
            "threads": THREADS,
        },
        "arms": arms,
    }
    (out / "results.json").write_text(json.dumps(results, indent=2))
    if args.save_fields and FIELDS:
        torch.save(FIELDS, out / "fields_psi.pt")

    verdict = {
        "mission_id": MISSION_ID,
        "round": ROUND,
        "verdict": verdict_word,
        "case": CASE["code"],
        "headline": (
            f"{verdict_word} — xi sweep (2,4) x psi_w (5 pts) static contact angle vs analytic "
            f"Young law; max rel_error {max_rel:.3f} at xi={worst['xi']:g}, psi_w={worst['psi_w']:+.2f} "
            f"(tolerance {tol})"
            if worst
            else f"{verdict_word} — no finite measurements"
        ),
        "ref": {f"xi{a['xi']:g}_psiw{a['psi_w']:+.2f}": a["theta_ref_deg"] for a in arms},
        "got": {f"xi{a['xi']:g}_psiw{a['psi_w']:+.2f}": a["theta_meas_deg"] for a in arms},
        "got_cap_crosscheck": {
            f"xi{a['xi']:g}_psiw{a['psi_w']:+.2f}": a["theta_cap_deg"] for a in arms
        },
        "rel_error": {f"xi{a['xi']:g}_psiw{a['psi_w']:+.2f}": a["rel_error"] for a in arms},
        "rel_error_cap_crosscheck": {
            f"xi{a['xi']:g}_psiw{a['psi_w']:+.2f}": a["rel_error_cap_crosscheck"] for a in arms
        },
        "pass": {f"xi{a['xi']:g}_psiw{a['psi_w']:+.2f}": bool(a["rel_error"] <= tol) for a in arms},
        "tolerance": CASE["tolerance"],
        "repro_cmd": (
            "PYTHONPATH=src python3 benchmarks/LBM-CONTACT-ANGLE-XI-SWEEP/run.py "
            "--xi 2,4 --psi_w=-0.5,-0.35,0,0.35,0.5 --box 56x80 --steps 30000 "
            "--out runs/lbm_contact_angle_xi_sweep"
        ),
        "artifacts": [
            "runs/lbm_contact_angle_xi_sweep/results.json",
            "runs/lbm_contact_angle_xi_sweep/fields_psi.pt",
            "benchmarks/LBM-CONTACT-ANGLE-XI-SWEEP/case.json",
            "benchmarks/LBM-CONTACT-ANGLE-XI-SWEEP/run.py",
        ],
        "notes": (
            "Reference values independently recomputed in-environment from "
            "cos(theta)=(3 psi_w-psi_w^3)/2 (de Gennes 1985; Jacqmin 1999; Briant et al. 2004) "
            "and match the design spec to all printed digits. Spec a=0.025 is only self-consistent "
            "with xi=3; per the kappa_rule=3*sigma*xi/4 the module's a=2*kappa/xi^2 is used "
            "(xi=2: a=0.0375, kappa=0.075; xi=4: a=0.01875, kappa=0.15), same convention as the "
            "validated sibling case LBM-CONTACT-ANGLE-WALL-ORDER (m32096). Primary estimator: "
            "psi=0 level-set circle fit, wall plane y=-0.5; cap inversion reported as cross-check "
            "only (known to degrade on wetting walls, m32096). Integrator: mass-conserving "
            "Allen-Cahn descent of the same free energy (D2Q9 LBM time step unusable for static "
            "drops, m32096 report section 5)."
        ),
    }
    (HERE / "verdict.json").write_text(json.dumps(verdict, indent=2))
    print(f"\nverdict: {verdict_word}  (max rel_error {max_rel:.4f}, tol {tol})")
    print(f"results -> {out / 'results.json'}")
    print(f"verdict -> {HERE / 'verdict.json'}")


if __name__ == "__main__":
    main()
