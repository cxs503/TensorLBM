"""MCMP verification surface (gap GAP-LBM-MCMP, p9148).

Machine-checkable acceptance gates for the two-component Shan-Chen
(pseudo-potential) model of this library
(:func:`tensorlbm.multiphase.collide_sc_two_component`):

  J1  Laplace law (static droplet):   |dp - sigma/R| / (sigma/R) < 3%
  J2  Static bubble equilibrium:      |R_eq - R_pred| / R_pred < 3%
  J3  Rayleigh-Taylor growth rate:    |sigma_sim - sigma_visc| / sigma_visc < 15%
  J4  Droplet volume conservation:    |V_end - V_init| / V_init < 1%
  J5  All criteria -> runs/ JSON

Everything here is a *measurement* wrapper over the existing solver kernels
(:mod:`tensorlbm.mcmp_verification` for the static droplet/bubble and
:mod:`tensorlbm.rayleigh_taylor` for the instability); no solver is modified.

Conventions (this library's, not the upstream inventories'):
* cross coupling ``G_12 < 0`` separates the components;
* linear pseudopotential ``psi(rho) = rho``;
* velocity-shift forcing; equilibrium pressure
  ``p = cs^2 (rho_1 + rho_2) + G_12 cs^2 psi_1 psi_2``;
* 2D Laplace law ``Delta p = sigma / R`` (3D sphere: ``2 sigma / R``).

A "bubble" in the two-component model is a droplet of the *second* component
(component-2 rich, light phase) inside a bath of the *first* component
(component-1 rich, heavy phase).  Because the pressure formula is symmetric in
``rho_1``/``rho_2``, the bubble satisfies the same Laplace law as the droplet
with the same sign: ``p_inside - p_outside = sigma / R``.  The equilibrium
radius is set by the total composition of the periodic box (the minority phase
must be large enough to form a connected region); the predicted radius is
``R_pred = sqrt((M_1 - rho_1^heavy n^2) / (pi (rho_1^light - rho_1^heavy)))``
with ``M_1`` the total component-1 mass of the box.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import torch

from .mcmp_verification import (
    CS2,
    Guardrail,
    init_static_droplet,
    measure_laplace,
    sc_mcmp_pressure,
    simulate_static_droplet,
)
from .rayleigh_taylor import (
    RTConfig,
    analytic_growth_rate,
    run_rayleigh_taylor,
    viscous_growth_rate,
)

__all__ = [
    "CS2",
    "Guardrail",
    "bubble_radius",
    "measure_bubble",
    "predict_bubble_radius",
    "droplet_mass",
    "verify_volume_conservation",
    "verify_laplace_law",
    "verify_bubble_equilibrium",
    "verify_rayleigh_taylor",
    "run_verification_surface",
    "J1_TOL",
    "J2_TOL",
    "J3_TOL",
    "J4_TOL",
]

# Pre-registered acceptance thresholds (fixed before any run; not tuned after).
J1_TOL = 0.03  # Laplace law: |dp - sigma/R| / (sigma/R) < 3%
J2_TOL = 0.03  # bubble equilibrium radius: |R_eq - R_pred| / R_pred < 3%
J3_TOL = 0.15  # RT growth rate vs viscous linear theory < 15%
J4_TOL = 0.01  # droplet volume conservation < 1%


# ---------------------------------------------------------------------------
# Bubble radius measurement (low -> high rho_1 crossing)
# ---------------------------------------------------------------------------


def bubble_radius(
    rho1: torch.Tensor,
    rho_av: float,
    *,
    n_rays: int = 4,
) -> dict[str, Any]:
    """Radius of a centred 2D bubble from the ``rho_1 = rho_av`` crossing.

    A bubble is a region of *low* ``rho_1`` (component-2 rich) inside a bath of
    *high* ``rho_1`` (component-1 rich).  Scans along ``n_rays`` from the centre
    and interpolates linearly at the first low->high crossing of ``rho_av``.

    Returns ``{"radius", "radius_spread", "crossings", "guardrails"}``; the
    radius is ``None`` (plus a guardrail code) when no crossing is found.
    """
    guardrails: list[Guardrail] = []
    ny, nx = rho1.shape
    if ny != nx:
        raise ValueError("bubble_radius expects a square field")
    n = ny
    c = n // 2
    scans = [
        [float(v) for v in rho1[c, c:]],  # +x
        [float(v) for v in torch.flip(rho1[c, : c + 1], dims=(0,))],  # -x
        [float(v) for v in rho1[c:, c]],  # +y
        [float(v) for v in torch.flip(rho1[: c + 1, c], dims=(0,))],  # -y
    ]
    crossings = 0
    radii: list[float] = []
    for ray in scans[:n_rays]:
        if not all(math.isfinite(v) for v in ray):
            guardrails.append(
                Guardrail("non_finite_field", "the density ray contains NaN/Inf: the run diverged")
            )
            return {"radius": None, "radius_spread": None, "crossings": 0, "guardrails": guardrails}
        if ray[0] >= rho_av:
            guardrails.append(
                Guardrail(
                    "centre_not_light",
                    f"rho1 at the centre is {ray[0]:.4f} >= rho_av {rho_av:.4f}: "
                    "no bubble to measure (the light phase dissolved)",
                )
            )
            break
        # first low->high crossing
        crossed = False
        for i in range(len(ray) - 1):
            if ray[i] < rho_av <= ray[i + 1]:
                r_in, r_out = ray[i], ray[i + 1]
                denom = r_out - r_in
                frac = 0.0 if abs(denom) < 1e-12 else (rho_av - r_in) / denom
                radii.append(i + min(max(frac, 0.0), 1.0))
                crossings += 1
                crossed = True
                break
        if not crossed:
            guardrails.append(
                Guardrail(
                    "no_crossing",
                    f"ray did not cross rho_av={rho_av:.4f}; bubble likely dissolved "
                    "orinto the periodic bath",
                )
            )
    if not radii:
        return {
            "radius": None,
            "radius_spread": None,
            "crossings": crossings,
            "guardrails": guardrails,
        }
    radius = sum(radii) / len(radii)
    spread = max(radii) - min(radii)
    if radius > 0.35 * n:
        guardrails.append(
            Guardrail(
                "periodic_image_risk",
                f"R={radius:.2f} exceeds 0.35*n={0.35 * n:.2f}; the bubble interacts "
                "with its periodic images",
            )
        )
    if spread > max(1.5, 0.05 * radius):
        guardrails.append(
            Guardrail(
                "anisotropic",
                f"ray radii spread {spread:.2f} > max(1.5, 5% of R={radius:.2f}): "
                "the interface is not circular",
            )
        )
    return {
        "radius": radius,
        "radius_spread": spread,
        "crossings": crossings,
        "guardrails": guardrails,
    }


def _box_mean(field: torch.Tensor, y0: int, x0: int, size: int) -> float:
    return float(field[y0 : y0 + size, x0 : x0 + size].mean())


def measure_bubble(run: dict[str, Any], *, box: int = 4) -> dict[str, Any]:
    """Measure ``Delta p``, ``R`` and ``sigma = Delta p R`` for one bubble run.

    The bubble (component-2 rich, light phase) sits at the centre; the bath
    (component-1 rich, heavy phase) at the corner.  ``Delta p`` is the
    centre-box minus corner-box mean of the equilibrium pressure
    (:func:`sc_mcmp_pressure`); ``R`` is the ``rho_1 = rho_av`` crossing.
    """
    rho1, rho2 = run["rho1"], run["rho2"]
    ny, nx = rho1.shape
    if not (bool(torch.isfinite(rho1).all()) and bool(torch.isfinite(rho2).all())):
        return {
            "G_12": run["G_12"],
            "n": ny,
            "radius_init": run["radius_init"],
            "steps_run": run["steps_run"],
            "converged": False,
            "u_max": run["u_max"],
            "p_centre": None,
            "p_corner": None,
            "dp": None,
            "radius": None,
            "radius_spread": None,
            "sigma": None,
            "rho1_light": None,
            "rho1_heavy": None,
            "rho2_light": None,
            "rho2_heavy": None,
            "guardrails": [
                dict(
                    Guardrail(
                        "non_finite_field",
                        f"density field is not finite after {run['steps_run']} steps: the run diverged",
                    )
                )
            ],
        }
    p = sc_mcmp_pressure(rho1, rho2, run["G_12"])
    c = ny // 2
    lo = c - box // 2
    p_centre = _box_mean(p, lo, lo, box)
    p_corner = _box_mean(p, 0, 0, box)
    rho1_light = _box_mean(rho1, lo, lo, box)
    rho1_heavy = _box_mean(rho1, 0, 0, box)
    rho2_light = _box_mean(rho2, lo, lo, box)
    rho2_heavy = _box_mean(rho2, 0, 0, box)
    rho_av = 0.5 * (rho1_light + rho1_heavy)
    rad = bubble_radius(rho1, rho_av)
    dp = p_centre - p_corner
    out: dict[str, Any] = {
        "G_12": run["G_12"],
        "n": ny,
        "radius_init": run["radius_init"],
        "steps_run": run["steps_run"],
        "converged": run["converged"],
        "u_max": run["u_max"],
        "p_centre": p_centre,
        "p_corner": p_corner,
        "dp": dp,
        "radius": rad["radius"],
        "radius_spread": rad["radius_spread"],
        "sigma": None if rad["radius"] is None else dp * rad["radius"],
        "rho1_light": rho1_light,
        "rho1_heavy": rho1_heavy,
        "rho2_light": rho2_light,
        "rho2_heavy": rho2_heavy,
        "density_ratio": rho1_heavy / rho1_light if rho1_light > 1e-12 else None,
        "guardrails": rad["guardrails"],
    }
    return out


# ---------------------------------------------------------------------------
# Equilibrium-radius prediction from the total composition
# ---------------------------------------------------------------------------


def predict_bubble_radius(
    n: int,
    rho1_light: float,
    rho1_heavy: float,
    *,
    mass1: float | None = None,
    radius_init: float | None = None,
) -> float:
    """Equilibrium radius of a 2D bubble from the box total composition.

    ``M_1 = rho_1^light pi R^2 + rho_1^heavy (n^2 - pi R^2)`` solves to
    ``R = sqrt((M_1 - rho_1^heavy n^2) / (pi (rho_1^light - rho_1^heavy)))``.
    ``mass1`` is the total component-1 mass of the box (default: computed from
    ``radius_init`` and the two bulk densities).
    """
    if mass1 is None:
        if radius_init is None:
            raise ValueError("need either mass1 or radius_init")
        mass1 = rho1_light * math.pi * radius_init**2 + rho1_heavy * (
            n**2 - math.pi * radius_init**2
        )
    denom = math.pi * (rho1_light - rho1_heavy)
    if abs(denom) < 1e-12:
        raise ValueError("rho1_light == rho1_heavy: no phase separation")
    arg = (mass1 - rho1_heavy * n**2) / denom
    if arg <= 0:
        raise ValueError(f"no positive bubble radius: M1={mass1:.3f} too small for the heavy bath")
    return math.sqrt(arg)


# ---------------------------------------------------------------------------
# Volume conservation (J4)
# ---------------------------------------------------------------------------


def droplet_mass(rho1: torch.Tensor) -> float:
    """Total component-1 mass (volume proxy) of a density field."""
    return float(rho1.sum())


def verify_volume_conservation(
    run: dict[str, Any],
    rho1_init: torch.Tensor,
    *,
    tol: float = J4_TOL,
) -> dict[str, Any]:
    """Check that the droplet/bubble volume is conserved over the run (J4).

    The periodic-box BGK collision + streaming is mass-conserving; the check
    quantifies the residual drift (should be at the float32 round-off level).
    """
    m_init = droplet_mass(rho1_init)
    m_end = droplet_mass(run["rho1"])
    rel_err = abs(m_end - m_init) / m_init if m_init > 0 else float("nan")
    return {
        "mass_init": m_init,
        "mass_end": m_end,
        "rel_err": rel_err,
        "pass": bool(rel_err < tol),
        "tol": tol,
    }


# ---------------------------------------------------------------------------
# Laplace law (J1)
# ---------------------------------------------------------------------------


def verify_laplace_law(
    *,
    G_12: float,
    n: int,
    radii: list[float],
    steps: int = 8000,
    tau1: float = 1.0,
    tau2: float = 1.0,
    tol: float = J1_TOL,
    device: torch.device | str = "cpu",
) -> dict[str, Any]:
    """Run static droplets at several radii and check ``Delta p = sigma / R``.

    ``sigma`` is the through-origin least-squares slope of ``Delta p`` vs
    ``1/R`` (single unknown); the per-case relative residual
    ``|Delta p_i - sigma / R_i| / (sigma / R_i)`` is the acceptance metric.
    """
    dev = torch.device(device)
    cases: list[dict[str, Any]] = []
    for r_init in radii:
        run = simulate_static_droplet(
            G_12=G_12,
            n=n,
            radius_init=r_init,
            steps=steps,
            tau1=tau1,
            tau2=tau2,
            device=dev,
        )
        case = measure_laplace(run)
        case["radius_init"] = r_init
        cases.append(case)
    # through-origin fit: sigma = sum(x y) / sum(x^2), x = 1/R
    xs = [1.0 / c["radius"] for c in cases if c["radius"] is not None and c["dp"] is not None]
    ys = [c["dp"] for c in cases if c["radius"] is not None and c["dp"] is not None]
    if len(xs) < 2:
        return {
            "G_12": G_12,
            "n": n,
            "pass": False,
            "cases": cases,
            "guardrails": [dict(Guardrail("insufficient_cases", "need >= 2 measurable radii"))],
        }
    sigma = sum(x * y for x, y in zip(xs, ys)) / sum(x * x for x in xs)
    per_case: list[dict[str, Any]] = []
    for c in cases:
        if c["radius"] is None or c["dp"] is None:
            per_case.append(
                {
                    "radius_init": c["radius_init"],
                    "radius": None,
                    "dp": None,
                    "rel_err": None,
                    "pass": False,
                }
            )
            continue
        ref = sigma / c["radius"]
        rel_err = abs(c["dp"] - ref) / ref if ref > 0 else float("nan")
        per_case.append(
            {
                "radius_init": c["radius_init"],
                "radius": c["radius"],
                "dp": c["dp"],
                "sigma_i": c["dp"] * c["radius"],
                "rel_err": rel_err,
                "pass": bool(rel_err < tol),
            }
        )
    max_rel_err = max(pc["rel_err"] for pc in per_case if pc["rel_err"] is not None)
    return {
        "G_12": G_12,
        "n": n,
        "radii": radii,
        "sigma": sigma,
        "per_case": per_case,
        "max_rel_err": max_rel_err,
        "pass": bool(max_rel_err < tol),
        "tol": tol,
    }


# ---------------------------------------------------------------------------
# Static bubble equilibrium (J2)
# ---------------------------------------------------------------------------


def verify_bubble_equilibrium(
    *,
    G_12: float,
    n: int,
    radii: list[float],
    steps: int = 8000,
    tau1: float = 1.0,
    tau2: float = 1.0,
    interface_width: float = 3.0,
    tol: float = J2_TOL,
    device: torch.device | str = "cpu",
) -> dict[str, Any]:
    """Run static bubbles and check the equilibrium radius vs the prediction.

    The bubble (component-2 rich, light phase) is initialised with the
    coexistence densities of :func:`~tensorlbm.mcmp_verification.estimate_coexistence`
    (planar slab, curvature-free).  The predicted equilibrium radius follows
    from the **actual** box total composition (``M_1`` of the initial field);
    the acceptance metric is ``|R_measured - R_pred| / R_pred``.
    """
    from .mcmp_verification import estimate_coexistence
    from .d2q9 import macroscopic

    dev = torch.device(device)
    co = estimate_coexistence(G_12=G_12, n=n, geometry="planar", steps=steps, device=dev)
    r1l, r1g = co["rho1_liq"], co["rho1_gas"]
    r2l, r2g = co["rho2_liq"], co["rho2_gas"]
    # bubble: light phase (component-2 rich) inside, heavy phase (component-1 rich) outside
    #   rho1_in = rho1_gas (light, low),  rho2_in = rho2_gas (light, high)
    #   rho1_out = rho1_liq (heavy, high), rho2_out = rho2_liq (heavy, low)
    cases: list[dict[str, Any]] = []
    for r_init in radii:
        f1_init, _ = init_static_droplet(
            n,
            r_init,
            r1g,
            r2g,
            r1l,
            r2l,
            interface_width=interface_width,
            device=dev,
        )
        rho1_init, _, _ = macroscopic(f1_init)
        m1_init = droplet_mass(rho1_init)
        run = simulate_static_droplet(
            G_12=G_12,
            n=n,
            radius_init=r_init,
            rho1_in=r1g,
            rho2_in=r2g,
            rho1_out=r1l,
            rho2_out=r2l,
            steps=steps,
            tau1=tau1,
            tau2=tau2,
            interface_width=interface_width,
            device=dev,
        )
        case = measure_bubble(run)
        case["radius_init"] = r_init
        case["mass1_init"] = m1_init
        # predicted equilibrium radius from the actual box total composition
        try:
            r_pred = predict_bubble_radius(n, r1g, r1l, mass1=m1_init)
        except ValueError as exc:
            r_pred = None
            case["guardrails"] = case["guardrails"] + [dict(Guardrail("no_prediction", str(exc)))]
        if case["radius"] is not None and r_pred is not None:
            rel_err = abs(case["radius"] - r_pred) / r_pred
            case["r_pred"] = r_pred
            case["rel_err"] = rel_err
            case["pass"] = bool(rel_err < tol)
        else:
            case["r_pred"] = r_pred
            case["rel_err"] = None
            case["pass"] = False
        cases.append(case)
    measurable = [c for c in cases if c["rel_err"] is not None]
    max_rel_err = max(c["rel_err"] for c in measurable) if measurable else None
    return {
        "G_12": G_12,
        "n": n,
        "radii": radii,
        "coexistence": {"rho1_liq": r1l, "rho1_gas": r1g, "rho2_liq": r2l, "rho2_gas": r2g},
        "cases": cases,
        "max_rel_err": max_rel_err,
        "pass": bool(max_rel_err is not None and max_rel_err < tol),
        "tol": tol,
    }


# ---------------------------------------------------------------------------
# Rayleigh-Taylor growth rate (J3)
# ---------------------------------------------------------------------------


def verify_rayleigh_taylor(
    *,
    lam: int = 64,
    layers: float = 8.0,
    g: float = 2.0e-4,
    atwood: float = 1.0 / 3.0,
    tau: float = 0.515,
    tau_phi: float = 0.501,
    n_steps: int = 2500,
    tol: float = J3_TOL,
    device: str = "cpu",
) -> dict[str, Any]:
    """Run one single-mode RT case and check the growth rate vs linear theory.

    The reference is the viscous linear growth rate
    ``sigma_visc = sqrt(A g k + nu^2 k^4) - nu k^2`` (Chandrasekhar 1961);
    the acceptance metric is ``|sigma_sim - sigma_visc| / sigma_visc``.
    """
    cfg = RTConfig(
        lam=lam,
        layers=layers,
        g=g,
        atwood=atwood,
        tau=tau,
        tau_phi=tau_phi,
        n_steps=n_steps,
        sample_every=5,
        a_lo_frac=0.01,
        a_hi_frac=0.05,
        stop_a_frac=10.0,
        seed_eigenmode=True,
        phase_scheme="bgk",
        device=device,
    )
    res = run_rayleigh_taylor(cfg)
    sigma_visc = res["sigma_viscous_theory"]
    rel_err = abs(res["sigma_sim"] - sigma_visc) / sigma_visc if sigma_visc > 0 else float("nan")
    return {
        "lam": lam,
        "layers": layers,
        "g": g,
        "atwood": atwood,
        "tau": tau,
        "nu": (tau - 0.5) / 3.0,
        "sigma_analytic": res["sigma_analytic"],
        "sigma_viscous": sigma_visc,
        "sigma_sim": res["sigma_sim"],
        "rel_err": rel_err,
        "rel_err_pct": 100.0 * rel_err,
        "fit_r2": res["fit_r2"],
        "steps_run": res["steps_run"],
        "pass": bool(rel_err < tol),
        "tol": tol,
    }


# ---------------------------------------------------------------------------
# Full surface runner (J5)
# ---------------------------------------------------------------------------


def run_verification_surface(
    *,
    out_dir: str | Path,
    G_12: float = -2.5,
    n: int = 64,
    radii: list[float] | None = None,
    bubble_radii: list[float] | None = None,
    steps: int = 8000,
    bubble_steps: int | None = None,
    rt_lam: int = 64,
    rt_steps: int = 2500,
    device: torch.device | str = "cpu",
) -> dict[str, Any]:
    """Run all five gates and write the machine-readable verdict to ``out_dir``.

    Returns the full result dict (also written as ``out_dir/verdict.json``).
    """
    from .d2q9 import macroscopic

    if radii is None:
        radii = [10.0, 14.0, 18.0]
    if bubble_radii is None:
        bubble_radii = radii
    if bubble_steps is None:
        bubble_steps = steps
    dev = torch.device(device)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    # J1 + J4: Laplace law and droplet volume conservation
    laplace = verify_laplace_law(G_12=G_12, n=n, radii=radii, steps=steps, device=dev)
    r_init = radii[0]
    f1_init, _ = init_static_droplet(
        n,
        r_init,
        0.92,
        0.08,
        0.14,
        0.86,
        device=dev,
    )
    rho1_init, _, _ = macroscopic(f1_init)
    run0 = simulate_static_droplet(
        G_12=G_12,
        n=n,
        radius_init=r_init,
        steps=steps,
        device=dev,
    )
    volume = verify_volume_conservation(run0, rho1_init)

    # J2: bubble equilibrium
    bubble = verify_bubble_equilibrium(
        G_12=G_12,
        n=n,
        radii=bubble_radii,
        steps=bubble_steps,
        device=dev,
    )

    # J3: Rayleigh-Taylor growth rate
    rt = verify_rayleigh_taylor(lam=rt_lam, n_steps=rt_steps, device=str(dev))

    verdict = {
        "case": "GAP-LBM-MCMP",
        "anchor": "p9148",
        "model": "two-component Shan-Chen (MCMP), linear psi, BGK, velocity-shift forcing",
        "gates": {
            "J1_laplace": {
                "value": laplace["max_rel_err"],
                "tol": J1_TOL,
                "pass": laplace["pass"],
                "detail": laplace,
            },
            "J2_bubble": {
                "value": bubble["max_rel_err"],
                "tol": J2_TOL,
                "pass": bubble["pass"],
                "detail": bubble,
            },
            "J3_rt": {"value": rt["rel_err"], "tol": J3_TOL, "pass": rt["pass"], "detail": rt},
            "J4_volume": {
                "value": volume["rel_err"],
                "tol": J4_TOL,
                "pass": volume["pass"],
                "detail": volume,
            },
        },
        "n_gates": 4,
        "env": {"torch": torch.__version__, "device": str(dev)},
    }
    verdict["n_all_pass"] = sum(
        1 for g in ("J1_laplace", "J2_bubble", "J3_rt", "J4_volume") if verdict["gates"][g]["pass"]
    )
    with (out / "verdict.json").open("w", encoding="utf-8") as fh:
        json.dump(verdict, fh, indent=2, sort_keys=True)
    return verdict
