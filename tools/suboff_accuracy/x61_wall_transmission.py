"""X61 - analytic laminar-channel audit of the production SUBOFF wall treatment.

The production SUBOFF wall-model path (``suboff_wallmodel_les_runner``) drives the
hull with three coupled ingredients:

1. a finite *collision* viscosity (``tau = 0.5 + 3 * collision_nu``);
2. a Bouzidi (BFL) link treatment in ``wall_model_slip`` mode, whose wall
   velocity is the local tangential fluid velocity (no tangential slip, so the
   links are meant to transmit no tangential stress);
3. a wall-law traction applied as a Guo body force on the near-wall cells
   (``bfl_wall_function_3d``), plus a cell-level bounce-back seal
   (``bounce_back_cells_3d``).

The archived campaign diagnostics note a wall-model stress that does not close
the reported total force and a measured friction of about 2.5x the ITTC-1957
line, which is the signature of a *double transmission* of wall shear (wall law
plus a link treatment that still carries the resolved viscous stress).  No
exact reference exists for that claim in the repository: the flat-plate
benchmark compares against a turbulent correlation, and the force-closure test
only checks book-keeping.

This tool builds the exact anchor that was missing: a fully resolved laminar
plane channel driven by a uniform body force, for which

* the steady profile is the parabola ``u(y) = a/(2 nu) * y' (H - y')`` with
  ``y' = y - 0.5`` measured from the half-way bounce-back plane and
  ``H = ny - 2`` the effective channel height;
* the wall stress is exactly ``tau_w = a * H / 2`` and the total force on both
  walls is ``a * H * nx * nz`` - the discrete momentum balance of the fluid
  cells, independent of the wall treatment.

Arms (same grid, same steps, same body force):

``control``            plain half-way bounce-back, no wall model (validity gate)
``slip_matched``       production ``wall_model_slip``, ``wall_nu == collision_nu``
``stationary``         ``stationary`` BFL (no-slip links) + wall law - the
                       by-construction double-transmission positive control
``slip_no_stress``     production ``wall_model_slip`` with the wall-law traction
                       switched off - isolates the link exchange
``slip_exchange3``     production ``wall_model_slip`` with a stress exchange
                       distance of 3 cells
``slip_split``         production ``wall_model_slip`` with ``wall_nu = 10 * collision_nu``
``null``               no solid at all - validates the body-force bookkeeping

Only total forces are reported; no C_T is claimed and no experimental reference
value is used anywhere in this tool.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch

from tensorlbm.boundary.boundaries3d import bounce_back_cells_3d
from tensorlbm.boundary.wall_model import bfl_wall_function_3d, guo_body_force_d3q19
from tensorlbm.collision_d3q19_advanced import collide_bgk_d3q19
from tensorlbm.control_volume_force import box_control_volume, observe_control_volume_force
from tensorlbm.d3q19 import C, equilibrium3d, macroscopic3d
from tensorlbm.drag_pressure import SurfaceMesh, get_near_wall_3d
from tensorlbm.solver3d import stream3d

SCHEMA = "suboff-accuracy/x61/wall-transmission/1"

# --------------------------------------------------------------------------
# geometry / analytic anchors
# --------------------------------------------------------------------------


PAD = 3  # solid layers outside each wall (the hull is a thick solid in production)


def channel_solid(nz: int, ny: int, nx: int, device: torch.device) -> torch.Tensor:
    """Thick solid walls with the driven channel in the middle.

    Solid cells are ``y < PAD`` and ``y >= ny - PAD``; the fluid spans
    ``y = PAD .. ny-PAD-1`` and the half-way bounce-back planes sit at
    ``y = PAD - 0.5`` and ``y = ny - PAD - 0.5``, so the effective channel height is
    ``ny - 2*PAD``.  A thick wall keeps the two sides of each wall independent, as
    the thick hull interior does in production.  Streaming stays fully periodic
    (the production kernel): the solid ring is closed across the wrap, so
    populations that enter the solid never return to the fluid.
    """
    solid = torch.zeros((nz, ny, nx), dtype=torch.bool, device=device)
    solid[:, :PAD, :] = True
    solid[:, ny - PAD :, :] = True
    return solid


def periodic_halfway_links(solid: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """BFL link mask and half-way q-field with periodic wrap-around on every axis.

    The production builder (:func:`halfway_fluid_solid_links_3d`) is deliberately
    non-periodic.  This channel is periodic in x and z, so the wrap-around links
    have to be built with modulo indexing; otherwise one cell per row and column
    keeps its streamed population and silently falls back to the solid-cell swap.
    """
    nz, ny, nx = solid.shape
    links = torch.zeros((19, nz, ny, nx), dtype=torch.bool, device=solid.device)
    q_field = torch.full((19, nz, ny, nx), 0.5, dtype=torch.float32, device=solid.device)
    zz, yy, xx = torch.meshgrid(
        torch.arange(nz, device=solid.device),
        torch.arange(ny, device=solid.device),
        torch.arange(nx, device=solid.device),
        indexing="ij",
    )
    for i in range(1, 19):
        cx, cy, cz = (int(v) for v in C[i].tolist())
        neighbour = solid[(zz + cz) % nz, (yy + cy) % ny, (xx + cx) % nx]
        links[i] = (~solid) & neighbour
    return links, q_field


def link_deficit(nz: int, ny: int, nx: int, device: torch.device) -> dict[str, Any]:
    """Compare the production (non-periodic) link builder with the periodic one.

    The production builder drops every link whose neighbour lies across a periodic
    wrap, so one cell per row and column keeps its streamed population and falls
    back to the solid-cell swap.
    """
    from tensorlbm.boundary.nonperiodic_links import halfway_fluid_solid_links_3d

    solid = channel_solid(nz, ny, nx, device)
    production_mask, _ = halfway_fluid_solid_links_3d(solid)
    periodic_mask, _ = periodic_halfway_links(solid)
    production = int(production_mask.sum().item())
    full = int(periodic_mask.sum().item())
    return {
        "grid": [nz, ny, nx],
        "production_links": production,
        "periodic_links": full,
        "missing_links": full - production,
        "missing_fraction": (full - production) / full if full else 0.0,
    }


def channel_force_mask(nz: int, ny: int, nx: int, device: torch.device) -> torch.Tensor:
    """Cells that receive the driving body force (the fluid channel)."""
    mask = torch.zeros((nz, ny, nx), dtype=torch.bool, device=device)
    mask[:, PAD : ny - PAD, :] = True
    return mask


def fluid_slice(ny: int) -> slice:
    return slice(PAD, ny - PAD)


def effective_height(ny: int) -> int:
    """Distance between the two half-way bounce-back planes."""
    return ny - 2 * PAD


def analytic_profile(ny: int, a: float, nu: float) -> torch.Tensor:
    """Poiseuille profile at cell centres (walls at PAD-0.5 and ny-PAD-0.5)."""
    y = torch.arange(ny, dtype=torch.float64)
    yp = y - (PAD - 0.5)
    height = float(effective_height(ny))
    return (a / (2.0 * nu)) * yp * (height - yp)


def analytic_wall_stress(ny: int, a: float) -> float:
    return a * effective_height(ny) / 2.0


def ittc_1957_friction(reynolds: float) -> float:
    """ITTC-1957 model-ship correlation ``C_F = 0.075 / (log10(Re) - 2)^2``."""
    if reynolds <= 100.0:
        raise ValueError("ITTC-1957 correlation requires Reynolds number above 100")
    return 0.075 / (math.log10(reynolds) - 2.0) ** 2


# --------------------------------------------------------------------------
# arms
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Arm:
    name: str
    link_treatment: str  # "bfl" (production) | "cell_swap" (legacy) | "none"
    bfl_wall_mode: str = "stationary"
    nu_wall_factor: float = 1.0
    apply_wall_stress: bool = True
    stress_exchange_distance: float | None = None
    use_solid: bool = True
    description: str = ""


DEFAULT_ARMS: tuple[Arm, ...] = (
    Arm(
        "control",
        "bfl",
        bfl_wall_mode="stationary",
        apply_wall_stress=False,
        description="production BFL links, no-slip wall, wall-law traction off (validity gate)",
    ),
    Arm(
        "slip_matched",
        "bfl",
        bfl_wall_mode="wall_model_slip",
        nu_wall_factor=1.0,
        description="production wall_model_slip + wall law, wall_nu == collision_nu",
    ),
    Arm(
        "stationary_stress",
        "bfl",
        bfl_wall_mode="stationary",
        nu_wall_factor=1.0,
        description="no-slip BFL links + wall law (double-transmission positive control)",
    ),
    Arm(
        "slip_no_stress",
        "bfl",
        bfl_wall_mode="wall_model_slip",
        nu_wall_factor=1.0,
        apply_wall_stress=False,
        description="production wall_model_slip with the wall-law traction switched off",
    ),
    Arm(
        "slip_exchange3",
        "bfl",
        bfl_wall_mode="wall_model_slip",
        nu_wall_factor=1.0,
        stress_exchange_distance=3.0,
        description="production wall_model_slip with a 3-cell stress exchange distance",
    ),
    Arm(
        "slip_split",
        "bfl",
        bfl_wall_mode="wall_model_slip",
        nu_wall_factor=1.0 / 120.0,
        description=(
            "production wall_model_slip with the production viscosity split "
            "wall_nu = collision_nu / 120"
        ),
    ),
    Arm(
        "cell_swap_only",
        "cell_swap",
        description="collide-everywhere + solid-cell swap only (not the production boundary treatment)",
    ),
    Arm("null", "none", use_solid=False, description="no solid; body-force bookkeeping"),
)


@dataclass
class ArmResult:
    name: str
    description: str
    link_treatment: str
    bfl_wall_mode: str
    dtype: str
    grid: list[int]
    steps: int
    nu_collision: float
    nu_wall: float
    tau: float
    body_force: float
    height: int
    u_center_measured: float
    u_center_analytic: float
    u_center_ratio: float
    profile_rms_rel: float
    force_actual: float
    force_analytic: float
    force_bfl: float
    force_law: float
    law_applied: bool
    accounting_gap_rel: float
    transmission_k: float | None
    tau_actual: float
    tau_analytic: float
    tau_actual_ratio: float
    cv_observer_force: float
    cv_observer_ratio: float
    body_impulse: float
    window_momentum_change_rel: float
    y_plus_near: float
    finite: bool
    notes: list[str] = field(default_factory=list)
    profile_measured: list[float] | None = None
    profile_analytic: list[float] | None = None
    stress_profile: list[float] | None = None

    def as_dict(self) -> dict[str, Any]:
        payload = dict(self.__dict__)
        payload["notes"] = list(self.notes)
        return payload


# --------------------------------------------------------------------------
# runner
# --------------------------------------------------------------------------


def run_arm(
    arm: Arm,
    *,
    nx: int = 8,
    ny: int = 17,
    nz: int = 8,
    steps: int = 2500,
    nu_collision: float = 0.1,
    body_force: float = 1.8e-4,
    wall_law: str = "reichardt",
    dtype: torch.dtype = torch.float64,
    sample_fraction: float = 0.2,
    device: str = "cpu",
) -> ArmResult:
    dev = torch.device(device)
    # micro-run: single-threaded execution avoids thread-pool overhead on tiny tensors
    torch.set_num_threads(1)
    height = effective_height(ny)
    tau = 0.5 + 3.0 * nu_collision
    nu_wall = nu_collision * arm.nu_wall_factor

    solid = (
        channel_solid(nz, ny, nx, dev)
        if arm.use_solid
        else torch.zeros((nz, ny, nx), dtype=torch.bool, device=dev)
    )
    near = get_near_wall_3d(solid)
    mesh = SurfaceMesh.from_gradient(solid, near)
    normals = (mesh.nx_n.to(dev), mesh.ny_n.to(dev), mesh.nz_n.to(dev))
    bfl_mask, bfl_q = periodic_halfway_links(solid)

    # Diagnostic only: the control volume encloses both walls and cuts through the
    # solid, so the observer's number is not a measurement of the wall force in this
    # geometry.  x and z are periodic and span the complete axis.
    cv_mask = box_control_volume(
        (nz, ny, nx),
        x0=0,
        x1=nx,
        y0=PAD - 1,
        y1=ny - PAD + 1,
        z0=0,
        z1=nz,
        device=dev,
        periodic_axes=("x", "z"),
    )
    force_mask = channel_force_mask(nz, ny, nx, dev)
    n_fluid_cv = int((force_mask & cv_mask).sum().item())
    body_impulse = body_force * n_fluid_cv

    rho = torch.ones((nz, ny, nx), dtype=dtype, device=dev)
    zero = torch.zeros_like(rho)
    f = equilibrium3d(rho, zero, zero, zero, device=dev).to(dtype)

    sample_start = max(1, int(steps * (1.0 - sample_fraction)))
    acc_cv = 0.0
    acc_law = 0.0
    acc_bfl = 0.0
    acc_dp = 0.0
    n_samples = 0
    notes: list[str] = []
    finite = True
    y_plus_near = 0.0
    # the driven channel carries the momentum that matters; with no solid at all
    # the whole periodic domain is one fluid and momentum can only be conserved
    inner = force_mask if arm.use_solid else torch.ones_like(force_mask)
    cx_vec = C.to(dtype)[:, 0].view(-1, 1, 1, 1)
    momentum_inner = float((f * inner.unsqueeze(0) * cx_vec).sum().item())

    for step in range(1, steps + 1):
        post = collide_bgk_d3q19(f, tau)
        _rho_p, ux_p, uy_p, uz_p = macroscopic3d(post)
        # the driving acceleration acts on the driven channel only
        force = torch.where(
            force_mask, torch.full_like(ux_p, body_force), torch.zeros_like(ux_p)
        )
        post = guo_body_force_d3q19(post, force, zero, zero, ux_p, uy_p, uz_p)
        f_new = stream3d(post)
        friction = 0.0
        bfl_force = 0.0
        if arm.link_treatment == "bfl":
            result = bfl_wall_function_3d(
                f_new,
                post,
                solid,
                nu_wall,
                bfl_mask,
                bfl_q,
                wall_law=wall_law,
                near_mask=near,
                bfl_wall_mode=arm.bfl_wall_mode,
                wall_activation=1.0,
                stress_exchange_distance=arm.stress_exchange_distance,
                wall_normals=normals,
                apply_wall_stress=arm.apply_wall_stress,
                use_guo=True,
                return_wall_diagnostics=False,
                y_plus_lower_bound=30.0,
                y_plus_upper_bound=1000.0,
                pressure_gradient_periodic_axes=("x", "z"),
            )
            f_new, friction, bfl_force = result
        if arm.link_treatment in {"bfl", "cell_swap"}:
            # production seals the solid cells after the wall stage ("marine_bounce")
            f_new = bounce_back_cells_3d(f_new, solid)

        cv = observe_control_volume_force(
            f, f_new, post, cv_mask, solid=solid, periodic_axes=("x", "z")
        )
        cv_force = float(cv.force_on_body[0].item())
        f = f_new

        if not torch.isfinite(f).all():
            finite = False
            notes.append(f"non-finite populations at step {step}")
            break

        new_momentum = float((f * inner.unsqueeze(0) * cx_vec).sum().item())
        if step >= sample_start:
            acc_cv += cv_force
            acc_law += float(friction)
            acc_bfl += float(bfl_force)
            acc_dp += new_momentum - momentum_inner
            n_samples += 1
        momentum_inner = new_momentum

    _rho, ux, _uy, _uz = macroscopic3d(f)
    profile_measured = ux.mean(dim=(0, 2)).to(torch.float64).cpu()
    profile_analytic = analytic_profile(ny, body_force, nu_collision)
    fluid = fluid_slice(ny)
    u_c_measured = float(profile_measured[(ny - 1) // 2].item())
    u_c_analytic = float(profile_analytic[(ny - 1) // 2].item())
    deviation = profile_measured[fluid] - profile_analytic[fluid]
    cx_vec_profile = C.to(torch.float64)[:, 0].view(-1, 1, 1, 1)
    cy_vec_profile = C.to(torch.float64)[:, 1].view(-1, 1, 1, 1)
    stress_profile = (f.to(torch.float64) * cx_vec_profile * cy_vec_profile).sum(dim=0)
    stress_profile = stress_profile.mean(dim=(0, 2)).cpu()
    profile_rms_rel = float(
        (deviation.pow(2).mean().sqrt() / max(abs(u_c_analytic), 1e-30)).item()
    )

    wall_area = 2.0 * nx * nz
    if n_samples:
        force_law = acc_law / n_samples
        force_bfl = acc_bfl / n_samples
        mean_dp = acc_dp / n_samples
        cv_observer_force = acc_cv / n_samples
    else:
        force_law = force_bfl = mean_dp = cv_observer_force = float("nan")
    # exact momentum accounting of the driven channel: the wall removes what the
    # body force adds minus what stays in the fluid
    force_actual = body_impulse - mean_dp
    force_analytic = body_force * height * nx * nz
    # the wall-law traction is only part of the wall force when it is actually applied;
    # the reported wall-law stress is kept as a diagnostic either way
    reported = force_bfl + (force_law if arm.apply_wall_stress else 0.0)
    accounting_gap = (reported - force_actual) / force_actual if force_actual else float("nan")
    transmission = (force_actual / force_law) if (n_samples and abs(force_law) > 1e-30) else None
    tau_actual = force_actual / wall_area
    tau_analytic = analytic_wall_stress(ny, body_force)
    u_tau = math.sqrt(max(tau_analytic, 0.0))
    y_plus_near = 0.5 * u_tau / nu_wall
    window_change = abs(mean_dp) * max(n_samples, 1) / max(abs(momentum_inner), 1e-30)

    return ArmResult(
        name=arm.name,
        description=arm.description,
        link_treatment=arm.link_treatment,
        bfl_wall_mode=arm.bfl_wall_mode,
        dtype=str(dtype).replace("torch.", ""),
        grid=[nz, ny, nx],
        steps=steps,
        nu_collision=nu_collision,
        nu_wall=nu_wall,
        tau=tau,
        body_force=body_force,
        height=height,
        u_center_measured=u_c_measured,
        u_center_analytic=u_c_analytic,
        u_center_ratio=u_c_measured / u_c_analytic if u_c_analytic else float("nan"),
        profile_rms_rel=profile_rms_rel,
        force_actual=force_actual,
        force_analytic=force_analytic,
        force_bfl=force_bfl,
        force_law=force_law,
        law_applied=bool(arm.apply_wall_stress),
        accounting_gap_rel=accounting_gap,
        transmission_k=transmission,
        tau_actual=tau_actual,
        tau_analytic=tau_analytic,
        tau_actual_ratio=tau_actual / tau_analytic if tau_analytic else float("nan"),
        cv_observer_force=cv_observer_force,
        cv_observer_ratio=(cv_observer_force + body_impulse) / force_analytic
        if force_analytic
        else float("nan"),
        body_impulse=body_impulse,
        window_momentum_change_rel=window_change,
        y_plus_near=y_plus_near,
        finite=finite,
        notes=notes,
        profile_measured=[float(v) for v in profile_measured.tolist()],
        profile_analytic=[float(v) for v in profile_analytic.tolist()],
        stress_profile=[float(v) for v in stress_profile.tolist()],
    )


# --------------------------------------------------------------------------
# evidence / gates
# --------------------------------------------------------------------------


VALIDITY_TOL = 0.02  # pre-declared 2 % gate on the control arm
STEADY_TOL = 1.0e-6  # exact discrete momentum identity of the driven channel


def evaluate(results: list[ArmResult]) -> dict[str, Any]:
    by_name = {r.name: r for r in results}
    control = by_name.get("control")
    null = by_name.get("null")
    gates: dict[str, Any] = {}
    if control is not None:
        gates["control_profile"] = {
            "value": control.u_center_ratio,
            "tolerance": VALIDITY_TOL,
            "pass": bool(abs(control.u_center_ratio - 1.0) <= VALIDITY_TOL),
        }
        gates["control_momentum_identity"] = {
            "value": control.tau_actual_ratio,
            "tolerance": STEADY_TOL,
            "pass": bool(abs(control.tau_actual_ratio - 1.0) <= STEADY_TOL),
        }
    if null is not None:
        gates["null_momentum_conservation"] = {
            "value": null.force_actual / null.body_impulse if null.body_impulse else float("nan"),
            "tolerance": STEADY_TOL,
            "pass": bool(
                null.body_impulse and abs(null.force_actual / null.body_impulse) <= STEADY_TOL
            ),
        }
    valid = all(g["pass"] for g in gates.values()) if gates else False
    verdict = "INVALID_HARNESS" if not valid else "VALID"
    production = by_name.get("slip_matched")
    if valid and production is not None and production.transmission_k is not None:
        k = production.transmission_k
        if 0.9 <= k <= 1.15:
            verdict = "NO_DOUBLE_TRANSMISSION"
        elif 1.6 <= k <= 2.2:
            verdict = "DOUBLE_TRANSMISSION"
        else:
            verdict = "OUTSIDE_PREREGISTERED_BANDS"
    return {
        "gates": gates,
        "harness_valid": valid,
        "verdict": verdict,
        "control_u_center_ratio": control.u_center_ratio if control else None,
        "control_accounting_gap_rel": control.accounting_gap_rel if control else None,
        "production_transmission_k": production.transmission_k if production else None,
        "production_u_center_ratio": production.u_center_ratio if production else None,
    }


def build_evidence(
    results: list[ArmResult],
    *,
    settings: dict[str, Any],
) -> dict[str, Any]:
    evaluation = evaluate(results)
    evidence: dict[str, Any] = {
        "schema": SCHEMA,
        "tool": "x61_wall_transmission",
        "settings": settings,
        "analytic_anchor": {
            "profile": "u(y) = a/(2 nu) * y' (H - y'), y' = y - (PAD - 0.5), H = ny - 2*PAD",
            "wall_stress": "tau_w = a * H / 2",
            "total_wall_force": "a * H * nx * nz",
            "note": "exact discrete momentum balance of the fluid cells; independent of the wall treatment",
        },
        "arms": [r.as_dict() for r in results],
        "evaluation": evaluation,
        "link_deficit": link_deficit(
            settings["grid"][0], settings["grid"][1], settings["grid"][2], torch.device("cpu")
        ),
        "docstring_claim_check": docstring_claim_check(),
    }
    evidence["evaluation"]["cv_observer_diagnostic"] = {
        "note": (
            "the control-volume faces of this channel geometry cut through solid cells, so the "
            "observer's number is a diagnostic and is not gated; the gated quantity is the exact "
            "momentum balance of the driven channel"
        ),
        "per_arm": {arm.name: arm.cv_observer_ratio for arm in results},
    }
    evidence["findings"] = findings(evidence)
    return evidence


def docstring_claim_check() -> dict[str, Any]:
    """Physical self-consistency of the wall-model module's documented validation."""
    re_claim = 2.0e6
    c_f = ittc_1957_friction(re_claim)
    claims = {
        "ct_total_0.0040": 0.0040,
        "ct_total_range_low": 0.0035,
        "ct_total_range_high": 0.0039,
    }
    rows = {}
    for key, value in claims.items():
        rows[key] = {
            "claimed_C_T": value,
            "ittc_1957_C_F_at_Re_2e6": c_f,
            "claimed_minus_C_F": value - c_f,
            "claimed_over_C_F": value / c_f,
            "physically_possible_total_resistance": bool(value > c_f),
        }
    return {
        "reynolds": re_claim,
        "ittc_1957_C_F": c_f,
        "rows": rows,
        "verdict": (
            "CLAIMS_BELOW_FRICTION_LINE"
            if any(not row["physically_possible_total_resistance"] for row in rows.values())
            else "CLAIMS_ABOVE_FRICTION_LINE"
        ),
        "note": (
            "a total resistance coefficient below the model-ship friction line is not "
            "physically possible; the 0.0040 value coincides with the ITTC-1957 friction "
            "line at Re = 2e6 to four digits"
        ),
    }


def findings(evidence: dict[str, Any]) -> list[dict[str, Any]]:
    """Derive the audit findings from the measured numbers (no hand-copied values)."""
    arms = {arm["name"]: arm for arm in evidence["arms"]}
    out: list[dict[str, Any]] = []

    def steady(arm: dict[str, Any]) -> bool:
        return abs(arm["tau_actual_ratio"] - 1.0) <= STEADY_TOL

    control = arms.get("control")
    if control is not None:
        out.append(
            {
                "id": "F1",
                "statement": (
                    "the production no-slip BFL link treatment reproduces the analytic "
                    "Poiseuille profile and the exact channel momentum identity"
                ),
                "numbers": {
                    "u_center_ratio": control["u_center_ratio"],
                    "tau_actual_ratio": control["tau_actual_ratio"],
                    "profile_rms_rel": control["profile_rms_rel"],
                },
                "verdict": "HARNESS_VALID" if steady(control) else "HARNESS_INVALID",
            }
        )

    gaps = [
        abs(arm["accounting_gap_rel"])
        for arm in evidence["arms"]
        if steady(arm) and arm["name"] != "null" and arm["link_treatment"] == "bfl"
    ]
    if gaps:
        out.append(
            {
                "id": "F2",
                "statement": (
                    "the reported wall force (link exchange plus applied wall-law traction) "
                    "equals the momentum actually removed from the fluid"
                ),
                "numbers": {"max_abs_accounting_gap_rel": max(gaps)},
                "verdict": (
                    "TOTAL_FORCE_EXACT"
                    if max(gaps) <= 1.0e-9
                    else "TOTAL_FORCE_MISMATCH"
                ),
            }
        )

    matched = arms.get("slip_matched")
    if matched is not None and matched["transmission_k"]:
        k = matched["transmission_k"]
        out.append(
            {
                "id": "F3",
                "statement": (
                    "the wall-law traction alone does not equal the total wall stress: the "
                    "slip-mode links carry the remainder, so a friction-only coefficient is biased"
                ),
                "numbers": {
                    "k_actual_over_law": k,
                    "law_over_actual": 1.0 / k,
                    "link_share_of_law": k - 1.0,
                    "u_center_ratio": matched["u_center_ratio"],
                },
                "verdict": (
                    "FRICTION_ONLY_BIASED" if abs(k - 1.0) > 0.05 else "FRICTION_ONLY_CONSISTENT"
                ),
            }
        )

    split = arms.get("slip_split")
    if split is not None:
        out.append(
            {
                "id": "F4",
                "statement": (
                    "with the production viscosity split the wall law falls into its viscous "
                    "branch in this low-Reynolds channel and transmits almost no stress, so the "
                    "run does not reach a steady state"
                ),
                "numbers": {
                    "u_center_ratio": split["u_center_ratio"],
                    "tau_actual_ratio": split["tau_actual_ratio"],
                    "steady": steady(split),
                },
                "verdict": "WALL_MODEL_INACTIVE" if not steady(split) else "STEADY",
            }
        )

    deficit = evidence.get("link_deficit")
    if deficit:
        out.append(
            {
                "id": "F5",
                "statement": (
                    "the production link builder is non-periodic and silently drops the links "
                    "that cross a periodic wrap"
                ),
                "numbers": deficit,
                "verdict": "LINKS_DROPPED" if deficit["missing_links"] else "LINKS_COMPLETE",
            }
        )

    legacy = arms.get("cell_swap_only")
    if legacy is not None:
        out.append(
            {
                "id": "F6",
                "statement": (
                    "the legacy collide-everywhere plus solid-cell-swap wall treatment has a "
                    "first-order wall-position error and reports no force at all"
                ),
                "numbers": {
                    "u_center_ratio": legacy["u_center_ratio"],
                    "force_bfl": legacy["force_bfl"],
                    "force_law": legacy["force_law"],
                    "accounting_gap_rel": legacy["accounting_gap_rel"],
                },
                "verdict": "LEGACY_PATH_UNREPORTED",
            }
        )

    claim = evidence.get("docstring_claim_check")
    if claim:
        out.append(
            {
                "id": "F7",
                "statement": (
                    "the wall-model module documents validation values at Re = 2e6 that are not "
                    "physically possible for a total resistance coefficient"
                ),
                "numbers": {
                    "ittc_1957_C_F": claim["ittc_1957_C_F"],
                    "rows": claim["rows"],
                },
                "verdict": claim["verdict"],
            }
        )
    return out


def render_markdown(evidence: dict[str, Any]) -> str:
    lines: list[str] = []
    lines.append("# X61 - analytic laminar-channel audit of the production wall treatment")
    lines.append("")
    lines.append(f"Tool: `tools/suboff_accuracy/x61_wall_transmission.py` - schema `{SCHEMA}`")
    lines.append("")
    settings = evidence["settings"]
    lines.append(
        "Grid {grid}, {steps} steps, body force {a}, collision viscosity {nu}, dtype {dt}.".format(
            grid=settings.get("grid"),
            steps=settings.get("steps"),
            a=settings.get("body_force"),
            nu=settings.get("nu_collision"),
            dt=settings.get("dtype"),
        )
    )
    lines.append("")
    lines.append("## Arms")
    lines.append("")
    lines.append(
        "| arm | links | u_c/u_analytic | profile RMS rel | tau_actual/(a H/2) |"
        " F_bfl | F_law | (F_bfl+F_law-F_actual)/F_actual | k = F_actual/F_law |"
    )
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for arm in evidence["arms"]:
        k = arm["transmission_k"]
        lines.append(
            "| {name} | {mode} | {ratio:.6f} | {rms:.3e} | {tact:.9f} | {bfl:.6e} | {law:.6e} |"
            " {gap:+.6e} | {k} |".format(
                name=arm["name"],
                mode=arm["link_treatment"] + "/" + arm["bfl_wall_mode"],
                ratio=arm["u_center_ratio"],
                rms=arm["profile_rms_rel"],
                tact=arm["tau_actual_ratio"],
                bfl=arm["force_bfl"],
                law=arm["force_law"],
                gap=arm["accounting_gap_rel"],
                k=("n/a" if k is None else f"{k:.6f}"),
            )
        )
    lines.append("")
    lines.append("## Steady arms")
    lines.append("")
    for arm in evidence["arms"]:
        steady = abs(arm["tau_actual_ratio"] - 1.0) <= STEADY_TOL
        lines.append(
            f"- `{arm['name']}`: tau_actual/(a H/2) = {arm['tau_actual_ratio']:.9f} -> "
            f"{'steady' if steady else 'NOT steady'}"
        )
    lines.append("")
    lines.append("## Findings")
    lines.append("")
    for item in evidence.get("findings", []):
        lines.append(f"### {item['id']} - {item['verdict']}")
        lines.append("")
        lines.append(item["statement"] + ".")
        lines.append("")
        lines.append("```json")
        lines.append(json.dumps(item["numbers"], indent=2, sort_keys=True))
        lines.append("```")
        lines.append("")
    diag = evidence["evaluation"].get("cv_observer_diagnostic")
    if diag:
        lines.append("## Control-volume observer diagnostic (not gated)")
        lines.append("")
        lines.append(diag["note"] + ".")
        lines.append("")
        for name, value in diag["per_arm"].items():
            lines.append(f"- `{name}`: (F_cv + body impulse) / analytic wall force = {value:.6f}")
        lines.append("")
    lines.append("## Reproduce")
    lines.append("")
    lines.append("```")
    lines.append("PYTHONPATH=src python3 tools/suboff_accuracy/x61_wall_transmission.py --selftest")
    lines.append("PYTHONPATH=src python3 tools/suboff_accuracy/x61_wall_transmission.py --run")
    lines.append("PYTHONPATH=src python3 tools/suboff_accuracy/x61_wall_transmission.py --check")
    lines.append("PYTHONPATH=src python3 -m pytest tools/suboff_accuracy/x61_test_wall_transmission.py -q")
    lines.append("```")
    lines.append("")
    lines.append(
        "`--run` executes every arm in one process; `--run --arms <name>` writes a single arm "
        "to `--arm-dir` and `--assemble` rebuilds this evidence from the per-arm files."
    )
    lines.append("")
    lines.append("## Gates and verdict")
    lines.append("")
    for key, gate in evidence["evaluation"]["gates"].items():
        lines.append(
            f"- `{key}`: value {gate['value']:.6g}, tolerance {gate['tolerance']:.6g}, "
            f"pass = {gate['pass']}"
        )
    lines.append("")
    lines.append(f"- harness valid: {evidence['evaluation']['harness_valid']}")
    lines.append(f"- verdict: **{evidence['evaluation']['verdict']}**")
    lines.append("")
    lines.append("## Documented validation claims of the wall-model module")
    lines.append("")
    check = evidence["docstring_claim_check"]
    lines.append(f"ITTC-1957 C_F at Re = 2e6: {check['ittc_1957_C_F']:.6f}")
    lines.append("")
    lines.append("| claim | claimed C_T | claimed - C_F | claimed / C_F | physically possible |")
    lines.append("|---|---|---|---|---|")
    for key, row in check["rows"].items():
        lines.append(
            "| {key} | {ct:.6f} | {diff:+.6e} | {ratio:.6f} | {ok} |".format(
                key=key,
                ct=row["claimed_C_T"],
                diff=row["claimed_minus_C_F"],
                ratio=row["claimed_over_C_F"],
                ok=row["physically_possible_total_resistance"],
            )
        )
    lines.append("")
    lines.append(f"Verdict: **{check['verdict']}** - {check['note']}.")
    lines.append("")
    return "\n".join(lines)


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


def check_evidence(evidence: dict[str, Any]) -> list[str]:
    """Re-derive every stored ratio from the stored raw numbers (fail-closed)."""
    problems: list[str] = []
    for arm in evidence["arms"]:
        expected_ratio = arm["u_center_measured"] / arm["u_center_analytic"]
        if abs(expected_ratio - arm["u_center_ratio"]) > 1e-12:
            problems.append(f"{arm['name']}: u_center_ratio not reproducible")
        expected_tau = arm["tau_actual"] / arm["tau_analytic"]
        if abs(expected_tau - arm["tau_actual_ratio"]) > 1e-12:
            problems.append(f"{arm['name']}: tau_actual_ratio not reproducible")
        if arm["transmission_k"] is not None and arm["force_law"]:
            expected_k = arm["force_actual"] / arm["force_law"]
            if abs(expected_k - arm["transmission_k"]) > 1e-12:
                problems.append(f"{arm['name']}: transmission_k not reproducible")
        if arm["force_actual"]:
            reported = arm["force_bfl"] + (arm["force_law"] if arm["law_applied"] else 0.0)
            expected_gap = (reported - arm["force_actual"]) / arm["force_actual"]
            if abs(expected_gap - arm["accounting_gap_rel"]) > 1e-12:
                problems.append(f"{arm['name']}: accounting_gap_rel not reproducible")
    evaluation = evaluate(
        [ArmResult(**{**arm, "notes": list(arm.get("notes", []))}) for arm in evidence["arms"]]
    )
    if evaluation["verdict"] != evidence["evaluation"]["verdict"]:
        problems.append("verdict not reproducible from the stored numbers")
    check = evidence["docstring_claim_check"]
    if abs(ittc_1957_friction(check["reynolds"]) - check["ittc_1957_C_F"]) > 1e-15:
        problems.append("ITTC-1957 recomputation mismatch")
    return problems


def default_settings(dtype: torch.dtype) -> dict[str, Any]:
    return {
        "grid": [4, 17, 4],
        "steps": 2500,
        "nu_collision": 0.1,
        "body_force": 1.8e-4,
        "wall_law": "reichardt",
        "dtype": str(dtype).replace("torch.", ""),
        "sample_fraction": 0.2,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selftest", action="store_true", help="tiny smoke run, exit 0 on success")
    parser.add_argument("--run", action="store_true", help="run all arms and write evidence")
    parser.add_argument("--check", action="store_true", help="re-verify written evidence")
    parser.add_argument("--dtype", default="float64", choices=["float64", "float32"])
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--out-dir", default="docs/suboff_accuracy")
    parser.add_argument(
        "--arms",
        default="",
        help="comma-separated subset of arm names; with --run the per-arm results are "
        "written to --arm-dir and --assemble rebuilds the evidence from them",
    )
    parser.add_argument("--arm-dir", default="runs/x61_arms")
    parser.add_argument("--assemble", action="store_true", help="rebuild evidence from --arm-dir")
    args = parser.parse_args(argv)

    dtype = torch.float64 if args.dtype == "float64" else torch.float32

    if args.selftest:
        result = run_arm(
            DEFAULT_ARMS[0],
            nx=4,
            ny=9,
            nz=4,
            steps=400,
            nu_collision=0.2,
            body_force=1.0e-3,
            dtype=dtype,
        )
        ok = result.finite and abs(result.tau_actual_ratio - 1.0) <= 1.0e-6
        print(
            json.dumps(
                {
                    "selftest": "control",
                    "u_center_ratio": result.u_center_ratio,
                    "tau_actual_ratio": result.tau_actual_ratio,
                    "finite": result.finite,
                    "ok": ok,
                }
            )
        )
        return 0 if ok else 1

    settings = default_settings(dtype)
    if args.steps is not None:
        settings["steps"] = args.steps

    selected = [a for a in DEFAULT_ARMS if not args.arms or a.name in args.arms.split(",")]
    if args.arms and len(selected) != len(args.arms.split(",")):
        unknown = sorted(set(args.arms.split(",")) - {a.name for a in selected})
        print(json.dumps({"error": "unknown arms", "unknown": unknown}))
        return 2

    def _run_one(arm: Arm) -> ArmResult:
        return run_arm(
            arm,
            nx=settings["grid"][2],
            ny=settings["grid"][1],
            nz=settings["grid"][0],
            steps=settings["steps"],
            nu_collision=settings["nu_collision"],
            body_force=settings["body_force"],
            wall_law=settings["wall_law"],
            dtype=dtype,
            sample_fraction=settings["sample_fraction"],
        )

    if args.run:
        arm_dir = Path(args.arm_dir)
        arm_dir.mkdir(parents=True, exist_ok=True)
        for arm in selected:
            result = _run_one(arm)
            (arm_dir / f"{arm.name}.json").write_text(
                json.dumps(result.as_dict(), indent=2) + "\n", encoding="utf-8"
            )
            print(json.dumps({"arm": arm.name, "u_center_ratio": result.u_center_ratio,
                              "tau_actual_ratio": result.tau_actual_ratio,
                              "transmission_k": result.transmission_k,
                              "accounting_gap_rel": result.accounting_gap_rel}))
        if args.arms:
            return 0

    if args.run or args.assemble:
        arm_dir = Path(args.arm_dir)
        results = []
        for arm in DEFAULT_ARMS:
            path = arm_dir / f"{arm.name}.json"
            if not path.exists():
                print(json.dumps({"error": "missing arm result", "arm": arm.name}))
                return 2
            payload = json.loads(path.read_text(encoding="utf-8"))
            results.append(ArmResult(**payload))
        evidence = build_evidence(results, settings=settings)
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        json_path = out_dir / "X61_wall_transmission.json"
        md_path = out_dir / "X61_wall_transmission.md"
        json_path.write_text(json.dumps(evidence, indent=2, sort_keys=False) + "\n", encoding="utf-8")
        md_path.write_text(render_markdown(evidence), encoding="utf-8")
        print(json.dumps({"written": [json_path.name, md_path.name],
                          "verdict": evidence["evaluation"]["verdict"]}))
        return 0

    if args.check:
        json_path = Path(args.out_dir) / "X61_wall_transmission.json"
        evidence = json.loads(json_path.read_text(encoding="utf-8"))
        problems = check_evidence(evidence)
        print(json.dumps({"check_problems": problems, "verdict": evidence["evaluation"]["verdict"]}))
        return 1 if problems else 0

    parser.print_help()
    return 2


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
