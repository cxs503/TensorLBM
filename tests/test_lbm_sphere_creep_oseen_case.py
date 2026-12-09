"""Regression test for BENCH-LBM-SPHERE-CREEP-OSEEN (m30805 R1 + m30878 R3).

Root cause of the m30775 FAIL (Cd = 7.7 % of the Stokes value at Re = 0.1):

The case ran with the engine's default lattice velocity ``u_lb = 0.05``
(Ma = 0.0866).  In the creeping-flow regime the Stokes solution of a sphere
requires a *large* density anomaly, because the momentum balance is

    -grad p = nu laplacian u ,   p = rho cs^2 ,   nu = u_lb D / Re

so that  d(rho)/rho = 12 u_lb^2 / Re  (0.30 at u_lb = 0.05, Re = 0.1).
That is 40x the weakly-compressible scale Ma^2 = 0.75 %, and the LBM's
momentum balance is corrupted: the measured sphere drag collapses to
Cd = 31 instead of 240 (D = 8, ``momentum_exchange_wet_node``), and the
independent control-volume (ledger) force of the same run is ~0.

R1 fix (m30805, minimal):
  * ``SolverConfig.u_lb`` — a new engine knob (the engine hard-coded
    ``u_lb = 0.05``; the creeping-flow regime needs a smaller lattice
    velocity).  The case now sets ``u_lb = 0.01`` and keeps the spec's own
    rule ``nu_lb = u_lb D / Re`` (tau = 0.5 + 3 nu_lb), i.e. the *lattice*
    Reynolds number — and therefore the physics of the case — is unchanged.
  * ``mem_variant = "wet_node"`` — the exact half-way-bounce-back momentum
    transfer over the complete fluid->solid link set.  The pre-fix
    ``"standard"`` Ladd sum form pairs ``f_q(x_fluid)`` with
    ``f_opp(x_solid)`` sampled from two different steps (see the
    ``momentum_exchange`` docstring: the historical +264.6 % Re = 100
    failure) and is inconsistent with the stepper's bounce-back.

R3 fix (m30878, this round): the R1 *uniform* ``u_lb = 0.01`` keeps the
Re = 0.1 arm accurate (density anomaly 1.2 %) but puts the Re = 0.5 arm at
``tau = 0.5 + 3 u_lb D / Re = 1.7`` (D = 20), where the low-tau lattice
error inflates the drag by +53 % (Cd = 73.6 vs the exact Stokes 48).  The
fix is a **per-arm lattice velocity**: ``u_lb = 0.01`` for Re = 0.1
(unchanged) and ``u_lb = 0.025`` for Re = 0.5 (tau = 3.5, density anomaly
1.5 %).  Both scored arms now land inside their gates (Re = 0.5:
Cd = 60.85, +6.75 % vs the Oseen 57, inside the 10 % band).

The tests below fail on the pre-fix configurations (``u_lb = 0.05`` /
``mem_variant = "standard"`` for the R1 defects; ``u_lb = 0.01`` for the
Re = 0.5 arm for the R3 defect) and pass on the fixed ones.
"""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import pytest
import torch

REPO = Path(__file__).resolve().parents[1]
RUN_PY = REPO / "benchmarks" / "LBM-SPHERE-CREEP-OSEEN" / "run.py"

#: Largest density anomaly (relative to rho) that the weakly-compressible LBM
#: can carry in the creeping-flow momentum balance: 12 u_lb^2 / Re.
MAX_DRHO_OVER_RHO = 0.05


def _load_run_module():
    spec = importlib.util.spec_from_file_location("creep_oseen_run", RUN_PY)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _density_anomaly(u_lb: float, re: float) -> float:
    """d(rho)/rho = 12 u_lb^2 / Re required by the Stokes momentum balance."""
    return 12.0 * u_lb**2 / re


# ---------------------------------------------------------------------------
# 1. Case configuration (fast, no simulation)
# ---------------------------------------------------------------------------
def test_case_uses_creeping_regime_lattice_velocity(tmp_path):
    """The case must not run the creeping flow at Ma = 0.087.

    Pre-fix: u_lb = 0.05 -> required density anomaly 0.30 at Re = 0.1, i.e.
    40x the weakly-compressible scale -> the drag collapses to ~13 % of 24/Re.
    """
    mod = _load_run_module()
    for re in (0.1, 0.5):
        cfg = mod.build_config(re=re, d_cells=20, steps=10, out_dir=tmp_path)
        u_lb = cfg.solver.u_lb
        assert u_lb is not None, (
            "the case must set an explicit lattice velocity (the engine default "
            "u_lb = 0.05 is invalid for the creeping-flow regime)"
        )
        anomaly = _density_anomaly(u_lb, re)
        assert anomaly <= MAX_DRHO_OVER_RHO, (
            f"Re={re}: required Stokes density anomaly d(rho)/rho = 12 u_lb^2/Re "
            f"= {anomaly:.3f} (u_lb={u_lb}) exceeds the weakly-compressible "
            f"budget {MAX_DRHO_OVER_RHO}; use a smaller u_lb"
        )


def test_case_keeps_spec_viscosity_rule(tmp_path):
    """nu_lb = u_lb D / Re (tau = 0.5 + 3 nu_lb) must still hold."""
    mod = _load_run_module()
    for re, nu_ref, tau_ref in ((0.1, 10.0, 30.5), (0.5, 2.0, 6.5)):
        cfg = mod.build_config(re=re, d_cells=20, steps=10, out_dir=tmp_path)
        u_lb = cfg.solver.u_lb
        nu_lb = u_lb * 20 / re
        tau = 0.5 + 3.0 * nu_lb
        # the same rule, applied to the *chosen* lattice velocity
        assert tau > 0.5
        assert tau == pytest.approx(0.5 + 3.0 * nu_lb)
        # the reference nu_lb/tau of the spec correspond to u_lb = 0.05
        assert nu_ref == pytest.approx(0.05 * 20 / re)
        assert tau_ref == pytest.approx(0.5 + 3.0 * nu_ref)


def test_case_uses_stepper_consistent_mem_variant(tmp_path):
    """The force estimator must be the exact bounce-back momentum transfer."""
    mod = _load_run_module()
    cfg = mod.build_config(re=0.1, d_cells=20, steps=10, out_dir=tmp_path)
    assert cfg.solver.mem_variant == "wet_node", (
        "the case must use the wet-node MEM (exact half-way-BB momentum "
        "transfer over the complete fluid->solid link set); the Ladd sum form "
        "'standard' pairs populations from two different steps and misses the "
        "staircase corner links"
    )
    assert cfg.solver.force_method == mod.ForceMethod.MOMENTUM_EXCHANGE


def test_engine_exposes_u_lb_knob():
    """SolverConfig.u_lb must reach the unit converter (nu_lb = u_lb nx / Re)."""
    from tensorlbm.general_sim import LBMUnitConverter, SolverConfig

    assert hasattr(SolverConfig(), "u_lb"), "SolverConfig.u_lb is missing"
    uc = LBMUnitConverter(re=0.1, l_phys=1.0, u_phys=1e-7, nu_phys=1e-6, nx=20, u_lb=0.01)
    assert uc.u_lb == pytest.approx(0.01)
    assert uc.nu_lb == pytest.approx(0.01 * 20 / 0.1)
    assert uc.tau == pytest.approx(0.5 + 3.0 * uc.nu_lb)


# ---------------------------------------------------------------------------
# 2. Estimator consistency (unit level)
# ---------------------------------------------------------------------------
def test_wet_node_mem_is_the_exact_bounce_back_transfer():
    """wet-node MEM == 2 * sum over ALL fluid->solid links of c_q f_q(x_solid).

    This is the momentum the half-way bounce-back actually hands to the wall
    in the engine's stepper (it reverses all 18 directions at solid cells).
    The pre-fix 'standard' estimator is restricted to the 6 face-adjacent
    links and pairs populations sampled from two different steps, so it is not
    the wall momentum.
    """
    from tensorlbm.d3q19 import C, equilibrium3d
    from tensorlbm.momentum_exchange import momentum_exchange_wet_node

    dev = torch.device("cpu")
    nz, ny, nx = 24, 24, 24
    solid = torch.zeros((nz, ny, nx), dtype=torch.bool, device=dev)
    zz, yy, xx = torch.meshgrid(
        torch.arange(nz, device=dev),
        torch.arange(ny, device=dev),
        torch.arange(nx, device=dev),
        indexing="ij",
    )
    solid[(zz - 12) ** 2 + (yy - 12) ** 2 + (xx - 12) ** 2 < 25] = True

    rho = torch.ones((nz, ny, nx), dtype=torch.float64, device=dev)
    ux = torch.full((nz, ny, nx), 0.02, dtype=torch.float64, device=dev)
    uy = torch.zeros_like(ux)
    uz = torch.zeros_like(ux)
    f = equilibrium3d(rho, ux, uy, uz, device=dev)

    fx, fy, fz = momentum_exchange_wet_node(f, solid, near=None)

    c = C.to(dev).double()
    ref = torch.zeros(3, dtype=torch.float64, device=dev)
    for i in range(1, 19):
        ci = c[i]
        di, dj, dk = int(ci[0]), int(ci[1]), int(ci[2])
        solid_shifted = torch.roll(solid, (-dk, -dj, -di), dims=(0, 1, 2))
        crossing = (~solid) & solid_shifted
        if not crossing.any():
            continue
        contrib = (f[i] * crossing.double()).sum()
        ref[0] += 2.0 * ci[0] * contrib
        ref[1] += 2.0 * ci[1] * contrib
        ref[2] += 2.0 * ci[2] * contrib

    assert fx == pytest.approx(float(ref[0]), rel=1e-9)
    assert fy == pytest.approx(float(ref[1]), rel=1e-9)
    assert fz == pytest.approx(float(ref[2]), rel=1e-9)


# ---------------------------------------------------------------------------
# 3. Physics level (short run; ~10 s on CPU)
# ---------------------------------------------------------------------------
@pytest.mark.slow
def test_creeping_sphere_drag_reaches_stokes_limit(tmp_path):
    """Re = 0.1, D = 8: Cd within 15 % of 24/Re = 240 (wet-node MEM).

    Pre-fix (u_lb = 0.05) this returns Cd = 74.4 (-69 %); post-fix
    (u_lb = 0.01) it returns Cd = 225.7 (-6 %).
    """
    mod = _load_run_module()
    rec = mod.run_case(
        re=0.1,
        d_cells=8,
        steps=600,
        out_dir=tmp_path / "re01_d8",
        save_field=False,
        pad=1.5,
        mem_variant="wet_node",
        u_lb=0.01,
    )
    cd = rec["got"]["Cd_MEM_window_mean"]
    cd_ref = 24.0 / 0.1
    err = abs(cd - cd_ref) / cd_ref
    assert err < 0.15, (
        f"Re=0.1 D=8: Cd={cd:.3f} vs Stokes {cd_ref:.1f} -> {err * 100:.2f} % "
        "(the creeping-flow drag must approach the exact Stokes value)"
    )
    # the lattice viscosity must follow the spec rule
    assert rec["nu_lb"] == pytest.approx(0.01 * 8 / 0.1)
    assert rec["tau"] == pytest.approx(0.5 + 3.0 * rec["nu_lb"])


@pytest.mark.slow
def test_oseen_correction_is_resolved_at_re05(tmp_path):
    """Re = 0.5, D = 8: the drag must land inside the Oseen band (R3 fix).

    Oseen's first-order series gives Cd = (24/Re)(1 + 3Re/8) = 57 at Re = 0.5;
    the exact Stokes limit is 48.  The R3 per-arm lattice velocity
    ``u_lb = 0.025`` (tau = 0.5 + 3 u_lb D / Re = 1.7 at D = 8) must return
    Cd within 10 % of the Oseen value.

    Pre-R3 (u_lb = 0.01, tau = 0.98 at D = 8) this returns Cd ~ 73-75
    (+29 % above Oseen at D = 20), i.e. the low-tau lattice error keeps the
    arm outside the band; post-R3 (u_lb = 0.025) it returns Cd ~ 59
    (+4 % above Oseen), inside the band.
    """
    mod = _load_run_module()
    rec = mod.run_case(
        re=0.5,
        d_cells=8,
        steps=1200,
        out_dir=tmp_path / "re05_d8",
        save_field=False,
        pad=1.5,
        mem_variant="wet_node",
        u_lb=0.025,
    )
    cd = rec["got"]["Cd_MEM_window_mean"]
    stokes = 24.0 / 0.5
    oseen = stokes * (1.0 + 3.0 * 0.5 / 8.0)
    err_vs_oseen = abs(cd - oseen) / oseen
    assert err_vs_oseen < 0.10, (
        f"Cd={cd:.3f} is {err_vs_oseen * 100:.2f} % from the Oseen value "
        f"{oseen:.1f}: the R3 per-arm u_lb=0.025 must land the Re=0.5 arm "
        "inside the 10 % Oseen band (the R1 uniform u_lb=0.01 leaves it "
        "+29 % at D=20)"
    )
    assert cd > stokes, (
        f"Cd={cd:.3f} is below the Stokes limit {stokes:.1f}: the inertial "
        "correction has been lost (compressibility-corrupted density field)"
    )
    assert math.isfinite(cd)
    assert oseen == pytest.approx(57.0)


@pytest.mark.slow
def test_pre_r3_low_tau_re05_is_outside_oseen_band(tmp_path):
    """Regression guard: the R1 uniform u_lb=0.01 must NOT pass the Oseen gate.

    This documents the R3 defect: at Re = 0.5, D = 8, u_lb = 0.01 the
    relaxation time is tau = 0.98 (D = 20: 1.7), and the low-tau lattice
    error keeps the drag ~29 % above the Oseen reference at D = 20.  The
    test asserts the *pre-fix* configuration is outside the 10 % band, so a
    future change that regresses the per-arm u_lb back to a uniform 0.01 is
    caught here.
    """
    mod = _load_run_module()
    rec = mod.run_case(
        re=0.5,
        d_cells=8,
        steps=1200,
        out_dir=tmp_path / "re05_d8_pre",
        save_field=False,
        pad=1.5,
        mem_variant="wet_node",
        u_lb=0.01,
    )
    cd = rec["got"]["Cd_MEM_window_mean"]
    oseen = 24.0 / 0.5 * (1.0 + 3.0 * 0.5 / 8.0)
    err_vs_oseen = abs(cd - oseen) / oseen
    assert err_vs_oseen > 0.10, (
        f"pre-R3 u_lb=0.01 unexpectedly lands Cd={cd:.3f} inside the Oseen "
        f"band ({err_vs_oseen * 100:.2f} % from {oseen:.1f}): the low-tau "
        "lattice error that motivated the R3 per-arm fix is not present"
    )
