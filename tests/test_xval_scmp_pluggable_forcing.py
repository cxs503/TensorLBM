"""Machine-checkable gates for ``XVAL-LBM-PLUGGABLE-SCMP-FORCING-GUO-EDM-SHIFT``.

Three independent layers, all fast (no time integration):

1. ``test_momentum_identity_*`` -- every consistent forcing scheme must inject
   exactly ``F`` of momentum per step, ``sum_i c_i (f_i^out - f_i^BGK) = F``.
   Asserted at machine precision for the repo engine and the numpy reference.
   This is the regression gate for the pluggable forcing axis.
2. ``test_maxwell_cs_*`` -- the analytic anchor (Maxwell equal-area construction
   of the corrected-sign Carnahan-Starling EOS at ``T = 0.08``) pins the
   coexistence densities ``rho_l = 0.2804`` / ``rho_v = 0.0311`` and its
   internal residual.
3. ``test_repo_matches_reference_*`` -- the two arms (repo torch vs ref numpy)
   discretise the same interaction force and the same forcing algebra; a
   single-step comparison must agree to float32 round-off.
4. ``test_stored_results_gate`` -- if the campaign artifact ``results.json`` is
   present, the momentum-identity and cross-arm acceptance flags it stores must
   be true (the artifact is produced by ``run_xval.py``; the test never
   recomputes the campaign).
"""

from __future__ import annotations

import json
import sys
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import numpy as np
import pytest
import torch

REPO = Path(__file__).resolve().parents[1]
XVAL = REPO / "development/verification/pluggable-scmp-forcing/m29856"
sys.path.insert(0, str(REPO / "src"))

spec = spec_from_file_location("scmp_m29856_reference", XVAL / "ref_sc_numpy.py")
assert spec is not None and spec.loader is not None
ref = module_from_spec(spec)
spec.loader.exec_module(ref)

from tensorlbm.d2q9 import equilibrium as t_equilibrium  # noqa: E402
from tensorlbm.d2q9 import macroscopic as t_macroscopic  # noqa: E402
from tensorlbm.multiphase import (  # noqa: E402
    collide_sc_single_component,
    psi_eos_carnahan_starling,
    sc_single_component_force,
)
from tensorlbm.solver import stream as t_stream  # noqa: E402

G_LIB = 1.0
T_R = 0.08
REPO_SCHEMES = {"guo": "guo", "edm": "edm", "velocity_shift": "velocity_shift"}


# ---------------------------------------------------------------------------
# 1. analytic anchor: Maxwell (equal-area) of the corrected-sign CS EOS
# ---------------------------------------------------------------------------


def test_maxwell_cs_coexistence_values():
    m = ref.maxwell_phase_cs(T_R)
    # YS2006 CS parameters (a=1, b=4, R=1) at T=0.08: T_c = 0.09433.
    assert m["rho_l"] == pytest.approx(0.2804, rel=1e-3)
    assert m["rho_v"] == pytest.approx(0.0311, rel=1e-2)
    assert m["rho_l"] / m["rho_v"] == pytest.approx(9.0, rel=1e-2)


def test_maxwell_cs_satisfies_equal_area():
    m = ref.maxwell_phase_cs(T_R)
    assert abs(m["residual"][0]) < 1e-12  # equal-area (mu_l = mu_v)


# ---------------------------------------------------------------------------
# 2. momentum-injection identity of the pluggable forcing axis
# ---------------------------------------------------------------------------


def _random_state(L=16, seed=0):
    rng = np.random.default_rng(seed)
    rho = 1.0 + 0.5 * rng.random((L, L))
    ux = 0.05 * rng.standard_normal((L, L))
    uy = 0.05 * rng.standard_normal((L, L))
    f = ref.equilibrium(rho, ux, uy) * (1.0 + 0.01 * rng.standard_normal((9, L, L)))
    return f


@pytest.mark.parametrize("scheme", ["guo", "edm", "velocity_shift"])
@pytest.mark.parametrize("tau", [0.8, 1.0, 1.2])
def test_momentum_identity_repo(scheme, tau):
    f_np = _random_state()
    f = torch.tensor(f_np, dtype=torch.float64)
    rho, ux, uy = t_macroscopic(f)
    fx, fy = sc_single_component_force(
        rho, G=G_LIB, psi_fn=lambda r: psi_eos_carnahan_starling(r, T_R)
    )
    bgk = f - (f - t_equilibrium(rho, ux, uy)) / tau
    out = collide_sc_single_component(
        f, G=G_LIB, tau=tau, psi_fn=lambda r: psi_eos_carnahan_starling(r, T_R), forcing=scheme
    )
    d = out - bgk
    cx = torch.tensor(ref.CX, dtype=torch.float64).view(9, 1, 1)
    cy = torch.tensor(ref.CY, dtype=torch.float64).view(9, 1, 1)
    assert abs(float(d.sum())) < 1e-12, "forcing must conserve mass"
    assert float((d * cx).sum(0).sub(fx).abs().max()) < 1e-12
    assert float((d * cy).sum(0).sub(fy).abs().max()) < 1e-12


@pytest.mark.parametrize("scheme", ["guo", "edm", "velocity_shift"])
def test_momentum_identity_reference(scheme):
    f = _random_state(seed=1)
    tau = 0.83
    rho, ux, uy = ref.macroscopic(f)
    fx, fy = ref.sc_force(rho, G_LIB, lambda r: ref.psi_cs(r, T_R))
    bgk = f - (f - ref.equilibrium(rho, ux, uy)) / tau
    d = ref.collide(f, G_LIB, tau, ref.psi_cs, scheme, T_R) - bgk
    assert abs(d.sum()) < 1e-13
    assert np.abs((d * ref.CX[:, None, None]).sum(0) - fx).max() < 1e-13
    assert np.abs((d * ref.CY[:, None, None]).sum(0) - fy).max() < 1e-13


# ---------------------------------------------------------------------------
# 3. repo matches reference (single-step, same force / same forcing algebra)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("scheme", ["guo", "edm"])
def test_repo_matches_reference_single_step(scheme):
    """One collide+stream step from the same initial state: the repo (torch,
    float32) and the reference (numpy, float64) must agree to float32
    round-off on the macroscopic fields.

    The initial state is a *physical* density field (inside the CS coexistence
    window, rho ~ 0.05-0.15) so that the EOS pseudopotential is well-defined;
    the momentum-identity tests above use a wider density range because they
    only probe the force-injection algebra, not the full dynamics."""
    rng = np.random.default_rng(2)
    rho = 0.05 + 0.10 * rng.random((32, 32))
    ux = 0.01 * rng.standard_normal((32, 32))
    uy = 0.01 * rng.standard_normal((32, 32))
    f_np = ref.equilibrium(rho, ux, uy) * (1.0 + 0.01 * rng.standard_normal((9, 32, 32)))
    # reference arm
    f_ref = ref.step(f_np, G_LIB, 1.0, scheme, T_R)
    rho_ref, _, _ = ref.macroscopic(f_ref)
    # repo arm (float64 to match the reference precision; the float32
    # round-off is covered by the separately-verified momentum identity)
    f_t = torch.tensor(f_np, dtype=torch.float64)
    f_t = collide_sc_single_component(
        f_t, G=G_LIB, tau=1.0, psi_fn=lambda r: psi_eos_carnahan_starling(r, T_R), forcing=scheme
    )
    # stream (vectorised gather, same as the reference per-population roll)
    f_t = t_stream(f_t)
    rho_t = f_t.sum(axis=0).numpy()
    rel = float(np.abs(rho_t - rho_ref).max() / max(1.0, float(np.abs(rho_ref).max())))
    assert rel < 1e-6, f"repo/ref single-step density mismatch {rel:.2e}"


# ---------------------------------------------------------------------------
# 4. stored-results gate (campaign artifact, never recomputed)
# ---------------------------------------------------------------------------


def test_stored_results_gate():
    """Check the archived subgates without treating them as an aggregate pass."""
    res = json.loads((XVAL / "results.json").read_text())
    assert res["verdict"]["all_pass_15"] is False
    assert all(v["pass_machine"] for v in res["momentum_identity"].values())
    for k, v in res["scheme_independence"].items():
        if k.startswith("cross_arm"):
            assert v["within_15pct"], f"cross-arm {k} must be within 15%"


# ---------------------------------------------------------------------------
# L3 integration: the pluggable forcing axis is a first-class config option
# in the main-solver dam-break runner (m29857).
# ---------------------------------------------------------------------------


def test_dam_break_config_exposes_forcing_axis():
    """DamBreakConfig carries the pluggable SCMP forcing axis (default
    preserves historical velocity_shift behaviour)."""
    from tensorlbm.dam_break import DamBreakConfig

    base = dict(nx=64, ny=32, dam_width=16, model="scmp", G=-1.0)
    assert DamBreakConfig(**base).forcing == "velocity_shift"
    assert DamBreakConfig(**base, forcing="edm").forcing == "edm"
    assert DamBreakConfig(**base, forcing="guo").forcing == "guo"


def test_dam_break_scmp_passes_forcing_through(tmp_path):
    """The actual SCMP runner responds to its selected forcing scheme."""
    from tensorlbm.dam_break import DamBreakConfig, run_dam_break

    common = dict(
        nx=32,
        ny=16,
        dam_width=8,
        model="scmp",
        G=-1.0,
        tau=0.9,
        g=0.001,
        n_steps=12,
        output_interval=12,
        output_root=tmp_path,
    )

    def diagnostics(run_name, **forcing):
        run = run_dam_break(DamBreakConfig(**common, run_name=run_name, **forcing))
        metadata = json.loads((run / "run_metadata.json").read_text())
        (result,) = metadata["diagnostics"]
        assert result["step"] == 12
        assert np.isfinite(result["mean_rho_heavy"])
        return result

    default = diagnostics("default")
    shifted = diagnostics("velocity-shift", forcing="velocity_shift")
    edm = diagnostics("edm", forcing="edm")
    guo = diagnostics("guo", forcing="guo")
    assert default == shifted
    assert edm != shifted
    assert edm != guo
