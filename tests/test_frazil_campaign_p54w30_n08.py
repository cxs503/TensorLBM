"""Campaign node p54w30-n08: frazil/grease-ice suspension power-law rheology.

Full-chain verification of the model chain

    c_v --(Krieger-Dougherty mu_r)--> K(c_v) = mu_w mu_r(c_v)
        --(flow index n(c_v))-------> mu_eff(c_v, gdot) = K gdot^(n-1)
        --(Richardson-Zaki)--------> v_s(c_v) = v_s0 (1 - c_v/phi_max)^m

against independent references, with the D2Q9 power-law LBM channel and the
D2Q5 settling column as the numerical half.

Machine-verifiable criteria (thresholds predeclared in
``benchmarks/LBM-FRAZIL-POWERLAW-CHAIN/case.json``):

(a) c_v -> 0: mu_eff -> mu_w, error < 1 %
(b) power-law Poiseuille LBM vs analytic, error < 5 % (n = 0.5, 0.7, 1.0)
(c) hindered settling vs Richardson-Zaki analytic, error < 10 %
(d) Krieger-Dougherty viscosity vs analytic, error < 5 %
(e) full chain pytest including the n = 1 degradation test

The one-click reproduction of every number is
``benchmarks/LBM-FRAZIL-POWERLAW-CHAIN/run.py`` (zero hand-typed numbers).
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tensorlbm.frazil_lbm import (  # noqa: E402
    poiseuille_analytic_profile,
    run_powerlaw_poiseuille,
)
from tensorlbm.frazil_rheology import (  # noqa: E402
    DEFAULT_N_PACKED,
    DEFAULT_PHI_MAX,
    FrazilRheologyError,
    frazil_apparent_viscosity,
    frazil_consistency_index,
    frazil_flow_index,
    relative_viscosity_krieger_dougherty,
    validate_flow_index,
)
from tensorlbm.frazil_settling_lbm import run_settling_column  # noqa: E402
from tensorlbm.frazil_suspension import (  # noqa: E402
    DEFAULT_D_FRAZIL,
    MU_WATER,
    RHO_ICE,
    RHO_WATER,
    concentration_sweep,
    hindered_settling_velocity,
    richardson_zaki_exponent,
    single_particle_settling_velocity,
)

# LBM settings identical to benchmarks/LBM-FRAZIL-POWERLAW-CHAIN/case.json
POISEUILLE = dict(
    H=24,
    nx=8,
    u_ref=0.03,
    nu_ref=0.2,
    nu_max=3.0,
    max_steps=8000,
    tol=1e-5,
    avg_steps=100,
    closure="neq",
    init="rest",
)
COLUMN = dict(
    c0=0.2, v_s0=0.08, exponent=3.5, H=48, nx=1, max_steps=4000, check_every=10, travel_cells=4.0
)


def _kd_ref(c_v: float) -> float:
    """Independent pure-Python Krieger-Dougherty (1959) evaluation."""
    return math.pow(1.0 - c_v / DEFAULT_PHI_MAX, -2.5 * DEFAULT_PHI_MAX)


def _rz_ref(c_v: float, v_s0: float, m: float) -> float:
    """Independent pure-Python Richardson-Zaki (1944) evaluation."""
    return v_s0 * math.pow(1.0 - c_v / DEFAULT_PHI_MAX, m)


def _run_poiseuille(n: float) -> dict:
    h_half = 0.5 * float(POISEUILLE["H"])
    gamma_wall = (n + 1.0) * POISEUILLE["u_ref"] / (n * h_half)
    K = POISEUILLE["nu_ref"] * gamma_wall ** (1.0 - n)
    ax = POISEUILLE["nu_ref"] * gamma_wall / h_half
    res = run_powerlaw_poiseuille(
        n=n,
        K=K,
        ax=ax,
        H=POISEUILLE["H"],
        nx=POISEUILLE["nx"],
        nu_max=POISEUILLE["nu_max"],
        max_steps=POISEUILLE["max_steps"],
        tol=POISEUILLE["tol"],
        avg_steps=POISEUILLE["avg_steps"],
        closure=POISEUILLE["closure"],
        init=POISEUILLE["init"],
    )
    u_exact, _ = poiseuille_analytic_profile(POISEUILLE["H"], n, K, ax)
    u_num = res["profile"].double()
    err = float(torch.linalg.vector_norm(u_num - u_exact) / torch.linalg.vector_norm(u_exact))
    q_num = float(u_num.sum())
    q_exact = float(u_exact.sum())
    return {
        "n": n,
        "K": K,
        "ax": ax,
        "l2_error": err,
        "steps": int(res["steps"]),
        "u_max_num": float(u_num.max()),
        "q_error": abs(q_num - q_exact) / q_exact,
    }


# ---------------------------------------------------------------------------
# (a) c_v -> 0: mu_eff -> mu_w, error < 1 %
# ---------------------------------------------------------------------------


class TestCriterionA_DiluteLimit:
    def test_kd_relative_viscosity_at_zero_is_exactly_one(self):
        assert float(relative_viscosity_krieger_dougherty(0.0)) == pytest.approx(1.0, abs=1e-15)

    @pytest.mark.parametrize("gamma", [0.01, 0.1, 1.0, 10.0, 100.0])
    def test_mu_eff_at_zero_concentration_is_water(self, gamma):
        mu, _ = frazil_apparent_viscosity(0.0, gamma, mu_water=MU_WATER)
        mu = float(torch.as_tensor(mu).reshape(-1)[0])
        assert abs(mu / MU_WATER - 1.0) < 0.01, f"mu_eff(c_v=0, gdot={gamma}) = {mu}"

    @pytest.mark.parametrize("c_v", [1e-6, 1e-5, 1e-4, 1e-3])
    def test_einstein_dilute_slope(self, c_v):
        kd = float(relative_viscosity_krieger_dougherty(c_v))
        assert abs(kd - (1.0 + 2.5 * c_v)) < 0.01 * c_v

    def test_dilute_limit_error_below_1pct(self):
        errors = []
        for gamma in (0.01, 0.1, 1.0, 10.0, 100.0):
            mu, _ = frazil_apparent_viscosity(0.0, gamma, mu_water=MU_WATER)
            errors.append(abs(float(torch.as_tensor(mu).reshape(-1)[0]) / MU_WATER - 1.0))
        assert max(errors) < 0.01


# ---------------------------------------------------------------------------
# (b) power-law Poiseuille LBM vs analytic, error < 5 % (n = 0.5, 0.7, 1.0)
# ---------------------------------------------------------------------------


class TestCriterionB_Poiseuille:
    @pytest.mark.parametrize("n", [0.5, 0.7, 1.0])
    def test_powerlaw_poiseuille_l2_below_5pct(self, n):
        r = _run_poiseuille(n)
        assert r["l2_error"] < 0.05, f"n={n}: L2 error {r['l2_error']:.4%} >= 5%"

    @pytest.mark.parametrize("n", [0.5, 0.7, 1.0])
    def test_flow_rate_below_5pct(self, n):
        """Predeclared quantity of criterion (b): the flow rate Q."""
        r = _run_poiseuille(n)
        assert r["q_error"] < 0.05, f"n={n}: flow-rate error {r['q_error']:.4%} >= 5%"

    @pytest.mark.parametrize("n", [0.5, 0.7, 1.0])
    def test_peak_velocity_bounded(self, n):
        """Peak velocity: < 5 % for n >= 0.7; the n = 0.5 plug core is
        clipped by nu_max (gamma_dot -> 0 at the centreline), so the peak
        carries a documented 10 % band while the flow-rate gate stays 5 %."""
        r = _run_poiseuille(n)
        h_half = 0.5 * float(POISEUILLE["H"])
        u_max_exact = (n / (n + 1.0)) * (r["ax"] / r["K"]) ** (1.0 / n) * h_half ** ((n + 1.0) / n)
        band = 0.10 if n < 0.6 else 0.05
        err = abs(r["u_max_num"] - u_max_exact) / u_max_exact
        assert err < band, f"n={n}: peak velocity error {err:.4%} >= {band:.0%}"


# ---------------------------------------------------------------------------
# (c) hindered settling vs Richardson-Zaki, error < 10 %
# ---------------------------------------------------------------------------


class TestCriterionC_Settling:
    def test_closure_matches_independent_closed_form(self):
        single = single_particle_settling_velocity(
            DEFAULT_D_FRAZIL, rho_particle=RHO_ICE, rho_fluid=RHO_WATER, mu_fluid=MU_WATER
        )
        v_s0 = float(single["velocity"])
        m = float(richardson_zaki_exponent(float(single["reynolds"])))
        for c_v in (0.05, 0.1, 0.2, 0.3, 0.4):
            v_num = float(
                hindered_settling_velocity(c_v, v_s0, exponent=m, phi_max=DEFAULT_PHI_MAX)
            )
            v_ref = _rz_ref(c_v, v_s0, m)
            assert abs(v_num - v_ref) / v_ref < 0.10

    def test_lbm_settling_column_interface_speed(self):
        run = run_settling_column(
            COLUMN["c0"],
            v_s0=COLUMN["v_s0"],
            exponent=COLUMN["exponent"],
            H=COLUMN["H"],
            nx=COLUMN["nx"],
            max_steps=COLUMN["max_steps"],
            check_every=COLUMN["check_every"],
            travel_cells=COLUMN["travel_cells"],
        )
        assert run["relative_error"] < 0.10, f"RZ interface error {run['relative_error']:.4%}"
        assert run["mass_drift"] < 1e-12

    def test_settling_velocity_decays_monotonically(self):
        single = single_particle_settling_velocity(
            DEFAULT_D_FRAZIL, rho_particle=RHO_ICE, rho_fluid=RHO_WATER, mu_fluid=MU_WATER
        )
        v_s0 = float(single["velocity"])
        m = float(richardson_zaki_exponent(float(single["reynolds"])))
        prev = None
        for c_v in (0.0, 0.1, 0.2, 0.3, 0.4):
            v = float(hindered_settling_velocity(c_v, v_s0, exponent=m, phi_max=DEFAULT_PHI_MAX))
            if prev is not None:
                assert v < prev
            prev = v


# ---------------------------------------------------------------------------
# (d) Krieger-Dougherty viscosity vs analytic, error < 5 %
# ---------------------------------------------------------------------------


class TestCriterionD_KriegerDougherty:
    @pytest.mark.parametrize("c_v", [0.05, 0.1, 0.2, 0.3, 0.4])
    def test_kd_matches_independent_closed_form(self, c_v):
        mu_num = float(relative_viscosity_krieger_dougherty(c_v, DEFAULT_PHI_MAX))
        mu_ref = _kd_ref(c_v)
        assert abs(mu_num - mu_ref) / mu_ref < 0.05

    def test_kd_at_03_is_two_sqrt_two(self):
        # (1 - 0.3/0.6)^(-2.5*0.6) = 0.5^(-1.5) = 2*sqrt(2)
        assert float(relative_viscosity_krieger_dougherty(0.3)) == pytest.approx(
            2.0 * math.sqrt(2.0), rel=1e-12
        )

    def test_kd_monotone_and_diverges(self):
        c = torch.linspace(0.0, 0.58, 30, dtype=torch.float64)
        mu = relative_viscosity_krieger_dougherty(c)
        assert bool((mu[1:] > mu[:-1]).all())
        assert float(relative_viscosity_krieger_dougherty(0.59)) > 100.0


# ---------------------------------------------------------------------------
# (e) full chain including the n = 1 degradation test
# ---------------------------------------------------------------------------


class TestCriterionE_FullChain:
    def test_n1_degenerates_to_newtonian_closure(self):
        n0 = float(frazil_flow_index(0.0))
        k0 = float(frazil_consistency_index(0.0, mu_water=MU_WATER))
        assert n0 == pytest.approx(1.0, abs=1e-14)
        assert k0 == pytest.approx(MU_WATER, rel=1e-12)
        for gamma in (0.01, 0.1, 1.0, 10.0, 100.0):
            mu, n = frazil_apparent_viscosity(0.0, gamma, mu_water=MU_WATER)
            assert float(n) == pytest.approx(1.0, abs=1e-14)
            assert float(torch.as_tensor(mu).reshape(-1)[0]) == pytest.approx(MU_WATER, rel=1e-12)

    def test_n1_poiseuille_run_is_newtonian_member(self):
        """The n = 1.0 LBM run of criterion (b) is the Newtonian degradation."""
        r = _run_poiseuille(1.0)
        assert r["l2_error"] < 0.05

    def test_flow_index_endpoints(self):
        assert float(frazil_flow_index(0.0)) == pytest.approx(1.0)
        # n(phi) = 1 - (1 - n_packed) (phi/phi_max)^1.5 approaches n_packed
        # as phi -> phi_max (excluded endpoint); at 99.9% of phi_max it is
        # within 1e-3 of the packed value
        n_near = float(frazil_flow_index(DEFAULT_PHI_MAX * 0.999))
        assert abs(n_near - DEFAULT_N_PACKED) < 1e-3
        assert float(frazil_flow_index(0.3)) == pytest.approx(
            1.0 - 0.55 * (0.3 / DEFAULT_PHI_MAX) ** 1.5, rel=1e-12
        )

    def test_concentration_sweep_self_consistent_at_cv0(self):
        sweep = concentration_sweep((0.0, 0.2, 0.4), (1.0,))
        row0 = sweep["rows"][0]
        assert row0["settling_velocity_ratio"] == pytest.approx(1.0, rel=1e-14)
        assert row0["drag_amplification"] == pytest.approx(1.0, rel=1e-14)
        assert row0["flow_capacity_ratio"] == pytest.approx(1.0, rel=1e-14)
        assert row0["flow_index"] == pytest.approx(1.0, rel=1e-14)

    def test_guard_rejects_invalid_flow_index(self):
        for bad in (0.0, -0.5, 1.5, 2.0):
            with pytest.raises(FrazilRheologyError):
                validate_flow_index(bad)

    def test_physical_answer_monotone(self):
        """mu_eff grows and v_s decays monotonically over c_v = 0 -> 0.4."""
        sweep = concentration_sweep((0.0, 0.05, 0.1, 0.2, 0.3, 0.4), (1.0,))
        rows = sweep["rows"]
        mu = [r["mu_relative_kd"] for r in rows]
        vs = [r["settling_velocity_ratio"] for r in rows]
        assert all(b > a for a, b in zip(mu, mu[1:]))
        assert all(b < a for a, b in zip(vs, vs[1:]))
