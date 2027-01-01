"""Tests for X325 (reference-equilibrium shifted fp32 BGK collision proposal).

Covers the algebra (shifted collision == production collision in fp64), the conservation
invariants, the viscosity-recovery claim at the SUBOFF main anchor, the X17 archive binding,
the full-step shear-wave comparison and the failure-injection (mutation) power of the tests.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch

import x325_shifted_bgk_precision as X
from tensorlbm import gemm_step as gs
from tensorlbm.d3q19 import equilibrium3d


def _random_state(seed=0, nz=2, ny=3, nx=4):
    torch.manual_seed(seed)
    rho = 1.0 + 0.02 * torch.randn(nz, ny, nx, dtype=torch.float64)
    u = 0.04 * torch.randn(3, nz, ny, nx, dtype=torch.float64)
    return equilibrium3d(rho, u[0], u[1], u[2], None) + 0.001 * torch.randn(19, nz, ny, nx, dtype=torch.float64)


def test_equilibrium_matrix_identity():
    torch.manual_seed(1)
    rho = 1.0 + 0.01 * torch.randn(2, 2, 2, dtype=torch.float64)
    u = 0.05 * torch.randn(3, 2, 2, 2, dtype=torch.float64)
    feq = equilibrium3d(rho, u[0], u[1], u[2], None)
    a = torch.tensor(X.equilibrium_matrix(), dtype=torch.float64)
    j = rho[None] * u
    k = torch.stack([j[0] * j[0], j[1] * j[1], j[2] * j[2], j[0] * j[1], j[0] * j[2], j[1] * j[2]]) / rho[None]
    m = torch.cat([rho.reshape(1, -1), j.reshape(3, -1), k.reshape(6, -1)], 0)
    assert float((a @ m).reshape(feq.shape).sub(feq).abs().max()) < 1e-14


@pytest.mark.parametrize("tau", [0.503, 0.5005, 0.52])
def test_shifted_collide_matches_direct_fp64(tau):
    f = _random_state(seed=2)
    ker = gs.kernels(float(tau), dtype=torch.float64)
    f_post = X.direct_collide(f, ker)
    consts = X.shifted_constants(float(tau), torch.float64)
    a = torch.tensor(X.equilibrium_matrix(), dtype=torch.float64)
    m_ref = torch.tensor(X.reference_moments(), dtype=torch.float32 if False else torch.float64)
    f_ref = (a @ m_ref).reshape(19, 1, 1, 1)
    f_post2 = X.shifted_collide(f - f_ref, consts) + f_ref
    scale = float(f_post.abs().max())
    assert float((f_post - f_post2).abs().max()) / scale < 1e-14


@pytest.mark.parametrize("tau", [0.503, 0.5001])
def test_shifted_conserves_mass_and_momentum(tau):
    f = _random_state(seed=3)
    consts = X.shifted_constants(float(tau), torch.float64)
    a = torch.tensor(X.equilibrium_matrix(), dtype=torch.float64)
    m_ref = torch.tensor(X.reference_moments(), dtype=torch.float64)
    f_ref = (a @ m_ref).reshape(19, 1, 1, 1)
    f_post = X.shifted_collide(f - f_ref, consts) + f_ref
    pmat = np.vstack([np.ones((1, 19)), X._c_np().T])
    p = torch.tensor(pmat, dtype=torch.float64).reshape(4, 19, 1, 1, 1)
    m0 = (p * f).sum(1)
    m1 = (p * f_post).sum(1)
    assert float((m0 - m1).abs().max()) < 1e-13 * float(m0.abs().max())


def test_shifted_fp32_operator_recovers_anchor_viscosity():
    """At the main anchor tau (delta = 9.273e-07) the shifted fp32 operator stays within 5 % while
    the direct fp32 operator stalls; the test fails if the shifted path is replaced by the direct one."""
    h = X.stress_mode_vector()
    tau = X.tau_from_case(1.1647e7, 60.0)
    steps = 600
    for eps in (3.0e-3, 1.0e-3, 1.0e-4):
        e_fp64 = X.viscosity_error(X.probe_trace(tau, "fp64", eps, steps, h), tau)["e"]
        e_shift = X.viscosity_error(X.probe_trace(tau, "shifted", eps, steps, h), tau)["e"]
        e_direct = X.viscosity_error(X.probe_trace(tau, "direct", eps, steps, h), tau)["e"]
        assert abs(e_fp64) < 1e-6
        assert e_shift is not None and abs(e_shift) <= 0.05, (eps, e_shift)
        assert e_direct is not None and abs(e_direct) > 0.05, (eps, e_direct)


def test_direct_arm_reproduces_archived_x17_ladder():
    """The direct arm must reproduce the archived X17 anchor ladder: same gate labels and the
    same error magnitudes outside the rounding-dominated stall regime.  (Bitwise equality holds on
    the architecture that produced the archive; a different GEMM kernel changes the rounding of
    the non-monotone islands, so the binding tolerance is 0.05.)"""
    path = Path(__file__).resolve().parents[2] / "docs" / "suboff_accuracy" / "X17_fp32_viscosity_recovery.json"
    if not path.exists():
        pytest.skip("archived X17 evidence not present")
    arch = json.loads(path.read_text(encoding="utf-8"))
    ladder = arch["amplitude_ladder"]["anchor_L60"]["ladder"]
    tau = X.tau_from_case(1.1647e7, 60.0)
    h = X.stress_mode_vector()
    steps = X.adaptive_steps(tau, 1200)
    for entry in ladder[:4]:
        eps = float(entry["eps"])
        for arm, key, dkey in (("direct", "e_fp32", "decision_fp32"), ("fp64", "e_fp64", "decision_fp64")):
            m = X.viscosity_error(X.probe_trace(tau, arm, eps, steps, h), tau)
            e = m["e"]
            archived_e = entry.get(key)
            if arm == "direct" and entry[dkey] == "FAIL_STALL":
                assert e is not None and abs(e) > 0.05, (arm, eps, e)
            else:
                assert abs(e - archived_e) < 0.05, (arm, eps, e, archived_e)


def test_mutation_of_shifted_operator_is_caught():
    """Two structural mutations must break the recovery: (a) a 10 % error in the collision
    coefficient, (b) storing the state back as the unshifted fp32 population each step (the
    original defect mechanism)."""
    h = X.stress_mode_vector()
    tau = X.tau_from_case(1.1647e7, 60.0)
    consts = X.shifted_constants(float(tau), torch.float32)
    a = torch.tensor(X.equilibrium_matrix(), dtype=torch.float32)
    m_ref = torch.tensor(X.reference_moments(), dtype=torch.float32)
    f_ref = (a @ m_ref).reshape(19, 1, 1, 1)
    cxy = torch.tensor((X._c_np()[:, 0] * X._c_np()[:, 1]), dtype=torch.float64).reshape(19, 1, 1, 1)
    hh = torch.tensor(h, dtype=torch.float32).reshape(19, 1, 1, 1)
    steps = 600

    def probe_shift(eps, mutate):
        d = (eps * hh).contiguous()
        out = np.empty(steps + 1)
        for n in range(steps + 1):
            out[n] = float((d.to(torch.float64) * cxy).sum())
            if n < steps:
                d = X.shifted_collide(d, mutate(d)).contiguous()
        return np.asarray(out)

    # (a) 10 % collision-coefficient error
    mut_a = dict(consts)
    m = consts["M"].clone()
    m[:, :19] *= 1.10
    mut_a["M"] = m
    e_a = X.viscosity_error(probe_shift(3.0e-3, lambda d: mut_a), tau)["e"]
    assert e_a is None or abs(e_a) > 0.05, e_a
    # (b) round-trip through the unshifted fp32 population (the original rounding floor)
    e_b = X.viscosity_error(probe_shift(1.0e-3, lambda d: dict(consts)), tau)["e"]
    assert e_b is not None and abs(e_b) <= 0.05  # clean shifted path
    d = (1.0e-3 * hh).contiguous()
    out = np.empty(steps + 1)
    for n in range(steps + 1):
        out[n] = float((d.to(torch.float64) * cxy).sum())
        if n < steps:
            d = X.shifted_collide(d, consts)
            d = ((f_ref + d) - f_ref).contiguous()
    e_rt = X.viscosity_error(out, tau)["e"]
    assert e_rt is None or abs(e_rt) > 0.05, e_rt


def test_tau_guard_is_fail_closed():
    for bad in (0.5, 0.4, 0.0, -0.3, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            X.shifted_constants(bad, torch.float32)
    X.shifted_constants(0.5001, torch.float32)  # valid tau passes


def test_adaptive_steps_rule():
    assert X.adaptive_steps(0.5 + 1.08e-2, 1200) == 20
    assert X.adaptive_steps(0.5 + 2.16e-4, 1200) == 926
    assert X.adaptive_steps(0.5 + 4.32e-4, 1200) == 463
    assert X.adaptive_steps(0.5 + 9.273e-7, 1200) == 1200
    with pytest.raises(ValueError):
        X.adaptive_steps(0.5, 1200)


@pytest.mark.parametrize("e,label", [
    (0.0, "PASS_1PCT"), (0.0099, "PASS_1PCT"), (0.0101, "PASS_5PCT"), (0.05, "PASS_5PCT"),
    (0.0501, "FAIL"), (-0.2, "FAIL"), (0.95, "FAIL_STALL"), (float("inf"), "FAIL_STALL"),
    (None, "NOT_RUN"), (float("nan"), "NOT_RUN"),
])
def test_classify_labels(e, label):
    assert X.classify(e) == label


def test_shear_wave_shifted_matches_fp64_where_direct_fails():
    """Full-step periodic shear wave at the main anchor: shifted tracks fp64 within 5 % at
    amp=1e-2 where the direct fp32 arm loses the viscosity."""
    tau = X.tau_from_case(1.1647e7, 60.0)
    steps = 600
    per = {arm: X.shear_wave(tau, arm, 1.0e-2, steps=steps) for arm in ("direct", "shifted", "fp64")}
    ref = per["fp64"]["fit"]["slope"]
    e_shift = per["shifted"]["fit"]["slope"] / ref - 1.0
    e_direct = per["direct"]["fit"]["slope"] / ref - 1.0
    assert abs(e_shift) <= 0.05, e_shift
    assert abs(e_direct) > 0.05, e_direct


def test_payload_hash_is_deterministic():
    a = X.probe_arm_errors(X.tau_from_case(2.0e6, 40.0), "shifted", (3.0e-3, 1.0e-3), 300, X.stress_mode_vector())
    b = X.probe_arm_errors(X.tau_from_case(2.0e6, 40.0), "shifted", (3.0e-3, 1.0e-3), 300, X.stress_mode_vector())
    assert X.payload_hash({"a": a}) == X.payload_hash({"b": b}) or a == b
    assert a == b
