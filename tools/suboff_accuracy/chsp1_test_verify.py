#!/usr/bin/env python3
"""CH-SP1 verification tests (pytest-free, same style as sp1_run_tests.py).

Run with::

    python3 tools/suboff_accuracy/chsp1_test_verify.py

Every test asserts an invariant of the CH-SP1 recomputation, not merely that
code runs:

* the independent log-linear fit recovers a synthetic exponential growth rate;
* the boundary block of the production runner leaves the inlet plane without
  sponge coefficient and the second far-field application does not restore the
  Nyquist velocity amplitude (it partially cancels it at the inlet and transfers
  non-equilibrium from the adjacent plane);
* the fp32 ulp near 0.5 is 2**-24 and the X17 tau-rounding error at the anchor
  is reproduced to better than 1e-3 relative.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))

import chsp1_verify as v  # noqa: E402


def test_loglinear_fit_recovers_synthetic_growth() -> None:
    """A synthetic Nyquist amplitude exp(r t) must be recovered exactly."""
    block = 40
    r_true = 0.01125
    rms = [1.0e-6 * math.exp(r_true * block * k) for k in range(8)]
    fit = v.loglin_fit(rms, block)
    assert abs(fit["rate_per_step"] - r_true) / r_true < 1e-9, fit
    assert fit["r2"] > 1.0 - 1e-12
    # a decaying series must give a negative rate with the same magnitude
    fit_dec = v.loglin_fit([1.0e-4 * math.exp(-r_true * block * k) for k in range(8)], block)
    assert abs(fit_dec["rate_per_step"] + r_true) / r_true < 1e-9
    # adding 1% multiplicative noise must keep the rate within 5%
    rng = np.random.default_rng(7)
    noisy = [v_ * (1.0 + 0.01 * rng.standard_normal()) for v_ in rms]
    fit_noisy = v.loglin_fit(noisy, block)
    assert abs(fit_noisy["rate_per_step"] - r_true) / r_true < 0.05
    # fewer than 2 blocks must not be silently fitted
    assert fit["n_blocks_fit"] == 8 and fit["n_samples_steps"] == 8 * block


def test_boundary_block_sponge_omits_inlet_and_outer_does_not_restore() -> None:
    """The runner's boundary block on a pure Nyquist mode (K6)."""
    code = v.k6()
    assert code["sponge_excludes_inlet"] is True
    assert code["sponge_call_line"] < code["outer_after_sponge_line"] < 10_000
    sy = code["synthetic"]
    assert sy["sigma_centre_x0"] == 0.0
    assert sy["sigma_centre_xlast"] > 0.1
    # the second outer(f) does not restore the Nyquist velocity amplitude
    assert sy["inlet_plane_recovery_ratio"] < 1.0
    assert sy["outlet_plane_recovery_ratio"] < 1.0
    # ... but it does rebuild non-equilibrium at the sponge-damped faces, where
    # the sponge state carried almost none (pure equilibrium velocity wave)
    assert sy["neq_rms_outlet_recovery_ratio"] > 100.0
    sy2 = code["synthetic_with_stress_component"]
    assert sy2["neq_rms_inlet_recovery_ratio"] > 1.0
    assert sy2["inlet_plane_recovery_ratio"] < 1.0
    assert 0.5 < sy2["outlet_plane_recovery_ratio"] < 1.1


def test_fp32_ulp_near_half_and_tau_rounding() -> None:
    """fp32 cannot be the 'tau-0.5 <= 3e-3' story: the ulp is 2**-24 (K7)."""
    ulp = float(np.spacing(np.float32(0.5)))
    assert ulp == 2.0 ** -24
    # representation error of tau-0.5 = 3e-3 with this ulp is < 1e-5 relative
    assert ulp / 2.0 / 3.0e-3 < 1.0e-5
    # the rounding error of c = 1 - 1/tau reproduces X17's e_param at the anchor
    x17 = json.loads((v.DOCS / "X17_fp32_viscosity_recovery.json").read_text(encoding="utf-8"))
    row = next(r for r in x17["config_table"] if r["config"] == "anchor_L60")
    tau, delta = float(row["tau"]), float(row["delta"])
    c32 = float(np.float32(1.0 - 1.0 / tau))
    e_recomputed = (1.0 / (1.0 - c32) - 0.5) / delta - 1.0
    e_reported = row["param_rounding"]["e_param"]
    assert abs(e_recomputed - e_reported) <= 1e-3 * abs(e_reported)
    assert abs(e_reported) > 1e-3  # order 0.4 %: the real anchor penalty


def test_claims_and_recompute_are_machine_consistent() -> None:
    """Every adjudicated claim carries numbers and a verdict from the vocabulary."""
    claims = json.loads((v.DOCS / "CHSP1_claims.json").read_text(encoding="utf-8"))
    ids = [c["id"] for c in claims["claims"]]
    assert ids == [f"K{i}" for i in range(1, 14)], ids
    allowed = {"CONFIRMED", "REFUTED", "UNVERIFIABLE"}
    for c in claims["claims"]:
        assert c["verdict"] in allowed, (c["id"], c["verdict"])
        assert c.get("my_number") is not None or c.get("my_numbers") or c.get("subverdicts"), c["id"]
    allowed_dispatch = {"可派", "缓派", "改后派"}
    for key in ("D1", "D2", "D3", "D4"):
        entry = claims["dispatch_verdicts"][key]
        assert isinstance(entry, dict) and entry["verdict"] in allowed_dispatch, key
        assert len(entry["reason"]) > 40, key
    recompute = json.loads((v.DOCS / "CHSP1_recompute.json").read_text(encoding="utf-8"))
    for i in range(1, 14):
        assert f"K{i}" in recompute["sections"], i
        assert "error" not in recompute["sections"][f"K{i}"], recompute["sections"][f"K{i}"]


def main() -> int:
    tests = [(name, fn) for name, fn in sorted(globals().items()) if name.startswith("test_")]
    failed = 0
    for name, fn in tests:
        try:
            fn()
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"FAIL {name} ({exc.__class__.__name__}: {str(exc)[:160]})")
        else:
            print(f"PASS {name}")
    print(f"TOTAL: {len(tests) - failed} passed, {failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
