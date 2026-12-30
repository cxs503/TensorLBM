"""Tests for X169 soft-band effective-geometry inflation audit.

Covers (a) strict JSON parsing, (b) zero-solver geometry metrics at tiny L,
(c) the power-law fit helpers, (d) the strict fail-closed artifact gate with a battery
of predeclared mutations (each must be rejected) and one legal control (must pass).
"""

from __future__ import annotations

import copy
import json
import math
import sys
from pathlib import Path

import pytest

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent.parent
for _p in (str(_ROOT / "src"), str(_HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import x169_soft_band_geometry as x169  # noqa: E402


# --------------------------------------------------------------------------- #
# strict JSON parsing
# --------------------------------------------------------------------------- #
def test_parse_strict_json_rejects_duplicate_keys():
    with pytest.raises(ValueError, match="duplicate JSON key"):
        x169.parse_strict_json('{"a": 1, "a": 2}')


def test_parse_strict_json_rejects_nan_and_infinity():
    for token in ("NaN", "Infinity", "-Infinity"):
        with pytest.raises(ValueError, match="non-finite"):
            x169.parse_strict_json('{"x": %s}' % token)


def test_parse_strict_json_accepts_plain_object():
    assert x169.parse_strict_json('{"a": [1, 2.5, "s"]}') == {"a": [1, 2.5, "s"]}


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def test_compute_ct_matches_frozen_normalization():
    assert x169.compute_ct(0.2392716407775879) == 0.2392716407775879 / 0.315764851302


def test_require_real_rejects_bool_string_and_nonfinite():
    for bad in (True, "1.0", float("nan"), float("inf")):
        with pytest.raises(ValueError):
            x169._require_real(bad, "v")
    with pytest.raises(ValueError):
        x169._require_real(0.0, "v", positive=True)


def test_require_int_rejects_bool_and_float():
    for bad in (True, 1.0, -1, "3"):
        with pytest.raises(ValueError):
            x169._require_int(bad, "n")


def test_fit_power_recovers_exact_power_law():
    xs = [1.0, 2.0, 4.0, 8.0]
    ys = [3.0 * x ** 1.75 for x in xs]
    fit = x169._fit_power(xs, ys)
    assert fit["exponent"] == pytest.approx(1.75, rel=1e-12)
    assert fit["prefactor"] == pytest.approx(3.0, rel=1e-12)
    assert fit["R2"] == pytest.approx(1.0, abs=1e-12)
    assert fit["n"] == 4


def test_fit_power_r2_drops_with_noise():
    xs = [1.0, 2.0, 3.0, 4.0]
    clean = [x ** 2 for x in xs]
    noisy = [x ** 2 * (1.0 + 0.5 * (-1) ** i) for i, x in enumerate(xs)]
    assert x169._fit_power(xs, clean)["R2"] > x169._fit_power(xs, noisy)["R2"]


# --------------------------------------------------------------------------- #
# geometry-only metrics (tiny L, zero solver steps)
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def tiny_geom():
    # L=20 is the smallest grid in the audit ladder: at L=12 no cell centre falls
    # inside the 0.7-cell-radius hull, so the hard-mask reference is empty.
    return x169.geometry_metrics(20.0, 0.5)


def test_tiny_geometry_positive_and_finite(tiny_geom):
    for key in ("V_eff", "A_front_eff", "S_eff", "A_front_nom", "S_nom"):
        assert math.isfinite(tiny_geom[key]) and tiny_geom[key] > 0.0
    assert tiny_geom["V_hard"] >= 1 and tiny_geom["A_front_hard"] >= 1
    assert isinstance(tiny_geom["V_hard"], int) and isinstance(tiny_geom["A_front_hard"], int)


def test_tiny_geometry_window_is_exact(tiny_geom):
    assert tiny_geom["truncation_ok"] is True
    assert tiny_geom["boundary_s_max"] <= 1e-4
    assert tiny_geom["cells_evaluated"] == (tiny_geom["z_window"][1] - tiny_geom["z_window"][0]) * tiny_geom["grid"]["ny"] * tiny_geom["grid"]["nx"]


def test_tiny_geometry_nominal_references(tiny_geom):
    L = tiny_geom["L"]
    assert tiny_geom["A_front_nom"] == pytest.approx(math.pi * (tiny_geom["r_over_l"] * L) ** 2, rel=1e-12)
    assert tiny_geom["S_nom"] == pytest.approx(x169.ANALYTICAL_AREA_RATIO * L * L, rel=1e-12)
    assert tiny_geom["grid"]["nx"] == round(6.0 * L)
    assert tiny_geom["grid"]["ny"] == round(2.1 * L)


def test_tiny_geometry_ratios_match_base_values(tiny_geom):
    assert tiny_geom["A_front_eff_over_nom"] == pytest.approx(
        tiny_geom["A_front_eff"] / tiny_geom["A_front_nom"], rel=1e-12
    )
    assert tiny_geom["V_eff_over_V_hard"] == pytest.approx(
        tiny_geom["V_eff"] / tiny_geom["V_hard"], rel=1e-12
    )
    assert tiny_geom["S_eff_over_nom"] == pytest.approx(
        tiny_geom["S_eff"] / tiny_geom["S_nom"], rel=1e-12
    )


def test_effective_blockage_grows_with_eps_at_tiny_L():
    a = x169.geometry_metrics(16.0, 0.2)["A_front_eff"]
    b = x169.geometry_metrics(16.0, 0.5)["A_front_eff"]
    c = x169.geometry_metrics(16.0, 1.0)["A_front_eff"]
    assert a < b < c


def test_effective_wetted_area_exceeds_nominal_at_tiny_L(tiny_geom):
    assert tiny_geom["S_eff_over_nom"] >= 1.0


def test_geometry_metrics_rejects_invalid_inputs():
    for L, eps in ((0.0, 0.5), (-12.0, 0.5), (12.0, 0.0), (12.0, -0.5), (True, 0.5), (12.0, "0.5")):
        with pytest.raises(ValueError):
            x169.geometry_metrics(L, eps)


def test_resolution_scaling_fit_on_synthetic_geometry():
    geom = {}
    for L in x169.DEFAULT_LS:
        geom[f"L={float(L):g}"] = {
            "eps=0.5": {"A_front_eff_over_nom": 1.0 + 10.0 * float(L) ** -1.0}
        }
    res = x169.fit_resolution_scaling(geom, 0.5)
    assert res["fit"]["exponent"] == pytest.approx(-1.0, rel=1e-12)
    assert res["L_required_5pct"] == pytest.approx(200.0, rel=1e-9)
    assert res["L_required_2pct"] == pytest.approx(500.0, rel=1e-9)


def test_eps_scan_fit_inverts_budget():
    per = {}
    for eps in (0.1, 0.2, 0.4):
        per[f"eps={eps:g}"] = {"A_front_eff_over_nom": 1.0 + 2.0 * eps ** 1.5}
    out = x169.fit_eps_scan({"L=60": per})
    rec = out["L=60"]
    assert rec["fit"]["exponent"] == pytest.approx(1.5, rel=1e-12)
    assert rec["eps_for_5pct"] == pytest.approx((0.05 / 2.0) ** (1.0 / 1.5), rel=1e-9)


# --------------------------------------------------------------------------- #
# strict artifact gate: legal control + predeclared mutations
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def artifact():
    assert x169.OUT.exists(), "X169 evidence artifact missing"
    return x169.parse_strict_json(x169.OUT.read_text(encoding="utf-8"))


def _mutate_arm(payload, index=0, **updates):
    p = copy.deepcopy(payload)
    p["arms"][index].update(updates)
    return p


def _mutate_geom(payload, L="L=20", eps="eps=0.5", **updates):
    p = copy.deepcopy(payload)
    p["geometry"][L][eps].update(updates)
    return p


def _mutate_analysis(payload, **updates):
    p = copy.deepcopy(payload)
    p["analysis"].update(updates)
    return p


def _mutate_prov(payload, **updates):
    p = copy.deepcopy(payload)
    p["provenance"].update(updates)
    return p


def test_artifact_check_passes(artifact):
    ok, errs = x169.check(x169.OUT)
    assert ok, errs


def test_legal_control_accepted(artifact):
    x169.validate_payload(copy.deepcopy(artifact))


def _mutations(artifact):
    """Predeclared mutation battery: (name, mutated payload)."""
    e0 = artifact["arms"][0]["eps"]
    eps_key = f"eps={e0:g}"
    l0 = artifact["geometry"]["L=20"][eps_key]
    out = [
        ("schema", {**copy.deepcopy(artifact), "schema": "suboff-acc/x169/v0"}),
        ("unknown_top_key", {**copy.deepcopy(artifact), "extra": 1}),
        ("missing_analysis_key", (lambda p: (p.pop("analysis"), p)[1])(copy.deepcopy(artifact))),
        ("arm_ct_tampered", _mutate_arm(artifact, C_T=artifact["arms"][0]["C_T"] * 1.01)),
        ("arm_fx_string", _mutate_arm(artifact, fx_mean_tail=str(artifact["arms"][0]["fx_mean_tail"]))),
        ("arm_finite_false", _mutate_arm(artifact, finite=False)),
        ("arm_stationary_true", _mutate_arm(artifact, stationary="stationary")),
        ("arm_error_set", _mutate_arm(artifact, error="boom")),
        ("arm_ms_zero", _mutate_arm(artifact, ms_per_step=0.0)),
        ("arm_wall_negative", _mutate_arm(artifact, wall_s=-1.0)),
        ("arm_L_wrong", _mutate_arm(artifact, L=30.0)),
        ("arm_steps_wrong", _mutate_arm(artifact, steps=200)),
        ("arm_ftt_wrong", _mutate_arm(artifact, ftt_steps=1.0)),
        ("arms_eps_reordered", (lambda p: (p["arms"].reverse(), p)[1])(copy.deepcopy(artifact))),
        ("arms_short", (lambda p: (p["arms"].pop(), p)[1])(copy.deepcopy(artifact))),
        ("geom_truncation_false", _mutate_geom(artifact, truncation_ok=False)),
        ("geom_boundary_s", _mutate_geom(artifact, boundary_s_max=0.01)),
        ("geom_A_front_eff_neg", _mutate_geom(artifact, A_front_eff=-1.0)),
        ("geom_A_front_nom_bad", _mutate_geom(artifact, A_front_nom=l0["A_front_nom"] * 1.05)),
        ("geom_S_nom_bad", _mutate_geom(artifact, S_nom=l0["S_nom"] * 1.05)),
        ("geom_ratio_inconsistent", _mutate_geom(artifact, A_front_eff_over_nom=l0["A_front_eff_over_nom"] * 1.05)),
        ("geom_V_ratio_inconsistent", _mutate_geom(artifact, V_eff_over_V_hard=1.0)),
        ("geom_eps_mismatch", (lambda p: (p["geometry"]["L=20"]["eps=0.5"].__setitem__(
            "eps", 0.9), p)[1])(copy.deepcopy(artifact))),
        ("geom_L_mismatch", (lambda p: (p["geometry"]["L=20"]["eps=0.5"].__setitem__(
            "L", 99.0), p)[1])(copy.deepcopy(artifact))),
        ("geom_missing_eps_key", (lambda p: (p["geometry"]["L=20"].pop(eps_key), p)[1])(copy.deepcopy(artifact))),
        ("geom_extra_L_key", (lambda p: (p["geometry"].__setitem__("L=7", p["geometry"]["L=20"]), p)[1])(copy.deepcopy(artifact))),
        ("geom_V_eff_bool", _mutate_geom(artifact, V_eff=True)),
        ("analysis_ct_ladder", _mutate_analysis(artifact, C_T_ladder=[0.1, 0.2, 0.3, 0.4])),
        ("analysis_afront_ladder", _mutate_analysis(artifact, A_front_ladder=[1.0, 2.0, 3.0, 4.0])),
        ("analysis_eps_sorted", _mutate_analysis(artifact, eps_sorted=[0.3, 0.5, 1.0, 0.7])),
        ("analysis_fit_exponent", _mutate_analysis(
            artifact, fit_C_T_vs_A_front={**artifact["analysis"]["fit_C_T_vs_A_front"], "exponent": 9.99})),
        ("analysis_fit_r2", _mutate_analysis(
            artifact, fit_C_T_vs_A_front={**artifact["analysis"]["fit_C_T_vs_A_front"], "R2": 0.5})),
        ("replication_x155_ct", (lambda p: (p["analysis"]["x155_replication"][0].__setitem__(
            "C_T_x155", p["analysis"]["x155_replication"][0]["C_T_x155"] * 1.01), p)[1])(copy.deepcopy(artifact))),
        ("replication_rel_diff", (lambda p: (p["analysis"]["x155_replication"][0].__setitem__(
            "rel_diff", 0.5), p)[1])(copy.deepcopy(artifact))),
        ("replication_short", (lambda p: (p["analysis"]["x155_replication"].pop(), p)[1])(copy.deepcopy(artifact))),
        ("delta_inconsistent", (lambda p: (p["analysis"]["delta_table"]["L=20"][eps_key].__setitem__(
            "deltaA_over_A_nom", 123.0), p)[1])(copy.deepcopy(artifact))),
        ("scaling_exponent", (lambda p: (p["analysis"]["resolution_scaling"]["eps=0.5"]["fit"].__setitem__(
            "exponent", -2.0), p)[1])(copy.deepcopy(artifact))),
        ("scan_eps_list", (lambda p: (p["analysis"]["eps_scan"]["L=120"]["eps_list"].pop(), p)[1])
         (copy.deepcopy(artifact))),
        ("prov_arms_hash", _mutate_prov(artifact, arms_sha256="0" * 64)),
        ("prov_geom_hash", _mutate_prov(artifact, geometry_sha256="0" * 64)),
        ("prov_tool_hash", _mutate_prov(artifact, tool_sha256="abc")),
        ("prov_time_order", _mutate_prov(artifact, generated_utc="2026-12-30T00:00:00Z")),
        ("prov_utc_suffix", _mutate_prov(artifact, generated_utc="2026-12-30 10:00:00")),
    ]
    return out


def test_predeclared_mutations_all_rejected(artifact):
    mutations = _mutations(artifact)
    assert len(mutations) >= 20
    unrejected = []
    for name, payload in mutations:
        try:
            x169.validate_payload(payload)
        except ValueError:
            continue
        except Exception as exc:  # noqa: BLE001 - any rejection counts, but report type
            if isinstance(exc, (KeyError, TypeError, IndexError)):
                continue
        unrejected.append(name)
    assert unrejected == [], f"mutations accepted by the strict gate: {unrejected}"


def test_raw_json_duplicate_key_rejected_on_file(tmp_path, artifact):
    text = x169.OUT.read_text(encoding="utf-8")
    bad = text.replace('"schema"', '"schema": "x", "schema"', 1)
    f = tmp_path / "dup.json"
    f.write_text(bad, encoding="utf-8")
    ok, errs = x169.check(f)
    assert not ok and "duplicate" in errs[0]


def test_check_rejects_missing_file(tmp_path):
    ok, errs = x169.check(tmp_path / "nope.json")
    assert not ok and errs == ["artifact missing"]


def test_artifact_reports_expected_physics(artifact):
    an = artifact["analysis"]
    assert 1.0 < an["fit_C_T_vs_A_front"]["exponent"] < 2.0
    assert an["fit_C_T_vs_A_front"]["R2"] > 0.99
    assert an["x155_replication"] and all(r["rel_diff"] <= 1e-12 for r in an["x155_replication"])
    l120 = an["delta_table"]["L=120"]["eps=0.5"]["deltaA_over_A_nom"]
    l240 = an["delta_table"]["L=240"]["eps=0.5"]["deltaA_over_A_nom"]
    assert 0.0 < l240 < l120
    assert an["resolution_scaling"]["eps=0.5"]["fit"]["exponent"] < 0.0
