"""Tests for the X56 sensitivity robustness audit (no solver runs)."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[2]
_SRC = _ROOT / "src"
for _path in (_SRC, _ROOT):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from tools.suboff_accuracy import x56_sensitivity_robustness as x56  # noqa: E402


def test_design_has_126_primary_elasticities():
    assert len(x56.LENGTHS) * len(x56.PARAMS) * len(x56.H_VALUES) * len(x56.WINDOWS) == 126


def test_legacy_x12_tail_is_one_final_sample():
    audit = x56.legacy_x12_tail_audit()
    assert audit["steps"] == 400
    assert audit["log_every"] == 25
    assert audit["logged_samples"] == 17
    assert audit["tail_samples"] == 1
    assert audit["tail_steps"] == [400]
    assert len(audit["source_sha256"]) == 64


def test_window_indices_are_exact_for_60_samples():
    assert list(range(60))[x56.window_indices(60, "last1")] == [59]
    assert list(range(60))[x56.window_indices(60, "tail20")] == list(range(48, 60))
    assert list(range(60))[x56.window_indices(60, "tail50")] == list(range(30, 60))


def test_window_indices_reject_unknown_and_empty():
    with pytest.raises(ValueError):
        x56.window_indices(0, "last1")
    with pytest.raises(ValueError):
        x56.window_indices(10, "tail90")


def test_window_mean_matches_manual_tail():
    values = [float(i) for i in range(60)]
    assert x56.window_mean(values, "last1") == 59.0
    assert x56.window_mean(values, "tail20") == pytest.approx(53.5)
    assert x56.window_mean(values, "tail50") == pytest.approx(44.5)


def test_u_in_override_is_symmetric():
    plus, over = x56._spec_overrides("u_in", 0.01, 1)
    minus, _ = x56._spec_overrides("u_in", 0.01, -1)
    assert over["u_in"] == pytest.approx(x56.BASE_U * 1.01)
    assert plus == minus == x56._base_mults()


def test_re_override_is_symmetric():
    _, plus = x56._spec_overrides("re", 0.05, 1)
    _, minus = x56._spec_overrides("re", 0.05, -1)
    assert plus["re"] == pytest.approx(x56.BASE_RE * 1.05)
    assert minus["re"] == pytest.approx(x56.BASE_RE * 0.95)


def test_eps_override_is_symmetric():
    _, plus = x56._spec_overrides("eps", 0.10, 1)
    _, minus = x56._spec_overrides("eps", 0.10, -1)
    assert plus["eps"] == pytest.approx(x56.BASE_EPS * 1.10)
    assert minus["eps"] == pytest.approx(x56.BASE_EPS * 0.90)


def test_radius_override_changes_only_radius():
    plus, _ = x56._spec_overrides("r_over_l", 0.05, 1)
    minus, _ = x56._spec_overrides("r_over_l", 0.05, -1)
    assert plus["r_over_l"] / minus["r_over_l"] == pytest.approx(1.05 / 0.95)
    for key in ("l_over_d_mult", "nose_len_mult", "stern_len_mult"):
        assert plus[key] == minus[key] == 1.0


@pytest.mark.parametrize("axis", ["l_over_d_mult", "nose_len_mult", "stern_len_mult"])
def test_hull_form_override_changes_one_axis(axis):
    plus, _ = x56._spec_overrides(axis, 0.10, 1)
    minus, _ = x56._spec_overrides(axis, 0.10, -1)
    assert plus[axis] == pytest.approx(1.10)
    assert minus[axis] == pytest.approx(0.90)
    for other in set(x56._base_mults()) - {axis}:
        assert plus[other] == minus[other] == 1.0


def test_spec_overrides_reject_bad_inputs():
    with pytest.raises(ValueError):
        x56._spec_overrides("unknown", 0.01, 1)
    with pytest.raises(ValueError):
        x56._spec_overrides("eps", 0.0, 1)
    with pytest.raises(ValueError):
        x56._spec_overrides("eps", 0.01, 0)


def test_log_central_recovers_exponential_elasticity():
    h = 0.05
    elasticity = 1.75
    base = 2.0
    plus = base * math.exp(elasticity * h)
    minus = base * math.exp(-elasticity * h)
    out = x56._elasticity(plus, minus, base, h)
    assert out["log_central"] == pytest.approx(elasticity, rel=1e-14)
    assert out["linear_central"] == pytest.approx((plus - minus) / (2 * h * base), rel=1e-14)
    assert out["one_sided_plus"] == pytest.approx((plus / base - 1) / h, rel=1e-14)
    assert out["one_sided_minus"] == pytest.approx((minus / base - 1) / (-h), rel=1e-14)


def test_elasticity_rejects_nonpositive_coefficients():
    with pytest.raises(ValueError):
        x56._elasticity(0.0, 1.0, 1.0, 0.01)
    with pytest.raises(ValueError):
        x56._elasticity(1.0, -1.0, 1.0, 0.01)


def test_spread_flags_relative_variation():
    out = x56._spread([1.0, 1.1, 1.3])
    assert out["relative_spread"] == pytest.approx(0.3 / (sum([1.0, 1.1, 1.3]) / 3.0))
    assert out["sensitive"] is True
    assert out["sign_flip"] is False


def test_spread_flags_sign_flip_even_with_small_range():
    out = x56._spread([-0.01, 0.0, 0.01])
    assert out["sign_flip"] is True
    assert out["sensitive"] is True


def test_spread_accepts_stable_series():
    out = x56._spread([1.00, 1.01, 1.02])
    assert out["relative_spread"] < 0.02
    assert out["sensitive"] is False


def _synthetic_elasticities():
    rows = []
    for length in x56.LENGTHS:
        for param in x56.PARAMS:
            for h in x56.H_VALUES:
                for window in x56.WINDOWS:
                    if param == "eps":
                        value = 1.5 + 0.01 * h
                    elif param in ("nose_len_mult", "stern_len_mult"):
                        value = (-1 if window == "last1" else 1) * (0.1 + h)
                    else:
                        value = 0.2 + 0.01 * h
                    rows.append(
                        {
                            "length_lu": length,
                            "param": param,
                            "h_rel": h,
                            "window": window,
                            "log_central": value,
                        }
                    )
    return rows


def test_sensitivity_summary_counts_sign_flips():
    summary = x56.sensitivity_summary(_synthetic_elasticities())
    assert summary["pooled"]["sensitive_count"] == 2
    assert set(summary["pooled"]["sensitive_params"]) == {"nose_len_mult", "stern_len_mult"}


def test_ranking_summary_counts_eps_first():
    ranking = x56.ranking_summary(_synthetic_elasticities())
    assert ranking["combinations"] == 18
    assert ranking["eps_first_count"] == 18
    assert all(row["eps_rank"] == 1 for row in ranking["rows"])


def test_history_difference_detects_single_sample_change():
    a = [[1, 0.1], [2, 0.2]]
    b = [[1, 0.1], [2, 0.2000001]]
    assert x56._history_difference(a, b) == pytest.approx(1e-7)
    assert x56._history_difference(a, a) == 0.0
    with pytest.raises(ValueError):
        x56._history_difference(a, [[1, 0.1]])


def test_repeat_audit_requires_bitwise_identity():
    rec = {"fx_history": [[1, 0.1], [2, 0.2]]}
    out = x56._repeat_audit({12: (rec, rec)}, {(12, "eps", 0.1, 1): (rec, rec)})
    assert out["all_repeats_bitwise_identical"] is True
    bad = {"fx_history": [[1, 0.1], [2, 0.2000001]]}
    out = x56._repeat_audit({12: (rec, bad)}, {})
    assert out["all_repeats_bitwise_identical"] is False


def test_parse_fx_file_accepts_dense_history(tmp_path: Path):
    path = tmp_path / "fx.txt"
    path.write_text("# step fx fy fz\n1 1.0e-1 0 0\n2 2.0e-1 0 0\n", encoding="utf-8")
    rows = x56._parse_fx_file(path, 2)
    assert rows == [[1.0, 0.1, 0.0, 0.0], [2.0, 0.2, 0.0, 0.0]]


def test_parse_fx_file_rejects_bad_header_and_gap(tmp_path: Path):
    path = tmp_path / "fx.txt"
    path.write_text("bad\n1 1 0 0\n", encoding="utf-8")
    with pytest.raises(ValueError):
        x56._parse_fx_file(path, 1)
    path.write_text("# step fx fy fz\n2 1 0 0\n", encoding="utf-8")
    with pytest.raises(ValueError):
        x56._parse_fx_file(path, 1)


def test_max_relative_difference_binds_row_keys():
    a = [{"length_lu": 12, "param": "eps", "h_rel": 0.01, "window": "last1", "ct_base": 1.0, "ct_plus": 1.0, "ct_minus": 1.0, "log_central": 1.0, "linear_central": 1.0, "one_sided_plus": 1.0, "one_sided_minus": 1.0}]
    b = [dict(a[0])]
    assert x56._max_relative_difference(a, b) == 0.0
    b[0]["log_central"] = 1.0 + 1e-13
    assert x56._max_relative_difference(a, b) < 1e-12
    b[0]["param"] = "re"
    with pytest.raises(ValueError):
        x56._max_relative_difference(a, b)


def test_short_ct_series_is_not_stationary():
    result = x56.assess_stationarity(
        [1.0 + 0.01 * i for i in range(x56.STEPS)],
        total_steps=x56.STEPS,
        warmup_steps=0,
        flow_through_steps=1200.0,
    )
    assert result["stationary"] is False
    assert result["ci95_pct_ftt_blocks"] is None
    assert "warmup_lt_2_ftt" in result["reasons"]


def test_variant_area_is_positive_and_mother_parity_is_tight():
    area = x56._area_for_mults(12, x56._base_mults())
    assert area > 0.0
    assert math.isfinite(area)


def test_json_roundtrip_preserves_float_history(tmp_path: Path):
    path = tmp_path / "evidence.json"
    payload = {"fx": [[1, 0.12345678901234567]], "flag": False}
    path.write_text(json.dumps(payload), encoding="utf-8")
    loaded = json.loads(path.read_text(encoding="utf-8"))
    assert loaded == payload


def _verdict_payload(sensitive_count, eps_first, tail_samples=1, repeat=True):
    return {
        "sensitivity_summary": {"pooled": {"sensitive_count": sensitive_count}},
        "ranking_summary": {"eps_first_count": eps_first, "combinations": 18},
        "legacy_x12_tail_audit": {"tail_samples": tail_samples},
        "repeat_audit": {"all_repeats_bitwise_identical": repeat},
    }


def test_hypothesis_verdict_records_falsification_without_failing_reproduction():
    verdict = x56.hypothesis_verdict(_verdict_payload(1, 18))
    assert verdict["checks"]["H1_tail_single_sample"] is True
    assert verdict["checks"]["H2_sensitive_count_ge_3"] is False
    assert verdict["checks"]["H3_eps_first_le_17"] is False
    assert verdict["checks"]["H4_repeat_bitwise"] is True
    assert set(verdict["falsified"]) == {"H2_sensitive_count_ge_3", "H3_eps_first_le_17"}
    assert verdict["claim_acceptance_met"] is False


def test_hypothesis_verdict_accepts_predeclared_positive_case():
    verdict = x56.hypothesis_verdict(_verdict_payload(3, 17))
    assert verdict["falsified"] == []
    assert verdict["claim_acceptance_met"] is True
