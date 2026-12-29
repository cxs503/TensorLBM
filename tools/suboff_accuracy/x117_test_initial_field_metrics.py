"""Invariant and adversarial tests for the X117 hardened initial-field metrics."""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import numpy as np
import pytest

from tools.suboff_accuracy import x117_initial_field_metrics as x117

REPO_ROOT = Path(__file__).resolve().parents[2]


def array(values: list[float], steps: list[float] | None = None) -> np.ndarray:
    step_values = steps if steps is not None else list(range(1, len(values) + 1))
    return np.column_stack(
        (
            np.asarray(step_values, dtype=np.float64),
            np.asarray(values, dtype=np.float64),
            np.zeros(len(values), dtype=np.float64),
            np.zeros(len(values), dtype=np.float64),
        )
    )


def fx_text(values: list[float], steps: list[float] | None = None) -> str:
    step_values = steps if steps is not None else list(range(1, len(values) + 1))
    lines = ["# step fx fy fz"]
    lines.extend(
        f"{step:.17g} {value:.17g} 0 0"
        for step, value in zip(step_values, values)
    )
    return "\n".join(lines) + "\n"


@pytest.fixture(scope="module")
def payload() -> dict:
    return x117.build_payload(REPO_ROOT)


def test_parse_valid_history() -> None:
    parsed = x117.parse_fx_text(fx_text([float(i) for i in range(1, 11)]))
    assert parsed.shape == (10, 4)
    assert parsed[0, 0] == 1
    assert parsed[-1, 0] == 10


def test_parse_rejects_bad_header() -> None:
    with pytest.raises(ValueError, match="header"):
        x117.parse_fx_text("step fx fy fz\n" + "\n".join(f"{i} 1 0 0" for i in range(1, 9)))


def test_parse_rejects_nondense_steps() -> None:
    with pytest.raises(ValueError, match="dense integers"):
        x117.parse_fx_text(fx_text([1.0] * 8, [1, 2, 4, 5, 6, 7, 8, 9]))


def test_parse_rejects_noninteger_steps() -> None:
    with pytest.raises(ValueError, match="dense integers"):
        x117.parse_fx_text(fx_text([1.0] * 8, [1, 2, 3, 4, 5, 6, 7, 8.5]))


def test_parse_rejects_nonfinite_history() -> None:
    with pytest.raises(ValueError, match="non-finite"):
        x117.parse_fx_text(fx_text([1.0] * 7 + [float("nan")]))


def test_parse_rejects_short_history() -> None:
    with pytest.raises(ValueError, match="eight"):
        x117.parse_fx_text(fx_text([1.0] * 7))


def test_metrics_reject_1d_input() -> None:
    with pytest.raises(ValueError, match="shape"):
        x117.metrics_numpy(np.ones(80), np.ones(80))


def test_metrics_reject_mismatched_shapes() -> None:
    with pytest.raises(ValueError, match="matching shape"):
        x117.metrics_numpy(array([1.0] * 80), array([1.0] * 79))


def test_metrics_reject_wrong_column_count() -> None:
    with pytest.raises(ValueError, match="shape"):
        x117.metrics_numpy(array([1.0] * 80)[:, :3], array([1.0] * 80)[:, :3])


def test_metrics_reject_too_few_samples() -> None:
    with pytest.raises(ValueError, match="eight"):
        x117.metrics_numpy(array([1.0] * 7), array([1.0] * 7))


def test_metrics_reject_nonfinite_uniform() -> None:
    uniform = array([1.0] * 80)
    uniform[3, 1] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        x117.metrics_numpy(uniform, array([1.0] * 80))


def test_metrics_reject_nonfinite_rest() -> None:
    rest = array([1.0] * 80)
    rest[3, 1] = float("inf")
    with pytest.raises(ValueError, match="non-finite"):
        x117.metrics_numpy(array([1.0] * 80), rest)


def test_metrics_reject_nondense_uniform_steps() -> None:
    uniform = array([1.0] * 80)
    uniform[2, 0] = 4.0
    with pytest.raises(ValueError, match="uniform force steps"):
        x117.metrics_numpy(uniform, array([1.0] * 80))


def test_metrics_reject_nondense_rest_steps() -> None:
    rest = array([1.0] * 80)
    rest[2, 0] = 4.0
    with pytest.raises(ValueError, match="rest force steps"):
        x117.metrics_numpy(array([1.0] * 80), rest)


def test_metrics_reject_noninteger_steps() -> None:
    with pytest.raises(ValueError, match="dense integers"):
        x117.metrics_numpy(array([1.0] * 8, [1, 2, 3, 4, 5, 6, 7, 8.5]), array([1.0] * 8))


def test_metrics_reject_zero_common_tail() -> None:
    with pytest.raises(ValueError, match="common tail mean is zero"):
        x117.metrics_numpy(array([0.0] * 80), array([0.0] * 80))


def test_metrics_reject_nonfinite_metric() -> None:
    with pytest.raises(ValueError, match="non-finite"):
        x117.metrics_numpy(array([1e308] * 80), array([1e308] * 80))



def test_metrics_reject_complex_input_without_discarding_imaginary_part() -> None:
    uniform = array([1.0] * 80).astype(np.complex128)
    uniform[3, 1] = 1.0 + 2.0j
    with pytest.raises(ValueError, match="real-valued"):
        x117.metrics_numpy(uniform, array([1.0] * 80))


def test_python_metrics_convert_overflow_to_value_error() -> None:
    text = fx_text([1e308] * 80)
    with pytest.raises(ValueError, match="non-finite"):
        x117.metrics_python(text, text)


def test_compare_metrics_rejects_nonfinite_values() -> None:
    result = x117.compare_metrics({"x": float("inf")}, {"x": float("inf")})
    assert result["pass"] is False
    assert result["mismatches"][0]["rel_diff"] is None


def test_pure_linear_trend_cannot_pass_period2_gate() -> None:
    steps = np.arange(1, 81, dtype=np.float64)
    uniform = array((1.0 + 0.01 * steps).tolist())
    rest = array((1.0 + 0.001 * steps).tolist())
    metric = x117.metrics_numpy(uniform, rest)
    assert metric["ratios"]["period2_detrended_parity_rest_over_uniform"] is None
    assert metric["hypothesis_checks"]["period2_detrended_parity_ratio_pass"] is False
    assert metric["transient_removal_supported"] is False


def test_single_touch_is_not_sustained_entry() -> None:
    uniform_values = [1.0] + [10.0] * 59 + [1.0] * 20
    rest_values = [1.0, 1.0] + [10.0] * 58 + [1.0] * 20
    metric = x117.metrics_numpy(array(uniform_values), array(rest_values))
    assert metric["uniform"]["first_inside_band_step"] == 1
    assert metric["uniform"]["first_sustained_inside_band_step"] == 61
    assert metric["rest"]["first_sustained_inside_band_step"] == 61


def test_missing_sustained_entry_cannot_support_removal() -> None:
    values = [9.0 if step % 2 == 0 else 11.0 for step in range(1, 81)]
    metric = x117.metrics_numpy(array(values), array(values))
    assert metric["uniform"]["first_sustained_inside_band_step"] is None
    assert metric["hypothesis_checks"]["sustained_entry_pass"] is None
    assert metric["transient_removal_supported"] is False


def test_zero_uniform_transient_ratio_is_fail_closed() -> None:
    metric = x117.metrics_numpy(array([1.0] * 80), array([1.0] * 80))
    assert metric["ratios"]["startup_l1_rest_over_uniform"] is None
    assert metric["transient_removal_supported"] is False


def test_strong_decaying_transient_can_support_removal() -> None:
    steps = np.arange(1, 81, dtype=np.float64)
    uniform = 1.0 + 0.5 * np.exp(-steps / 10.0) + 0.2 * ((-1.0) ** steps) * np.exp(-steps / 20.0)
    rest = 1.0 + 0.05 * np.exp(-steps / 10.0) + 0.02 * ((-1.0) ** steps) * np.exp(-steps / 20.0)
    metric = x117.metrics_numpy(array(uniform.tolist()), array(rest.tolist()))
    assert metric["ratios"]["startup_l1_rest_over_uniform"] <= 0.5
    assert metric["ratios"]["period2_detrended_parity_rest_over_uniform"] <= 0.2
    assert metric["hypothesis_checks"]["sustained_entry_pass"] is True
    assert metric["transient_removal_supported"] is True


def test_independent_implementations_match_on_random_histories() -> None:
    rng = np.random.default_rng(117)
    uniform = 1.0 + rng.normal(0.0, 0.1, 80)
    rest = 1.0 + rng.normal(0.0, 0.05, 80)
    primary = x117.metrics_numpy(array(uniform.tolist()), array(rest.tolist()))
    independent = x117.metrics_python(fx_text(uniform.tolist()), fx_text(rest.tolist()))
    assert x117.compare_metrics(primary, independent)["pass"] is True


def test_python_parser_rejects_mismatched_step_columns() -> None:
    with pytest.raises(ValueError, match="dense integers"):
        x117.metrics_python(fx_text([1.0] * 8), fx_text([1.0] * 8, [1, 2, 3, 4, 5, 6, 7, 9]))


def test_compare_metrics_detects_tampering() -> None:
    metric = x117.metrics_numpy(array([1.0] * 80), array([1.0] * 80))
    changed = copy.deepcopy(metric)
    changed["common_tail_mean"] += 1.0
    result = x117.compare_metrics(changed, metric)
    assert result["pass"] is False
    assert result["mismatches"][0]["path"] == "/common_tail_mean"


def test_compare_metrics_handles_zero_reference() -> None:
    result = x117.compare_metrics({"x": 1.0}, {"x": 0.0})
    assert result["pass"] is False
    assert result["mismatches"][0]["rel_diff"] is None


def test_payload_has_four_matching_history_hashes(payload: dict) -> None:
    assert payload["summary"]["n_force_histories"] == 4
    assert payload["summary"]["n_history_sha_matches"] == 4
    for case in payload["cases"]:
        assert all(case["histories"][arm]["sha_match"] for arm in ("uniform", "rest"))


def test_payload_independent_recompute_gate(payload: dict) -> None:
    assert payload["summary"]["max_independent_recompute_rel_diff"] <= 1e-12
    assert payload["summary"]["all_independent_recomputes_pass"] is True


def test_payload_matches_mapped_x50_metrics(payload: dict) -> None:
    assert payload["summary"]["max_x50_metric_rel_diff"] <= 1e-12
    assert payload["summary"]["all_x50_comparisons_pass"] is True


def test_payload_preserves_negative_x50_conclusion(payload: dict) -> None:
    assert payload["summary"]["n_not_stationary"] == 2
    assert payload["summary"]["n_transient_removal_supported"] == 0
    assert all(case["C_T"] is None for case in payload["cases"])


def test_payload_reproduces_all_x57_defects(payload: dict) -> None:
    assert payload["summary"]["n_x57_defects_reproduced"] == 3
    assert payload["x57_defect_projection"]["non_dense_steps"]["x117_rejected"] is True
    assert payload["x57_defect_projection"]["single_touch_entry"]["x117_uniform_sustained_step"] == 61
    assert payload["x57_defect_projection"]["linear_trend_projection"]["x117_transient_removal_supported"] is False


def test_payload_rejects_all_predeclared_adversarial_cases(payload: dict) -> None:
    assert payload["summary"]["n_adversarial_cases"] == 17
    assert payload["summary"]["n_adversarial_passed"] == 17
    assert payload["summary"]["all_adversarial_passed"] is True


def test_payload_detrended_ratios_match_preregistered_values(payload: dict) -> None:
    observed = {
        case["L"]: case["metrics"]["ratios"][
            "period2_detrended_parity_rest_over_uniform"
        ]
        for case in payload["cases"]
    }
    assert observed[12.0] == pytest.approx(0.7223570410461374, rel=1e-12)
    assert observed[20.0] == pytest.approx(0.469199657989, rel=1e-12)


def test_render_markdown_contains_computed_numbers(payload: dict) -> None:
    markdown = x117.render_markdown(payload)
    assert f"{payload['summary']['max_independent_recompute_rel_diff']:.12g}" in markdown
    assert "17/17" in markdown
    assert "0/2" in markdown


def test_check_payload_detects_top_level_tampering(payload: dict) -> None:
    changed = copy.deepcopy(payload)
    changed["summary"]["n_history_sha_matches"] = 3
    assert x117.check_payload(changed, payload) == ["/summary"]


def test_selftest_cli_passes(capsys: pytest.CaptureFixture[str]) -> None:
    assert x117.main(["selftest"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["selftest"] == "PASS"


def test_saved_evidence_check_passes(capsys: pytest.CaptureFixture[str]) -> None:
    assert x117.main(["check"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["check"] == "PASS"
    assert result["errors"] == []
