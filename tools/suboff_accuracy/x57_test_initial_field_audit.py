"""Tests for the independent X57 audit of X50 initial-field metrics."""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import pytest

from tools.suboff_accuracy import x57_initial_field_audit as audit

REPO_ROOT = Path(__file__).resolve().parents[2]


def _rows(values: list[float], steps: list[int] | None = None) -> list[tuple[float, float, float, float]]:
    steps = steps or list(range(1, len(values) + 1))
    return [(float(step), float(value), 0.0, 0.0) for step, value in zip(steps, values)]


@pytest.fixture(scope="module")
def source() -> dict:
    return json.loads((REPO_ROOT / audit.DEFAULT_X50_JSON).read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def payload() -> dict:
    return audit.build_payload(REPO_ROOT)


def test_parse_valid_history() -> None:
    rows = audit.parse_fx_text(audit.format_fx_text(_rows([float(i) for i in range(1, 11)])))
    assert len(rows) == 10
    assert rows[0][0] == 1.0
    assert rows[-1][0] == 10.0


def test_parse_rejects_bad_header() -> None:
    with pytest.raises(ValueError, match="header"):
        audit.parse_fx_text("step fx fy fz\n" + "\n".join(f"{i} 1 0 0" for i in range(1, 9)))


def test_parse_rejects_nondense_steps() -> None:
    text = audit.format_fx_text(_rows([1.0] * 8, [1, 2, 4, 5, 6, 7, 8, 9]))
    with pytest.raises(ValueError, match="dense integers"):
        audit.parse_fx_text(text)


def test_parse_rejects_noninteger_steps() -> None:
    text = audit.format_fx_text(_rows([1.0] * 8, [1, 2, 3, 4, 5, 6, 7, 8.5]))
    with pytest.raises(ValueError, match="dense integers"):
        audit.parse_fx_text(text)


def test_parse_rejects_nonfinite_history() -> None:
    text = audit.format_fx_text(_rows([1.0] * 7 + [float("nan")]))
    with pytest.raises(ValueError, match="non-finite"):
        audit.parse_fx_text(text)


def test_parse_rejects_short_history() -> None:
    with pytest.raises(ValueError, match="eight"):
        audit.parse_fx_text(audit.format_fx_text(_rows([1.0] * 7)))


def test_format_parse_roundtrip() -> None:
    rows = _rows([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
    assert audit.parse_fx_text(audit.format_fx_text(rows)) == rows


def test_recompute_supports_strong_synthetic_removal() -> None:
    steps = list(range(1, 81))
    uniform = _rows([1.0 + 0.001 * step + 0.5 * ((-1.0) ** step) for step in steps])
    rest = _rows([1.0 + 0.001 * step + 0.05 * ((-1.0) ** step) for step in steps])
    metrics = audit.recompute_x50_metrics(uniform, rest, 0.05)
    assert metrics["transient_removal_supported"] is True
    assert metrics["ratios"]["startup_l1_rest_over_uniform"] < 0.2
    assert metrics["ratios"]["period2_alt_rest_over_uniform"] < 0.2


def test_recompute_real_case_l12(source: dict) -> None:
    case = source["cases"][0]
    uniform = audit.parse_fx_text(case["runs"]["uniform"]["fx_text"])
    rest = audit.parse_fx_text(case["runs"]["rest"]["fx_text"])
    independent = audit.recompute_x50_metrics(uniform, rest, 0.05)
    comparison = audit.compare_metrics(independent, case["metrics"])
    assert comparison["pass"] is True
    assert comparison["max_relative_diff"] <= 1e-12


def test_recompute_real_case_l20(source: dict) -> None:
    case = source["cases"][1]
    uniform = audit.parse_fx_text(case["runs"]["uniform"]["fx_text"])
    rest = audit.parse_fx_text(case["runs"]["rest"]["fx_text"])
    independent = audit.recompute_x50_metrics(uniform, rest, 0.05)
    comparison = audit.compare_metrics(independent, case["metrics"])
    assert comparison["pass"] is True
    assert comparison["max_relative_diff"] <= 1e-12


def test_compare_metrics_detects_tampering(source: dict) -> None:
    case = source["cases"][0]
    uniform = audit.parse_fx_text(case["runs"]["uniform"]["fx_text"])
    rest = audit.parse_fx_text(case["runs"]["rest"]["fx_text"])
    independent = audit.recompute_x50_metrics(uniform, rest, 0.05)
    tampered = copy.deepcopy(case["metrics"])
    tampered["common_tail_mean"] += 1.0
    comparison = audit.compare_metrics(independent, tampered)
    assert comparison["pass"] is False
    assert comparison["mismatches"]


def test_compare_metrics_exact_payload(source: dict) -> None:
    case = source["cases"][0]
    uniform = audit.parse_fx_text(case["runs"]["uniform"]["fx_text"])
    rest = audit.parse_fx_text(case["runs"]["rest"]["fx_text"])
    independent = audit.recompute_x50_metrics(uniform, rest, 0.05)
    assert audit.compare_metrics(independent, case["metrics"])["pass"] is True


def test_all_four_raw_history_hashes_match(payload: dict) -> None:
    assert payload["summary"]["n_force_histories"] == 4
    assert payload["summary"]["n_sha_matches"] == 4
    assert all(row["sha_match"] for row in payload["raw_history_checks"])


def test_l1_sensitivity_has_32_rows(payload: dict) -> None:
    assert payload["summary"]["n_l1_ratios"] == 32
    assert len(payload["sensitivity"]["l1"]) == 32


def test_all_l1_ratios_are_above_threshold(payload: dict) -> None:
    assert payload["summary"]["all_l1_ratios_above_threshold"] is True
    assert payload["summary"]["min_l1_ratio"] > 0.50


def test_l1_ratio_range_matches_preregistered_envelope(payload: dict) -> None:
    assert 0.75 <= payload["summary"]["min_l1_ratio"] <= 0.98
    assert 0.75 <= payload["summary"]["max_l1_ratio"] <= 0.98


def test_period2_sensitivity_has_six_rows(payload: dict) -> None:
    assert payload["summary"]["n_period2_ratios"] == 6
    assert len(payload["sensitivity"]["period2"]) == 6


def test_all_period2_ratios_are_above_threshold(payload: dict) -> None:
    assert payload["summary"]["all_period2_ratios_above_threshold"] is True
    assert payload["summary"]["min_period2_ratio"] > 0.20


def test_detrended_parity_rejects_pure_linear_trend() -> None:
    values = [1.0 + 0.01 * step for step in range(1, 81)]
    assert audit._period2_amplitude(values, "detrended_parity") < 1e-12


def test_projection_is_nonzero_for_pure_linear_trend() -> None:
    values = [1.0 + 0.01 * step for step in range(1, 81)]
    assert audit._period2_amplitude(values, "projection") > 1e-3


def test_second_difference_recovers_exact_period2_amplitude() -> None:
    values = [3.0 + 0.02 * step + 0.4 * ((-1.0) ** step) for step in range(1, 81)]
    assert audit._period2_amplitude(values, "second_difference") == pytest.approx(0.4, rel=1e-14)


def test_sustained_entry_rejects_single_touch() -> None:
    values = [1.0] + [10.0] * 59 + [1.0] * 20
    assert audit._sustained_entry(values, 1.0, 0.05, min_run=5) == 61


def test_defect_probe_nondense_steps(payload: dict) -> None:
    probe = payload["defect_probes"]["non_dense_steps"]
    assert probe["target_accepted"] is True
    assert probe["independent_rejected"] is True
    assert probe["defect_reproduced"] is True


def test_defect_probe_single_touch(payload: dict) -> None:
    probe = payload["defect_probes"]["single_touch_entry"]
    assert probe["target_uniform_first_step"] == 1
    assert probe["target_rest_first_step"] == 1
    assert probe["independent_uniform_sustained_step"] == 61
    assert probe["independent_rest_sustained_step"] == 61
    assert probe["defect_reproduced"] is True


def test_defect_probe_linear_trend_projection(payload: dict) -> None:
    probe = payload["defect_probes"]["linear_trend_projection"]
    assert probe["target_period2_ratio_pass"] is True
    assert probe["independent_uniform_detrended_parity"] < 1e-12
    assert probe["independent_rest_detrended_parity"] < 1e-12
    assert probe["defect_reproduced"] is True


def test_three_defects_are_reproduced(payload: dict) -> None:
    assert payload["defect_probes"]["n_defects_reproduced"] == 3


def test_production_claims_are_located(payload: dict) -> None:
    claims = payload["production_claim_audit"]["claims"]
    assert payload["production_claim_audit"]["n_claims"] == 2
    assert {claim["path"] for claim in claims} == {
        "src/tensorlbm/suboff_fast_cpu.py",
        "src/tensorlbm/suboff_ad.py",
    }
    assert all(claim["supported_by_x50_micro_evidence"] is False for claim in claims)


def test_payload_summary_is_audit_pass(payload: dict) -> None:
    summary = payload["summary"]
    assert summary["all_recomputations_pass"] is True
    assert summary["x50_negative_conclusion_robust"] is True
    assert summary["production_wording_supported"] is False
    assert summary["audit_pass"] is True


def test_payload_binds_source_commit_and_hashes(payload: dict) -> None:
    assert len(payload["source"]["x50_tool_commit"]) == 40
    assert len(payload["source"]["x50_evidence_sha256"]) == 64
    assert len(payload["source"]["x50_tool_sha256"]) == 64
    assert len(payload["preregistration"]["sha256"]) == 64


def test_source_commit_fallback_for_archive_without_git(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(audit, "_last_commit_for_path", lambda repo_root, relative_path: "unavailable")
    archived = audit.build_payload(REPO_ROOT)
    assert archived["source"]["x50_tool_commit"] == "bf7c468cda41b05f9c75cdd0535f1921a3b7920d"


def test_check_payload_detects_top_level_tampering(payload: dict) -> None:
    tampered = copy.deepcopy(payload)
    tampered["summary"]["n_sha_matches"] = 3
    assert audit.check_payload(tampered, payload) == ["/summary"]


def test_render_markdown_contains_key_numbers(payload: dict) -> None:
    markdown = audit.render_markdown(payload)
    assert f"{payload['summary']['min_l1_ratio']:.12g}" in markdown
    assert f"{payload['summary']['min_period2_ratio']:.12g}" in markdown
    assert "Defects reproduced: **3/3**" in markdown
    assert "not a stationarity or experimental" in markdown


def test_selftest_cli_passes(capsys: pytest.CaptureFixture[str]) -> None:
    assert audit.main(["selftest", "--repo-root", str(REPO_ROOT)]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["selftest"] == "PASS"


def test_run_and_check_cli_roundtrip(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    json_path = tmp_path / "audit.json"
    md_path = tmp_path / "audit.md"
    base = ["--repo-root", str(REPO_ROOT), "--json", str(json_path), "--md", str(md_path)]
    assert audit.main(["run", *base]) == 0
    capsys.readouterr()
    assert audit.main(["check", *base]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["pass"] is True
    assert result["audit_pass"] is True


def test_build_rejects_wrong_lane(tmp_path: Path) -> None:
    source = json.loads((REPO_ROOT / audit.DEFAULT_X50_JSON).read_text(encoding="utf-8"))
    source["lane"] = "NOT-X50"
    path = tmp_path / "wrong.json"
    path.write_text(json.dumps(source), encoding="utf-8")
    with pytest.raises(ValueError, match="not lane X50"):
        audit.build_payload(REPO_ROOT, x50_path=path)


def test_l1_reference_modes_are_distinct_on_real_data(source: dict) -> None:
    case = source["cases"][0]
    uniform = [row[1] for row in audit.parse_fx_text(case["runs"]["uniform"]["fx_text"])]
    rest = [row[1] for row in audit.parse_fx_text(case["runs"]["rest"]["fx_text"])]
    ratios = {
        mode: audit._l1_for_reference(uniform, rest, 40, mode)[2]
        for mode in audit.L1_REFERENCES
    }
    assert len(set(round(value, 12) for value in ratios.values())) == 4


def test_no_nonfinite_numbers_in_payload(payload: dict) -> None:
    text = json.dumps(payload, allow_nan=False)
    assert "NaN" not in text
    assert "Infinity" not in text
    assert math.isfinite(payload["summary"]["max_recompute_relative_diff"])
