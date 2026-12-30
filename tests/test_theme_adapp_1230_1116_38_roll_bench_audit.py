"""Tests for the strict roll-stream AD benchmark evidence audit."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from tools.theme_adapp_1230_1116_38_roll_bench_audit import (
    AUDIT_SCHEMA,
    IMPLEMENTATIONS,
    MUTATION_NAMES,
    PHASES,
    SCOPES,
    StrictJSONError,
    apply_mutation,
    load_strict_json,
    mutation_json_text,
    run_mutation_suite,
    validate_path,
    validate_results,
)

ROOT = Path(__file__).resolve().parents[1]
CANONICAL = (
    ROOT
    / "docs"
    / "theme-adapp-1230-0850-71"
    / "theme_adapp_1230_0850_71_results.json"
)
TOOL = ROOT / "tools" / "theme_adapp_1230_1116_38_roll_bench_audit.py"


def _canonical_data() -> dict:
    return json.loads(CANONICAL.read_text(encoding="utf-8"))


def _write_json(tmp_path: Path, data: object, name: str = "result.json") -> Path:
    path = tmp_path / name
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


def _legacy_accepts(path: Path, tmp_path: Path) -> bool:
    from tools.theme_adapp_1230_0850_71_report import build_report

    new_log = tmp_path / "pytest_new.txt"
    related_log = tmp_path / "pytest_related.txt"
    new_log.write_text("1 passed\n", encoding="utf-8")
    related_log.write_text("1 passed\n", encoding="utf-8")
    try:
        build_report(path, new_log, related_log)
    except Exception:
        return False
    return True


def test_canonical_result_is_valid_and_gate_passes() -> None:
    audit = validate_path(CANONICAL)
    assert audit["schema"] == AUDIT_SCHEMA
    assert audit["valid"] is True
    assert audit["gate_pass"] is True
    assert audit["errors"] == []
    assert audit["max_relative_difference"] <= 1.0e-12


def test_every_timing_summary_is_recomputed_from_raw_samples() -> None:
    data = _canonical_data()
    audit = validate_results(data)
    assert audit["valid"] is True
    rows = {row["scope"]: row for row in audit["recomputed"]["rows"]}
    for source in data["rows"]:
        recomputed = rows[source["scope"]]
        for implementation in IMPLEMENTATIONS:
            for phase in PHASES:
                actual = recomputed[implementation][phase]
                expected = source[implementation][phase]
                assert actual["count"] == expected["count"]
                assert actual["min_us"] == expected["min_us"]
                assert actual["median_us"] == expected["median_us"]
                assert actual["max_us"] == expected["max_us"]


def test_total_reductions_are_recomputed_from_raw_medians() -> None:
    data = _canonical_data()
    audit = validate_results(data)
    rows = {row["scope"]: row for row in audit["recomputed"]["rows"]}
    for source in data["rows"]:
        expected = 1.0 - (
            source["roll"]["total_us"]["median_us"]
            / source["reference"]["total_us"]["median_us"]
        )
        assert rows[source["scope"]]["total_reduction"] == expected
        assert source["total_reduction"] == expected


def test_finite_difference_errors_are_recomputed() -> None:
    data = _canonical_data()
    audit = validate_results(data)
    rows = {row["scope"]: row for row in audit["recomputed"]["rows"]}
    for source in data["rows"]:
        fd = source["finite_difference"]
        expected = abs(fd["ad_directional"] - fd["fd_directional"]) / max(
            abs(fd["ad_directional"]), abs(fd["fd_directional"]), 1.0e-30
        )
        assert rows[source["scope"]]["finite_difference_relative_error"] == expected
        assert fd["relative_error"] == expected


def test_all_gate_fields_are_recomputed() -> None:
    data = _canonical_data()
    audit = validate_results(data)
    assert audit["recomputed"]["gate"] == data["gate"]
    assert audit["recomputed"]["gate"] == {
        "performance_scopes": 3,
        "parity_pass": True,
        "fd_pass": True,
        "suboff_pass": True,
        "pass": True,
    }


def test_suboff_geometry_gradients_are_recomputed() -> None:
    data = _canonical_data()
    audit = validate_results(data)
    assert audit["valid"] is True
    assert audit["recomputed"]["suboff"]["geometry_gradients"] == data["suboff_parity"][
        "geometry_gradients"
    ]


@pytest.mark.parametrize("mutation", MUTATION_NAMES)
def test_legacy_report_accepts_but_strict_gate_rejects_each_mutation(
    mutation: str, tmp_path: Path
) -> None:
    text = CANONICAL.read_text(encoding="utf-8")
    data = json.loads(text)
    path = tmp_path / f"{mutation}.json"
    path.write_text(mutation_json_text(text, data, mutation), encoding="utf-8")
    assert _legacy_accepts(path, tmp_path) is True
    audit = validate_path(path)
    assert audit["valid"] is False
    assert audit["errors"]


def test_duplicate_gate_key_is_rejected_at_json_load(tmp_path: Path) -> None:
    text = CANONICAL.read_text(encoding="utf-8")
    mutated = mutation_json_text(text, json.loads(text), "duplicate_gate_pass_key")
    path = tmp_path / "result.json"
    path.write_text(mutated, encoding="utf-8")
    with pytest.raises(StrictJSONError, match="duplicate JSON key: pass"):
        load_strict_json(path)


def test_nan_constant_is_rejected_at_json_load(tmp_path: Path) -> None:
    data = _canonical_data()
    data["rows"][0]["reference"]["total_us"]["samples_us"][0] = float("nan")
    path = _write_json(tmp_path, data)
    with pytest.raises(StrictJSONError, match="non-finite JSON constant"):
        load_strict_json(path)


def test_overflow_to_infinity_is_rejected(tmp_path: Path) -> None:
    text = CANONICAL.read_text(encoding="utf-8")
    first_sample = json.loads(text)["rows"][0]["reference"]["total_us"]["samples_us"][0]
    text = text.replace(str(first_sample), "1e999", 1)
    path = tmp_path / "overflow.json"
    path.write_text(text, encoding="utf-8")
    audit = validate_path(path)
    assert audit["valid"] is False
    assert any("finite number" in error for error in audit["errors"])


def test_boolean_is_not_accepted_as_integer_count() -> None:
    data = _canonical_data()
    data["rows"][0]["reference"]["total_us"]["count"] = True
    audit = validate_results(data)
    assert audit["valid"] is False
    assert any("expected integer" in error for error in audit["errors"])


def test_missing_top_level_key_is_rejected() -> None:
    data = _canonical_data()
    del data["environment"]
    audit = validate_results(data)
    assert audit["valid"] is False
    assert any("missing keys" in error for error in audit["errors"])


def test_unexpected_top_level_key_is_rejected() -> None:
    data = _canonical_data()
    data["unexpected"] = True
    audit = validate_results(data)
    assert audit["valid"] is False
    assert any("unexpected keys" in error for error in audit["errors"])


def test_wrong_schema_is_rejected() -> None:
    data = _canonical_data()
    data["schema"] = "other/v1"
    audit = validate_results(data)
    assert audit["valid"] is False
    assert any("$.schema" in error for error in audit["errors"])


def test_expected_commit_mismatch_is_rejected() -> None:
    audit = validate_path(CANONICAL, expected_commit="0" * 40)
    assert audit["valid"] is False
    assert any("source_commit" in error for error in audit["errors"])


def test_malformed_source_commit_is_rejected() -> None:
    data = _canonical_data()
    data["source_commit"] = "not-a-commit"
    audit = validate_results(data)
    assert audit["valid"] is False
    assert any("source_commit" in error for error in audit["errors"])


def test_nonpositive_timing_sample_is_rejected() -> None:
    data = _canonical_data()
    data["rows"][0]["roll"]["forward_us"]["samples_us"][0] = 0.0
    audit = validate_results(data)
    assert audit["valid"] is False
    assert any("positive number" in error for error in audit["errors"])


def test_total_sample_must_equal_forward_plus_backward() -> None:
    data = _canonical_data()
    data["rows"][0]["roll"]["total_us"]["samples_us"][0] += 1.0
    audit = validate_results(data)
    assert audit["valid"] is False
    assert any("derived value mismatch" in error for error in audit["errors"])


def test_bitwise_true_with_nonzero_difference_is_rejected() -> None:
    data = _canonical_data()
    data["rows"][0]["parity"]["forward_max_abs_diff"] = 1.0
    audit = validate_results(data)
    assert audit["valid"] is False
    assert any("disagrees with" in error for error in audit["errors"])


def test_geometry_aggregate_flag_must_match_row_flags() -> None:
    data = _canonical_data()
    data["suboff_parity"]["geometry_gradients"][0]["bitwise"] = False
    audit = validate_results(data)
    assert audit["valid"] is False
    assert any("aggregate flag" in error for error in audit["errors"])


def test_gate_field_must_match_recomputed_gate() -> None:
    data = _canonical_data()
    data["gate"]["pass"] = False
    audit = validate_results(data)
    assert audit["valid"] is False
    assert any("$.gate.pass" in error for error in audit["errors"])


def test_legal_control_canonical_is_accepted() -> None:
    assert validate_path(CANONICAL)["valid"] is True


def test_legal_control_row_order_is_accepted(tmp_path: Path) -> None:
    data = _canonical_data()
    data["rows"].reverse()
    path = _write_json(tmp_path, data)
    assert validate_path(path)["valid"] is True


def test_legal_control_key_order_is_accepted(tmp_path: Path) -> None:
    data = _canonical_data()
    path = tmp_path / "sorted.json"
    path.write_text(json.dumps(data, sort_keys=True), encoding="utf-8")
    assert validate_path(path)["valid"] is True


def test_legal_control_whitespace_is_accepted(tmp_path: Path) -> None:
    data = _canonical_data()
    path = tmp_path / "compact.json"
    path.write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
    assert validate_path(path)["valid"] is True


def test_cli_check_accepts_canonical_result() -> None:
    completed = subprocess.run(
        [sys.executable, str(TOOL), "--results", str(CANONICAL), "--check"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    payload = json.loads(completed.stdout)
    assert payload["valid"] is True
    assert payload["gate_pass"] is True


def test_cli_check_rejects_representative_mutation(tmp_path: Path) -> None:
    data = apply_mutation(_canonical_data(), "total_reduction")
    path = _write_json(tmp_path, data)
    completed = subprocess.run(
        [sys.executable, str(TOOL), "--results", str(path), "--check"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 1, completed.stdout + completed.stderr
    payload = json.loads(completed.stdout)
    assert payload["valid"] is False
    assert payload["error_count"] >= 1


def test_mutation_suite_reports_twelve_legacy_false_accepts() -> None:
    suite = run_mutation_suite(CANONICAL)
    assert suite["mutation_count"] == 12
    assert suite["legacy_report_accepted_count"] == 12
    assert suite["strict_rejected_count"] == 12
    assert suite["all_legacy_accepted"] is True
    assert suite["all_strict_rejected"] is True
    assert {row["mutation"] for row in suite["rows"]} == set(MUTATION_NAMES)


def test_expected_scope_set_is_exact() -> None:
    data = _canonical_data()
    data["rows"][0]["scope"] = "band"
    audit = validate_results(data)
    assert audit["valid"] is False
    assert any("duplicate scope" in error for error in audit["errors"])
    assert set(SCOPES) == {"periodic", "band", "full"}
