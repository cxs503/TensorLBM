"""Tests for the X126 independent adversarial audit of X124."""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
TOOL_PATH = REPO_ROOT / "tools" / "suboff_accuracy" / "x126_x124_adversarial_audit.py"
SPEC = importlib.util.spec_from_file_location("x126_x124_adversarial_audit", TOOL_PATH)
assert SPEC is not None and SPEC.loader is not None
x126 = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(x126)


@pytest.fixture(scope="module")
def payload() -> dict:
    return x126.build_payload()


@pytest.fixture(scope="module")
def target_payload() -> dict:
    return x126.x124.build_payload()


@pytest.fixture(scope="module")
def target_hashes() -> dict:
    return {x126._relative(path): x126._sha256(path) for path in x126.TARGET_FILES}


def test_summary_exact(payload: dict) -> None:
    assert payload["summary"] == {
        "max_relative_difference": payload["summary"]["max_relative_difference"],
        "n_current_ct_evidence_eligible": 0,
        "n_evidence_mutations": 14,
        "n_fields_compared": 633,
        "n_numeric_controls": 2,
        "n_numeric_defects": 8,
        "n_numeric_probes": 10,
        "n_runs_reconstructed": 28,
        "n_strict_rejections": 14,
        "n_target_false_accepts": 11,
    }


def test_reconstruction_tolerance(payload: dict) -> None:
    assert payload["independent_reconstruction"]["max_relative_difference"] <= 1.0e-12


def test_reconstruction_inventory(payload: dict, target_payload: dict) -> None:
    actual = {row["run_unit_id"] for row in payload["independent_reconstruction"]["runs"]}
    expected = {row["run_unit_id"] for row in target_payload["runs"]}
    assert actual == expected
    assert len(actual) == 28


def test_reconstruction_unique_ids(payload: dict) -> None:
    ids = [row["run_unit_id"] for row in payload["independent_reconstruction"]["runs"]]
    assert len(ids) == len(set(ids)) == 28


def test_current_status_counts(payload: dict) -> None:
    rows = payload["independent_reconstruction"]["runs"]
    assert sum(row["stationarity_status"] == "WITHHELD_NON_DENSE" for row in rows) == 14
    assert sum(row["stationarity_status"] == "未定常" for row in rows) == 14
    assert sum(row["ct_evidence_eligible"] for row in rows) == 0


def test_extension_range(payload: dict) -> None:
    values = [row["extension_plan"]["min_additional_steps"] for row in payload["independent_reconstruction"]["runs"]]
    assert min(values) == 3000
    assert max(values) == 249360


def test_target_gate_flags(payload: dict) -> None:
    assert payload["target_gate_pass"] is False
    assert payload["strict_gate_pass"] is True


def test_findings_ids(payload: dict) -> None:
    assert [row["id"] for row in payload["findings"]] == ["X126-F1", "X126-F2", "X126-F3", "X126-F4", "X126-F5"]


def test_findings_severity(payload: dict) -> None:
    assert [row["severity"] for row in payload["findings"]] == [
        "high_blocking", "high_blocking", "medium", "high_blocking", "medium"
    ]


def test_source_hashes(payload: dict) -> None:
    assert len(payload["source_files"]) >= 49
    for rel, digest in payload["source_files"].items():
        assert x126._sha256(REPO_ROOT / rel) == digest


def test_target_snapshot_hashes(payload: dict) -> None:
    assert set(payload["target_snapshot_hashes"]) == {x126._relative(path) for path in x126.TARGET_FILES}
    for rel, digest in payload["target_snapshot_hashes"].items():
        assert x126._sha256(REPO_ROOT / rel) == digest


def test_scope_zero(payload: dict) -> None:
    assert payload["scope"]["solver_steps"] == 0
    assert payload["scope"]["remote_jobs"] == 0
    assert payload["scope"]["gpu_jobs"] == 0
    assert payload["scope"]["physical_C_T_claim"] is False


def test_reviewed_commits(payload: dict) -> None:
    assert payload["reviewed_target_commit"] == "059bfc0e9d2746794823bed607aacc885d2b8a24"
    assert payload["reviewed_head"] == "3dfda019c4a8f5cbd252b8e26a67d38acd348d60"


def test_checks_not_run(payload: dict) -> None:
    assert "flow-solver execution" in payload["checks_not_run"]
    assert "remote compute" in payload["checks_not_run"]
    assert "independent human review" in payload["checks_not_run"]


def test_independence_limitations(payload: dict) -> None:
    assert len(payload["independence_limitations"]) == 3
    assert "same executor" in payload["independence_limitations"][0]


def test_overstated_claims_avoided(payload: dict) -> None:
    assert len(payload["overstated_claims_avoided"]) == 3
    assert all("No " in item for item in payload["overstated_claims_avoided"])


@pytest.mark.parametrize("case_id", [f"M{i:02d}" for i in range(1, 15)])
def test_mutation_case(payload: dict, case_id: str) -> None:
    row = next(item for item in payload["evidence_mutations"]["cases"] if item["id"] == case_id)
    assert row["target_accepted"] is row["expected_target_accept"]
    assert row["strict_accepted"] is False
    assert row["target_false_accept"] is row["target_accepted"]


def test_mutation_counts(payload: dict) -> None:
    assert payload["evidence_mutations"]["n_target_false_accepts"] == 11
    assert payload["evidence_mutations"]["n_strict_rejections"] == 14


@pytest.mark.parametrize("case_id", [f"N{i:02d}" for i in range(1, 11)])
def test_numeric_case(payload: dict, case_id: str) -> None:
    row = next(item for item in payload["numeric_contract"]["cases"] if item["id"] == case_id)
    assert row["defect"] is row["expected_defect"]
    if row["expected_defect"]:
        assert row["target_error"] == "OverflowError" or row["target_violations"]
    else:
        assert row["target_error"] == "ValueError"
        assert row["strict_error"] == "ValueError"


def test_n01_exact_reference(payload: dict) -> None:
    row = next(item for item in payload["numeric_contract"]["cases"] if item["id"] == "N01")
    assert row["target_plan"]["target_warmup_steps"] == 2
    assert row["target_plan"]["target_post_warmup_steps"] == 8
    assert row["strict_plan"]["target_warmup_steps"] == 3
    assert row["strict_plan"]["target_post_warmup_steps"] == 9
    assert row["strict_plan"]["target_total_steps"] == 12


def test_n02_exact_reference(payload: dict) -> None:
    row = next(item for item in payload["numeric_contract"]["cases"] if item["id"] == "N02")
    assert row["target_plan"]["target_warmup_steps"] == 4
    assert row["target_plan"]["target_post_warmup_steps"] == 16
    assert row["strict_plan"]["target_warmup_steps"] == 5
    assert row["strict_plan"]["target_post_warmup_steps"] == 17
    assert row["strict_plan"]["target_total_steps"] == 22


def test_n03_exact_reference(payload: dict) -> None:
    row = next(item for item in payload["numeric_contract"]["cases"] if item["id"] == "N03")
    assert row["target_plan"]["target_post_warmup_steps"] == 100
    assert row["strict_plan"]["target_post_warmup_steps"] == 101
    assert row["strict_plan"]["target_total_steps"] == 501


@pytest.mark.parametrize("case_id", ["N04", "N05", "N06", "N07", "N08"])
def test_overflow_is_typed_by_reference(payload: dict, case_id: str) -> None:
    row = next(item for item in payload["numeric_contract"]["cases"] if item["id"] == case_id)
    assert row["target_error"] == "OverflowError"
    assert row["strict_error"] == "ValueError"


def test_strict_bundle_accepts_original(tmp_path: Path, target_payload: dict, target_hashes: dict) -> None:
    paths = x126._copy_bundle(tmp_path / "bundle")
    accepted, errors = x126.strict_check_bundle(paths, target_payload, target_hashes)
    assert accepted, errors


def test_strict_json_duplicate_rejected() -> None:
    with pytest.raises(ValueError):
        x126._load_json_strict_text('{"a": 1, "a": 1}')


def test_strict_json_nonstandard_constant_rejected() -> None:
    with pytest.raises(ValueError):
        x126._load_json_strict_text('{"a": NaN}')


def test_canonical_distinguishes_bool_and_int() -> None:
    assert x126._canonical(True) != x126._canonical(1)
    assert x126._canonical(False) != x126._canonical(0)


def test_decimal_plan_benchmark_exact() -> None:
    plan = x126.decimal_extension_plan(1200, 600, 80.0 / 0.06)
    assert plan["target_warmup_steps"] == 2667
    assert plan["target_post_warmup_steps"] == 10667
    assert plan["min_additional_steps"] == 12134
    assert plan["target_total_steps"] == 13334


def test_decimal_plan_rejects_huge() -> None:
    with pytest.raises(ValueError):
        x126.decimal_extension_plan(10 ** 400, 0, 10.0)


def test_markdown_key_numbers(payload: dict) -> None:
    text = x126.render_markdown(payload)
    assert "28/28" in text
    assert "11/14" in text
    assert "14/14" in text
    assert "8/10" in text
    assert "0/28" in text
    assert "待独立复核" in text


def test_prereg_lane() -> None:
    blob = json.loads(x126.X126_PREREG.read_text(encoding="utf-8"))
    assert blob["lane"] == "X126"
    assert blob["kind"] == "audit"
    assert blob["target"] == "X124"


def test_verification_summary(payload: dict) -> None:
    verification = json.loads(x126.X126_VERIFICATION.read_text(encoding="utf-8"))
    assert verification["summary"] == payload["summary"]


def test_verification_site_gate() -> None:
    verification = json.loads(x126.X126_VERIFICATION.read_text(encoding="utf-8"))
    results = verification["site_gate"]["results"]
    assert set(results) == {x126._relative(path) for path in x126.X126_FILES}
    assert all(value == [] for value in results.values())


def test_check_evidence_expected_rc(payload: dict) -> None:
    stream = io.StringIO()
    with contextlib.redirect_stdout(stream):
        rc = x126.main(["--check"])
    assert rc == 1
    output = json.loads(stream.getvalue())
    assert output["evidence_match"] is True
    assert output["target_gate_pass"] is False
    assert output["strict_gate_pass"] is True


def test_no_site_or_mission_terms(payload: dict) -> None:
    text = TOOL_PATH.read_text(encoding="utf-8") + x126.render_markdown(payload)
    for forbidden in ("m" + "36407", "theme-" + "suboff", "/" + "root/", "do" + "nau", "sd" + "aa", "a" + "100", "x86" + "_64", "loong" + "64", "cj" + "169"):
        assert forbidden not in text
