from __future__ import annotations

import contextlib
import copy
import importlib.util
import io
import json
from pathlib import Path

import pytest

TOOL_PATH = Path(__file__).with_name("x137_x126_adversarial_audit.py")
SPEC = importlib.util.spec_from_file_location("x137_x126_adversarial_audit", TOOL_PATH)
assert SPEC is not None and SPEC.loader is not None
x137 = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(x137)


@pytest.fixture(scope="module")
def payload() -> dict:
    return x137.build_payload()


def test_baseline_reproduction(payload: dict) -> None:
    baseline = payload["baseline_reproduction"]
    assert baseline["stored_json_matches_fresh"] is True
    assert baseline["stored_markdown_matches_fresh"] is True
    assert baseline["x124_original_strict_accepted"] is True
    assert baseline["x126_original_check_accepted"] is True
    assert baseline["summary_matches_expected"] is True
    assert baseline["summary"]["n_runs_reconstructed"] == 28
    assert baseline["summary"]["n_fields_compared"] == 633
    assert baseline["summary"]["n_evidence_mutations"] == 14
    assert baseline["summary"]["n_numeric_probes"] == 10


def test_summary_counts(payload: dict) -> None:
    assert payload["summary"] == {
        "n_baseline_runs_reconstructed": 28,
        "n_baseline_fields_compared": 633,
        "n_baseline_evidence_mutations": 14,
        "n_baseline_numeric_probes": 10,
        "n_new_mutations": 32,
        "n_target_false_accepts": 28,
        "n_target_rejections": 4,
        "n_strict_rejections": 32,
        "n_legal_controls": 8,
        "n_legal_control_strict_accepts": 8,
    }


@pytest.mark.parametrize("case_id", [f"A{i:02d}" for i in range(1, 19)])
def test_x124_bundle_mutation(payload: dict, case_id: str) -> None:
    row = next(item for item in payload["mutation_audit"]["cases"] if item["id"] == case_id)
    assert row["target_accepted"] is row["expected_target_accept"]
    assert row["strict_accepted"] is False
    assert row["strict_errors"]


@pytest.mark.parametrize("case_id", [f"B{i:02d}" for i in range(1, 15)])
def test_x126_evidence_mutation(payload: dict, case_id: str) -> None:
    row = next(item for item in payload["mutation_audit"]["cases"] if item["id"] == case_id)
    assert row["target_accepted"] is True
    assert row["strict_accepted"] is False
    assert row["strict_errors"]


@pytest.mark.parametrize("case_id", ["A01", "A02", "A14"])
def test_tool_and_test_are_bound(payload: dict, case_id: str) -> None:
    row = next(item for item in payload["mutation_audit"]["cases"] if item["id"] == case_id)
    assert row["target_accepted"] is True
    assert any("source hash mismatch" in error for error in row["strict_errors"])


@pytest.mark.parametrize("case_id", ["A15", "A16", "A17", "A18"])
def test_core_controls_remain_effective(payload: dict, case_id: str) -> None:
    row = next(item for item in payload["mutation_audit"]["cases"] if item["id"] == case_id)
    assert row["target_accepted"] is False
    assert row["strict_accepted"] is False


def test_preregistration_is_bound(payload: dict) -> None:
    row = next(item for item in payload["mutation_audit"]["cases"] if item["id"] == "B14")
    assert row["target_accepted"] is True
    assert "preregistration artifact mismatch" in row["strict_errors"]


@pytest.mark.parametrize("case_id", [f"L{i:02d}" for i in range(1, 9)])
def test_legal_controls(payload: dict, case_id: str) -> None:
    row = next(item for item in payload["legal_controls"]["cases"] if item["id"] == case_id)
    assert row["target_accepted"] is True
    assert row["strict_accepted"] is True
    assert row["strict_errors"] == []


def test_gate_flags(payload: dict) -> None:
    assert payload["target_gate_pass"] is False
    assert payload["strict_gate_pass"] is True


def test_findings_are_severity_ranked(payload: dict) -> None:
    findings = payload["findings"]
    assert [row["id"] for row in findings] == ["X137-F1", "X137-F2", "X137-F3", "X137-F4"]
    assert [row["severity"] for row in findings[:3]] == ["high_blocking"] * 3
    assert findings[3]["severity"] == "medium"


def test_source_hashes_match(payload: dict) -> None:
    for rel, digest in payload["source_files"].items():
        assert x137._sha256(x137.REPO_ROOT / rel) == digest


def test_strict_json_duplicate_rejected() -> None:
    with pytest.raises(ValueError):
        x137.x126._load_json_strict_text('{"a": 1, "a": 1}')


def test_strict_json_nonstandard_constant_rejected() -> None:
    with pytest.raises(ValueError):
        x137.x126._load_json_strict_text('{"a": NaN}')


def test_original_x124_bundle_strict_accepted(payload: dict, tmp_path: Path) -> None:
    target_payload = x137.x126.x124.build_payload()
    hashes = {x137._relative(path): x137._sha256(path) for path in x137.x126.TARGET_FILES}
    verification = x137._load_json_strict(x137.x126.TARGET_VERIFICATION)
    paths = x137._copy_x124_bundle(tmp_path / "x137_original_x124")
    accepted, errors = x137.strict_check_x124_bundle(paths, target_payload, hashes, verification)
    assert accepted, errors


def test_original_x126_bundle_strict_accepted(payload: dict, tmp_path: Path) -> None:
    target_payload = x137.x126.build_payload()
    hashes = {x137._relative(path): x137._sha256(path) for path in x137.x126.X126_FILES}
    verification = x137._load_json_strict(x137.X126_VERIFICATION)
    prereg = x137._load_json_strict(x137.X126_PREREG)
    paths = x137._copy_x126_bundle(tmp_path / "x137_original_x126")
    accepted, errors = x137.strict_check_x126_bundle(paths, target_payload, hashes, verification, prereg)
    assert accepted, errors


def test_markdown_key_numbers(payload: dict) -> None:
    text = x137.render_markdown(payload)
    assert "28/28" in text
    assert "28/32" in text
    assert "32/32" in text
    assert "8/8" in text
    assert "待独立复核" in text


def test_prereg_contract(payload: dict) -> None:
    blob = json.loads(x137.X137_PREREG.read_text(encoding="utf-8"))
    assert blob["lane"] == "X137"
    assert blob["kind"] == "audit"
    assert blob["target"] == "X126"
    assert blob["created_at"].endswith("+00:00")


def test_verification_contract(payload: dict) -> None:
    verification = json.loads(x137.X137_VERIFICATION.read_text(encoding="utf-8"))
    assert verification == x137._expected_verification(payload)


def test_check_evidence_expected_rc(payload: dict) -> None:
    stream = io.StringIO()
    with contextlib.redirect_stdout(stream):
        rc = x137.main(["--check"])
    output = json.loads(stream.getvalue())
    assert rc == 1
    assert output["evidence_match"] is True
    assert output["target_gate_pass"] is False
    assert output["strict_gate_pass"] is True


def test_payload_size_below_limit(payload: dict) -> None:
    assert len(json.dumps(payload, ensure_ascii=False).encode("utf-8")) < 5_000_000


def test_no_site_or_mission_terms(payload: dict) -> None:
    text = TOOL_PATH.read_text(encoding="utf-8") + x137.render_markdown(payload)
    for forbidden in ("m" + "36498", "theme-" + "suboff", "/" + "root/", "do" + "nau", "a" + "100", "x86" + "_64", "loong" + "64"):
        assert forbidden not in text


def test_forged_reference_hashes_rejected(tmp_path: Path) -> None:
    target_payload = x137.x126.x124.build_payload()
    hashes = {x137._relative(path): x137._sha256(path) for path in x137.x126.TARGET_FILES}
    verification = x137._load_json_strict(x137.x126.TARGET_VERIFICATION)
    paths = x137._copy_x124_bundle(tmp_path / "forged_hashes")
    hashes[x137._relative(x137.x126.TARGET_TOOL)] = "0" * 64
    accepted, errors = x137.strict_check_x124_bundle(paths, target_payload, hashes, verification)
    assert accepted is False
    assert "reference hash map mismatch" in errors


def test_forged_expected_verification_rejected(tmp_path: Path) -> None:
    target_payload = x137.x126.x124.build_payload()
    hashes = {x137._relative(path): x137._sha256(path) for path in x137.x126.TARGET_FILES}
    verification = x137._load_json_strict(x137.x126.TARGET_VERIFICATION)
    verification["disposition"] = "approved"
    paths = x137._copy_x124_bundle(tmp_path / "forged_verification")
    accepted, errors = x137.strict_check_x124_bundle(paths, target_payload, hashes, verification)
    assert accepted is False
    assert "reference verification mismatch" in errors


def test_forged_x126_prereg_rejected(tmp_path: Path) -> None:
    target_payload = x137.x126.build_payload()
    hashes = {x137._relative(path): x137._sha256(path) for path in x137.x126.X126_FILES}
    verification = x137._load_json_strict(x137.X126_VERIFICATION)
    prereg = x137._load_json_strict(x137.X126_PREREG)
    prereg["hypothesis"] = "forged hypothesis"
    paths = x137._copy_x126_bundle(tmp_path / "forged_prereg")
    accepted, errors = x137.strict_check_x126_bundle(paths, target_payload, hashes, verification, prereg)
    assert accepted is False
    assert "reference preregistration mismatch" in errors


def test_forged_target_payload_rejected(tmp_path: Path) -> None:
    target_payload = copy.deepcopy(x137.x126.build_payload())
    target_payload["summary"]["n_runs_reconstructed"] = 27
    hashes = {x137._relative(path): x137._sha256(path) for path in x137.x126.X126_FILES}
    verification = x137._load_json_strict(x137.X126_VERIFICATION)
    prereg = x137._load_json_strict(x137.X126_PREREG)
    paths = x137._copy_x126_bundle(tmp_path / "forged_payload")
    accepted, errors = x137.strict_check_x126_bundle(paths, target_payload, hashes, verification, prereg)
    assert accepted is False
    assert "reference payload mismatch" in errors
