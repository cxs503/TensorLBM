from __future__ import annotations

import contextlib
import copy
import importlib.util
import io
import json
from pathlib import Path

import pytest

TOOL_PATH = Path(__file__).with_name("x165_x137_self_gate_audit.py")
SPEC = importlib.util.spec_from_file_location("x165_x137_self_gate_audit", TOOL_PATH)
assert SPEC is not None and SPEC.loader is not None
x165 = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(x165)
REAL_X137_BUILD = x165.x137.build_payload


@pytest.fixture(scope="module")
def trusted_x137_payload() -> dict:
    return REAL_X137_BUILD()


@pytest.fixture(scope="module")
def payload(trusted_x137_payload: dict) -> dict:
    original = x165.x137.build_payload
    x165.x137.build_payload = lambda: copy.deepcopy(trusted_x137_payload)
    try:
        return x165.build_payload()
    finally:
        x165.x137.build_payload = original


def test_baseline_summary(payload: dict) -> None:
    assert payload["summary"] == {
        "n_baseline_runs_reconstructed": 28,
        "n_baseline_fields_compared": 633,
        "n_baseline_evidence_mutations": 14,
        "n_baseline_numeric_probes": 10,
        "n_baseline_strict_rejections": 32,
        "n_baseline_legal_controls": 8,
        "n_new_mutations": 18,
        "n_target_false_accepts": 12,
        "n_target_rejections": 6,
        "n_strict_rejections": 18,
        "n_legal_controls": 6,
        "n_legal_control_target_accepts": 6,
        "n_legal_control_strict_accepts": 6,
        "n_trusted_source_hashes": 6,
    }


def test_gate_flags(payload: dict) -> None:
    assert payload["target_gate_pass"] is False
    assert payload["strict_gate_pass"] is True
    assert payload["disposition"] == "request_changes_to_X137_self_evidence_gate"


def test_trusted_source_hashes(payload: dict) -> None:
    assert payload["baseline_reproduction"]["trusted_source_hashes_match"] is True
    for rel, digest in x165.TRUSTED_X137_SHA256.items():
        assert x165._sha256(x165.REPO_ROOT / rel) == digest


def test_git_binding(payload: dict) -> None:
    binding = payload["baseline_reproduction"]["git_binding"]
    assert binding["all_required_pass"] is True
    assert binding["reviewed_head_contains_x137_tool"] is False
    assert binding["checks"]["target_source_matches::tools/suboff_accuracy/x126_x124_adversarial_audit.py"] is True
    assert binding["checks"]["target_source_matches::tools/suboff_accuracy/x126_test_x124_adversarial_audit.py"] is True


@pytest.mark.parametrize("case_id", [f"M{i:02d}" for i in range(1, 19)])
def test_mutation_contract(payload: dict, case_id: str) -> None:
    row = next(item for item in payload["mutation_audit"]["cases"] if item["id"] == case_id)
    assert row["target_accepted"] is row["expected_target_accept"]
    assert row["strict_accepted"] is False
    assert row["strict_errors"]


@pytest.mark.parametrize("case_id", [f"L{i:02d}" for i in range(1, 7)])
def test_legal_control_contract(payload: dict, case_id: str) -> None:
    row = next(item for item in payload["legal_controls"]["cases"] if item["id"] == case_id)
    assert row["target_accepted"] is True
    assert row["strict_accepted"] is True
    assert row["strict_errors"] == []


def test_findings_are_severity_ranked(payload: dict) -> None:
    findings = payload["findings"]
    assert [row["id"] for row in findings] == ["X165-F1", "X165-F2", "X165-F3", "X165-F4", "X165-F5"]
    assert [row["severity"] for row in findings[:3]] == ["high_blocking"] * 3
    assert [row["severity"] for row in findings[3:]] == ["medium"] * 2


def test_markdown_key_numbers(payload: dict) -> None:
    text = x165.render_markdown(payload)
    assert "28/28" in text
    assert "12/18" in text
    assert "18/18" in text
    assert "6/6" in text
    assert "待独立复核" in text


def test_prereg_contract() -> None:
    blob = json.loads(x165.X165_PREREG.read_text(encoding="utf-8"))
    assert blob["lane"] == "X165"
    assert blob["kind"] == "audit"
    assert blob["target"] == "X137"
    assert blob["created_at"].endswith("+00:00")


def test_verification_contract(payload: dict) -> None:
    verification = json.loads(x165.X165_VERIFICATION.read_text(encoding="utf-8"))
    assert verification == x165._expected_verification(payload)


def test_check_evidence_expected_rc(payload: dict) -> None:
    stream = io.StringIO()
    original_build = x165.build_payload
    x165.build_payload = lambda: payload
    try:
        with contextlib.redirect_stdout(stream):
            rc = x165.main(["--check"])
    finally:
        x165.build_payload = original_build
    output = json.loads(stream.getvalue())
    assert rc == 1
    assert output["evidence_match"] is True
    assert output["target_gate_pass"] is False
    assert output["strict_gate_pass"] is True


def test_payload_size_below_limit(payload: dict) -> None:
    assert len(json.dumps(payload, ensure_ascii=False).encode("utf-8")) < 5_000_000


def test_no_site_or_mission_terms(payload: dict) -> None:
    text = TOOL_PATH.read_text(encoding="utf-8") + x165.render_markdown(payload)
    for forbidden in ("m" + "36629", "theme-" + "suboff", "/" + "root/", "do" + "nau", "a" + "100", "x86" + "_64", "loong" + "64"):
        assert forbidden not in text


def test_strict_json_duplicate_rejected() -> None:
    with pytest.raises(ValueError):
        x165.x137.x126._load_json_strict_text('{"a": 1, "a": 1}')


def test_strict_json_nonstandard_constant_rejected() -> None:
    with pytest.raises(ValueError):
        x165.x137.x126._load_json_strict_text('{"a": NaN}')


def test_synthesized_payload_matches_real_builder(trusted_x137_payload: dict, tmp_path: Path) -> None:
    trusted = trusted_x137_payload
    spec = x165._mutation_specs()[0]
    paths, synthesized, overrides = x165._prepare_candidate(tmp_path / "M01", spec, trusted)
    with x165._candidate_environment(paths, overrides):
        real = REAL_X137_BUILD()
    assert x165._canonical(real) == x165._canonical(synthesized)


def test_source_files_hashes_match(payload: dict) -> None:
    for rel, digest in payload["source_files"].items():
        assert x165._sha256(x165.REPO_ROOT / rel) == digest


def test_original_bundle_strict_accepted(payload: dict, trusted_x137_payload: dict) -> None:
    paths = {
        "tool": x165.X137_TOOL,
        "test": x165.X137_TEST,
        "main_json": x165.X137_JSON,
        "main_md": x165.X137_MD,
        "verification": x165.X137_VERIFICATION,
        "prereg": x165.X137_PREREG,
    }
    accepted, errors = x165.strict_check_self_bundle(
        paths,
        trusted_x137_payload,
        x165._load_json_strict(x165.X137_VERIFICATION),
        x165._load_json_strict(x165.X137_PREREG),
    )
    assert accepted, errors


def test_forged_prereg_rejected(payload: dict, trusted_x137_payload: dict, tmp_path: Path) -> None:
    paths = x165._copy_bundle(tmp_path / "forged_prereg")
    blob = x165._load_json_strict(paths["prereg"])
    blob["hypothesis"] = "forged hypothesis"
    x165._write_json(paths["prereg"], blob)
    accepted, errors = x165.strict_check_self_bundle(
        paths,
        trusted_x137_payload,
        x165._load_json_strict(x165.X137_VERIFICATION),
        x165._load_json_strict(x165.X137_PREREG),
    )
    assert accepted is False
    assert "preregistration artifact mismatch" in errors


def test_forged_tool_rejected(payload: dict, trusted_x137_payload: dict, tmp_path: Path) -> None:
    paths = x165._copy_bundle(tmp_path / "forged_tool")
    paths["tool"].write_text(paths["tool"].read_text(encoding="utf-8") + "\n# tamper\n", encoding="utf-8")
    accepted, errors = x165.strict_check_self_bundle(
        paths,
        trusted_x137_payload,
        x165._load_json_strict(x165.X137_VERIFICATION),
        x165._load_json_strict(x165.X137_PREREG),
    )
    assert accepted is False
    assert "tool source bytes mismatch" in errors
