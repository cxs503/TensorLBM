from __future__ import annotations

import contextlib
import copy
import importlib.util
import io
import json
import tempfile
from pathlib import Path

import pytest

TOOL_PATH = Path(__file__).with_name("x251_x244_result_contract_audit.py")
SPEC = importlib.util.spec_from_file_location("x251_under_test", TOOL_PATH)
assert SPEC is not None and SPEC.loader is not None
x251 = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(x251)


@pytest.fixture(scope="module")
def payload() -> dict:
    return x251.build_payload()


def _mutation(payload: dict, case_id: str) -> dict:
    return next(row for row in payload["mutation_audit"]["cases"] if row["id"] == case_id)


def _control(payload: dict, case_id: str) -> dict:
    return next(row for row in payload["legal_controls"]["cases"] if row["id"] == case_id)


def test_schema_and_reviewed_commit(payload: dict) -> None:
    assert payload["schema"] == "suboff-accuracy-x251-x244-result-contract-audit/v1"
    assert payload["target"] == "X244"
    assert payload["reviewed_target_commit"] == "41130ea7d075f4702e46883700ec7836c7ada88a"


def test_summary_matches_preregistered_counts(payload: dict) -> None:
    assert payload["summary"] == {
        "n_mutations": 14,
        "n_target_false_accept": 8,
        "n_target_crash": 4,
        "n_target_false_reject": 0,
        "n_target_correct_reject": 2,
        "n_target_prediction_mismatch": 1,
        "n_strict_reject": 14,
        "n_legal_controls": 4,
        "n_legal_target_accept": 4,
        "n_legal_strict_accept": 4,
    }


def test_gate_flags(payload: dict) -> None:
    assert payload["prediction_match"] is False
    assert payload["target_gate_pass"] is False
    assert payload["strict_gate_pass"] is True
    assert payload["disposition"] == "request_changes_to_X244_result_contract"


def test_scope_has_no_physical_or_remote_claim(payload: dict) -> None:
    assert payload["scope"]["solver_steps"] == 0
    assert payload["scope"]["remote_jobs"] == 0
    assert payload["scope"]["gpu_jobs"] == 0
    assert payload["scope"]["physical_C_T_claim"] is False


@pytest.mark.parametrize("case_id", [f"M{i:02d}" for i in range(1, 15)])
def test_mutation_contract(payload: dict, case_id: str) -> None:
    row = _mutation(payload, case_id)
    assert row["expectation_match"] is (row["classification"] == row["expected"])
    assert row["strict"]["status"] == "reject"
    assert row["strict_reject"] is True


@pytest.mark.parametrize("case_id", [f"L{i:02d}" for i in range(1, 5)])
def test_legal_control_contract(payload: dict, case_id: str) -> None:
    row = _control(payload, case_id)
    assert row["target"]["status"] == "accept"
    assert row["strict"]["status"] == "accept"
    assert row["target_accept"] is True
    assert row["strict_accept"] is True


def test_false_accepts_span_both_module_boundaries(payload: dict) -> None:
    false_accepts = [row for row in payload["mutation_audit"]["cases"] if row["target_false_accept"]]
    assert [row["id"] for row in false_accepts] == ["M01", "M02", "M03", "M09", "M11", "M12", "M13", "M14"]
    assert {row["layer"] for row in false_accepts} == {"x240", "x154"}


def test_crashes_are_structured_by_strict_proxy(payload: dict) -> None:
    crashes = [row for row in payload["mutation_audit"]["cases"] if row["target"]["status"] == "crash"]
    assert [row["id"] for row in crashes] == ["M05", "M06", "M07", "M08"]
    assert all(row["strict"]["status"] == "reject" for row in crashes)
    assert all(any("X251 invalid gate result" in error for error in row["strict"]["errors"]) for row in crashes)


def test_correct_rejections_remain_rejections(payload: dict) -> None:
    rows = [row for row in payload["mutation_audit"]["cases"] if row["classification"] == "correct_reject"]
    assert [row["id"] for row in rows] == ["M04", "M10"]


def test_findings_are_severity_ranked(payload: dict) -> None:
    findings = payload["findings"]
    assert [row["id"] for row in findings] == ["X251-F1", "X251-F2", "X251-F3", "X251-F4"]
    assert [row["severity"] for row in findings[:2]] == ["high_blocking", "high_blocking"]
    assert [row["severity"] for row in findings[2:]] == ["medium", "medium"]


def test_markdown_key_numbers(payload: dict) -> None:
    text = x251.render_markdown(payload)
    assert "8/14" in text
    assert "4/14" in text
    assert "14/14" in text
    assert "4/4" in text
    assert "待独立复核" in text


def test_prereg_contract() -> None:
    blob = json.loads(x251.PREREG.read_text(encoding="utf-8"))
    assert blob["lane"] == "X251"
    assert blob["kind"] == "audit"
    assert blob["target"] == "X244 validate_strict/_call_gate result-type contract"
    assert blob["created_at"].endswith("+00:00")
    assert blob["updates"][-1]["update"].startswith("运行前分类澄清")


def test_source_files_hashes_match(payload: dict) -> None:
    for rel, digest in payload["source_files"].items():
        assert x251._sha256(x251.ROOT / rel) == digest


def test_payload_size_below_limit(payload: dict) -> None:
    assert len(json.dumps(payload, ensure_ascii=False).encode("utf-8")) < 5_000_000


def test_no_site_or_mission_terms(payload: dict) -> None:
    text = TOOL_PATH.read_text(encoding="utf-8") + x251.render_markdown(payload)
    for forbidden in ("m" + "37041", "theme-" + "suboff", "/" + "root/", "do" + "nau", "a" + "100", "x86" + "_64", "loong" + "64"):
        assert forbidden not in text


@pytest.mark.parametrize(
    "result",
    [
        None,
        [],
        {"ok": "false", "errors": [], "n_independent_checks": 0},
        {"ok": 1, "errors": [], "n_independent_checks": 0},
        {"ok": True, "errors": None, "n_independent_checks": 0},
        {"ok": True, "errors": "warning", "n_independent_checks": 0},
        {"ok": True, "errors": [], "n_independent_checks": "0"},
        {"ok": True, "errors": [], "n_independent_checks": True},
        {"ok": True, "errors": [], "n_independent_checks": -1},
    ],
)
def test_result_contract_rejects_invalid_types(result) -> None:
    assert x251._result_contract_error(result) is not None


@pytest.mark.parametrize(
    "result",
    [
        {"ok": True, "errors": [], "n_independent_checks": 0},
        {"ok": False, "errors": ["reason"], "n_independent_checks": 3, "extra": "allowed"},
    ],
)
def test_result_contract_accepts_valid_types(result) -> None:
    assert x251._result_contract_error(result) is None


def test_strict_proxy_delegates_non_gate_attributes() -> None:
    proxy = x251.StrictModuleProxy(x251.x154)
    assert proxy._load_json_strict == x251.x154._load_json_strict


def test_strict_proxy_preserves_valid_result() -> None:
    result = {"ok": True, "errors": [], "n_independent_checks": 2}
    proxy = x251.StrictModuleProxy(x251._X240Variant(result))
    assert proxy.validate_strict() == result


def test_strict_proxy_replaces_invalid_result() -> None:
    proxy = x251.StrictModuleProxy(x251._X240Variant({"ok": "false", "errors": [], "n_independent_checks": 0}))
    result = proxy.validate_strict()
    assert result["ok"] is False
    assert result["n_independent_checks"] == 0
    assert result["errors"][0].startswith("X251 invalid gate result")


def test_real_modules_are_accepted_by_strict_wrapper() -> None:
    with tempfile.TemporaryDirectory(prefix="x251_test_fixture_") as temporary:
        fixture = Path(temporary) / "repo"
        fixture.mkdir()
        x251.x154._materialize_fixture(x251.ROOT, x251.x244.PINNED_X127_COMMIT, fixture)
        report = x251._load_json_strict(fixture / x251.x244.X07_REPORT)
        result = x251.strict_validate(
            fixture,
            expected_generated_utc=report["generated_utc"],
            x154_module=x251.x154,
            x240_module=x251.x240,
        )
    assert result["ok"] is True, result


def test_verification_contract(payload: dict) -> None:
    verification = json.loads(x251.VERIFICATION.read_text(encoding="utf-8"))
    assert verification == x251._expected_verification(payload)


def test_check_evidence_expected_rc(payload: dict, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(x251, "build_payload", lambda: copy.deepcopy(payload))
    stream = io.StringIO()
    with contextlib.redirect_stdout(stream):
        rc = x251.main(["--check"])
    output = json.loads(stream.getvalue())
    assert rc == 0
    assert output["evidence_match"] is True
    assert output["target_gate_pass"] is False
    assert output["strict_gate_pass"] is True
