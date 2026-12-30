from __future__ import annotations

import contextlib
import copy
import importlib.util
import io
import json
from pathlib import Path

import pytest

TOOL_PATH = Path(__file__).with_name("x254_x251_consistency_audit.py")
SPEC = importlib.util.spec_from_file_location("x254_under_test", TOOL_PATH)
assert SPEC is not None and SPEC.loader is not None
x254 = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(x254)


@pytest.fixture(scope="module")
def payload() -> dict:
    return x254.build_payload()


def _mutation(payload: dict, case_id: str) -> dict:
    return next(row for row in payload["mutation_audit"]["cases"] if row["id"] == case_id)


def _control(payload: dict, case_id: str) -> dict:
    return next(row for row in payload["legal_controls"]["cases"] if row["id"] == case_id)


def test_summary_counts(payload: dict) -> None:
    assert payload["counts"] == {
        "n_mutations": 12,
        "n_x251_contract_false_accept": 12,
        "n_x251_final_false_accept": 9,
        "n_x251_final_crash": 0,
        "n_x251_final_correct_reject": 3,
        "n_prediction_mismatch": 1,
        "n_x254_contract_reject": 12,
        "n_x254_final_reject": 12,
        "n_legal_controls": 6,
        "n_x251_legal_contract_accept": 6,
        "n_x254_legal_contract_accept": 6,
        "n_legal_target_final_matches": 6,
        "n_legal_strict_final_matches": 6,
    }
    assert payload["target_gate_pass"] is False
    assert payload["strict_gate_pass"] is True


def test_false_accepts_span_outer_errors_and_inner_empty_failure(payload: dict) -> None:
    rows = [row for row in payload["mutation_audit"]["cases"] if row["target_false_accept"]]
    assert [row["id"] for row in rows] == [f"M{i:02d}" for i in range(1, 9)] + ["M12"]
    assert {row["layer"] for row in rows} == {"x240", "x154"}


def test_non_false_accept_mutations_fail_closed(payload: dict) -> None:
    rows = [row for row in payload["mutation_audit"]["cases"] if not row["target_false_accept"]]
    assert [row["id"] for row in rows] == ["M09", "M10", "M11"]
    assert all(row["target"]["status"] == "reject" for row in rows)
    assert all(row["strict"]["status"] == "reject" for row in rows)
    assert _mutation(payload, "M12")["expectation_match"] is False


def test_x251_type_contract_accepts_all_inconsistent(payload: dict) -> None:
    assert all(row["x251_contract_accept"] for row in payload["mutation_audit"]["cases"])


def test_x254_rejects_all_mutations(payload: dict) -> None:
    assert all(not row["x254_contract_accept"] for row in payload["mutation_audit"]["cases"])
    assert all(row["strict_reject"] for row in payload["mutation_audit"]["cases"])


def test_legal_controls_contract_and_final(payload: dict) -> None:
    assert all(row["x251_contract_accept"] for row in payload["legal_controls"]["cases"])
    assert all(row["x254_contract_accept"] for row in payload["legal_controls"]["cases"])
    assert all(row["target_final_matches"] for row in payload["legal_controls"]["cases"])
    assert all(row["strict_final_matches"] for row in payload["legal_controls"]["cases"])


def test_findings_are_severity_ranked(payload: dict) -> None:
    findings = payload["findings"]
    assert [row["id"] for row in findings] == ["X254-F1", "X254-F2", "X254-F3"]
    assert [row["severity"] for row in findings] == ["high_blocking", "high_blocking", "medium"]


def test_markdown_key_numbers(payload: dict) -> None:
    text = x254.render_markdown(payload)
    assert "9/12" in text
    assert "12/12" in text
    assert "6/6" in text
    assert "待独立复核" in text


def test_prereg_contract() -> None:
    blob = json.loads(x254.PREREG.read_text(encoding="utf-8"))
    assert blob["lane"] == "X254"
    assert blob["kind"] == "audit"
    assert blob["target"] == "X251 StrictModuleProxy/_result_contract_error ok/errors consistency"
    assert blob["created_at"].endswith("+00:00")
    assert len(blob["planned_runs"]) == 3


def test_source_files_hashes_match(payload: dict) -> None:
    for rel, digest in payload["source_files"].items():
        assert x254._sha256(x254.ROOT / rel) == digest


def test_payload_size_below_limit(payload: dict) -> None:
    assert len(json.dumps(payload, ensure_ascii=False).encode("utf-8")) < 5_000_000


def test_no_site_or_mission_terms(payload: dict) -> None:
    text = (
        TOOL_PATH.read_text(encoding="utf-8")
        + Path(__file__).read_text(encoding="utf-8")
        + x254.PREREG.read_text(encoding="utf-8")
        + x254.render_markdown(payload)
    )
    for forbidden in (
        "m" + "37059",
        "theme-" + "suboff",
        "/" + "root/",
        "do" + "nau",
        "a" + "100",
        "x86" + "_64",
        "loong" + "64",
    ):
        assert forbidden not in text


def test_verification_contract(payload: dict) -> None:
    verification = json.loads(x254.VERIFICATION.read_text(encoding="utf-8"))
    assert verification == x254._expected_verification(payload)


def test_check_evidence_expected_rc(payload: dict, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(x254, "build_payload", lambda: copy.deepcopy(payload))
    stream = io.StringIO()
    with contextlib.redirect_stdout(stream):
        rc = x254.main(["--check"])
    output = json.loads(stream.getvalue())
    assert rc == 0
    assert output["evidence_match"] is True
    assert output["target_gate_pass"] is False
    assert output["strict_gate_pass"] is True


@pytest.mark.parametrize("case_id", [f"M{i:02d}" for i in range(1, 13)])
def test_mutation_contract(payload: dict, case_id: str) -> None:
    row = _mutation(payload, case_id)
    assert row["expectation_match"] is (row["classification"] == row["expected"])
    assert row["x254_contract_accept"] is False
    assert row["strict"]["status"] == "reject"
    if row["target_false_accept"]:
        assert row["target"]["status"] == "accept"
    else:
        assert row["target"]["status"] == "reject"


@pytest.mark.parametrize("case_id", [f"L{i:02d}" for i in range(1, 7)])
def test_legal_control_contract(payload: dict, case_id: str) -> None:
    row = _control(payload, case_id)
    assert row["x251_contract_accept"] is True
    assert row["x254_contract_accept"] is True
    assert row["target_final_matches"] is True
    assert row["strict_final_matches"] is True


@pytest.mark.parametrize(
    "result",
    [
        {"ok": True, "errors": ["failure"], "n_independent_checks": 0},
        {"ok": True, "errors": [""], "n_independent_checks": 1},
        {"ok": False, "errors": [], "n_independent_checks": 0},
        {"ok": False, "errors": [], "n_independent_checks": 3},
    ],
)
def test_consistency_contract_rejects_invalid_combinations(result: dict) -> None:
    assert x254._consistency_error(result) is not None


@pytest.mark.parametrize(
    "result",
    [
        {"ok": True, "errors": [], "n_independent_checks": 0},
        {"ok": True, "errors": [], "n_independent_checks": 7, "extra": "allowed"},
        {"ok": False, "errors": ["reason"], "n_independent_checks": 3},
        {"ok": False, "errors": ["reason", "second"], "n_independent_checks": 2},
    ],
)
def test_consistency_contract_accepts_valid_combinations(result: dict) -> None:
    assert x254._consistency_error(result) is None
