from __future__ import annotations

import contextlib
import copy
import importlib.util
import io
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
TOOL_PATH = Path(__file__).with_name("x261_x254_container_contract_audit.py")


def _load_tool():
    spec = importlib.util.spec_from_file_location("_x261_test_module", TOOL_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


x261 = _load_tool()


@pytest.fixture(scope="module")
def payload() -> dict:
    return x261.build_payload()


def _mutation(payload: dict, case_id: str) -> dict:
    return next(row for row in payload["mutation_audit"]["cases"] if row["id"] == case_id)


def _control(payload: dict, case_id: str) -> dict:
    return next(row for row in payload["legal_controls"]["cases"] if row["id"] == case_id)


def test_summary_counts(payload: dict) -> None:
    assert payload["summary"] == {
        "x254_contract_accept": 6,
        "x254_final_false_accept": 3,
        "x254_final_crash": 0,
        "x261_contract_reject": 6,
        "x261_final_reject": 6,
        "x261_final_crash": 0,
        "x261_legal_contract_accept": 6,
        "prediction_mismatch": 3,
    }
    assert payload["target_gate_pass"] is False
    assert payload["strict_gate_pass"] is True


def test_x254_false_accepts_only_outer_subclasses(payload: dict) -> None:
    rows = [row for row in payload["mutation_audit"]["cases"] if row["target_false_accept"]]
    assert [row["id"] for row in rows] == ["M01", "M03", "M05"]
    assert all(row["layer"] == "x240" for row in rows)
    inner = [row for row in payload["mutation_audit"]["cases"] if row["layer"] == "x154"]
    assert all(row["target"]["status"] == "reject" for row in inner)


def test_x254_contract_accepts_all_subclasses(payload: dict) -> None:
    assert all(row["x254_contract_accept"] for row in payload["mutation_audit"]["cases"])


def test_x261_contract_rejects_all_subclasses(payload: dict) -> None:
    assert all(not row["x261_contract_accept"] for row in payload["mutation_audit"]["cases"])


def test_x261_final_rejects_all_without_crash(payload: dict) -> None:
    rows = payload["mutation_audit"]["cases"]
    assert all(row["strict"]["status"] == "reject" for row in rows)
    assert all(row["strict_reject"] for row in rows)
    assert payload["counts"]["n_x261_final_crash"] == 0


def test_legal_controls_keep_expected_outcomes(payload: dict) -> None:
    rows = payload["legal_controls"]["cases"]
    assert all(row["x254_contract_accept"] for row in rows)
    assert all(row["x261_contract_accept"] for row in rows)
    assert all(row["target_final_matches"] for row in rows)
    assert all(row["strict_final_matches"] for row in rows)


def test_findings_are_severity_ranked(payload: dict) -> None:
    findings = payload["findings"]
    assert [row["id"] for row in findings] == ["X261-F1", "X261-F2", "X261-F3"]
    assert [row["severity"] for row in findings] == ["high_blocking", "high_blocking", "medium"]


def test_markdown_key_numbers(payload: dict) -> None:
    text = x261.render_markdown(payload)
    assert "**6/6**" in text
    assert "**3/6**" in text
    assert "**0/6**" in text
    assert "待独立复核" in text
    assert "not applicable" in text


def test_prereg_contract() -> None:
    blob = json.loads(x261.PREREG.read_text(encoding="utf-8"))
    assert blob["lane"] == "X261"
    assert blob["kind"] == "audit"
    assert blob["target"] == "X254 ConsistentModuleProxy/_consistency_error exact result-container contract"
    assert blob["created_at"].endswith("+00:00")
    assert len(blob["planned_runs"]) == 3


def test_source_files_hashes_match(payload: dict) -> None:
    for rel, digest in payload["source_files"].items():
        assert x261._sha256(x261.ROOT / rel) == digest


def test_payload_size_below_limit(payload: dict) -> None:
    assert len(json.dumps(payload, ensure_ascii=False).encode("utf-8")) < 5_000_000


def test_no_site_or_mission_terms(payload: dict) -> None:
    text = (
        TOOL_PATH.read_text(encoding="utf-8")
        + Path(__file__).read_text(encoding="utf-8")
        + x261.PREREG.read_text(encoding="utf-8")
        + x261.render_markdown(payload)
    )
    for forbidden in (
        "m" + "37086",
        "theme-" + "suboff",
        "/" + "root/",
        "do" + "nau",
        "a" + "100",
        "x86" + "_64",
        "loong" + "64",
    ):
        assert forbidden not in text


def test_verification_contract(payload: dict) -> None:
    verification = json.loads(x261.VERIFICATION.read_text(encoding="utf-8"))
    assert verification == x261._expected_verification(payload)


def test_check_evidence_expected_rc(payload: dict, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(x261, "build_payload", lambda: copy.deepcopy(payload))
    stream = io.StringIO()
    with contextlib.redirect_stdout(stream):
        rc = x261.main(["--check"])
    output = json.loads(stream.getvalue())
    assert rc == 0
    assert output["evidence_match"] is True
    assert output["target_gate_pass"] is False
    assert output["strict_gate_pass"] is True


@pytest.mark.parametrize("case_id", [f"M{i:02d}" for i in range(1, 7)])
def test_mutation_contract(payload: dict, case_id: str) -> None:
    row = _mutation(payload, case_id)
    assert row["expectation_match"] is (row["target"]["status"] == "accept")
    assert row["x254_contract_accept"] is True
    assert row["x261_contract_accept"] is False
    assert row["target"]["status"] == ("accept" if row["layer"] == "x240" else "reject")
    assert row["strict"]["status"] == "reject"


@pytest.mark.parametrize("case_id", [f"L{i:02d}" for i in range(1, 7)])
def test_legal_control_contract(payload: dict, case_id: str) -> None:
    row = _control(payload, case_id)
    assert row["x254_contract_accept"] is True
    assert row["x261_contract_accept"] is True
    assert row["target_final_matches"] is True
    assert row["strict_final_matches"] is True


@pytest.mark.parametrize("kind", ["masking_dict", "false_bool_list", "stateful_get_dict"])
def test_exact_container_contract_rejects_subclasses(kind: str) -> None:
    assert x261._exact_container_error(x261._make_result(kind)) is not None


@pytest.mark.parametrize(
    "result",
    [
        {"ok": True, "errors": [], "n_independent_checks": 0},
        {"ok": False, "errors": ["reason"], "n_independent_checks": 1},
        {"ok": True, "errors": [], "n_independent_checks": 2, "extra": "allowed"},
    ],
)
def test_exact_container_contract_accepts_builtin_containers(result: dict) -> None:
    assert x261._exact_container_error(result) is None
