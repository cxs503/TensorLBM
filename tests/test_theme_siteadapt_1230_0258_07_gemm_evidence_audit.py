"""Regression tests for the adversarial GEMM evidence audit."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from benchmarks.theme_siteadapt_1230_0003_31_gemm_backend_consistency import (
    EvidenceError,
    run_case,
    verify_evidence,
)
from benchmarks.theme_siteadapt_1230_0258_07_gemm_evidence_audit import (
    _MUTATIONS,
    _apply_mutation,
    main,
    run_audit,
    verify_audit,
)

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def evidence():
    return run_case(threads=1)


@pytest.fixture(scope="module")
def audit():
    return run_audit(threads=1)


def test_valid_evidence_is_accepted(evidence) -> None:
    summary = verify_evidence(evidence)
    assert summary["check"] == "PASS"
    assert summary["max_rel_vs_eager"] <= 1.0e-10


def test_audit_rejects_every_predeclared_mutation(audit) -> None:
    summary = verify_audit(audit)
    assert summary["check"] == "PASS"
    assert summary["mutation_count"] == len(_MUTATIONS)
    assert audit["accepted_mutations"] == []
    assert audit["all_mutations_rejected"] is True


@pytest.mark.parametrize("mutation", _MUTATIONS, ids=[row["name"] for row in _MUTATIONS])
def test_each_mutation_is_rejected(evidence, mutation) -> None:
    corrupted = copy.deepcopy(evidence)
    _apply_mutation(corrupted, mutation)
    with pytest.raises(EvidenceError):
        verify_evidence(corrupted)


def test_history_metric_is_recomputed_not_trusted(evidence) -> None:
    corrupted = copy.deepcopy(evidence)
    corrupted["backends"]["torch"]["paths"]["split"]["cd"][0] *= 1.01
    with pytest.raises(EvidenceError, match="does not match the archived histories"):
        verify_evidence(corrupted)


def test_argmax_is_recomputed_not_trusted(evidence) -> None:
    corrupted = copy.deepcopy(evidence)
    row = corrupted["backends"]["torch"]["comparisons_vs_eager"]["split"]["cd"]
    row["argmax_rel_step_1based"] = 1 if row["argmax_rel_step_1based"] != 1 else 2
    with pytest.raises(EvidenceError, match="argmax_rel_step_1based does not match"):
        verify_evidence(corrupted)


def test_smallk_probe_shape_is_frozen(evidence) -> None:
    corrupted = copy.deepcopy(evidence)
    corrupted["smallk_probe"]["calls"][0]["shape"] = [999, 999, 999]
    with pytest.raises(EvidenceError, match="shape does not match the frozen probe"):
        verify_evidence(corrupted)


def test_final_state_hash_and_zero_metric_are_consistent(evidence) -> None:
    corrupted = copy.deepcopy(evidence)
    corrupted["backends"]["smallk"]["paths"]["split"]["final_state_sha256"] = "f" * 64
    with pytest.raises(EvidenceError, match="must be nonzero when hashes differ"):
        verify_evidence(corrupted)


def test_archived_results_verify_against_current_sources() -> None:
    path = ROOT / "docs" / "theme_siteadapt_1230_0003_31" / "results.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    assert verify_evidence(data)["check"] == "PASS"


def test_audit_cli_check_accepts_current_artifact(audit, tmp_path, capsys) -> None:
    path = tmp_path / "audit.json"
    path.write_text(json.dumps(audit), encoding="utf-8")
    assert main(["--check", str(path)]) == 0
    output = json.loads(capsys.readouterr().out)
    assert output["check"] == "PASS"


def test_audit_cli_check_rejects_accepted_mutation(audit, tmp_path, capsys) -> None:
    corrupted = copy.deepcopy(audit)
    corrupted["mutations"][0]["accepted"] = True
    corrupted["accepted_mutations"] = [corrupted["mutations"][0]["name"]]
    path = tmp_path / "audit.json"
    path.write_text(json.dumps(corrupted), encoding="utf-8")
    assert main(["--check", str(path)]) == 1
    output = json.loads(capsys.readouterr().out)
    assert output["check"] == "FAIL"
