"""Fail-closed contract tests for the multi-step AD/FD evidence verifier."""

from __future__ import annotations

import copy
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from tools import theme_adapp_1229_1738_40_ad_fd_rollout as harness  # noqa: E402
from tools import theme_adapp_1229_1917_21_verify_audit as audit  # noqa: E402

_EVIDENCE = _ROOT / "docs" / "theme_adapp_1229_1738_40" / "results.json"
_BASELINE = _ROOT / "docs" / "theme_adapp_1229_1917_21" / "baseline.json"
_FIXED = _ROOT / "docs" / "theme_adapp_1229_1917_21" / "fixed.json"
_VERIFIER = _ROOT / "tools" / "theme_adapp_1229_1738_40_ad_fd_rollout.py"
_AUDIT_TOOL = _ROOT / "tools" / "theme_adapp_1229_1917_21_verify_audit.py"


@pytest.fixture(scope="module")
def payload() -> dict:
    return json.loads(_EVIDENCE.read_text(encoding="utf-8"))


def test_committed_numerical_evidence_still_passes(payload: dict) -> None:
    assert harness.verify(payload) == []
    assert payload["summary"]["verdict"] == "PASS"
    assert payload["summary"]["gated_directions"] == 10
    assert payload["summary"]["floor_points"] == 110


def test_optional_empty_verify_mismatches_is_allowed(payload: dict) -> None:
    without = copy.deepcopy(payload)
    without.pop("verify_mismatches")
    assert harness.verify(without) == []
    with_empty = copy.deepcopy(payload)
    with_empty["verify_mismatches"] = []
    assert harness.verify(with_empty) == []


@pytest.mark.parametrize(
    "name,description,mutation",
    audit.MUTATIONS,
    ids=[row[0] for row in audit.MUTATIONS],
)
def test_predeclared_mutations_are_rejected_without_crash(
    payload: dict, name: str, description: str, mutation
) -> None:
    candidate = copy.deepcopy(payload)
    mutation(candidate)
    problems = harness.verify(candidate)
    assert problems, f"{name} ({description}) was accepted"
    assert all(isinstance(problem, str) and problem for problem in problems)


def test_audit_records_all_37_mutations_as_rejected(payload: dict) -> None:
    result = audit.run_audit(_EVIDENCE, _VERIFIER)
    assert result["summary"] == {
        "mutations": 37,
        "REJECTED": 37,
        "ACCEPTED_PASS": 0,
        "ACCEPTED_NONPASS": 0,
        "CRASH": 0,
        "all_rejected_without_crash": True,
    }


def test_baseline_artifact_records_real_pre_fix_failures() -> None:
    baseline = json.loads(_BASELINE.read_text(encoding="utf-8"))
    assert baseline["summary"]["mutations"] == 37
    assert baseline["summary"]["ACCEPTED_PASS"] == 29
    assert baseline["summary"]["ACCEPTED_NONPASS"] == 1
    assert baseline["summary"]["CRASH"] == 5
    assert baseline["summary"]["REJECTED"] == 2


def test_fixed_artifact_is_bound_to_current_verifier(payload: dict) -> None:
    fixed = json.loads(_FIXED.read_text(encoding="utf-8"))
    assert fixed["verifier_source_sha256"] == hashlib.sha256(_VERIFIER.read_bytes()).hexdigest()
    assert fixed["source_evidence_sha256"] == hashlib.sha256(_EVIDENCE.read_bytes()).hexdigest()
    assert fixed["summary"]["all_rejected_without_crash"] is True
    assert harness.verify(payload) == []


def test_non_pass_verdict_is_rejected(payload: dict) -> None:
    candidate = copy.deepcopy(payload)
    candidate["summary"]["verdict"] = "FAIL"
    problems = harness.verify(candidate)
    assert any("verdict" in problem for problem in problems)


def test_non_object_payload_is_rejected_without_crash() -> None:
    for value in (None, [], "evidence", 7):
        assert harness.verify(value)


def test_summary_numeric_string_is_not_coerced(payload: dict) -> None:
    candidate = copy.deepcopy(payload)
    candidate["summary"]["fp64_best_max_rel"] = str(candidate["summary"]["fp64_best_max_rel"])
    problems = harness.verify(candidate)
    assert any("summary fp64_best_max_rel" in problem for problem in problems)


def test_huge_integer_is_rejected_without_overflow(payload: dict) -> None:
    candidate = copy.deepcopy(payload)
    candidate["directions"][0]["ad64"] = 10**1000
    problems = harness.verify(candidate)
    assert problems


def test_unknown_nested_key_is_rejected(payload: dict) -> None:
    candidate = copy.deepcopy(payload)
    candidate["directions"][0]["fp64_rows"][0]["unexpected"] = 1.0
    problems = harness.verify(candidate)
    assert any("unknown keys" in problem and "unexpected" in problem for problem in problems)


def test_cli_verify_accepts_good_and_rejects_malformed(payload: dict, tmp_path: Path) -> None:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(_ROOT / "src") + os.pathsep + str(_ROOT)
    good = tmp_path / "good.json"
    good.write_text(json.dumps(payload), encoding="utf-8")
    completed = subprocess.run(
        [
            sys.executable,
            str(_AUDIT_TOOL.parent / "theme_adapp_1229_1738_40_ad_fd_rollout.py"),
            "--verify",
            str(good),
        ],
        cwd=_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert "verify: 0 mismatches" in completed.stdout

    malformed = copy.deepcopy(payload)
    malformed["directions"][0].pop("ad64")
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps(malformed), encoding="utf-8")
    completed = subprocess.run(
        [
            sys.executable,
            str(_AUDIT_TOOL.parent / "theme_adapp_1229_1738_40_ad_fd_rollout.py"),
            "--verify",
            str(bad),
        ],
        cwd=_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert completed.returncode == 1, completed.stdout + completed.stderr
    assert "verify:" in completed.stdout
    assert "mismatches" in completed.stdout
    assert "Traceback" not in completed.stderr
