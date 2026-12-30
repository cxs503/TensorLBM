"""Adversarial contract tests for the strict L=120 AD scale-ledger gate."""

from __future__ import annotations

import copy
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
GATE_PATH = REPO_ROOT / "tools" / "theme-adapp-1230-1945-13_scale_ledger_gate.py"
LEGACY_PATH = REPO_ROOT / "tools" / "theme_adapp_1229_1759_53_scale_ledger.py"
RESULTS_PATH = (
    REPO_ROOT
    / "docs"
    / "theme_adapp_1229_1759_53"
    / "theme_adapp_1229_1759_53_results.json"
)


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


GATE = _load("strict_scale_ledger_gate", GATE_PATH)
LEGACY = _load("strict_scale_ledger_gate_legacy", LEGACY_PATH)


@pytest.fixture(scope="module")
def result() -> dict:
    return json.loads(RESULTS_PATH.read_text(encoding="utf-8"))


def test_unmodified_artifact_is_accepted_by_both_verifiers(result: dict) -> None:
    assert LEGACY.verify_results(result, REPO_ROOT) == []
    assert GATE.verify_ledger(result, REPO_ROOT, LEGACY) == []


@pytest.mark.parametrize("name,mutate", GATE.MUTATIONS, ids=[row[0] for row in GATE.MUTATIONS])
def test_predeclared_mutation_is_legacy_false_accept_and_strict_reject(
    result: dict, name: str, mutate
) -> None:
    candidate = copy.deepcopy(result)
    mutate(candidate, REPO_ROOT, LEGACY)
    legacy_errors = LEGACY.verify_results(candidate, REPO_ROOT)
    strict_errors = GATE.verify_ledger(candidate, REPO_ROOT, LEGACY)
    assert legacy_errors == [], f"{name}: legacy did not reproduce the false accept"
    assert strict_errors, f"{name}: strict gate accepted the mutation"


@pytest.mark.parametrize(
    "name,candidate_factory",
    [
        ("original", lambda value: copy.deepcopy(value)),
        ("json_roundtrip", lambda value: json.loads(json.dumps(value, allow_nan=False))),
        (
            "reversed_top_level_keys",
            lambda value: dict(reversed(list(copy.deepcopy(value).items()))),
        ),
    ],
)
def test_serialization_controls_remain_accepted(
    result: dict, name: str, candidate_factory
) -> None:
    candidate = candidate_factory(result)
    assert LEGACY.verify_results(candidate, REPO_ROOT) == [], name
    assert GATE.verify_ledger(candidate, REPO_ROOT, LEGACY) == [], name


def test_audit_summary_meets_predeclared_thresholds(result: dict) -> None:
    audit = GATE.build_audit(result, REPO_ROOT, LEGACY)
    summary = audit["summary"]
    assert summary["mutation_count"] == 24
    assert summary["legacy_false_accepts"] == 24
    assert summary["legacy_false_accepts"] >= audit["predeclared"][
        "minimum_legacy_false_accepts"
    ]
    assert summary["strict_rejects"] == 24
    assert summary["control_count"] == summary["controls_accepted"] == 4
    assert summary["base_error_count"] == 0
    assert summary["pass"] is True


def test_calibration_replay_matches_stable_fields(result: dict) -> None:
    replay = GATE.replay_calibration(result, REPO_ROOT, LEGACY)
    assert replay["pass"] is True, replay["errors"]
    assert replay["cases"] == 4
    assert replay["timing_fields_compared"] is False
    assert replay["max_gradient_relative_l2"] <= GATE.GRADIENT_LIMIT


def test_strict_gate_fails_closed_on_non_object() -> None:
    assert GATE.verify_ledger([], REPO_ROOT, LEGACY) == ["result: expected object"]


def test_strict_gate_rejects_unknown_top_level_key(result: dict) -> None:
    candidate = copy.deepcopy(result)
    candidate["unexpected"] = True
    errors = GATE.verify_ledger(candidate, REPO_ROOT, LEGACY)
    assert any("result.unexpected: unexpected key" in error for error in errors)


def test_strict_gate_rejects_bool_as_integer_config(result: dict) -> None:
    candidate = copy.deepcopy(result)
    candidate["config"]["benchmark"]["repeats"] = True
    errors = GATE.verify_ledger(candidate, REPO_ROOT, LEGACY)
    assert any("config.benchmark.repeats" in error for error in errors)


def test_safe_source_path_rejects_traversal_and_symlink(tmp_path: Path) -> None:
    (tmp_path / "docs").mkdir()
    (tmp_path / "README.md").write_text("fixture\n", encoding="utf-8")
    (tmp_path / "link.md").symlink_to(tmp_path / "README.md")
    assert GATE._safe_source_path(tmp_path, "docs/../README.md") is None
    assert GATE._safe_source_path(tmp_path, "link.md") is None
    assert GATE._safe_source_path(tmp_path, "README.md") == (tmp_path / "README.md").resolve()


def test_cli_check_exits_zero() -> None:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT / "src")
    proc = subprocess.run(
        [sys.executable, str(GATE_PATH), "--check"],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert json.loads(proc.stdout) == {"pass": True, "errors": []}


def test_cli_audit_exits_zero_and_writes_machine_readable_evidence(tmp_path: Path) -> None:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT / "src")
    output = tmp_path / "audit.json"
    proc = subprocess.run(
        [sys.executable, str(GATE_PATH), "--audit", "--output", str(output)],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    audit = json.loads(output.read_text(encoding="utf-8"))
    assert audit["summary"]["pass"] is True
    assert audit["summary"]["legacy_false_accepts"] == 24
    assert audit["summary"]["strict_rejects"] == 24
