"""Tests for the strict-policy audit evidence tool."""

from __future__ import annotations

import copy
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOOL_PATH = ROOT / "tools" / "theme-siteadapt-1230-1632-81_policy_audit.py"


def _load():
    spec = importlib.util.spec_from_file_location("theme_siteadapt_1230_1632_81_audit", TOOL_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


AUDIT = _load()


def test_audit_reproduces_false_accepts_and_strict_rejections() -> None:
    evidence = AUDIT.run(ROOT)
    assert evidence["all_expectations"] is True
    assert evidence["summary"] == {
        "invalid_cases": 15,
        "before_false_accepts": 14,
        "after_rejections": 15,
        "controls": 6,
        "after_control_accepts": 6,
        "coverage_probes": 4,
        "before_coverage_false_accepts": 4,
        "after_coverage_detections": 4,
        "legacy_live_findings": 0,
        "snapshot_live_findings": 0,
        "ci_wired": True,
    }


def test_evidence_check_accepts_fresh_run(tmp_path: Path) -> None:
    evidence = AUDIT.run(ROOT)
    path = tmp_path / "results.json"
    path.write_text(json.dumps(evidence), encoding="utf-8")
    assert AUDIT.check(path, ROOT) == []


def test_evidence_check_rejects_tamper(tmp_path: Path) -> None:
    evidence = AUDIT.run(ROOT)
    tampered = copy.deepcopy(evidence)
    tampered["summary"]["after_rejections"] = 1
    path = tmp_path / "tampered.json"
    path.write_text(json.dumps(tampered), encoding="utf-8")
    assert AUDIT.check(path, ROOT)
