"""Regression tests for the T14 semantic contract adversarial audit."""

from __future__ import annotations

import copy
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
TOOL = ROOT / "tools/theme-siteadapt-1229-1820-70_retest_gate.py"
AUDIT = ROOT / "tools/theme-siteadapt-1229-1846-92_retest_semantic_audit.py"
BASELINE_REF = "e16423ac0"
HISTORICAL = [
    ROOT / "docs/evidence/hyb_scale_fastbatch/full_metrics.json",
    ROOT / "docs/evidence/hyb_scale_fastbatch/medium_metrics.json",
    ROOT / "docs/evidence/hyb_scale_fastbatch/over_metrics.json",
    ROOT / "docs/evidence/hyb_scale_fastbatch/small_metrics.json",
]


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


MOD = _load("t14_semantic_current", TOOL)
AUDIT_MOD = _load("t14_semantic_audit", AUDIT)


def _load_metrics(path: Path = HISTORICAL[0]) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.mark.parametrize("path", HISTORICAL, ids=lambda p: p.stem)
def test_real_history_still_passes(path: Path) -> None:
    result = MOD.validate_metrics(_load_metrics(path), path.name)
    assert result["passed"], result["findings"]


@pytest.mark.parametrize(
    "name,mutate", AUDIT_MOD.MUTATIONS, ids=[name for name, _ in AUDIT_MOD.MUTATIONS]
)
def test_predeclared_semantic_mutation_is_rejected(name, mutate) -> None:
    data = _load_metrics()
    mutate(data)
    result = MOD.validate_metrics(data, name)
    assert result["passed"] is False
    assert any(f["severity"] == "ERROR" for f in result["findings"])


def test_baseline_and_current_audit_contract() -> None:
    report = AUDIT_MOD.run_audit(BASELINE_REF, HISTORICAL)
    assert report["baseline_history_passed"] == 4
    assert report["current_history_passed"] == 4
    assert report["baseline_not_rejected"] >= 8
    assert report["current_rejected"] == report["n_mutations"] == 16
    assert report["current_crashed"] == 0
    assert report["fixed_contract"] is True


def test_unhashable_round_id_returns_finding_instead_of_crashing() -> None:
    data = _load_metrics()
    data["rounds"][0]["round"] = []
    result = MOD.validate_metrics(data, "unhashable.json")
    assert result["passed"] is False
    assert "invalid_round_id" in {f["code"] for f in result["findings"]}


def test_counted_round_must_exactly_match_rounds_entry() -> None:
    data = _load_metrics()
    data["counted_rounds"][0]["n_ok"] = 0
    result = MOD.validate_metrics(data, "forged_counted.json")
    assert result["passed"] is False
    assert "counted_round_mismatch" in {f["code"] for f in result["findings"]}


def test_fractional_counts_are_not_integers() -> None:
    data = _load_metrics()
    AUDIT_MOD._fractional_counts(data)
    result = MOD.validate_metrics(data, "fractional.json")
    assert result["passed"] is False
    assert "invalid_integer" in {f["code"] for f in result["findings"]}


def test_missing_reproducibility_evidence_is_rejected() -> None:
    data = _load_metrics()
    data.pop("reproducibility_across_rounds")
    result = MOD.validate_metrics(data, "missing_repro.json")
    assert result["passed"] is False
    assert "invalid_reproducibility" in {f["code"] for f in result["findings"]}


def test_audit_cli_writes_machine_checkable_report(tmp_path: Path) -> None:
    out = tmp_path / "audit.json"
    md = tmp_path / "audit.md"
    proc = subprocess.run(
        [
            sys.executable,
            str(AUDIT),
            "--baseline-ref",
            BASELINE_REF,
            "--out",
            str(out),
            "--md",
            str(md),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["schema"] == "siteadapt-t14-semantic-audit/1"
    assert report["current_rejected"] == 16
    assert report["current_crashed"] == 0
    assert report["fixed_contract"] is True
    assert "pending independent review" in md.read_text(encoding="utf-8")


def test_audit_mutations_do_not_mutate_source_file() -> None:
    before = HISTORICAL[0].read_bytes()
    data = _load_metrics()
    snapshot = copy.deepcopy(data)
    for _, mutate in AUDIT_MOD.MUTATIONS:
        probe = copy.deepcopy(data)
        mutate(probe)
        assert probe != snapshot
    assert data == snapshot
    assert HISTORICAL[0].read_bytes() == before
