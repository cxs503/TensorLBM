"""Regression tests for the T14 reproducibility semantic contract audit."""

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
AUDIT = ROOT / "tools/theme-siteadapt-1229-1943-37_repro_semantic_audit.py"
BASELINE_REF = "d3f68523c"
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


MOD = _load("t14_repro_current", TOOL)
AUDIT_MOD = _load("t14_repro_audit", AUDIT)


def _load_metrics(path: Path = HISTORICAL[0]) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.mark.parametrize("path", HISTORICAL, ids=lambda p: p.stem)
def test_real_history_still_passes(path: Path) -> None:
    result = MOD.validate_metrics(_load_metrics(path), path.name)
    assert result["passed"], result["findings"]


@pytest.mark.parametrize(
    "spec", AUDIT_MOD.MUTATIONS, ids=[spec["name"] for spec in AUDIT_MOD.MUTATIONS]
)
def test_predeclared_reproducibility_mutation_is_rejected(spec) -> None:
    path = next(p for p in HISTORICAL if p.name == spec["source"])
    data = _load_metrics(path)
    spec["apply"](data)
    result = MOD.validate_metrics(data, spec["name"])
    assert result["passed"] is False
    codes = {f["code"] for f in result["findings"] if f["severity"] == "ERROR"}
    assert spec["expected_code"] in codes


def test_multi_round_positive_comparison_is_allowed() -> None:
    data = _load_metrics(HISTORICAL[0])
    data["reproducibility_across_rounds"] = {
        "n_items_compared": 1,
        "max_rel_diff_fx_last": 0.0,
    }
    result = MOD.validate_metrics(data, "positive.json")
    assert result["passed"], result["findings"]


def test_comparison_count_equal_to_smallest_round_is_allowed() -> None:
    data = _load_metrics(HISTORICAL[0])
    data["reproducibility_across_rounds"] = {
        "n_items_compared": 316,
        "max_rel_diff_fx_last": 0.0,
    }
    result = MOD.validate_metrics(data, "boundary.json")
    assert result["passed"], result["findings"]


def test_single_round_zero_comparison_and_zero_diff_is_allowed() -> None:
    data = _load_metrics(HISTORICAL[2])
    result = MOD.validate_metrics(data, "single.json")
    assert result["passed"], result["findings"]


def test_baseline_and_current_audit_contract() -> None:
    report = AUDIT_MOD.run_audit(BASELINE_REF, HISTORICAL)
    assert report["baseline_history_passed"] == 4
    assert report["current_history_passed"] == 4
    assert report["baseline_false_passes"] == 6
    assert report["current_rejected"] == report["n_mutations"] == 6
    assert report["current_crashed"] == 0
    assert report["fixed_contract"] is True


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
    assert report["schema"] == "siteadapt-t14-repro-semantic-audit/1"
    assert report["baseline_false_passes"] == 6
    assert report["current_rejected"] == 6
    assert report["current_crashed"] == 0
    assert report["fixed_contract"] is True
    assert "pending independent review" in md.read_text(encoding="utf-8")


def test_audit_mutations_do_not_mutate_source_files() -> None:
    before = {path: path.read_bytes() for path in HISTORICAL}
    for spec in AUDIT_MOD.MUTATIONS:
        path = next(p for p in HISTORICAL if p.name == spec["source"])
        data = _load_metrics(path)
        snapshot = copy.deepcopy(data)
        spec["apply"](data)
        assert data != snapshot
    assert {path: path.read_bytes() for path in HISTORICAL} == before
