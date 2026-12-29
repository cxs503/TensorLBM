"""Regression tests for the T14 node-selection spelling bypass fix."""

from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
TOOL = ROOT / "tools/theme-siteadapt-1229-1820-70_retest_gate.py"
AUDIT = ROOT / "tools/theme_siteadapt_1229_2112_09_node_selection_audit.py"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


MOD = _load("t14_node_selection_test_current", TOOL)
AUDIT_MOD = _load("t14_node_selection_test_audit", AUDIT)


def _safe_argv(extra: tuple[str, ...] = ()) -> list[str]:
    return [sys.executable, "-c", "print('ok')", *extra]


@pytest.fixture()
def safe_receipt(tmp_path: Path):
    out = tmp_path / "safe"
    receipt, rc = MOD.run_command(_safe_argv(), out)
    assert rc == 0
    assert MOD.validate_receipt(receipt, out)["passed"]
    return receipt, out


@pytest.mark.parametrize("variant", AUDIT_MOD.VARIANTS)
def test_run_rejects_attached_node_selection_before_launch(
    variant: str, tmp_path: Path
) -> None:
    out = tmp_path / "rejected"
    with pytest.raises(ValueError, match="node-selection"):
        MOD.run_command(_safe_argv((variant,)), out)
    assert not out.exists()


@pytest.mark.parametrize("variant", AUDIT_MOD.VARIANTS)
def test_receipt_validator_rejects_hash_consistent_forged_variant(
    variant: str, safe_receipt
) -> None:
    template, receipt_dir = safe_receipt
    receipt = copy.deepcopy(template)
    receipt["argv"] = _safe_argv((variant,))
    receipt["command_sha256"] = MOD._command_hash(receipt["argv"])
    checked = MOD.validate_receipt(receipt, receipt_dir)
    assert checked["passed"] is False
    assert "node_selection_flag" in {
        f["code"] for f in checked["findings"] if f["severity"] == "ERROR"
    }


@pytest.mark.parametrize(
    "name,extra", AUDIT_MOD.POSITIVE_CONTROLS, ids=[row[0] for row in AUDIT_MOD.POSITIVE_CONTROLS]
)
def test_application_prefix_controls_are_not_rejected(
    name: str, extra: tuple[str, ...], tmp_path: Path
) -> None:
    out = tmp_path / name
    receipt, rc = MOD.run_command(_safe_argv(extra), out)
    assert rc == 0
    checked = MOD.validate_receipt(receipt, out)
    assert checked["passed"], checked["findings"]


@pytest.mark.parametrize(
    "rel", AUDIT_MOD.HISTORICAL, ids=[path.stem for path in AUDIT_MOD.HISTORICAL]
)
def test_historical_metrics_remain_valid(rel: Path) -> None:
    data = json.loads((ROOT / rel).read_text(encoding="utf-8"))
    checked = MOD.validate_metrics(data, rel.as_posix())
    assert checked["passed"], checked["findings"]


def test_audit_reproduces_baseline_bypass_and_fixed_contract() -> None:
    report = AUDIT_MOD.run_audit()
    assert report["baseline_launched"] == report["n_variants"] == 11
    assert report["baseline_receipts_accepted"] == 11
    assert report["current_rejected_before_launch"] == 11
    assert report["current_forged_receipts_rejected"] == 11
    assert report["current_crashes"] == 0
    assert report["positive_controls_passed"] == report["n_positive_controls"] == 8
    assert report["historical_metrics_passed"] == report["n_historical"] == 4
    assert report["fixed_contract"] is True


def test_cli_rejects_attached_node_flag_without_receipt(tmp_path: Path) -> None:
    out = tmp_path / "cli"
    proc = subprocess.run(
        [
            sys.executable,
            str(TOOL),
            "run",
            "--out-dir",
            str(out),
            "--",
            sys.executable,
            "-c",
            "print('must not run')",
            "--node=x",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 2
    assert "RUN_REJECTED" in proc.stderr
    assert not (out / "receipt.json").exists()


def test_detector_distinguishes_flags_from_prefixes_and_code_strings() -> None:
    assert MOD._node_selection_flags(
        ["--node-count", "--node=x", "-N2", "--hostile", "--ordinary"]
    ) == ["--node=x", "-N2"]
    assert MOD._node_selection_flags([sys.executable, "-c", "print('--node=x')"]) == []


@pytest.mark.parametrize("flag", sorted(MOD.NODE_SELECTION_FLAGS))
def test_exact_node_selection_flags_remain_rejected(flag: str) -> None:
    assert MOD._node_selection_flags([flag]) == [flag]
