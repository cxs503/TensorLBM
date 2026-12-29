"""Tests for the SITE_ADAPT T14 non-pinned retest execution/evidence gate."""

from __future__ import annotations

import copy
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
TOOL = ROOT / "tools" / "theme-siteadapt-1229-1820-70_retest_gate.py"
SPEC = importlib.util.spec_from_file_location("theme_siteadapt_1229_1820_70_retest_gate", TOOL)
assert SPEC is not None and SPEC.loader is not None
MOD = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MOD)

HISTORICAL = [
    ROOT / "docs/evidence/hyb_scale_fastbatch/full_metrics.json",
    ROOT / "docs/evidence/hyb_scale_fastbatch/medium_metrics.json",
    ROOT / "docs/evidence/hyb_scale_fastbatch/over_metrics.json",
    ROOT / "docs/evidence/hyb_scale_fastbatch/small_metrics.json",
]


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(TOOL), *args],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=60,
    )


@pytest.mark.parametrize("path", HISTORICAL, ids=lambda p: p.stem)
def test_historical_metrics_pass(path: Path) -> None:
    result = MOD.validate_metrics(_load(path), path.relative_to(ROOT).as_posix())
    assert result["passed"], result["findings"]
    assert result["n_counted_rounds"] >= 1
    assert result["max_errors"]["utilisation"] <= 1e-3
    assert result["max_errors"]["effective_efficiency"] <= 1e-3
    assert result["max_errors"]["waste_closure"] <= 0.15


def test_full_historical_file_is_valid_mutation_baseline() -> None:
    data = _load(HISTORICAL[0])
    audit = MOD.audit_mutations(data, "full_metrics.json")
    assert audit["baseline_passed"]
    assert audit["n_mutations"] >= 12
    assert audit["n_detected"] == audit["n_mutations"]
    assert audit["all_detected"]


@pytest.mark.parametrize("index", range(len(MOD.MUTATIONS)), ids=[m["name"] for m in MOD.MUTATIONS])
def test_predeclared_mutation_is_rejected(index: int) -> None:
    data = _load(HISTORICAL[0])
    MOD.MUTATIONS[index]["apply"](data)
    result = MOD.validate_metrics(data, "mutated_full_metrics.json")
    assert not result["passed"]
    assert any(f["severity"] == "ERROR" for f in result["findings"])


def test_run_command_writes_valid_receipt(tmp_path: Path) -> None:
    receipt, rc = MOD.run_command([sys.executable, "-c", "print('ok')"], tmp_path / "run")
    assert rc == 0
    assert receipt["node_class"] in MOD.GENERIC_CLASSES
    assert receipt["affinity_cpus"] > 0
    assert receipt["wall_s"] > 0
    assert receipt["timed_out"] is False
    checked = MOD.validate_receipt(receipt, tmp_path / "run")
    assert checked["passed"], checked["findings"]
    assert (tmp_path / "run/stdout.txt").read_text(encoding="utf-8").strip() == "ok"


def test_run_rejects_node_selection_before_execution(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="node-selection"):
        MOD.run_command(
            [sys.executable, "-c", "print('must not run')", "--node", "x"], tmp_path / "run"
        )
    assert not (tmp_path / "run/receipt.json").exists()


def test_receipt_tamper_is_rejected(tmp_path: Path) -> None:
    receipt, rc = MOD.run_command([sys.executable, "-c", "print('ok')"], tmp_path / "run")
    assert rc == 0
    receipt["argv"] = [sys.executable, "-c", "print('tampered')"]
    checked = MOD.validate_receipt(receipt, tmp_path / "run")
    assert not checked["passed"]
    assert "command_hash_mismatch" in {f["code"] for f in checked["findings"]}


def test_receipt_node_class_tamper_is_rejected(tmp_path: Path) -> None:
    receipt, rc = MOD.run_command([sys.executable, "-c", "print('ok')"], tmp_path / "run")
    assert rc == 0
    receipt["node_class"] = "slow" if receipt["node_class"] == "fast" else "fast"
    checked = MOD.validate_receipt(receipt, tmp_path / "run")
    assert not checked["passed"]
    assert "node_class_mismatch" in {f["code"] for f in checked["findings"]}


def test_cli_check_accepts_four_historical_files(tmp_path: Path) -> None:
    out = tmp_path / "check.json"
    md = tmp_path / "check.md"
    args = ["check", "--out", str(out), "--md", str(md)]
    for path in HISTORICAL:
        args += ["--metrics", str(path)]
    proc = _run_cli(*args)
    assert proc.returncode == 0, proc.stderr + proc.stdout
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["passed"] is True
    assert report["n_metrics"] == 4
    assert not any(f["severity"] == "ERROR" for f in report["findings"])
    assert "# T14 non-pinned retest evidence check" in md.read_text(encoding="utf-8")


def test_cli_check_rejects_mutated_file(tmp_path: Path) -> None:
    data = _load(HISTORICAL[0])
    data["rc"] = 1
    metrics = tmp_path / "mutated.json"
    metrics.write_text(json.dumps(data), encoding="utf-8")
    out = tmp_path / "check.json"
    proc = _run_cli(
        "check", "--metrics", str(metrics), "--out", str(out), "--md", str(tmp_path / "check.md")
    )
    assert proc.returncode == 1
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["passed"] is False
    assert any(f["code"] == "nonzero_rc" for f in report["findings"])


def test_cli_audit_mutations_reports_all_detected(tmp_path: Path) -> None:
    out = tmp_path / "audit.json"
    md = tmp_path / "audit.md"
    proc = _run_cli(
        "audit-mutations",
        "--metrics",
        str(HISTORICAL[0]),
        "--out",
        str(out),
        "--md",
        str(md),
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["all_detected"] is True
    assert report["n_detected"] == report["n_mutations"] >= 12
    assert "| mutation | detected | finding codes |" in md.read_text(encoding="utf-8")


def test_template_has_no_result_data(tmp_path: Path) -> None:
    out = tmp_path / "template.json"
    proc = _run_cli("template", "--out", str(out))
    assert proc.returncode == 0, proc.stderr + proc.stdout
    template = json.loads(out.read_text(encoding="utf-8"))
    assert template["kind"] == "template_only_no_result_data"
    assert template["ledger"]["formulas"]["waste_closure"] == (
        "waste_domain_s = idle + interference - baseline_slack"
    )
    assert template["acceptance"]["node_selection_allowed"] is False
    assert "n_ok is reported separately" in template["ledger"]["counting_rule"]


def test_cli_run_smoke_receipt(tmp_path: Path) -> None:
    out_dir = tmp_path / "run"
    proc = _run_cli("run", "--out-dir", str(out_dir), "--", sys.executable, "-c", "print('ok')")
    assert proc.returncode == 0, proc.stderr + proc.stdout
    receipt = json.loads((out_dir / "receipt.json").read_text(encoding="utf-8"))
    assert receipt["rc"] == 0
    assert receipt["node_class"] in MOD.GENERIC_CLASSES
    assert receipt["execution_mode"] == "in_job_non_pinned"


def test_cli_run_rejects_node_flag(tmp_path: Path) -> None:
    out_dir = tmp_path / "run"
    proc = _run_cli(
        "run", "--out-dir", str(out_dir), "--", sys.executable, "-c", "print('bad')", "--node", "x"
    )
    assert proc.returncode == 2
    assert "RUN_REJECTED" in proc.stderr
    assert not (out_dir / "receipt.json").exists()


def test_ledger_definition_uses_correct_closure_sign() -> None:
    formulas = MOD.LEDGER_DEFINITION["formulas"]
    assert formulas["waste_closure"] == "waste_domain_s = idle + interference - baseline_slack"
    assert formulas["effective_efficiency"] == "speedup_vs_single_domain / n_domains"


def test_deepcopy_mutation_does_not_change_source() -> None:
    data = _load(HISTORICAL[0])
    original = copy.deepcopy(data)
    MOD.MUTATIONS[0]["apply"](data)
    assert data != original
    assert _load(HISTORICAL[0]) == original
