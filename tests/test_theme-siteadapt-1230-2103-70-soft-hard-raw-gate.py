"""Tests for mandatory T11 raw evidence and runner provenance."""

from __future__ import annotations

import importlib.util
import json
import os
import signal
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "benchmarks" / "theme-siteadapt-1230-2103-70-soft-hard-raw-gate.py"
SPEC = importlib.util.spec_from_file_location("theme_siteadapt_t11_raw_gate", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
GATE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(GATE)


@pytest.fixture(scope="module")
def mutation_report() -> dict:
    return GATE.run_mutation_audit()


def test_canonical_raw_bundle_passes(tmp_path: Path) -> None:
    result = GATE.make_valid_result()
    GATE.materialize_evidence(result, tmp_path)
    verdict = GATE.audit_raw(result, tmp_path)
    assert verdict["verdict"] == "PASS", verdict["reasons"]
    assert all(check["passed"] for check in verdict["raw_checks"])


def test_mutation_audit_reproduces_twelve_false_accepts(mutation_report: dict) -> None:
    assert mutation_report["baseline_legacy_verdict"] == "PASS"
    assert mutation_report["baseline_raw_verdict"] == "PASS"
    assert mutation_report["total"] == 12
    assert mutation_report["legacy_false_accepts"] == 12
    assert mutation_report["raw_rejected"] == 12
    assert mutation_report["missed"] == 0
    assert mutation_report["legal_controls_passed"] == 4
    assert mutation_report["verdict"] == "PASS"


@pytest.mark.parametrize("index", range(12))
def test_each_predeclared_mutation_is_rejected(mutation_report: dict, index: int) -> None:
    record = mutation_report["records"][index]
    assert record["legacy_false_accept"] is True
    assert record["rejected"] is True
    assert record["raw_verdict"] == "FAIL"
    assert record["reasons"]


@pytest.mark.parametrize("index", range(4))
def test_legal_controls_are_accepted(mutation_report: dict, index: int) -> None:
    record = mutation_report["control_records"][index]
    assert record["verdict"] == "PASS", record["reasons"]


def test_evidence_directory_is_mandatory() -> None:
    result = GATE.make_valid_result()
    assert GATE.CONTRACT.audit_cumulative(result)["verdict"] == "PASS"
    verdict = GATE.audit_raw(result, None)
    assert verdict["verdict"] == "FAIL"
    assert verdict["reasons"] == ["raw evidence_dir is required"]


def test_missing_evidence_directory_fails_closed(tmp_path: Path) -> None:
    result = GATE.make_valid_result()
    verdict = GATE.audit_raw(result, tmp_path / "missing")
    assert verdict["verdict"] == "FAIL"
    assert "non-symlink directory" in verdict["reasons"][0]


def test_symlink_evidence_root_is_rejected(tmp_path: Path) -> None:
    result = GATE.make_valid_result()
    real = tmp_path / "real"
    GATE.materialize_evidence(result, real)
    link = tmp_path / "link"
    link.symlink_to(real, target_is_directory=True)
    assert GATE.CONTRACT.audit_cumulative(result, evidence_dir=link)["verdict"] == "PASS"
    verdict = GATE.audit_raw(result, link)
    assert verdict["verdict"] == "FAIL"
    assert "non-symlink directory" in verdict["reasons"][0]


def test_hardlinked_raw_file_is_rejected(tmp_path: Path) -> None:
    result = GATE.make_valid_result()
    GATE.materialize_evidence(result, tmp_path)
    fx = tmp_path / f"{GATE.CONTRACT.UPSTREAM.OUTPUT_PREFIX}-soft-r1_fx.txt"
    os.link(fx, tmp_path / "second-name.txt")
    assert GATE.CONTRACT.audit_cumulative(result, evidence_dir=tmp_path)["verdict"] == "PASS"
    verdict = GATE.audit_raw(result, tmp_path)
    assert verdict["verdict"] == "FAIL"
    assert any("cannot be read safely" in reason for reason in verdict["reasons"])


def test_fifo_is_rejected_without_blocking(tmp_path: Path) -> None:
    fifo = tmp_path / "raw-fx.txt"
    os.mkfifo(fifo)

    def timeout_handler(_signum: int, _frame: object) -> None:
        raise AssertionError("raw-file read blocked on a FIFO")

    previous = signal.signal(signal.SIGALRM, timeout_handler)
    signal.alarm(1)
    try:
        with pytest.raises(ValueError, match="not a regular file"):
            GATE._read_regular_file_once(fifo, label="fifo")
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)


@pytest.mark.parametrize("value", [None, [], {}, {"schema": GATE.CONTRACT.UPSTREAM.SCHEMA}])
def test_malformed_bundle_fails_closed(tmp_path: Path, value: object) -> None:
    verdict = GATE.audit_raw(value, tmp_path)
    assert verdict["verdict"] == "FAIL"
    assert verdict["reasons"]


def test_missing_config_field_fails_closed(tmp_path: Path) -> None:
    result = GATE.make_valid_result()
    GATE.materialize_evidence(result, tmp_path)
    result["config"].pop("threads")
    verdict = GATE.audit_raw(result, tmp_path)
    assert verdict["verdict"] == "FAIL"
    assert any("raw audit failed" in reason for reason in verdict["reasons"])


def test_raw_force_tamper_with_updated_hash_is_rejected(tmp_path: Path) -> None:
    result = GATE.make_valid_result()
    GATE.materialize_evidence(result, tmp_path)
    arm = result["repeats"][0]["arms"][0]
    fx_path = tmp_path / arm["fx_file"]
    rows = fx_path.read_text(encoding="utf-8").splitlines()
    rows[-1] = rows[-1].replace(str(arm["analysis"]["fx_mean_tail"]), "0.0")
    fx_path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    arm["fx_sha256"] = GATE._sha256_bytes(fx_path.read_bytes())
    verdict = GATE.audit_raw(result, tmp_path)
    assert verdict["verdict"] == "FAIL"
    assert any("does not reproduce analysis" in reason for reason in verdict["reasons"])


def test_raw_stdout_tamper_with_updated_hash_is_rejected(tmp_path: Path) -> None:
    result = GATE.make_valid_result()
    GATE.materialize_evidence(result, tmp_path)
    arm = result["repeats"][0]["arms"][0]
    stdout_path = tmp_path / arm["stdout_file"]
    tampered = dict(arm["sres"])
    tampered["finite"] = False
    stdout_path.write_text("SRES " + json.dumps(tampered, sort_keys=True) + "\n", encoding="utf-8")
    arm["stdout_sha256"] = GATE._sha256_bytes(stdout_path.read_bytes())
    verdict = GATE.audit_raw(result, tmp_path)
    assert verdict["verdict"] == "FAIL"
    assert any("raw stdout SRES does not match record" in reason for reason in verdict["reasons"])


def test_cli_mutations_check_exits_zero(tmp_path: Path) -> None:
    output = tmp_path / "mutations.json"
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO / "src") + os.pathsep + env.get("PYTHONPATH", "")
    proc = subprocess.run(
        [sys.executable, str(SCRIPT), "mutations", "--output", str(output), "--check"],
        cwd=REPO,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["verdict"] == "PASS"
    assert report["legacy_false_accepts"] == 12
    assert report["raw_rejected"] == 12
