"""Tests for the cumulative T11 preregistration and run-identity contract."""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "benchmarks" / "theme-siteadapt-1230-1913-89-soft-hard-contract.py"
SPEC = importlib.util.spec_from_file_location("theme_siteadapt_t11_contract", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
CONTRACT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(CONTRACT)


@pytest.mark.parametrize(
    ("steps", "log_every", "expected"),
    [
        (1, 100, [1]),
        (5, 1, [1, 2, 3, 4, 5]),
        (5, 2, [1, 2, 4, 5]),
        (5, 100, [1, 5]),
        (8000, 100, [1, *range(100, 8001, 100)]),
    ],
)
def test_expected_force_steps(steps: int, log_every: int, expected: list[int]) -> None:
    assert CONTRACT.expected_force_steps(steps, log_every) == expected


@pytest.mark.parametrize(("steps", "log_every"), [(0, 1), (1, 0), (True, 1), (1, False)])
def test_expected_force_steps_rejects_invalid_counts(steps: int, log_every: int) -> None:
    with pytest.raises(ValueError):
        CONTRACT.expected_force_steps(steps, log_every)


def test_expected_grid_matches_production_scaling() -> None:
    assert CONTRACT.expected_grid(60.0) == [126, 126, 360]
    assert CONTRACT.expected_grid(20.0) == [42, 42, 120]


def test_valid_synthetic_bundle_passes_both_gates() -> None:
    result = CONTRACT.make_valid_synthetic_result()
    assert CONTRACT.UPSTREAM.audit_result(result)["verdict"] == "PASS"
    verdict = CONTRACT.audit_cumulative(result)
    assert verdict["verdict"] == "PASS", verdict["reasons"]
    assert verdict["run_identity"]["verdict"] == "PASS"


@pytest.fixture(scope="module")
def mutation_report() -> dict:
    return CONTRACT.run_mutation_audit()


def test_mutation_audit_reproduces_and_rejects_sixteen(mutation_report: dict) -> None:
    assert mutation_report["baseline_upstream_verdict"] == "PASS"
    assert mutation_report["baseline_cumulative_verdict"] == "PASS"
    assert mutation_report["total"] == 16
    assert mutation_report["upstream_false_accepts"] == 16
    assert mutation_report["cumulative_rejected"] == 16
    assert mutation_report["missed"] == 0
    assert mutation_report["verdict"] == "PASS"


@pytest.mark.parametrize("index", range(16))
def test_each_predeclared_mutation_is_rejected(mutation_report: dict, index: int) -> None:
    record = mutation_report["records"][index]
    assert record["upstream_false_accept"] is True
    assert record["rejected"] is True
    assert record["cumulative_verdict"] == "FAIL"
    assert record["reasons"]


@pytest.mark.parametrize("key", list(CONTRACT.EXPECTED_THRESHOLDS))
def test_threshold_type_confusion_is_rejected(key: str) -> None:
    result = CONTRACT.make_valid_synthetic_result()
    result["config"][key] = str(result["config"][key])
    verdict = CONTRACT.audit_run_identity(result)
    assert verdict["verdict"] == "FAIL"
    assert any(f"preregistered threshold {key}" in reason for reason in verdict["reasons"])


@pytest.mark.parametrize("value", [None, [], {}, {"schema": CONTRACT.UPSTREAM.SCHEMA}])
def test_malformed_bundle_fails_closed(value: object) -> None:
    verdict = CONTRACT.audit_cumulative(value)
    assert verdict["verdict"] == "FAIL"
    assert verdict["reasons"]


def _materialize_evidence(result: dict, evidence_dir: Path) -> None:
    evidence_dir.mkdir(parents=True, exist_ok=True)
    schedule = CONTRACT.expected_force_steps(
        int(result["config"]["steps"]), int(result["config"]["log_every"])
    )
    for arm in result["repeats"][0]["arms"]:
        name = arm["arm"]
        fx_path = evidence_dir / f"{CONTRACT.UPSTREAM.OUTPUT_PREFIX}-{name}-r1_fx.txt"
        stdout_path = evidence_dir / f"{CONTRACT.UPSTREAM.OUTPUT_PREFIX}-{name}-r1_stdout.txt"
        stderr_path = evidence_dir / f"{CONTRACT.UPSTREAM.OUTPUT_PREFIX}-{name}-r1_stderr.txt"
        fx = arm["analysis"]["fx_mean_tail"]
        fx_path.write_text(
            "# step fx fy fz\n" + "".join(f"{step} {fx:.17g} 0 0\n" for step in schedule),
            encoding="utf-8",
        )
        stdout_path.write_text("SRES " + json.dumps(arm["sres"], sort_keys=True) + "\n", encoding="utf-8")
        stderr_path.write_text("", encoding="utf-8")
        arm["fx_file"] = fx_path.name
        arm["stdout_file"] = stdout_path.name
        arm["stderr_file"] = stderr_path.name
        arm["fx_sha256"] = CONTRACT.UPSTREAM._sha256(fx_path)
        arm["stdout_sha256"] = CONTRACT.UPSTREAM._sha256(stdout_path)
        arm["stderr_sha256"] = CONTRACT.UPSTREAM._sha256(stderr_path)


def test_raw_evidence_control_passes(tmp_path: Path) -> None:
    result = CONTRACT.make_valid_synthetic_result()
    _materialize_evidence(result, tmp_path)
    verdict = CONTRACT.audit_cumulative(result, evidence_dir=tmp_path)
    assert verdict["verdict"] == "PASS", verdict["reasons"]


def test_shortened_force_history_with_updated_hash_is_rejected(tmp_path: Path) -> None:
    result = CONTRACT.make_valid_synthetic_result()
    _materialize_evidence(result, tmp_path)
    arm = result["repeats"][0]["arms"][0]
    fx_path = tmp_path / arm["fx_file"]
    rows = fx_path.read_text(encoding="utf-8").splitlines()
    # Drop the final sample and keep every summary internally consistent.
    fx_path.write_text("\n".join(rows[:-1]) + "\n", encoding="utf-8")
    schedule = CONTRACT.expected_force_steps(8000, 100)[:-1]
    fx = arm["analysis"]["fx_mean_tail"]
    analysis = arm["analysis"]
    analysis["n_rows"] = len(schedule)
    analysis["n_tail_rows"] = max(1, int(len(schedule) * 0.1))
    analysis["tail_step_first"] = schedule[-analysis["n_tail_rows"]]
    analysis["tail_step_last"] = schedule[-1]
    analysis["fx_min_tail"] = fx
    analysis["fx_max_tail"] = fx
    arm["fx_sha256"] = CONTRACT.UPSTREAM._sha256(fx_path)

    upstream = CONTRACT.UPSTREAM.audit_result(result, evidence_dir=tmp_path)
    assert upstream["verdict"] == "PASS", upstream["reasons"]
    cumulative = CONTRACT.audit_cumulative(result, evidence_dir=tmp_path)
    assert cumulative["verdict"] == "FAIL"
    assert cumulative["run_identity"]["verdict"] == "FAIL"
    assert any("force row count" in reason for reason in cumulative["run_identity"]["reasons"])
    assert any("raw fx steps" in reason for reason in cumulative["run_identity"]["reasons"])


def test_cross_arm_raw_filename_is_rejected(tmp_path: Path) -> None:
    result = CONTRACT.make_valid_synthetic_result()
    _materialize_evidence(result, tmp_path)
    soft, hard = result["repeats"][0]["arms"]
    soft["fx_file"], hard["fx_file"] = hard["fx_file"], soft["fx_file"]
    soft["fx_sha256"], hard["fx_sha256"] = hard["fx_sha256"], soft["fx_sha256"]
    verdict = CONTRACT.audit_run_identity(result, evidence_dir=tmp_path)
    assert verdict["verdict"] == "FAIL"
    assert any("fx_file is not canonical" in reason for reason in verdict["reasons"])


def test_symlink_raw_force_file_is_rejected(tmp_path: Path) -> None:
    result = CONTRACT.make_valid_synthetic_result()
    _materialize_evidence(result, tmp_path)
    arm = result["repeats"][0]["arms"][0]
    fx_path = tmp_path / arm["fx_file"]
    target = tmp_path / "outside-fx.txt"
    target.write_text(fx_path.read_text(encoding="utf-8"), encoding="utf-8")
    fx_path.unlink()
    fx_path.symlink_to(target.name)
    verdict = CONTRACT.audit_run_identity(result, evidence_dir=tmp_path)
    assert verdict["verdict"] == "FAIL"
    assert any("not a regular file" in reason for reason in verdict["reasons"])


def test_cli_mutations_command_exits_zero(tmp_path: Path) -> None:
    output = tmp_path / "mutations.json"
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO / "src") + os.pathsep + env.get("PYTHONPATH", "")
    proc = subprocess.run(
        [sys.executable, str(SCRIPT), "mutations", "--output", str(output)],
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
    assert report["cumulative_rejected"] == 16
