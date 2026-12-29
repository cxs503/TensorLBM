from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
ANALYSER_PATH = ROOT / "examples" / "suboff_multinode_fast" / "analyse_ladder.py"
PROBE_PATH = ROOT / "benchmarks" / "theme-siteadapt-1229-2148-36_timing_provenance_probe.py"
ARCHIVED_SRES = ROOT / "docs" / "evidence" / "mn_r3" / "sres_mnr3a_p2.json"
SPEC = importlib.util.spec_from_file_location("ladder_analyser", ANALYSER_PATH)
assert SPEC and SPEC.loader
analyser = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(analyser)


def _timed(steps: range | list[int], start: float = 1000.0, delta: float = 0.385) -> str:
    values = list(steps)
    return "".join(
        f"{start + delta * index:.3f} FX step={step} fx=0 fy=0 fz=0\n"
        for index, step in enumerate(values)
    )


def _write_case(tmp_path: Path, timed: str | None, create_timed: bool = True) -> tuple[Path, Path]:
    fetch = tmp_path / "fetch"
    fetch.mkdir()
    record = json.loads(ARCHIVED_SRES.read_text(encoding="utf-8"))
    record["steps"] = 2000
    record["steps_done"] = 2000
    record["batch"] = "slow"
    (fetch / "sres_case.json").write_text(json.dumps(record), encoding="utf-8")
    if create_timed:
        (fetch / "timed_case.log").write_text(timed or "", encoding="utf-8")
    return fetch, tmp_path / "out"


def _run_cli(
    fetch: Path, out: Path, strict: bool = False
) -> tuple[subprocess.CompletedProcess[str], dict]:
    command = [
        sys.executable,
        str(ANALYSER_PATH),
        "--fetch",
        str(fetch),
        "--out",
        str(out),
        "--job-id",
        "case",
        "--tag",
        "case",
        "--nodes",
        "2",
        "--cpus-per-node",
        "592",
        "--ref-ms",
        "628.251",
        "--ref-batch",
        "slow",
    ]
    if strict:
        command.append("--strict-timing")
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")
    completed = subprocess.run(
        command,
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    path = out / "rung_case.json"
    return completed, json.loads(path.read_text(encoding="utf-8"))


def test_read_per_step_keeps_sorted_compatibility(tmp_path: Path) -> None:
    path = tmp_path / "timed.log"
    path.write_text(
        "1000.770 FX step=3 fx=0 fy=0 fz=0\n"
        "1000.000 FX step=1 fx=0 fy=0 fz=0\n"
        "1000.385 FX step=2 fx=0 fy=0 fz=0\n",
        encoding="utf-8",
    )
    assert analyser.read_per_step(str(path)) == [(1, 1000.0), (2, 1000.385), (3, 1000.77)]


def test_reader_records_malformed_and_nonfinite_lines(tmp_path: Path) -> None:
    path = tmp_path / "timed.log"
    path.write_text(
        "1000.000 FX step=1 fx=0 fy=0 fz=0\n"
        "not-a-time FX step=2 fx=0 fy=0 fz=0\n"
        "nan FX step=3 fx=0 fy=0 fz=0\n"
        "inf FX step=4 fx=0 fy=0 fz=0\n"
        "unrelated output\n",
        encoding="utf-8",
    )
    pairs, issues = analyser.read_per_step_audited(str(path))
    assert pairs == [(1, 1000.0)]
    assert issues == {
        "file_present": True,
        "malformed_fx_lines": 1,
        "nonfinite_timestamps": 2,
    }


def test_audit_complete_coverage() -> None:
    pairs = [(step, 1000.0 + step) for step in range(1, 2001)]
    result = analyser.audit_timing(pairs)
    assert result["status"] == "complete"
    assert result["covers_target"] is True
    assert result["missing_step_count"] == 0


def test_audit_partial_coverage_counts_exact_missing_steps() -> None:
    result = analyser.audit_timing([(step, 1000.0 + step) for step in range(1, 21)])
    assert result["status"] == "partial"
    assert result["missing_step_count"] == 1980
    assert result["missing_steps_head"] == list(range(21, 41))


def test_audit_duplicate_steps_are_invalid() -> None:
    result = analyser.audit_timing([(1, 1.0), (1, 2.0), (2, 3.0)])
    assert result["status"] == "invalid"
    assert result["duplicate_step_count"] == 1


def test_audit_reordered_steps_are_invalid() -> None:
    result = analyser.audit_timing([(2, 1.0), (1, 2.0)])
    assert result["status"] == "invalid"
    assert result["out_of_order"] is True


def test_audit_timestamp_regression_is_invalid() -> None:
    result = analyser.audit_timing([(1, 1001.0), (2, 1000.0)])
    assert result["status"] == "invalid"
    assert result["nonmonotonic_timestamp_count"] == 1


def test_audit_nonpositive_steps_are_invalid() -> None:
    result = analyser.audit_timing([(0, 1.0), (1, 2.0)])
    assert result["status"] == "invalid"
    assert result["nonpositive_step_count"] == 1


def test_audit_distinguishes_missing_file_from_empty_file() -> None:
    absent = analyser.audit_timing([], parse_issues={"file_present": False})
    missing = analyser.audit_timing([], parse_issues={"file_present": True})
    assert absent["status"] == "absent"
    assert missing["status"] == "missing"


@pytest.mark.parametrize("target", [0, -1, True, 1.5])
def test_audit_rejects_invalid_target(target: object) -> None:
    with pytest.raises(ValueError, match="positive integer"):
        analyser.audit_timing([], target_steps=target)  # type: ignore[arg-type]


def test_partial_timestamps_never_produce_measured_label() -> None:
    provenance = analyser.audit_timing([(step, 1000.0 + step) for step in range(1, 21)])
    value, basis, source = analyser.estimate_t2000(
        {"n": 10, "mean_ms": 385.0}, 384.83, 2000, provenance
    )
    assert value == pytest.approx(770.0)
    assert basis == "extrapolated_from_steady"
    assert source == "timestamp_steady"


def test_complete_timestamps_produce_measured_label() -> None:
    provenance = analyser.audit_timing([(step, 1000.0 + step) for step in range(1, 2001)])
    value, basis, source = analyser.estimate_t2000(
        {"n": 10, "mean_ms": 385.0}, 384.83, 2000, provenance
    )
    assert value == pytest.approx(770.0)
    assert basis == "measured"
    assert source == "timestamp_steady"


def test_absent_timestamp_log_uses_solver_mean_only_after_2000_steps() -> None:
    provenance = analyser.audit_timing([], parse_issues={"file_present": False})
    assert analyser.estimate_t2000({"n": 0}, 384.83, 2000, provenance)[1:] == (
        "measured",
        "solver_mean",
    )
    assert analyser.estimate_t2000({"n": 0}, 384.83, 20, provenance)[1:] == (
        "extrapolated_from_mean",
        "solver_mean",
    )


def test_present_but_empty_timestamp_log_is_extrapolated() -> None:
    provenance = analyser.audit_timing([], parse_issues={"file_present": True})
    assert analyser.estimate_t2000({"n": 0}, 384.83, 2000, provenance)[1:] == (
        "extrapolated_from_mean",
        "solver_mean",
    )


def test_cli_non_strict_relabels_partial_timestamps(tmp_path: Path) -> None:
    fetch, out = _write_case(tmp_path, _timed(range(1, 21)))
    completed, result = _run_cli(fetch, out)
    assert completed.returncode == 0, completed.stderr
    assert result["t2000_basis"] == "extrapolated_from_steady"
    assert result["timing_provenance"]["status"] == "partial"
    assert result["strict_timing_passed"] is None


def test_cli_strict_rejects_partial_timestamps_and_writes_evidence(tmp_path: Path) -> None:
    fetch, out = _write_case(tmp_path, _timed(range(1, 21)))
    completed, result = _run_cli(fetch, out, strict=True)
    assert completed.returncode == 1
    assert "STRICT_TIMING_FAIL status=partial" in completed.stdout
    assert result["strict_timing_passed"] is False
    assert result["t2000_basis"] == "extrapolated_from_steady"


def test_cli_strict_accepts_complete_timestamps(tmp_path: Path) -> None:
    fetch, out = _write_case(tmp_path, _timed(range(1, 2001)))
    completed, result = _run_cli(fetch, out, strict=True)
    assert completed.returncode == 0, completed.stderr
    assert result["strict_timing_passed"] is True
    assert result["t2000_basis"] == "measured"
    assert result["t2000_source"] == "timestamp_steady"


@pytest.mark.parametrize(
    "name,timed,create_timed",
    [
        ("duplicate", _timed(range(1, 21)) + _timed([20]), True),
        ("reordered", _timed(list(range(20, 0, -1))), True),
        ("malformed", "bad FX step=1 fx=0 fy=0 fz=0\n" + _timed(range(1, 21)), True),
        ("nonfinite", "nan FX step=1 fx=0 fy=0 fz=0\n" + _timed(range(2, 21)), True),
        ("gap", _timed(range(1, 11)) + _timed(range(21, 31)), True),
        ("empty", "", True),
        ("absent", None, False),
    ],
)
def test_strict_cli_rejects_predeclared_timing_mutations(
    tmp_path: Path, name: str, timed: str | None, create_timed: bool
) -> None:
    fetch, out = _write_case(tmp_path, timed, create_timed=create_timed)
    completed, result = _run_cli(fetch, out, strict=True)
    assert completed.returncode == 1, name
    assert result["strict_timing_passed"] is False, name
    assert result["t2000_basis"] != "measured", name


def test_archived_sres_without_timestamp_log_retains_solver_mean_measurement(
    tmp_path: Path,
) -> None:
    fetch, out = _write_case(tmp_path, None, create_timed=False)
    completed, result = _run_cli(fetch, out)
    assert completed.returncode == 0, completed.stderr
    assert result["timing_provenance"]["status"] == "absent"
    assert result["t2000_basis"] == "measured"
    assert result["t2000_source"] == "solver_mean"


def test_reproduction_probe_records_strict_analyser_rejection(tmp_path: Path) -> None:
    output = tmp_path / "probe.json"
    completed = subprocess.run(
        [sys.executable, str(PROBE_PATH), "--strict", "--output", str(output)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["fixture"]["is_performance_measurement"] is False
    assert payload["returncode"] == 1
    assert payload["result"]["strict_timing_passed"] is False
    assert payload["result"]["t2000_basis"] == "extrapolated_from_steady"
