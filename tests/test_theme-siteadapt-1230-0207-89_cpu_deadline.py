from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
PROBE_PATH = ROOT / "tools" / "theme-siteadapt-1230-0207-89_timeout_probe.py"
SPEC = importlib.util.spec_from_file_location("cpu_deadline_probe", PROBE_PATH)
assert SPEC and SPEC.loader
probe = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(probe)

from tensorlbm import suboff_fast_cpu as fast


def _env() -> dict[str, str]:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    return env


@pytest.mark.parametrize(
    "value",
    [-1.0, float("nan"), float("inf"), float("-inf"), True, False, "1", None, 1 + 0j],
)
def test_max_wall_rejects_invalid_values(value: object) -> None:
    with pytest.raises(ValueError, match="finite non-negative real scalar"):
        fast._coerce_max_wall(value)


@pytest.mark.parametrize("value", [0, 0.5, 30, np.float64(1.25), np.int64(2)])
def test_max_wall_accepts_finite_non_negative_reals(value: object) -> None:
    assert fast._coerce_max_wall(value) == float(value)


def test_run_rejects_invalid_max_wall_before_shared_memory(monkeypatch: pytest.MonkeyPatch) -> None:
    def forbidden(*args, **kwargs):
        raise AssertionError("shared memory must not be created for invalid max_wall")

    monkeypatch.setattr(fast.shared_memory, "SharedMemory", forbidden)
    cfg = fast.SuboffFastConfig(L=4.0, P=2, steps=1, max_wall=float("nan"))
    with pytest.raises(ValueError, match="finite non-negative real scalar"):
        fast.run_suboff_fast(cfg)


def _run_child(mode: str, output: Path) -> dict:
    proc = subprocess.run(
        [
            sys.executable,
            str(PROBE_PATH),
            "--child",
            mode,
            "--max-wall",
            "0.5",
            "--output",
            str(output),
        ],
        cwd=ROOT,
        env=_env(),
        capture_output=True,
        text=True,
        timeout=5,
        check=False,
    )
    assert proc.returncode == 1, proc.stderr
    return json.loads(output.read_text(encoding="utf-8"))


def test_all_hung_workers_timeout_and_cleanup(tmp_path: Path) -> None:
    result = _run_child("hang-all", tmp_path / "hang_all.json")
    assert result["elapsed_s"] < 5.0
    assert result["record"]["error"] == "wall timeout after 0.500 s"
    assert result["record"]["nerr"] == 2
    assert result["record"]["reported"] == 0
    assert result["active_children"] == 0
    assert result["shared_memory_created"] == 5
    assert result["shared_memory_leaks"] == []


def test_partial_report_times_out_with_exact_missing_count(tmp_path: Path) -> None:
    result = _run_child("hang-after-report", tmp_path / "hang_after_report.json")
    assert result["elapsed_s"] < 5.0
    assert result["record"]["error"] == "wall timeout after 0.500 s"
    assert result["record"]["nerr"] == 1
    assert result["record"]["reported"] == 1
    assert result["active_children"] == 0
    assert result["shared_memory_leaks"] == []


def test_cli_returns_structured_timeout(tmp_path: Path) -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "tensorlbm.suboff_fast_cpu",
            "--L",
            "4",
            "--P",
            "2",
            "--steps",
            "1",
            "--threads",
            "1",
            "--pin",
            "none",
            "--max-wall",
            "0.001",
        ],
        cwd=ROOT,
        env=_env(),
        capture_output=True,
        text=True,
        timeout=5,
        check=False,
    )
    assert proc.returncode == 1, proc.stderr
    rows = [line[5:] for line in proc.stdout.splitlines() if line.startswith("SRES ")]
    assert len(rows) == 1
    rec = json.loads(rows[0])
    assert "wall timeout" in rec["error"]
    assert rec["max_wall_s"] == 0.001
    assert "SDONE" in proc.stdout.splitlines()


def test_legal_default_and_bounded_arms_are_bitwise_equal(tmp_path: Path) -> None:
    result = probe._legal_comparison(tmp_path / "legal.json")
    assert result["deterministic_summary_equal"] is True
    assert result["arrays"]["final"]["bitwise_equal"] is True
    assert result["arrays"]["final"]["shape"] == [19, 8, 8, 24]
    assert result["arrays"]["final"]["dtype"] == "float32"


def test_evidence_validator_rejects_regressions() -> None:
    good = json.loads((ROOT / "docs/evidence/theme-siteadapt-1230-0207-89/after.json").read_text())
    assert probe.validate(good) == []
    bad_timeout = json.loads(json.dumps(good))
    bad_timeout["probes"]["hang-all"]["timed_out"] = True
    assert any("wrapper timed out" in item for item in probe.validate(bad_timeout))
    bad_count = json.loads(json.dumps(good))
    bad_count["probes"]["hang-after-report"]["child"]["record"]["nerr"] = 2
    assert any("nerr" in item for item in probe.validate(bad_count))
    bad_leak = json.loads(json.dumps(good))
    bad_leak["probes"]["hang-all"]["child"]["shared_memory_leaks"] = ["leaked"]
    assert any("shared-memory leak" in item for item in probe.validate(bad_leak))
    bad_legal = json.loads(json.dumps(good))
    bad_legal["legal"]["arrays"]["final"]["bitwise_equal"] = False
    assert any("final dump differs" in item for item in probe.validate(bad_legal))


def test_stop_processes_ignores_unstarted_workers() -> None:
    class Unstarted:
        pid = None

        def is_alive(self):
            raise AssertionError("unstarted process must not be queried")

    fast._stop_processes([Unstarted()])


def test_stop_processes_escalates_to_kill() -> None:
    class Stubborn:
        pid = 123

        def __init__(self):
            self.alive = True
            self.terminated = False
            self.killed = False

        def is_alive(self):
            return self.alive

        def terminate(self):
            self.terminated = True

        def join(self, timeout=None):
            return None

        def kill(self):
            self.killed = True
            self.alive = False

    proc = Stubborn()
    fast._stop_processes([proc])
    assert proc.terminated is True
    assert proc.killed is True
    assert proc.alive is False


def test_cli_help_documents_deadline() -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "tensorlbm.suboff_fast_cpu", "-h"],
        cwd=ROOT,
        env=_env(),
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    assert proc.returncode == 0
    assert "--max-wall" in proc.stdout
    assert "0 disables it" in " ".join(proc.stdout.split())
