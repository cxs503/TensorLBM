"""Regression tests for the full-node launcher startup contract."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "examples" / "suboff_multinode_fast" / "launch_fullnode.sh"
PROBE_PATH = ROOT / "benchmarks" / "theme_siteadapt_1229_2051_87_launcher_contract_probe.py"
SPEC = importlib.util.spec_from_file_location("launcher_contract_probe", PROBE_PATH)
assert SPEC is not None and SPEC.loader is not None
probe = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(probe)


@pytest.mark.parametrize("name,args", probe._invalid_cases())
def test_invalid_numeric_arguments_fail_before_spawning(name: str, args: list[str]) -> None:
    row = probe.run_case(SCRIPT, name, args)
    assert row["returncode"] == 2, row["stderr"]
    assert row["children"] == []


@pytest.mark.parametrize(
    "flag",
    ["--nodes", "--procs-per-node", "--threads", "--launcher", "--registry"],
)
def test_missing_option_value_is_rejected(flag: str) -> None:
    completed = subprocess.run(
        ["bash", str(SCRIPT), flag],
        capture_output=True,
        text=True,
        timeout=5,
        check=False,
    )
    assert completed.returncode == 2
    assert "missing value" in completed.stderr


def test_multinode_without_launcher_is_rejected() -> None:
    row = probe.run_case(
        SCRIPT,
        "multinode_without_launcher",
        ["--nodes", "2", "--procs-per-node", "1", "--threads", "1"],
    )
    assert row["returncode"] == 2
    assert row["children"] == []
    assert "requires --launcher" in row["stderr"]


def test_valid_local_mode_runs_every_rank_with_explicit_environment() -> None:
    row = probe.run_case(
        SCRIPT,
        "valid_local",
        ["--nodes", "1", "--procs-per-node", "2", "--threads", "1"],
    )
    assert row["returncode"] == 0, row["stderr"]
    assert sorted(child["local_rank"] for child in row["children"]) == [0, 1]
    assert sorted(child["rank"] for child in row["children"]) == [0, 1]
    assert {child["world_size"] for child in row["children"]} == {2}
    assert {child["nnodes"] for child in row["children"]} == {1}
    assert {child["omp_num_threads"] for child in row["children"]} == {"1"}
    assert {child["openblas_num_threads"] for child in row["children"]} == {"1"}


def test_single_child_failure_is_propagated_after_waiting_for_all_children() -> None:
    row = probe.run_case(
        SCRIPT,
        "single_child_failure",
        ["--nodes", "1", "--procs-per-node", "2", "--threads", "1"],
        exit_by_local_rank={1: 9},
    )
    assert row["returncode"] == 9
    assert len(row["children"]) == 2


def test_dual_child_failure_preserves_first_rank_failure_code() -> None:
    row = probe.run_case(
        SCRIPT,
        "dual_child_failure",
        ["--nodes", "1", "--procs-per-node", "2", "--threads", "1"],
        exit_by_local_rank={0: 7, 1: 9},
    )
    assert row["returncode"] == 7
    assert len(row["children"]) == 2


def test_launcher_mode_remains_available_for_multinode_requests() -> None:
    row = probe.run_case(
        SCRIPT,
        "launcher_mode",
        ["--nodes", "2", "--procs-per-node", "2", "--threads", "1"],
        use_launcher=True,
    )
    assert row["returncode"] == 0, row["stderr"]
    assert row["launcher_called"] is True
    assert row["children"] == []


def test_negative_consistent_local_rank_is_rejected() -> None:
    import os

    env = os.environ.copy()
    env["NODE_RANK"] = ""
    env["RANK"] = "-1"
    env["LOCAL_RANK"] = "-1"
    env["WORLD_SIZE"] = "2"
    completed = subprocess.run(
        [
            "bash",
            str(SCRIPT),
            "--inner",
            "--nodes",
            "1",
            "--procs-per-node",
            "2",
            "--threads",
            "1",
            "--registry",
            str(ROOT / "outputs" / "theme_siteadapt_1229_2051_87_negative_rank"),
            "--",
            sys.executable,
            "-c",
            "raise SystemExit(0)",
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=5,
        check=False,
    )
    assert completed.returncode == 3
    assert "bad rank" in completed.stderr


def test_cli_writes_machine_readable_passing_evidence(tmp_path: Path) -> None:
    output = tmp_path / "launcher-contract.json"
    completed = subprocess.run(
        [
            sys.executable,
            str(PROBE_PATH),
            "--script",
            str(SCRIPT),
            "--suite",
            "fixed",
            "--output",
            str(output),
        ],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["summary"] == {
        "contract_passed": True,
        "failed": 0,
        "passed": 20,
        "total": 20,
    }
    assert all(case["passed"] for case in report["cases"])


def test_real_two_rank_solver_smoke_through_local_launcher(tmp_path: Path) -> None:
    import os

    shim_dir = tmp_path / "shim"
    shim_dir.mkdir()
    numactl = shim_dir / "numactl"
    numactl.write_text("#!/bin/bash\nshift 2\nexec \"$@\"\n", encoding="utf-8")
    numactl.chmod(0o755)
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    env = os.environ.copy()
    env["PATH"] = str(shim_dir) + os.pathsep + env.get("PATH", "")
    env["PYTHONPATH"] = str(ROOT / "src")
    completed = subprocess.run(
        [
            "bash",
            str(SCRIPT),
            "--nodes",
            "1",
            "--procs-per-node",
            "2",
            "--threads",
            "1",
            "--registry",
            str(tmp_path / "registry"),
            "--",
            sys.executable,
            "-m",
            "tensorlbm.suboff_fast_dist",
            "--mode",
            "fullnode",
            "--L",
            "12",
            "--n-nodes",
            "1",
            "--p-local",
            "2",
            "--steps",
            "2",
            "--warm",
            "1",
            "--pin",
            "none",
            "--threads",
            "1",
            "--init",
            "uniform",
            "--log-every",
            "1",
            "--tag",
            "launcher_contract",
            "--out-dir",
            str(out_dir),
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    records = [
        json.loads(line[5:])
        for line in completed.stdout.splitlines()
        if line.startswith("SRES ")
    ]
    assert sorted(record["local_rank"] for record in records) == [0, 1]
    assert all(record["finite"] is True for record in records)
    assert all(record["steps_done"] == 2 for record in records)
