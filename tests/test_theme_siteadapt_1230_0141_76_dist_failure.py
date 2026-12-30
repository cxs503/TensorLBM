"""Regression tests for distributed fast-path failure propagation and dumps."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from multiprocessing import shared_memory
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]


def _environment() -> dict[str, str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(REPO / "src"), str(REPO)])
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    return env


def _reject_nonfinite(value: str) -> None:
    raise ValueError("non-finite JSON constant: %s" % value)


def _parse_sres(stdout: str) -> dict:
    records = [
        json.loads(line[5:], parse_constant=_reject_nonfinite)
        for line in stdout.splitlines()
        if line.startswith("SRES ")
    ]
    assert records, "no SRES record in solver output"
    return records[-1]


def _run_dist(
    out_dir: Path,
    *,
    steps: int,
    tag: str,
    wfile: Path | None = None,
    dump_final: Path | None = None,
    dump_w: Path | None = None,
) -> dict:
    cmd = [
        sys.executable,
        "-m",
        "tensorlbm.suboff_fast_dist",
        "--L",
        "4",
        "--p-local",
        "1",
        "--n-nodes",
        "1",
        "--node",
        "0",
        "--threads",
        "1",
        "--pin",
        "none",
        "--steps",
        str(steps),
        "--warm",
        "0",
        "--init",
        "uniform",
        "--tag",
        tag,
        "--out-dir",
        str(out_dir),
    ]
    if wfile is not None:
        cmd += ["--wfile", str(wfile)]
    if dump_final is not None:
        cmd += ["--dump-final", str(dump_final)]
    if dump_w is not None:
        cmd += ["--dump-w", str(dump_w)]
    started = time.perf_counter()
    proc = subprocess.run(
        cmd,
        cwd=REPO,
        env=_environment(),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=25,
    )
    return {
        "command": cmd,
        "returncode": proc.returncode,
        "elapsed_s": time.perf_counter() - started,
        "sres": _parse_sres(proc.stdout),
        "stdout": proc.stdout,
        "stderr": proc.stderr,
    }


def _run_cpu(*, dump_final: Path, dump_w: Path, steps: int = 1) -> dict:
    cmd = [
        sys.executable,
        "-m",
        "tensorlbm.suboff_fast_cpu",
        "--L",
        "4",
        "--P",
        "1",
        "--threads",
        "1",
        "--pin",
        "none",
        "--steps",
        str(steps),
        "--warm",
        "0",
        "--init",
        "uniform",
        "--dump-final",
        str(dump_final),
        "--dump-w",
        str(dump_w),
        "--tag",
        "cpu_reference",
    ]
    proc = subprocess.run(
        cmd,
        cwd=REPO,
        env=_environment(),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=25,
    )
    return {
        "returncode": proc.returncode,
        "sres": _parse_sres(proc.stdout),
        "stdout": proc.stdout,
        "stderr": proc.stderr,
    }


@pytest.fixture(scope="module")
def failure_one_step(tmp_path_factory: pytest.TempPathFactory) -> dict:
    root = tmp_path_factory.mktemp("dist_failure_one")
    return _run_dist(
        root,
        steps=1,
        tag="tsa76_fail_one_%d" % os.getpid(),
        wfile=root / "missing.npy",
        dump_final=root / "should_not_exist.npy",
    )


@pytest.fixture(scope="module")
def failure_zero_steps(tmp_path_factory: pytest.TempPathFactory) -> dict:
    root = tmp_path_factory.mktemp("dist_failure_zero")
    return _run_dist(
        root,
        steps=0,
        tag="tsa76_fail_zero_%d" % os.getpid(),
        wfile=root / "missing.npy",
    )


@pytest.fixture(scope="module")
def legal_zero_steps(tmp_path_factory: pytest.TempPathFactory) -> dict:
    root = tmp_path_factory.mktemp("dist_legal_zero")
    return _run_dist(
        root,
        steps=0,
        tag="tsa76_legal_zero_%d" % os.getpid(),
    )


@pytest.fixture(scope="module")
def legal_dump(tmp_path_factory: pytest.TempPathFactory) -> dict:
    root = tmp_path_factory.mktemp("dist_legal_dump")
    dist_final = root / "dist_final.npy"
    dist_w = root / "dist_w.npy"
    cpu_final = root / "cpu_final.npy"
    cpu_w = root / "cpu_w.npy"
    dist = _run_dist(
        root,
        steps=1,
        tag="tsa76_legal_dump_%d" % os.getpid(),
        dump_final=dist_final,
        dump_w=dist_w,
    )
    cpu = _run_cpu(dump_final=cpu_final, dump_w=cpu_w)
    return {
        "dist": dist,
        "cpu": cpu,
        "dist_final": np.load(dist_final),
        "dist_w": np.load(dist_w),
        "cpu_final": np.load(cpu_final),
        "cpu_w": np.load(cpu_w),
    }


def test_setup_failure_aborts_first_barrier(failure_one_step: dict) -> None:
    rec = failure_one_step
    assert rec["returncode"] == 1
    assert rec["elapsed_s"] < 20.0
    assert "FileNotFoundError" in rec["sres"]["error"]
    assert rec["sres"]["dead"] == "barrier aborted"


def test_setup_failure_reports_rank_and_exception(failure_one_step: dict) -> None:
    errors = failure_one_step["sres"]["worker_errors"]
    assert len(errors) == 1
    assert errors[0]["rank"] == 0
    assert "FileNotFoundError" in errors[0]["error"]


def test_failed_dump_is_not_written(failure_one_step: dict) -> None:
    cmd = failure_one_step["command"]
    dump_path = Path(cmd[cmd.index("--dump-final") + 1])
    assert not dump_path.exists()


def test_failure_cleans_shared_memory(failure_one_step: dict) -> None:
    cmd = failure_one_step["command"]
    tag = cmd[cmd.index("--tag") + 1]
    for suffix in ("lo0", "hi0", "fp", "slo", "shi", "rlo", "rhi", "fg", "ref"):
        name = "%s_n0_%s" % (tag, suffix)
        try:
            shm = shared_memory.SharedMemory(name=name)
        except FileNotFoundError:
            continue
        shm.close()
        shm.unlink()
        pytest.fail("shared-memory segment was not cleaned: %s" % name)


def test_zero_step_failure_returns_error(failure_zero_steps: dict) -> None:
    rec = failure_zero_steps
    assert rec["returncode"] == 1
    assert "FileNotFoundError" in rec["sres"]["error"]
    assert len(rec["sres"]["workers"]) == 1
    assert len(rec["sres"]["workers"][0]) == 17
    assert rec["sres"]["workers"][0][1] is None


def test_zero_step_success_is_strict_json(legal_zero_steps: dict) -> None:
    rec = legal_zero_steps
    assert rec["returncode"] == 0
    assert "error" not in rec["sres"]
    assert rec["sres"]["workers"][0][9] is True
    assert rec["sres"]["workers"][0][2] == 0.0
    json.dumps(rec["sres"], allow_nan=False)


def test_cpu_zero_step_success_is_strict_json(tmp_path: Path) -> None:
    rec = _run_cpu(
        dump_final=tmp_path / "cpu_zero_final.npy",
        dump_w=tmp_path / "cpu_zero_w.npy",
        steps=0,
    )
    assert rec["returncode"] == 0
    assert "error" not in rec["sres"]
    assert rec["sres"]["ms_min"] == 0.0
    json.dumps(rec["sres"], allow_nan=False)


def test_dump_roundtrip_matches_cpu_reference(legal_dump: dict) -> None:
    assert legal_dump["dist"]["returncode"] == 0
    assert legal_dump["cpu"]["returncode"] == 0
    assert legal_dump["dist_final"].shape == (19, 8, 8, 24)
    assert legal_dump["dist_w"].shape == (8, 8, 24)
    assert legal_dump["dist_final"].dtype == np.float32
    assert legal_dump["dist_w"].dtype == np.float32
    assert np.array_equal(legal_dump["dist_final"], legal_dump["cpu_final"])
    assert np.array_equal(legal_dump["dist_w"], legal_dump["cpu_w"])


def test_dump_force_history_matches_cpu_reference(legal_dump: dict) -> None:
    dist_hist = legal_dump["dist"]["sres"]["workers"][0][12]
    cpu_fx = legal_dump["cpu"]["sres"]["fx_last"]
    assert dist_hist[-1][1] == cpu_fx
    assert legal_dump["dist"]["sres"]["workers"][0][9] is True


def test_legal_dump_sres_has_no_error(legal_dump: dict) -> None:
    assert "error" not in legal_dump["dist"]["sres"]
    assert legal_dump["dist"]["sres"]["dead"] == ""
