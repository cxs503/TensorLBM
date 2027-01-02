from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "benchmarks" / "sme_f64_gemm_benchmark.py"
from theme_siteadapt_1230_0447_52_probe_workers import hang as _hang_worker
from theme_siteadapt_1230_0447_52_probe_workers import ignore_term as _ignore_term_worker
from theme_siteadapt_1230_0447_52_probe_workers import report_then_hang as _report_then_hang_worker

from benchmarks import sme_f64_gemm_benchmark as BENCH

APP_KEYS = {
    "kind",
    "tag",
    "L",
    "P",
    "grid",
    "cells",
    "steps",
    "warmup",
    "threads_per_worker",
    "dtype",
    "enabled",
    "sme_available",
    "ms_per_step_max",
    "ms_per_step_mean",
    "ms_min",
    "finite",
    "native_calls",
    "fallback_calls",
    "setup_s_max",
    "wall_s",
    "peak_rss_gb",
    "memory",
    "requested_cpus",
    "workers",
}
TIMING_KEYS = {
    "wall_s",
    "setup_s_max",
    "ms_per_step_max",
    "ms_per_step_mean",
    "ms_min",
    "peak_rss_gb",
}
WORKER_TIMING_KEYS = {"ms_per_step", "ms_min", "ms_max", "samples_s", "setup_s"}


def _config(**overrides):
    values = dict(L=4.0, P=1, threads=1, steps=40, warmup=0, enabled=False, tag="off")
    values.update(overrides)
    return values


@pytest.mark.parametrize(
    "value", [True, False, None, "1", [], -1.0, float("nan"), float("inf"), float("-inf"), 1j]
)
def test_run_app_once_rejects_invalid_max_wall(value):
    with pytest.raises(ValueError, match="max_wall_s"):
        BENCH.run_app_once(**_config(max_wall_s=value))


@pytest.mark.parametrize("value", [0.001, 1, 1e9])
def test_positive_seconds_accepts_finite_positive(value):
    assert BENCH._positive_seconds(value) == float(value)


@pytest.mark.parametrize("value", [True, False, None, "1", 0, -1, float("nan"), float("inf")])
def test_positive_seconds_rejects_invalid(value):
    with pytest.raises(ValueError):
        BENCH._positive_seconds(value)


def test_subreaper_probe_is_boolean_on_this_runner():
    assert isinstance(BENCH._enable_child_subreaper(), bool)
    if sys.platform.startswith("linux"):
        assert BENCH._enable_child_subreaper() is True


def test_process_stat_and_pid_alive_contract():
    stat = BENCH._process_stat(os.getpid())
    assert stat is not None and stat[1] == os.getppid()
    assert BENCH._pid_alive(os.getpid()) is True
    assert BENCH._pid_alive(2**30) is False


def test_descendant_pids_contains_real_child():
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        descendants = BENCH._descendant_pids(os.getpid())
        assert os.getpid() in descendants
        assert proc.pid in descendants
        assert BENCH._direct_children(os.getpid()) == [proc.pid]
    finally:
        proc.kill()
        proc.wait(timeout=3)


def test_terminate_workers_empty_is_bounded():
    started = time.perf_counter()
    assert BENCH._terminate_workers([]) == {"terminated_pids": [], "surviving_pids": []}
    assert time.perf_counter() - started < 0.5


def test_terminate_workers_escalates_past_ignored_sigterm():
    code = "import signal,time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(30)"
    proc = subprocess.Popen([sys.executable, "-c", code])
    started = time.perf_counter()
    try:
        cleanup = BENCH._terminate_workers([proc])
        assert time.perf_counter() - started < 3.0
        assert cleanup["surviving_pids"] == []
        assert proc.poll() is not None
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=3)


def test_terminate_workers_kills_escaped_descendant(tmp_path):
    pid_file = tmp_path / "descendant.pid"
    code = (
        "import pathlib,signal,subprocess,sys,time; "
        "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
        f"p=subprocess.Popen([sys.executable,'-c',\"import signal,time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(30)\"]); "
        f"pathlib.Path({str(pid_file)!r}).write_text(str(p.pid)); time.sleep(30)"
    )
    parent = subprocess.Popen([sys.executable, "-c", code])
    descendant = None
    try:
        deadline = time.time() + 5.0
        while time.time() < deadline and not pid_file.exists():
            time.sleep(0.02)
        descendant = int(pid_file.read_text())
        assert BENCH._pid_alive(descendant)
        cleanup = BENCH._terminate_workers([parent])
        assert cleanup["surviving_pids"] == []
        assert not BENCH._pid_alive(descendant)
        assert parent.poll() is not None
    finally:
        if parent.poll() is None:
            parent.kill()
            parent.wait(timeout=3)
        if descendant is not None and BENCH._pid_alive(descendant):
            os.kill(descendant, signal.SIGKILL)


def test_run_app_once_all_worker_hang_times_out():
    started = time.perf_counter()
    record = BENCH.run_app_once(**_config(max_wall_s=0.3, _worker_target=_hang_worker))
    assert time.perf_counter() - started < 3.0
    assert record["timed_out"] is True
    assert record["reported"] == 0
    assert "wall timeout" in record["error"]
    assert record["cleanup"]["surviving_pids"] == []


def test_run_app_once_partial_report_then_hang_times_out():
    started = time.perf_counter()
    record = BENCH.run_app_once(
        **_config(P=2, max_wall_s=0.3, _worker_target=_report_then_hang_worker)
    )
    assert time.perf_counter() - started < 3.0
    assert record["timed_out"] is True
    assert record["reported"] == 1
    assert record["workers"] == [{"rank": 0, "error": "probe-report"}]
    assert record["cleanup"]["surviving_pids"] == []


def test_run_app_once_ignored_sigterm_times_out_and_reaps():
    started = time.perf_counter()
    record = BENCH.run_app_once(**_config(max_wall_s=0.3, _worker_target=_ignore_term_worker))
    assert time.perf_counter() - started < 3.0
    assert record["timed_out"] is True
    assert record["cleanup"]["surviving_pids"] == []


def test_success_schema_and_bounded_path_are_unchanged():
    default = BENCH.run_app_once(**_config())
    bounded = BENCH.run_app_once(**_config(max_wall_s=30.0))
    assert set(default) == APP_KEYS
    assert set(bounded) == APP_KEYS
    assert default["finite"] is True and bounded["finite"] is True
    keys = set(default) - TIMING_KEYS
    left = {key: default[key] for key in keys}
    right = {key: bounded[key] for key in keys}
    for record in (left, right):
        record["workers"] = [
            {key: value for key, value in worker.items() if key not in WORKER_TIMING_KEYS}
            for worker in record["workers"]
        ]
    assert left == right


def test_run_app_forwards_cli_deadline(monkeypatch):
    captured = {}
    monkeypatch.setattr(BENCH, "run_app_once", lambda **kwargs: captured.update(kwargs) or {})
    args = type(
        "Args",
        (),
        dict(L=4.0, P=1, threads_app=1, steps=40, warmup=0, sme_state="off", max_wall=0.5),
    )()
    BENCH.run_app(args)
    assert captured["max_wall_s"] == 0.5


def test_source_has_no_unbounded_worker_join():
    source = SCRIPT.read_text(encoding="utf-8")
    assert "proc.join()" not in source
    assert source.count("_join_process(proc,") >= 2


def test_cli_rejects_negative_deadline():
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "src")
    proc = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--mode",
            "app",
            "--out",
            "/tmp/unused.json",
            "--max-wall",
            "-1",
        ],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 2
    assert "--max-wall" in proc.stderr


def test_cli_timeout_writes_failure_json_and_reaps_stopped_worker(tmp_path):
    out = tmp_path / "timeout.json"
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "src")
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    cmd = [
        sys.executable,
        str(SCRIPT),
        "--mode",
        "app",
        "--out",
        str(out),
        "--L",
        "4",
        "--P",
        "1",
        "--threads-app",
        "1",
        "--steps",
        "40",
        "--sme-state",
        "off",
        "--max-wall",
        "0.5",
    ]
    proc = subprocess.Popen(
        cmd, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
    )
    worker = None
    try:
        deadline = time.time() + 20.0
        while time.time() < deadline:
            children = BENCH._direct_children(proc.pid)
            for pid in children:
                try:
                    cmdline = (
                        Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode()
                    )
                except OSError:
                    continue
                if "spawn_main" in cmdline:
                    worker = pid
                    break
            if worker is not None or proc.poll() is not None:
                break
            time.sleep(0.02)
        assert worker is not None
        os.kill(worker, signal.SIGSTOP)
        stdout, stderr = proc.communicate(timeout=20)
        assert proc.returncode == 1, stdout[-1000:] + stderr[-1000:]
        report = json.loads(out.read_text(encoding="utf-8"))
        record = report["app"][0]
        assert record["timed_out"] is True
        assert record["reported"] == 0
        assert record["cleanup"]["surviving_pids"] == []
        assert not BENCH._pid_alive(worker)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=3)
        if worker is not None and BENCH._pid_alive(worker):
            os.kill(worker, signal.SIGKILL)


def _load_evidence_tool():
    import importlib.util

    path = ROOT / "tools" / "theme-siteadapt-1230-0447-52_sme_benchmark_deadline.py"
    spec = importlib.util.spec_from_file_location("sme_deadline_evidence_tool", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_evidence_tool_accepts_real_results():
    tool = _load_evidence_tool()
    report = json.loads(
        (ROOT / "docs" / "theme-siteadapt-1230-0447-52" / "results.json").read_text()
    )
    tool.validate_report(report)


@pytest.mark.parametrize(
    "mutation", ["source_hash", "returncode", "survivor", "descendant", "legal"]
)
def test_evidence_tool_rejects_tampering(mutation):
    import copy

    tool = _load_evidence_tool()
    report = json.loads(
        (ROOT / "docs" / "theme-siteadapt-1230-0447-52" / "results.json").read_text()
    )
    broken = copy.deepcopy(report)
    if mutation == "source_hash":
        broken["source_sha256"] = "0" * 64
    elif mutation == "returncode":
        broken["probes"]["hang_all"]["returncode"] = 0
    elif mutation == "survivor":
        broken["probes"]["hang_all"]["record"]["cleanup"]["surviving_pids"] = [123]
    elif mutation == "descendant":
        broken["probes"]["escape_descendant"]["descendant_alive"] = True
    else:
        broken["legal"]["deterministic_summary_equal"] = False
    with pytest.raises(ValueError):
        tool.validate_report(broken)
