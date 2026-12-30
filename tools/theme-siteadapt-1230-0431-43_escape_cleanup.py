#!/usr/bin/env python3
"""Reproduce and verify cleanup of escaped descendants after a benchmark timeout."""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import importlib.util
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
HARNESS = ROOT / "benchmarks" / "suboff_fast_cpu_node.py"
BASELINE = ROOT / "docs" / "theme-siteadapt-1230-0431-43" / "baseline.json"
NORMAL_EXIT_BASELINE = ROOT / "docs" / "theme-siteadapt-1230-0431-43" / "normal_exit_baseline.json"
SCHEMA = "theme-siteadapt-benchmark-escape-cleanup/1"
TIMEOUT_S = 0.10
MAX_ELAPSED_S = 2.0
TIMING_SRES_KEYS = {"ms_per_step", "ms_min", "mlups", "setup_s_max", "wall_s"}
VARIANT_NAMES = ("detached_hold", "doublefork_hold", "detached_close")
VARIANT_CODES = {
    "detached_hold": """import os, signal, sys, time, pathlib
child = os.fork()
if child == 0:
    getattr(os, 'set' + 'sid')()
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    pathlib.Path(sys.argv[1]).write_text(str(os.getpid()))
    time.sleep(30)
    os._exit(0)
time.sleep(30)
""",
    "doublefork_hold": """import os, signal, sys, time, pathlib
first = os.fork()
if first == 0:
    os._exit(0)
second = os.fork()
if second == 0:
    getattr(os, 'set' + 'sid')()
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    pathlib.Path(sys.argv[1]).write_text(str(os.getpid()))
    time.sleep(30)
    os._exit(0)
os.waitpid(first, 0)
time.sleep(30)
""",
    "detached_close": """import os, signal, sys, time, pathlib
child = os.fork()
if child == 0:
    getattr(os, 'set' + 'sid')()
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    os.close(1)
    os.close(2)
    pathlib.Path(sys.argv[1]).write_text(str(os.getpid()))
    time.sleep(30)
    os._exit(0)
time.sleep(30)
""",
}

NORMAL_EXIT_CODE = """import os, signal, sys, time, pathlib
child = os.fork()
if child == 0:
    getattr(os, 'set' + 'sid')()
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    os.close(1)
    os.close(2)
    pathlib.Path(sys.argv[1]).write_text(str(os.getpid()))
    time.sleep(30)
    os._exit(0)
"""


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_harness():
    spec = importlib.util.spec_from_file_location("suboff_fast_cpu_node_escape", HARNESS)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _args() -> SimpleNamespace:
    return SimpleNamespace(
        L=4.0,
        P=1,
        threads=1,
        steps=1,
        warm=0,
        init="rest",
        re=1000.0,
        u_in=0.06,
        eps=0.5,
        log_every=1,
        pin="numa",
        stream="slice",
        tag="escape_probe",
        max_wall_s=TIMEOUT_S,
    )


def _pid_alive(pid: int) -> bool:
    try:
        return Path("/proc/%d/stat" % pid).read_text(encoding="utf-8").split()[2] != "Z"
    except OSError:
        return False


def _wait_dead(pid: int, timeout_s: float = 1.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while _pid_alive(pid) and time.monotonic() < deadline:
        time.sleep(0.01)
    return not _pid_alive(pid)


def _subreaper_state() -> int | None:
    if os.name != "posix" or not Path("/proc/self/task").is_dir():
        return None
    libc = ctypes.CDLL(None, use_errno=True)
    try:
        prctl = libc.prctl
    except AttributeError:
        return None
    prctl.restype = ctypes.c_int
    value = ctypes.c_int()
    if prctl(37, ctypes.byref(value), 0, 0, 0) != 0:
        return None
    return int(value.value)


def _run_variant(module, name: str, tmp_path: Path) -> dict:
    tmp_path.mkdir(parents=True, exist_ok=True)
    pid_file = tmp_path / (name + ".pid")
    original = module.solver_command
    module.solver_command = lambda args, fx_file: [
        sys.executable,
        "-c",
        VARIANT_CODES[name],
        str(pid_file),
    ]
    before = _subreaper_state()
    try:
        started = time.perf_counter()
        record = module.run_repeat(_args(), 0, tmp_path, ROOT)
        elapsed = time.perf_counter() - started
    finally:
        module.solver_command = original
    after = _subreaper_state()
    if not pid_file.exists():
        raise RuntimeError("probe did not create its descendant pid file")
    descendant_pid = int(pid_file.read_text(encoding="utf-8"))
    alive_after_return = _pid_alive(descendant_pid)
    if alive_after_return:
        try:
            os.kill(descendant_pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        _wait_dead(descendant_pid)
    return {
        "variant": name,
        "elapsed_s": round(elapsed, 6),
        "returncode": record.get("returncode"),
        "timed_out": record.get("timed_out") is True,
        "error": record.get("error", ""),
        "descendant_pid": descendant_pid,
        "descendant_alive_after_return": alive_after_return,
        "subreaper_before": before,
        "subreaper_after": after,
        "subreaper_restored": before == after,
    }


def _normal_completion(module) -> dict:
    before = _subreaper_state()
    stdout, stderr, returncode, timed_out = module._run_solver(
        [sys.executable, "-c", "print('normal-ok')"],
        cwd=ROOT,
        env=dict(os.environ),
        max_wall_s=1.0,
    )
    after = _subreaper_state()
    return {
        "returncode": returncode,
        "timed_out": timed_out,
        "stdout": stdout.strip(),
        "stderr": stderr.strip(),
        "subreaper_before": before,
        "subreaper_after": after,
        "subreaper_restored": before == after,
    }


def _normal_exit_cleanup(module) -> dict:
    with tempfile.TemporaryDirectory(prefix="benchmark_escape_normal_exit_") as tmp:
        pid_file = Path(tmp) / "descendant.pid"
        before = _subreaper_state()
        started = time.perf_counter()
        stdout, stderr, returncode, timed_out = module._run_solver(
            [sys.executable, "-c", NORMAL_EXIT_CODE, str(pid_file)],
            cwd=ROOT,
            env=dict(os.environ),
            max_wall_s=1.0,
        )
        elapsed = time.perf_counter() - started
        after = _subreaper_state()
        if not pid_file.exists():
            raise RuntimeError("normal-exit probe did not create its descendant pid file")
        descendant_pid = int(pid_file.read_text(encoding="utf-8"))
        alive_after_return = _pid_alive(descendant_pid)
        if alive_after_return:
            try:
                os.kill(descendant_pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            _wait_dead(descendant_pid)
    return {
        "elapsed_s": round(elapsed, 6),
        "returncode": returncode,
        "timed_out": timed_out,
        "stdout": stdout.strip(),
        "stderr": stderr.strip(),
        "descendant_pid": descendant_pid,
        "descendant_alive_after_return": alive_after_return,
        "subreaper_before": before,
        "subreaper_after": after,
        "subreaper_restored": before == after,
    }


def _run_harness_cli(out_path: Path, work_dir: Path, max_wall_s: float | None) -> dict:
    command = [
        sys.executable,
        str(HARNESS),
        "--L",
        "4",
        "--P",
        "1",
        "--threads",
        "1",
        "--steps",
        "1",
        "--warm",
        "0",
        "--repeats",
        "1",
        "--work-dir",
        str(work_dir),
        "--out",
        str(out_path),
    ]
    if max_wall_s is not None:
        command += ["--max-wall", str(max_wall_s)]
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(ROOT / "src"), str(ROOT)])
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    completed = subprocess.run(
        command,
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    if completed.returncode != 0:
        raise RuntimeError(
            "valid micro harness failed rc=%d: %s"
            % (completed.returncode, completed.stderr[-500:])
        )
    return json.loads(out_path.read_text(encoding="utf-8"))


def _valid_micro() -> dict:
    with tempfile.TemporaryDirectory(prefix="benchmark_escape_valid_") as tmp:
        root = Path(tmp)
        without = _run_harness_cli(root / "without.json", root / "without", None)
        with_deadline = _run_harness_cli(root / "with.json", root / "with", 10.0)
        without_sres = without["repeats"][0]["sres"]
        with_sres = with_deadline["repeats"][0]["sres"]
        stable_without = {k: v for k, v in without_sres.items() if k not in TIMING_SRES_KEYS}
        stable_with = {k: v for k, v in with_sres.items() if k not in TIMING_SRES_KEYS}
        fx_without = (root / "without" / "fx_r1.txt").read_text(encoding="utf-8")
        fx_with = (root / "with" / "fx_r1.txt").read_text(encoding="utf-8")
        return {
            "returncode_without": 0,
            "returncode_with": 0,
            "stable_sres_equal": stable_without == stable_with,
            "fx_equal": fx_without == fx_with,
            "fx_rows": len(fx_without.splitlines()),
            "all_finite_with": with_deadline["summary"]["all_finite"],
            "max_wall_s": with_deadline["config"]["max_wall_s"],
        }


def _expected_checks(report: dict) -> dict[str, bool]:
    variants = report["variants"]
    baseline = report["baseline"]
    normal = report["normal"]
    valid = report["valid"]
    normal_exit = report["normal_exit"]
    return {
        "baseline_escaped_3_of_3": baseline["summary"]["escaped_descendants"] == 3
        and baseline["summary"]["total"] == 3,
        "normal_exit_baseline_reproduced": report["normal_exit_baseline"]["summary"]
        == {"escaped_descendants": 1, "total": 1},
        "three_variants_present": [row["variant"] for row in variants] == list(VARIANT_NAMES),
        "all_timeout_records": all(
            row["returncode"] == 124 and row["timed_out"] is True for row in variants
        ),
        "all_descendants_reaped": all(
            row["descendant_alive_after_return"] is False for row in variants
        ),
        "all_elapsed_under_budget": all(
            row["elapsed_s"] < MAX_ELAPSED_S for row in variants
        ),
        "subreaper_restored": all(row["subreaper_restored"] is True for row in variants)
        and normal["subreaper_restored"] is True,
        "normal_completion_unchanged": normal["returncode"] == 0
        and normal["timed_out"] is False
        and normal["stdout"] == "normal-ok"
        and normal["stderr"] == "",
        "normal_exit_descendant_reaped": normal_exit["returncode"] == 0
        and normal_exit["timed_out"] is False
        and normal_exit["descendant_alive_after_return"] is False
        and normal_exit["subreaper_restored"] is True,
        "valid_micro_unchanged": valid["stable_sres_equal"] is True
        and valid["fx_equal"] is True
        and valid["all_finite_with"] is True
        and valid["max_wall_s"] == 10.0,
        "no_new_children_remain": report["cleanup"]["remaining_new_children"] == [],
    }


def run_probe() -> dict:
    module = _load_harness()
    initial_children = module._child_pids()
    with tempfile.TemporaryDirectory(prefix="benchmark_escape_probe_") as tmp:
        root = Path(tmp)
        variants = [_run_variant(module, name, root / name) for name in VARIANT_NAMES]
    normal = _normal_completion(module)
    normal_exit = _normal_exit_cleanup(module)
    valid = _valid_micro()
    remaining = sorted(module._child_pids() - initial_children)
    baseline = json.loads(BASELINE.read_text(encoding="utf-8"))
    normal_exit_baseline = json.loads(NORMAL_EXIT_BASELINE.read_text(encoding="utf-8"))
    report = {
        "schema": SCHEMA,
        "design": {
            "timeout_s": TIMEOUT_S,
            "max_elapsed_s": MAX_ELAPSED_S,
            "variants": list(VARIANT_NAMES),
            "valid_micro": {"L": 4, "P": 1, "steps": 1, "threads": 1},
            "timing_sres_keys_excluded": sorted(TIMING_SRES_KEYS),
            "normal_exit_timeout_s": 1.0,
        },
        "sources": {
            "harness_sha256": _sha256(HARNESS),
            "baseline_sha256": _sha256(BASELINE),
            "normal_exit_baseline_sha256": _sha256(NORMAL_EXIT_BASELINE),
        },
        "baseline": baseline,
        "normal_exit_baseline": normal_exit_baseline,
        "variants": variants,
        "normal": normal,
        "normal_exit": normal_exit,
        "valid": valid,
        "cleanup": {"remaining_new_children": remaining},
    }
    checks = _expected_checks(report)
    report["checks"] = checks
    report["summary"] = {
        "passed": all(checks.values()),
        "checks_passed": sum(checks.values()),
        "checks_total": len(checks),
    }
    return report


def validate_report(report: dict) -> None:
    if report.get("schema") != SCHEMA:
        raise ValueError("schema mismatch")
    if report.get("sources", {}).get("harness_sha256") != _sha256(HARNESS):
        raise ValueError("source hash mismatch")
    if report.get("sources", {}).get("baseline_sha256") != _sha256(BASELINE):
        raise ValueError("baseline hash mismatch")
    if report.get("sources", {}).get("normal_exit_baseline_sha256") != _sha256(NORMAL_EXIT_BASELINE):
        raise ValueError("normal-exit baseline hash mismatch")
    design = report.get("design", {})
    expected_design = {
        "timeout_s": TIMEOUT_S,
        "max_elapsed_s": MAX_ELAPSED_S,
        "variants": list(VARIANT_NAMES),
        "valid_micro": {"L": 4, "P": 1, "steps": 1, "threads": 1},
        "timing_sres_keys_excluded": sorted(TIMING_SRES_KEYS),
        "normal_exit_timeout_s": 1.0,
    }
    if design != expected_design:
        raise ValueError("design mismatch")
    expected = _expected_checks(report)
    if report.get("checks") != expected:
        raise ValueError("checks do not match raw evidence")
    if not all(expected.values()):
        raise ValueError("checks failed or incomplete")
    summary = report.get("summary", {})
    if summary.get("passed") is not True:
        raise ValueError("summary mismatch")
    if summary.get("checks_passed") != len(expected):
        raise ValueError("summary passed-count mismatch")
    if summary.get("checks_total") != len(expected):
        raise ValueError("summary total-count mismatch")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="")
    parser.add_argument("--check", default="")
    args = parser.parse_args(argv)
    if args.check:
        report = json.loads(Path(args.check).read_text(encoding="utf-8"))
        validate_report(report)
        print(json.dumps({"check": "PASS", "summary": report["summary"]}, sort_keys=True))
        return 0
    if not args.output:
        parser.error("--output is required unless --check is used")
    report = run_probe()
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    validate_report(report)
    print(json.dumps({"output": str(path), "summary": report["summary"]}, sort_keys=True))
    return 0 if report["summary"]["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
