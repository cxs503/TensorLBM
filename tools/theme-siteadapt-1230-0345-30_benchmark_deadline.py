#!/usr/bin/env python3
"""Reproduce and verify the single-node SUBOFF benchmark wall-clock deadline."""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib.util
import io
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
SCHEMA = "theme-siteadapt-benchmark-deadline/1"
TIMEOUT_S = 0.10
MAX_ELAPSED_S = 2.0
INVALID_VALUES = ("0", "-1", "nan", "inf")
TIMING_SRES_KEYS = {"ms_per_step", "ms_min", "mlups", "setup_s_max", "wall_s"}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_harness():
    spec = importlib.util.spec_from_file_location("suboff_fast_cpu_node_deadline", HARNESS)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _args(*, max_wall_s: float | None = None) -> SimpleNamespace:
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
        tag="deadline_probe",
        max_wall_s=max_wall_s,
    )


def _pid_alive(pid: int) -> bool:
    stat = Path("/proc/%d/stat" % pid)
    if not stat.exists():
        return False
    try:
        return stat.read_text(encoding="utf-8").split()[2] != "Z"
    except OSError:
        return False


def _legacy_hang_probe() -> dict:
    """Run the historical unbounded subprocess pattern under an outer watchdog."""
    code = (
        "import subprocess,sys; "
        "subprocess.run([sys.executable,'-c','import time; time.sleep(30)'])"
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(ROOT / "src"), str(ROOT)])
    proc = subprocess.Popen(
        [sys.executable, "-c", code],
        cwd=str(ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=(os.name == "posix"),
    )
    started = time.perf_counter()
    try:
        proc.communicate(timeout=1.0)
        status = "returned"
        returncode = proc.returncode
    except subprocess.TimeoutExpired:
        status = "still_running_after_1s"
        returncode = None
        if os.name == "posix":
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        else:
            proc.kill()
        proc.communicate(timeout=2.0)
    return {
        "status": status,
        "elapsed_s": round(time.perf_counter() - started, 3),
        "returncode": returncode,
    }


def _direct_timeout(module, tmp_path: Path) -> dict:
    tmp_path.mkdir(parents=True, exist_ok=True)
    original = module.solver_command
    module.solver_command = lambda args, fx_file: [
        sys.executable,
        "-c",
        "import time; print('started', flush=True); time.sleep(30)",
    ]
    try:
        started = time.perf_counter()
        record = module.run_repeat(_args(max_wall_s=TIMEOUT_S), 0, tmp_path, ROOT)
        elapsed = time.perf_counter() - started
    finally:
        module.solver_command = original
    return {"record": record, "elapsed_s": round(elapsed, 3)}


def _tree_timeout(module, tmp_path: Path) -> dict:
    tmp_path.mkdir(parents=True, exist_ok=True)
    pid_file = tmp_path / "child.pid"
    parent_code = """
import os, signal, sys, time, pathlib
child = os.fork()
if child == 0:
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    time.sleep(30)
    os._exit(0)
pathlib.Path(sys.argv[1]).write_text(str(child))
time.sleep(30)
"""
    original = module.solver_command
    module.solver_command = lambda args, fx_file: [
        sys.executable,
        "-c",
        parent_code,
        str(pid_file),
    ]
    try:
        started = time.perf_counter()
        record = module.run_repeat(_args(max_wall_s=TIMEOUT_S), 0, tmp_path, ROOT)
        elapsed = time.perf_counter() - started
    finally:
        module.solver_command = original
    if not pid_file.exists():
        raise RuntimeError("process-tree probe did not create its child pid file")
    child_pid = int(pid_file.read_text(encoding="utf-8"))
    deadline = time.monotonic() + 1.0
    while _pid_alive(child_pid) and time.monotonic() < deadline:
        time.sleep(0.02)
    return {
        "record": record,
        "elapsed_s": round(elapsed, 3),
        "child_pid": child_pid,
        "child_alive": _pid_alive(child_pid),
    }


def _invalid_values(module) -> list[dict]:
    rows = []
    for value in INVALID_VALUES:
        stderr = io.StringIO()
        try:
            with contextlib.redirect_stderr(stderr):
                module.build_parser().parse_args(["--max-wall", value])
        except SystemExit as exc:
            rows.append({"value": value, "exit_code": exc.code, "rejected": exc.code == 2})
        else:
            rows.append({"value": value, "exit_code": None, "rejected": False})
    return rows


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
    with tempfile.TemporaryDirectory(prefix="benchmark_deadline_valid_") as tmp:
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
            "complete_without": without["complete"],
            "complete_with": with_deadline["complete"],
            "all_finite_without": without["summary"]["all_finite"],
            "all_finite_with": with_deadline["summary"]["all_finite"],
            "max_wall_s": with_deadline["config"]["max_wall_s"],
            "stable_sres_equal": stable_without == stable_with,
            "stable_sres_keys": sorted(stable_without),
            "excluded_timing_keys": sorted(TIMING_SRES_KEYS),
            "fx_equal": fx_without == fx_with,
            "fx_rows": len(fx_without.splitlines()),
            "fx_last": with_sres["fx_last"],
        }


def _main_timeout(module, tmp_path: Path) -> dict:
    original = module.solver_command
    module.solver_command = lambda args, fx_file: [
        sys.executable,
        "-c",
        "import time; time.sleep(30)",
    ]
    out = tmp_path / "timeout.json"
    try:
        rc = module.main(
            [
                "--L",
                "4",
                "--P",
                "1",
                "--threads",
                "1",
                "--steps",
                "1",
                "--repeats",
                "1",
                "--max-wall",
                str(TIMEOUT_S),
                "--out",
                str(out),
            ]
        )
    finally:
        module.solver_command = original
    report = json.loads(out.read_text(encoding="utf-8"))
    return {
        "returncode": rc,
        "complete": report["complete"],
        "summary": report["summary"],
        "repeat": report["repeats"][0],
    }


def run_probe() -> dict:
    module = _load_harness()
    with tempfile.TemporaryDirectory(prefix="benchmark_deadline_probe_") as tmp:
        root = Path(tmp)
        direct = _direct_timeout(module, root / "direct")
        tree = _tree_timeout(module, root / "tree")
        invalid = _invalid_values(module)
        main_timeout = _main_timeout(module, root / "main")
    valid = _valid_micro()
    legacy = _legacy_hang_probe()
    direct_record = direct["record"]
    tree_record = tree["record"]
    checks = {
        "legacy_hang_reproduced": legacy["status"] == "still_running_after_1s",
        "direct_timeout_fast": direct["elapsed_s"] < MAX_ELAPSED_S,
        "direct_timeout_record": direct_record.get("timed_out") is True
        and direct_record.get("returncode") == 124
        and "wall timeout" in direct_record.get("error", ""),
        "direct_partial_output_retained": "started" in direct_record.get("stdout_tail", ""),
        "tree_timeout_fast": tree["elapsed_s"] < MAX_ELAPSED_S,
        "tree_timeout_record": tree_record.get("timed_out") is True
        and tree_record.get("returncode") == 124,
        "tree_child_not_alive": tree["child_alive"] is False,
        "invalid_values_rejected": len(invalid) == 4 and all(r["rejected"] for r in invalid),
        "main_returns_failure": main_timeout["returncode"] == 1
        and main_timeout["summary"].get("n_ok") == 0
        and main_timeout["repeat"].get("timed_out") is True,
        "valid_micro_unchanged": valid["stable_sres_equal"] is True
        and valid["fx_equal"] is True
        and valid["complete_with"] is True
        and valid["all_finite_with"] is True,
    }
    return {
        "schema": SCHEMA,
        "design": {
            "timeout_s": TIMEOUT_S,
            "max_elapsed_s": MAX_ELAPSED_S,
            "invalid_values": list(INVALID_VALUES),
            "valid_micro": {"L": 4, "P": 1, "steps": 1, "threads": 1},
            "timing_sres_keys_excluded": sorted(TIMING_SRES_KEYS),
        },
        "sources": {"harness_sha256": _sha256(HARNESS)},
        "legacy": legacy,
        "direct": direct,
        "tree": tree,
        "invalid": invalid,
        "main_timeout": main_timeout,
        "valid": valid,
        "checks": checks,
        "summary": {"passed": all(checks.values()), "checks_passed": sum(checks.values()), "checks_total": len(checks)},
    }


def validate_report(report: dict) -> None:
    if report.get("schema") != SCHEMA:
        raise ValueError("schema mismatch")
    if report.get("sources", {}).get("harness_sha256") != _sha256(HARNESS):
        raise ValueError("source hash mismatch")
    design = report.get("design", {})
    if design.get("timeout_s") != TIMEOUT_S or design.get("max_elapsed_s") != MAX_ELAPSED_S:
        raise ValueError("design mismatch")
    if design.get("invalid_values") != list(INVALID_VALUES):
        raise ValueError("invalid-value design mismatch")
    direct = report["direct"]
    tree = report["tree"]
    invalid = report["invalid"]
    main_timeout = report["main_timeout"]
    valid = report["valid"]
    actual = {
        "legacy_hang_reproduced": report["legacy"]["status"] == "still_running_after_1s",
        "direct_timeout_fast": direct["elapsed_s"] < MAX_ELAPSED_S,
        "direct_timeout_record": direct["record"].get("timed_out") is True
        and direct["record"].get("returncode") == 124
        and "wall timeout" in direct["record"].get("error", ""),
        "direct_partial_output_retained": "started" in direct["record"].get("stdout_tail", ""),
        "tree_timeout_fast": tree["elapsed_s"] < MAX_ELAPSED_S,
        "tree_timeout_record": tree["record"].get("timed_out") is True
        and tree["record"].get("returncode") == 124,
        "tree_child_not_alive": tree["child_alive"] is False,
        "invalid_values_rejected": len(invalid) == 4
        and all(row.get("rejected") is True for row in invalid),
        "main_returns_failure": main_timeout["returncode"] == 1
        and main_timeout["summary"].get("n_ok") == 0
        and main_timeout["repeat"].get("timed_out") is True,
        "valid_micro_unchanged": valid["stable_sres_equal"] is True
        and valid["fx_equal"] is True
        and valid["complete_with"] is True
        and valid["all_finite_with"] is True,
    }
    checks = report.get("checks", {})
    if checks != actual:
        raise ValueError("checks do not match raw evidence")
    if not all(value is True for value in actual.values()):
        raise ValueError("checks failed or incomplete")
    summary = report.get("summary", {})
    if summary.get("passed") is not True or summary.get("checks_passed") != len(actual):
        raise ValueError("summary mismatch")
    if summary.get("checks_total") != len(actual):
        raise ValueError("summary total mismatch")
    if direct["elapsed_s"] >= MAX_ELAPSED_S:
        raise ValueError("direct timeout exceeded budget")
    if tree["elapsed_s"] >= MAX_ELAPSED_S:
        raise ValueError("tree timeout exceeded budget")
    if tree["child_alive"] is not False:
        raise ValueError("child still alive")
    if valid["stable_sres_equal"] is not True or valid["fx_equal"] is not True:
        raise ValueError("valid micro result changed")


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
    validate_report(report)
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(path), "summary": report["summary"]}, sort_keys=True))
    return 0 if report["summary"]["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
