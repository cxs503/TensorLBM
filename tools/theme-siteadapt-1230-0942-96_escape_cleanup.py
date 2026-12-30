#!/usr/bin/env python3
"""Reproduce and gate escaped-descendant cleanup in the T14 retest executor."""

from __future__ import annotations

import argparse
import copy
import ctypes
import datetime as dt
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import types
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
TOOL_REL = Path("tools/theme-siteadapt-1229-1820-70_retest_gate.py")
DEFAULT_BASELINE_REF = "30d354e48"
SCHEMA = "siteadapt-t14-retest-escape-audit/1"
TIMEOUT_S = 0.25
MAX_ELAPSED_S = 2.0
VARIANT_NAMES = ("detached_hold", "doublefork_hold", "detached_close", "normal_exit")
HISTORICAL = [
    Path("docs/evidence/hyb_scale_fastbatch/full_metrics.json"),
    Path("docs/evidence/hyb_scale_fastbatch/medium_metrics.json"),
    Path("docs/evidence/hyb_scale_fastbatch/over_metrics.json"),
    Path("docs/evidence/hyb_scale_fastbatch/small_metrics.json"),
]

VARIANT_CODES = {
    "detached_hold": """import os, pathlib, signal, sys, time
pid = os.fork()
if pid == 0:
    os.setsid()
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    pathlib.Path(sys.argv[1]).write_text(str(os.getpid()))
    time.sleep(30)
    os._exit(0)
time.sleep(30)
""",
    "doublefork_hold": """import os, pathlib, signal, sys, time
pid = os.fork()
if pid == 0:
    grandchild = os.fork()
    if grandchild == 0:
        os.setsid()
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        pathlib.Path(sys.argv[1]).write_text(str(os.getpid()))
        time.sleep(30)
        os._exit(0)
    os._exit(0)
time.sleep(30)
""",
    "detached_close": """import os, pathlib, signal, sys, time
pid = os.fork()
if pid == 0:
    os.setsid()
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    os.close(1)
    os.close(2)
    pathlib.Path(sys.argv[1]).write_text(str(os.getpid()))
    time.sleep(30)
    os._exit(0)
time.sleep(30)
""",
    "normal_exit": """import os, pathlib, signal, sys, time
pid = os.fork()
if pid == 0:
    os.setsid()
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    os.close(1)
    os.close(2)
    pathlib.Path(sys.argv[1]).write_text(str(os.getpid()))
    time.sleep(30)
    os._exit(0)
""",
}


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def _git(*args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def _git_bytes(*args: str) -> bytes:
    return subprocess.check_output(["git", *args], cwd=ROOT)


def _load_source(source: str, name: str) -> types.ModuleType:
    module = types.ModuleType(name)
    module.__file__ = str(ROOT / TOOL_REL)
    exec(compile(source, module.__file__, "exec"), module.__dict__)
    return module


def _load_baseline(ref: str) -> types.ModuleType:
    return _load_source(_git("show", f"{ref}:{TOOL_REL.as_posix()}"), "t14_retest_baseline")


def _load_current() -> types.ModuleType:
    return _load_source((ROOT / TOOL_REL).read_text(encoding="utf-8"), "t14_retest_current")


def _pid_alive(pid: int) -> bool:
    try:
        return Path(f"/proc/{pid}/stat").read_text(encoding="utf-8").split()[2] != "Z"
    except OSError:
        return False


def _wait_dead(pid: int, timeout_s: float = 1.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while _pid_alive(pid) and time.monotonic() < deadline:
        time.sleep(0.01)
    return not _pid_alive(pid)


def _kill_if_alive(pid: int) -> None:
    if not _pid_alive(pid):
        return
    try:
        os.kill(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    _wait_dead(pid)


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


def _run_variant(module: types.ModuleType, name: str, root: Path) -> dict[str, Any]:
    root.mkdir(parents=True, exist_ok=True)
    pid_file = root / f"{name}.pid"
    before = _subreaper_state()
    started = time.perf_counter()
    receipt, rc = module.run_command(
        [sys.executable, "-c", VARIANT_CODES[name], str(pid_file)],
        root / "receipt",
        timeout=1.0 if name == "normal_exit" else TIMEOUT_S,
    )
    elapsed = time.perf_counter() - started
    after = _subreaper_state()
    if not pid_file.is_file():
        raise RuntimeError(f"probe {name} did not create its descendant pid file")
    descendant_pid = int(pid_file.read_text(encoding="utf-8"))
    alive_after_return = _pid_alive(descendant_pid)
    _kill_if_alive(descendant_pid)
    return {
        "variant": name,
        "elapsed_s": round(elapsed, 6),
        "returncode": int(rc),
        "timed_out": receipt["timed_out"] is True,
        "descendant_pid": descendant_pid,
        "descendant_alive_after_return": alive_after_return,
        "subreaper_before": before,
        "subreaper_after": after,
        "subreaper_restored": before == after,
    }


def _positive_control(module: types.ModuleType, root: Path) -> dict[str, Any]:
    receipt, rc = module.run_command(
        [sys.executable, "-c", "print('retest-ok')"], root / "positive", timeout=1.0
    )
    checked = module.validate_receipt(receipt, root / "positive")
    return {
        "returncode": int(rc),
        "stdout": (root / "positive" / "stdout.txt").read_text(encoding="utf-8").strip(),
        "receipt_passed": checked["passed"],
    }


def _protected_child_control(module: types.ModuleType, root: Path) -> dict[str, Any]:
    child = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(30)"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    try:
        receipt, rc = module.run_command(
            [sys.executable, "-c", "print('protected-ok')"],
            root / "protected",
            timeout=1.0,
        )
        return {
            "returncode": int(rc),
            "protected_child_alive": child.poll() is None,
            "receipt_passed": module.validate_receipt(receipt, root / "protected")["passed"],
        }
    finally:
        if child.poll() is None:
            child.kill()
        child.wait(timeout=2.0)


def _atomic_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def _write_md(path: Path, report: dict[str, Any]) -> None:
    lines = [
        "# T14 retest executor escaped-descendant audit",
        "",
        f"- Schema: `{report['schema']}`",
        f"- Baseline ref: `{report['baseline_ref']}`",
        f"- Baseline commit: `{report['baseline_commit']}`",
        f"- Current commit: `{report['current_commit']}`",
        f"- Baseline escaped: {report['baseline_escaped']}/{report['n_variants']}",
        f"- Current escaped: {report['current_escaped']}/{report['n_variants']}",
        f"- Fixed contract: `{report['fixed_contract']}`",
        "",
        "| variant | baseline alive | current alive | current rc | current timed_out | current elapsed_s |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in report["variants"]:
        lines.append(
            f"| `{row['variant']}` | {row['baseline']['descendant_alive_after_return']} | "
            f"{row['current']['descendant_alive_after_return']} | {row['current']['returncode']} | "
            f"{row['current']['timed_out']} | {row['current']['elapsed_s']} |"
        )
    lines += [
        "",
        "The liveness reference is the operating-system process table plus the child exit status; "
        "this is an infrastructure check, not a physical benchmark.",
        "",
        "Disposition: implementation complete, pending independent verification.",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_audit(baseline_ref: str = DEFAULT_BASELINE_REF) -> dict[str, Any]:
    baseline = _load_baseline(baseline_ref)
    current = _load_current()
    baseline_commit = _git("rev-parse", baseline_ref)
    current_commit = _git("rev-parse", "HEAD")
    baseline_source_bytes = _git_bytes("show", f"{baseline_ref}:{TOOL_REL.as_posix()}")
    current_source_bytes = (ROOT / TOOL_REL).read_bytes()
    baseline_source = baseline_source_bytes.decode("utf-8")
    current_source = current_source_bytes.decode("utf-8")

    import tempfile

    with tempfile.TemporaryDirectory(prefix="t14_retest_escape_") as tmp:
        root = Path(tmp)
        variants = []
        for index, name in enumerate(VARIANT_NAMES):
            variants.append(
                {
                    "variant": name,
                    "baseline": _run_variant(baseline, name, root / f"baseline_{index}"),
                    "current": _run_variant(current, name, root / f"current_{index}"),
                }
            )
        positive = _positive_control(current, root / "controls")
        protected = _protected_child_control(current, root / "controls")
        historical = []
        for rel in HISTORICAL:
            data = json.loads((ROOT / rel).read_text(encoding="utf-8"))
            checked = current.validate_metrics(data, rel.as_posix())
            historical.append({"source": rel.as_posix(), "passed": checked["passed"]})

    baseline_escaped = sum(
        row["baseline"]["descendant_alive_after_return"] for row in variants
    )
    current_escaped = sum(row["current"]["descendant_alive_after_return"] for row in variants)
    timeout_rows = [row["current"] for row in variants if row["variant"] != "normal_exit"]
    normal_rows = [row["current"] for row in variants if row["variant"] == "normal_exit"]
    checks = {
        "four_variants_present": len(variants) == len(VARIANT_NAMES),
        "baseline_reproduces_escape": baseline_escaped == len(VARIANT_NAMES),
        "all_current_descendants_reaped": current_escaped == 0,
        "all_current_elapsed_under_budget": all(
            row["current"]["elapsed_s"] < MAX_ELAPSED_S for row in variants
        ),
        "timeout_semantics_preserved": all(
            row["returncode"] == 124 and row["timed_out"] is True for row in timeout_rows
        ),
        "normal_exit_semantics_preserved": all(
            row["returncode"] == 0 and row["timed_out"] is False for row in normal_rows
        ),
        "subreaper_state_restored": all(
            row["current"]["subreaper_restored"] is True for row in variants
        ),
        "positive_control_passed": positive["returncode"] == 0
        and positive["stdout"] == "retest-ok"
        and positive["receipt_passed"] is True,
        "unrelated_child_protected": protected["returncode"] == 0
        and protected["protected_child_alive"] is True
        and protected["receipt_passed"] is True,
        "historical_metrics_unchanged": len(historical) == len(HISTORICAL)
        and all(row["passed"] for row in historical),
    }
    return {
        "schema": SCHEMA,
        "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "baseline_ref": baseline_ref,
        "baseline_commit": baseline_commit,
        "current_commit": current_commit,
        "sources": {
            "baseline_tool_sha256": _sha256_bytes(baseline_source_bytes),
            "current_tool_sha256": _sha256_bytes(current_source_bytes),
        },
        "design": {
            "timeout_s": TIMEOUT_S,
            "max_elapsed_s": MAX_ELAPSED_S,
            "variants": list(VARIANT_NAMES),
        },
        "n_variants": len(variants),
        "baseline_escaped": baseline_escaped,
        "current_escaped": current_escaped,
        "variants": variants,
        "positive_control": positive,
        "protected_child_control": protected,
        "historical_metrics": historical,
        "checks": checks,
        "fixed_contract": all(checks.values()),
        "summary": {
            "checks_passed": sum(checks.values()),
            "checks_total": len(checks),
            "passed": all(checks.values()),
        },
    }


def validate_report(report: Any) -> None:
    if not isinstance(report, dict) or report.get("schema") != SCHEMA:
        raise ValueError("unsupported or missing schema")
    design = report.get("design")
    if not isinstance(design, dict) or design.get("variants") != list(VARIANT_NAMES):
        raise ValueError("variant design does not match the predeclared set")
    rows = report.get("variants")
    if not isinstance(rows, list) or len(rows) != len(VARIANT_NAMES):
        raise ValueError("variant result count does not match the design")
    if any(not isinstance(row, dict) for row in rows):
        raise ValueError("variant rows must be objects")
    if [row.get("variant") for row in rows] != list(VARIANT_NAMES):
        raise ValueError("variant result order or names do not match the design")
    for row in rows:
        if not isinstance(row.get("baseline"), dict) or not isinstance(row.get("current"), dict):
            raise ValueError("variant rows require baseline and current objects")
        for side in ("baseline", "current"):
            values = row[side]
            if type(values.get("descendant_alive_after_return")) is not bool:
                raise ValueError("descendant liveness must be boolean")
            if type(values.get("returncode")) is not int:
                raise ValueError("returncode must be an integer")
            if type(values.get("timed_out")) is not bool:
                raise ValueError("timed_out must be boolean")
            if type(values.get("subreaper_restored")) is not bool:
                raise ValueError("subreaper_restored must be boolean")
            elapsed = values.get("elapsed_s")
            if (
                isinstance(elapsed, bool)
                or not isinstance(elapsed, (int, float))
                or not math.isfinite(elapsed)
                or elapsed < 0
            ):
                raise ValueError("elapsed_s must be a nonnegative finite number")
    baseline_escaped = sum(
        row["baseline"]["descendant_alive_after_return"] for row in rows
    )
    current_escaped = sum(row["current"]["descendant_alive_after_return"] for row in rows)
    if type(report.get("baseline_escaped")) is not int or report["baseline_escaped"] != baseline_escaped:
        raise ValueError("baseline escaped count does not match raw rows")
    if type(report.get("current_escaped")) is not int or report["current_escaped"] != current_escaped:
        raise ValueError("current escaped count does not match raw rows")
    if type(report.get("n_variants")) is not int or report["n_variants"] != len(VARIANT_NAMES):
        raise ValueError("n_variants does not match the design")
    positive = report.get("positive_control")
    protected = report.get("protected_child_control")
    historical = report.get("historical_metrics")
    if not isinstance(positive, dict) or not isinstance(protected, dict):
        raise ValueError("positive and protected-child controls must be objects")
    if not isinstance(historical, list) or any(not isinstance(row, dict) for row in historical):
        raise ValueError("historical metrics must be a list of objects")
    expected_checks = {
        "four_variants_present": len(rows) == len(VARIANT_NAMES),
        "baseline_reproduces_escape": baseline_escaped == len(VARIANT_NAMES),
        "all_current_descendants_reaped": current_escaped == 0,
        "all_current_elapsed_under_budget": all(
            row["current"]["elapsed_s"] < MAX_ELAPSED_S for row in rows
        ),
        "timeout_semantics_preserved": all(
            row["current"]["returncode"] == 124 and row["current"]["timed_out"] is True
            for row in rows
            if row["variant"] != "normal_exit"
        ),
        "normal_exit_semantics_preserved": all(
            row["current"]["returncode"] == 0 and row["current"]["timed_out"] is False
            for row in rows
            if row["variant"] == "normal_exit"
        ),
        "subreaper_state_restored": all(
            row["current"]["subreaper_restored"] is True for row in rows
        ),
        "positive_control_passed": positive.get("returncode") == 0
        and positive.get("stdout") == "retest-ok"
        and positive.get("receipt_passed") is True,
        "unrelated_child_protected": protected.get("returncode") == 0
        and protected.get("protected_child_alive") is True
        and protected.get("receipt_passed") is True,
        "historical_metrics_unchanged": len(historical) == len(HISTORICAL)
        and all(row.get("passed") is True for row in historical),
    }
    if report.get("checks") != expected_checks:
        raise ValueError("checks do not match raw evidence")
    if report.get("fixed_contract") is not all(expected_checks.values()):
        raise ValueError("fixed_contract does not match checks")
    expected_summary = {
        "checks_passed": sum(expected_checks.values()),
        "checks_total": len(expected_checks),
        "passed": all(expected_checks.values()),
    }
    if report.get("summary") != expected_summary:
        raise ValueError("summary does not match checks")
    sources = report.get("sources")
    if not isinstance(sources, dict):
        raise ValueError("sources must be an object")
    if not isinstance(report.get("baseline_ref"), str) or not report["baseline_ref"]:
        raise ValueError("baseline_ref must be a nonempty string")
    baseline_source = _git_bytes("show", f"{report['baseline_ref']}:{TOOL_REL.as_posix()}")
    current_source = (ROOT / TOOL_REL).read_bytes()
    if sources != {
        "baseline_tool_sha256": _sha256_bytes(baseline_source),
        "current_tool_sha256": _sha256_bytes(current_source),
    }:
        raise ValueError("source hashes do not match the checked-out tools")
    if report.get("baseline_commit") != _git("rev-parse", report["baseline_ref"]):
        raise ValueError("baseline commit does not match the ref")
    current_commit = report.get("current_commit")
    if not isinstance(current_commit, str) or not current_commit:
        raise ValueError("current_commit must be a nonempty string")
    ancestor = subprocess.run(
        ["git", "merge-base", "--is-ancestor", current_commit, "HEAD"],
        cwd=ROOT,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    if ancestor.returncode != 0:
        raise ValueError("current commit is not an ancestor of HEAD")
    committed_source = _git_bytes("show", f"{current_commit}:{TOOL_REL.as_posix()}")
    if _sha256_bytes(committed_source) != sources["current_tool_sha256"]:
        raise ValueError("current commit does not contain the bound tool source")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-ref", default=DEFAULT_BASELINE_REF)
    parser.add_argument("--out")
    parser.add_argument("--md")
    parser.add_argument("--check")
    args = parser.parse_args(argv)
    if args.check:
        try:
            validate_report(json.loads(Path(args.check).read_text(encoding="utf-8")))
        except (ValueError, KeyError, TypeError, OSError, subprocess.CalledProcessError) as exc:
            print(json.dumps({"check": "FAIL", "error": str(exc)}, ensure_ascii=False))
            return 1
        print(json.dumps({"check": "PASS", "evidence": args.check}, ensure_ascii=False))
        return 0
    if not args.out or not args.md:
        parser.error("--out and --md are required unless --check is used")
    report = run_audit(args.baseline_ref)
    _atomic_json(Path(args.out), report)
    _write_md(Path(args.md), report)
    print(
        json.dumps(
            {
                "out": args.out,
                "baseline_escaped": report["baseline_escaped"],
                "current_escaped": report["current_escaped"],
                "fixed_contract": report["fixed_contract"],
            },
            sort_keys=True,
        )
    )
    return 0 if report["fixed_contract"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
