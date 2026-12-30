#!/usr/bin/env python3
"""Reproduce and verify the SME application benchmark wall-clock deadline."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from theme_siteadapt_1230_0447_52_probe_workers import escape_descendant, hang, ignore_term, report_then_hang

SCHEMA = "tensorlbm-sme-benchmark-deadline/1"
SOURCE = ROOT / "benchmarks" / "sme_f64_gemm_benchmark.py"
BEFORE = ROOT / "docs" / "theme-siteadapt-1230-0447-52" / "before.json"
PROBES = {
    "hang_all": (hang, 1, 0),
    "report_then_hang": (report_then_hang, 2, 1),
    "ignore_sigterm": (ignore_term, 1, 0),
    "escape_descendant": (escape_descendant, 1, 0),
}
TIMING_KEYS = {"wall_s", "setup_s_max", "ms_per_step_max", "ms_per_step_mean", "ms_min", "peak_rss_gb"}
WORKER_TIMING_KEYS = {"ms_per_step", "ms_min", "ms_max", "samples_s", "setup_s"}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _child(probe: str, output: Path) -> int:
    from benchmarks import sme_f64_gemm_benchmark as bench

    target, workers, _ = PROBES[probe]
    started = time.perf_counter()
    record = bench.run_app_once(
        L=4.0,
        P=workers,
        threads=1,
        steps=40,
        warmup=0,
        enabled=False,
        tag="off",
        max_wall_s=0.3,
        _worker_target=target,
    )
    payload = {"internal_elapsed_s": time.perf_counter() - started, "record": record}
    output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    ok = (
        record.get("timed_out") is True
        and "wall timeout" in str(record.get("error", ""))
        and record.get("cleanup", {}).get("surviving_pids") == []
        and payload["internal_elapsed_s"] < 3.0
    )
    return 1 if ok else 2


def _run_probe(probe: str, directory: Path) -> dict:
    from benchmarks import sme_f64_gemm_benchmark as bench

    output = directory / f"{probe}.json"
    descendant_file = directory / f"{probe}.descendant.pid"
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + str(ROOT / "tests")
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["PROBE_DESCENDANT_FILE"] = str(descendant_file)
    cmd = [sys.executable, str(Path(__file__).resolve()), "--child", probe, "--output", str(output)]
    started = time.perf_counter()
    proc = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True, timeout=30)
    external_elapsed_s = time.perf_counter() - started
    payload = json.loads(output.read_text(encoding="utf-8")) if output.exists() else {}
    descendant = int(descendant_file.read_text()) if descendant_file.exists() else None
    return {
        "returncode": proc.returncode,
        "external_elapsed_s": external_elapsed_s,
        "stdout_tail": proc.stdout[-500:],
        "stderr_tail": proc.stderr[-500:],
        "descendant_pid": descendant,
        "descendant_alive": bool(descendant is not None and bench._pid_alive(descendant)),
        **payload,
    }


def _normalized_success(record: dict) -> dict:
    result = {key: value for key, value in record.items() if key not in TIMING_KEYS}
    result["workers"] = [
        {key: value for key, value in worker.items() if key not in WORKER_TIMING_KEYS}
        for worker in record["workers"]
    ]
    return result


def _legal_comparison(directory: Path) -> dict:
    from benchmarks import sme_f64_gemm_benchmark as bench

    common = dict(L=4.0, P=1, threads=1, steps=40, warmup=0, enabled=False, tag="off")
    default = bench.run_app_once(**common)
    bounded = bench.run_app_once(**common, max_wall_s=30.0)
    payload = {
        "default": default,
        "bounded": bounded,
        "deterministic_summary_equal": _normalized_success(default) == _normalized_success(bounded),
        "timing_fields_excluded": sorted(TIMING_KEYS | WORKER_TIMING_KEYS),
    }
    (directory / "legal.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return payload


def build_report(directory: Path) -> dict:
    before = json.loads(BEFORE.read_text(encoding="utf-8"))
    probes = {name: _run_probe(name, directory) for name in PROBES}
    legal = _legal_comparison(directory)
    checks = {
        "legacy_hang_reproduced": before.get("still_running_after_1s") is True,
        "all_probe_returncodes_are_one": all(item["returncode"] == 1 for item in probes.values()),
        "all_internal_elapsed_below_3s": all(item["internal_elapsed_s"] < 3.0 for item in probes.values()),
        "all_timeouts_recorded": all(item["record"].get("timed_out") is True for item in probes.values()),
        "all_cleanup_survivors_empty": all(item["record"].get("cleanup", {}).get("surviving_pids") == [] for item in probes.values()),
        "partial_report_count_preserved": probes["report_then_hang"]["record"].get("reported") == 1,
        "escaped_descendant_dead": probes["escape_descendant"]["descendant_alive"] is False,
        "legal_summary_unchanged": legal["deterministic_summary_equal"] is True,
        "legal_runs_finite": legal["default"].get("finite") is True and legal["bounded"].get("finite") is True,
    }
    return {
        "schema": SCHEMA,
        "source_sha256": _sha256(SOURCE),
        "design": {
            "max_wall_s": 0.3,
            "max_internal_elapsed_s": 3.0,
            "probes": {name: {"workers": value[1], "expected_reported": value[2]} for name, value in PROBES.items()},
            "legal": {"L": 4.0, "P": 1, "steps": 40, "threads": 1},
        },
        "before": before,
        "probes": probes,
        "legal": legal,
        "checks": checks,
        "summary": {"passed": all(checks.values()), "checks_passed": sum(checks.values()), "checks_total": len(checks)},
    }


def validate_report(report: dict) -> None:
    if report.get("schema") != SCHEMA:
        raise ValueError("schema mismatch")
    if report.get("source_sha256") != _sha256(SOURCE):
        raise ValueError("source hash mismatch")
    if report.get("before", {}).get("still_running_after_1s") is not True:
        raise ValueError("legacy hang was not reproduced")
    probes = report.get("probes", {})
    if set(probes) != set(PROBES):
        raise ValueError("probe set mismatch")
    for name, (_, workers, expected_reported) in PROBES.items():
        item = probes[name]
        record = item.get("record", {})
        if item.get("returncode") != 1:
            raise ValueError(f"{name}: returncode is not 1")
        if item.get("internal_elapsed_s", float("inf")) >= 3.0:
            raise ValueError(f"{name}: internal elapsed time exceeds 3 s")
        if record.get("timed_out") is not True or "wall timeout" not in str(record.get("error", "")):
            raise ValueError(f"{name}: missing timeout record")
        if record.get("reported") != expected_reported:
            raise ValueError(f"{name}: reported count mismatch")
        if record.get("cleanup", {}).get("surviving_pids") != []:
            raise ValueError(f"{name}: surviving worker")
        if workers == 1 and record.get("max_wall_s") != 0.3:
            raise ValueError(f"{name}: deadline mismatch")
    if probes["escape_descendant"].get("descendant_alive") is not False:
        raise ValueError("escaped descendant remains alive")
    legal = report.get("legal", {})
    if legal.get("deterministic_summary_equal") is not True:
        raise ValueError("legal deterministic summary changed")
    if legal.get("default", {}).get("finite") is not True or legal.get("bounded", {}).get("finite") is not True:
        raise ValueError("legal run is non-finite")
    checks = report.get("checks", {})
    if not checks or not all(value is True for value in checks.values()):
        raise ValueError("one or more checks failed")
    summary = report.get("summary", {})
    if summary.get("passed") is not True or summary.get("checks_passed") != len(checks):
        raise ValueError("summary mismatch")


def _markdown(report: dict) -> str:
    lines = [
        "# SME application benchmark deadline evidence",
        "",
        "## Result",
        "",
        f"- Legacy hang reproduced: `{report['before']['still_running_after_1s']}`",
        f"- Checks: `{report['summary']['checks_passed']}/{report['summary']['checks_total']}`",
        f"- Source SHA-256: `{report['source_sha256']}`",
        "",
        "| probe | rc | internal elapsed (s) | reported | timed_out | survivors | descendant alive |",
        "|---|---:|---:|---:|---|---|---:|",
    ]
    for name, item in report["probes"].items():
        record = item["record"]
        lines.append(
            f"| {name} | {item['returncode']} | {item['internal_elapsed_s']:.6f} | "
            f"{record.get('reported')} | {record.get('timed_out')} | "
            f"{len(record.get('cleanup', {}).get('surviving_pids', []))} | {item['descendant_alive']} |"
        )
    lines.extend([
        "",
        "## Interpretation limits",
        "",
        "The probe processes are real children; no numerical result is mocked. The legal comparison excludes timing and peak-RSS fields and checks the deterministic benchmark summary only. This is implementation evidence pending independent review, not an engineering acceptance verdict.",
        "",
    ])
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--child", choices=tuple(PROBES))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--check", type=Path)
    args = parser.parse_args(argv)
    if args.child:
        if args.output is None:
            parser.error("--output is required with --child")
        return _child(args.child, args.output)
    if args.check:
        report = json.loads(args.check.read_text(encoding="utf-8"))
        validate_report(report)
        print(json.dumps({"check": "PASS", "summary": report["summary"]}, sort_keys=True))
        return 0
    if args.output is None:
        parser.error("--output is required unless --check is used")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    report = build_report(args.output.parent)
    validate_report(report)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    args.output.with_suffix(".md").write_text(_markdown(report), encoding="utf-8")
    print(json.dumps({"output": str(args.output), "summary": report["summary"]}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
