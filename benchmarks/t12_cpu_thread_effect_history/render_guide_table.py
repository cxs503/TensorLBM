#!/usr/bin/env python3
"""Render the T12 thread-scaling evidence table into the performance guide.

Reads the thread-scaling evidence JSON (produced by
``benchmarks/theme_siteadapt_t12_thread_scale.py``) and rewrites the section
between the ``T12-TABLE:BEGIN`` / ``T12-TABLE:END`` markers in the guide
markdown.  Every number in the guide table comes from the JSON (zero
hand-copying); re-running this script is idempotent.

Fail-closed: exits non-zero if the JSON is missing, malformed, or fails the
minimum schema checks (schema version, >=4 thread points per workload,
finite positive medians, min<=median<=max, samples consistent with median).

Usage:
    python3 benchmarks/t12_cpu_thread_effect_history/render_guide_table.py \
        --json docs/evidence/theme-siteadapt-1231-2214-43_thread_scale_container.json \
        --guide docs/theme-siteadapt-1231-2214-43_thread_numa_perf_guide.md
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path

SCHEMA_VERSION = "tensorlbm.siteadapt.t12.thread_scale.v1"
BEGIN = "<!-- T12-TABLE:BEGIN -->"
END = "<!-- T12-TABLE:END -->"
MIN_THREAD_POINTS = 4


def _is_finite_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _check_row(row: dict, threads: list, repeats: int, where: str) -> None:
    t = row.get("threads")
    if not isinstance(t, int) or isinstance(t, bool) or t < 1 or t not in threads:
        raise ValueError(f"{where}: row threads must be a positive int from report.threads")
    med, mn, mx = row.get("median_ms"), row.get("min_ms"), row.get("max_ms")
    for name, value in (("median_ms", med), ("min_ms", mn), ("max_ms", mx)):
        if not _is_finite_number(value) or value < 0:
            raise ValueError(f"{where}: {name} must be a non-negative finite number")
    if mn > med or med > mx:
        raise ValueError(f"{where}: min/median/max ordering inconsistent")
    if med <= 0:
        raise ValueError(f"{where}: median_ms must be positive")
    samples = row.get("samples_ms")
    if samples is not None:
        if not isinstance(samples, list) or len(samples) != repeats:
            raise ValueError(f"{where}: samples_ms must contain exactly repeats values")
        if any(not _is_finite_number(v) or v < 0 for v in samples):
            raise ValueError(f"{where}: samples_ms must be non-negative finite numbers")
        if med != float(statistics.median(samples)):
            raise ValueError(f"{where}: median_ms inconsistent with samples_ms")
        if mn != min(samples) or mx != max(samples):
            raise ValueError(f"{where}: min/max_ms inconsistent with samples_ms")


def validate_report(report: dict) -> None:
    if report.get("schema") != SCHEMA_VERSION:
        raise ValueError(f"schema must be {SCHEMA_VERSION!r}")
    threads = report.get("threads")
    if not isinstance(threads, list) or len(threads) < MIN_THREAD_POINTS:
        raise ValueError(f"threads must be a list with >= {MIN_THREAD_POINTS} points")
    repeats = report.get("repeats")
    if not isinstance(repeats, int) or isinstance(repeats, bool) or repeats < 1:
        raise ValueError("repeats must be a positive int")
    for section in ("gemm", "step"):
        workloads = report.get(section)
        if not isinstance(workloads, list) or not workloads:
            raise ValueError(f"{section} must be a non-empty list")
        for w in workloads:
            rows = w.get("rows")
            if not isinstance(rows, list) or len(rows) < MIN_THREAD_POINTS:
                raise ValueError(f"{section} workload needs >= {MIN_THREAD_POINTS} rows")
            seen: set = set()
            for row in rows:
                if not isinstance(row, dict):
                    raise ValueError(f"{section}: rows must be dictionaries")
                _check_row(row, threads, repeats, f"{section} workload")
                seen.add(row["threads"])
            if len(seen) != len(rows):
                raise ValueError(f"{section}: duplicate thread points in one workload")
            rec = w.get("recommended")
            if not isinstance(rec, dict) or rec.get("recommended_threads") not in threads:
                raise ValueError(f"{section}: recommended_threads must be one of report.threads")
            ratio = rec.get("full_core_penalty_ratio")
            if not _is_finite_number(ratio) or ratio < 1.0 - 1e-12:
                raise ValueError(f"{section}: full_core_penalty_ratio must be finite and >= 1")


def _fmt_ms(value: float) -> str:
    return f"{value:.4f}"


def render_table(report: dict) -> str:
    lines: list[str] = []
    lines.append(
        f"Machine class (instruction-set family): `{report['machine_class']}` | "
        f"thread points: {report['threads']} | repeats: {report['repeats']} | "
        f"warmup: {report['warmup']} | seed: {report['seed']} | "
        f"run duration: {report['duration_s']:.1f} s"
    )
    lines.append("")
    for w in report["gemm"]:
        shape = "x".join(str(s) for s in w["shape"])
        rec = w["recommended"]
        lines.append(f"### GEMM shape {shape} (D3Q19 collision multiply)")
        lines.append("")
        lines.append("| threads | median_ms | min_ms | max_ms |")
        lines.append("|---|---|---|---|")
        for row in sorted(w["rows"], key=lambda r: int(r["threads"])):
            lines.append(
                f"| {row['threads']} | {_fmt_ms(row['median_ms'])} | "
                f"{_fmt_ms(row['min_ms'])} | {_fmt_ms(row['max_ms'])} |"
            )
        lines.append("")
        lines.append(
            f"Recommended: **{rec['recommended_threads']} threads** "
            f"(best median {_fmt_ms(rec['best_median_ms'])} ms; "
            f"full-core({rec['full_core_threads']}) penalty ratio "
            f"{rec['full_core_penalty_ratio']:.3f})."
        )
        lines.append("")
    for w in report["step"]:
        rec = w["recommended"]
        lines.append(f"### D3Q19 BGK collision + streaming step, grid {w['grid']}^3 ({w['cells']} cells)")
        lines.append("")
        lines.append("| threads | median_ms | min_ms | max_ms |")
        lines.append("|---|---|---|---|")
        for row in sorted(w["rows"], key=lambda r: int(r["threads"])):
            lines.append(
                f"| {row['threads']} | {_fmt_ms(row['median_ms'])} | "
                f"{_fmt_ms(row['min_ms'])} | {_fmt_ms(row['max_ms'])} |"
            )
        lines.append("")
        lines.append(
            f"Recommended: **{rec['recommended_threads']} threads** "
            f"(best median {_fmt_ms(rec['best_median_ms'])} ms; "
            f"full-core({rec['full_core_threads']}) penalty ratio "
            f"{rec['full_core_penalty_ratio']:.3f})."
        )
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", type=Path, required=True, help="evidence JSON path")
    parser.add_argument("--guide", type=Path, required=True, help="guide markdown path")
    args = parser.parse_args()

    try:
        report = json.loads(args.json.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        print(f"error: cannot read/parse evidence JSON: {exc}", file=sys.stderr)
        return 2
    try:
        validate_report(report)
    except ValueError as exc:
        print(f"error: evidence JSON failed validation: {exc}", file=sys.stderr)
        return 2

    text = args.guide.read_text(encoding="utf-8")
    if BEGIN not in text or END not in text:
        print("error: guide is missing the T12-TABLE markers", file=sys.stderr)
        return 2
    head, rest = text.split(BEGIN, 1)
    _, tail = rest.split(END, 1)
    table = render_table(report)
    args.guide.write_text(head + BEGIN + "\n" + table + END + tail, encoding="utf-8")
    print(f"rendered table from {args.json.name} into {args.guide.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
