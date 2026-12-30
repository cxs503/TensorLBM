#!/usr/bin/env python3
"""Detect node batch class (fast/slow/other) based on total memory.

This tool reads /proc/meminfo and classifies the node:
- >= 580,000,000 KB (~592 GB): "slow"
- >= 500,000,000 KB (~525 GB): "fast"
- else: "other"

It outputs a JSON with node_class, mem_total_kb, and affinity_cpus.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

try:  # Support both ``python tools/...`` and package imports.
    from .siteadapt_node_class import parse_mem_total_strict, read_meminfo_strict
except ImportError:  # pragma: no cover - depends on the invocation style
    from siteadapt_node_class import parse_mem_total_strict, read_meminfo_strict


def _affinity_cpus() -> int:
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:
        return os.cpu_count() or 0


def _record_from_total(mem_total_kb: int | None) -> dict:
    if mem_total_kb is None:
        node_class = "unknown"
    elif mem_total_kb >= 580_000_000:
        node_class = "slow"
    elif mem_total_kb >= 500_000_000:
        node_class = "fast"
    else:
        node_class = "other"
    return {
        "node_class": node_class,
        "mem_total_kb": mem_total_kb,
        "affinity_cpus": _affinity_cpus(),
    }


def detect_node_batch(
    meminfo_text: str | None = None, meminfo_path: str = "/proc/meminfo"
) -> dict:
    """Detect node batch class with the legacy lenient parser.

    ``meminfo_text`` and ``meminfo_path`` are optional injection points; the
    no-argument behavior remains the historical ``/proc/meminfo`` probe.
    """
    if meminfo_text is None:
        try:
            meminfo_text = Path(meminfo_path).read_text()
        except OSError:
            return _record_from_total(None)
    mem_total_kb = None
    for line in meminfo_text.splitlines():
        if line.startswith("MemTotal:"):
            mem_total_kb = int(line.split()[1])
            break
    return _record_from_total(mem_total_kb)


def detect_node_batch_strict(
    meminfo_text: str | None = None, meminfo_path: str = "/proc/meminfo"
) -> dict:
    """Detect node batch class only from an unambiguous ``MemTotal`` record.

    Invalid or ambiguous probes raise ``ValueError`` instead of producing a
    plausible label.  The returned schema and class thresholds are identical
    to :func:`detect_node_batch`.
    """
    if meminfo_text is None:
        meminfo_text = read_meminfo_strict(meminfo_path)
    return _record_from_total(parse_mem_total_strict(meminfo_text))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--strict",
        action="store_true",
        help="reject malformed or ambiguous MemTotal records",
    )
    parser.add_argument(
        "--meminfo-file",
        default=None,
        help="read a meminfo snapshot instead of /proc/meminfo",
    )
    args = parser.parse_args(argv)
    try:
        if args.strict:
            result = detect_node_batch_strict(
                meminfo_path=args.meminfo_file or "/proc/meminfo"
            )
        else:
            result = detect_node_batch(
                meminfo_path=args.meminfo_file or "/proc/meminfo"
            )
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
