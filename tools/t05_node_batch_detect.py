#!/usr/bin/env python3
"""Detect node batch class (fast/slow/other) based on total memory.

This tool reads /proc/meminfo and classifies the node:
- >= 580,000,000 KB (~592 GB): "slow"
- >= 500,000,000 KB (~525 GB): "fast"
- else: "other"

It outputs a JSON with node_class, mem_total_kb, and affinity_cpus.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path


def detect_node_batch() -> dict:
    """Detect node batch class from /proc/meminfo."""
    mem_total_kb = None
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal:"):
                mem_total_kb = int(line.split()[1])
                break
    except OSError:
        pass

    if mem_total_kb is None:
        node_class = "unknown"
    elif mem_total_kb >= 580_000_000:
        node_class = "slow"
    elif mem_total_kb >= 500_000_000:
        node_class = "fast"
    else:
        node_class = "other"

    try:
        affinity_cpus = len(os.sched_getaffinity(0))
    except AttributeError:
        affinity_cpus = os.cpu_count() or 0

    return {
        "node_class": node_class,
        "mem_total_kb": mem_total_kb,
        "affinity_cpus": affinity_cpus,
    }


def main() -> None:
    result = detect_node_batch()
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
