"""Generic node-class self-determination from total memory.

Compute nodes in a fleet are not all equal: two memory batches were
observed whose full-core aggregate bandwidth differs, so a job script
must record *which* class it landed on before any timing is compared
across jobs.  This module turns that ad-hoc ``grep MemTotal`` step into
a small, dependency-free, testable function with a stable JSON record.

Design rules
------------
- Generic naming only: the class labels are ``fast`` / ``slow`` and the
  record never names a site, node, vendor, model, account or path.
- The rule is a single configurable threshold in kB (the kernel's
  native unit for ``/proc/meminfo``).  The default sits between the two
  observed batches (about 525 GB and about 592 GB, decimal).
- ``node_class_record`` accepts injected meminfo text so tests and
  offline audits never depend on the local ``/proc``.

Usage
-----
As a library::

    from siteadapt_node_class import node_class_record
    rec = node_class_record()          # reads /proc/meminfo
    rec["node_class"]                  # "fast" or "slow"

As a CLI (job scripts)::

    python3 tools/siteadapt_node_class.py --json > work/node_class.json
    python3 tools/siteadapt_node_class.py --class-only
    python3 tools/siteadapt_node_class.py --meminfo-file probe.txt --json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Optional

#: Default split between the two observed memory batches, in kB.
#: Observed: ~525_000_000 kB (fast batch) and ~592_000_000 kB (slow
#: batch); the threshold is the midpoint convention already used by the
#: in-repo collector, expressed in the kernel's native unit.
DEFAULT_THRESHOLD_KB = 560_000_000

#: Default location of the kernel memory report.
DEFAULT_MEMINFO_PATH = "/proc/meminfo"

#: The only class labels this module may emit (generic, site-free).
GENERIC_CLASSES = ("fast", "slow")

_MEMINFO_KEYS = ("MemTotal", "MemAvailable", "MemFree")


def parse_meminfo(text: str) -> dict[str, int]:
    """Parse the kB-valued fields of a ``/proc/meminfo`` document.

    Returns a dict with any of ``MemTotal`` / ``MemAvailable`` /
    ``MemFree`` present in ``text``.  Malformed values are skipped, not
    raised, so a partial document still yields the usable fields.
    """
    out: dict[str, int] = {}
    for line in text.splitlines():
        parts = line.split()
        if len(parts) < 2 or not parts[0].endswith(":"):
            continue
        key = parts[0][:-1]
        if key not in _MEMINFO_KEYS:
            continue
        try:
            out[key] = int(parts[1])
        except ValueError:
            continue
    return out


def mem_total_kb(text: str) -> int:
    """Return ``MemTotal`` (kB) from a meminfo document, or raise."""
    fields = parse_meminfo(text)
    if "MemTotal" not in fields:
        raise ValueError("MemTotal is unavailable")
    return fields["MemTotal"]


def classify_node(
    mem_total_kb: int, threshold_kb: int = DEFAULT_THRESHOLD_KB
) -> str:
    """Classify a node from its total memory.

    ``mem_total_kb >= threshold_kb`` -> ``"slow"`` (the larger-memory,
    lower aggregate-bandwidth batch); otherwise ``"fast"``.
    """
    if mem_total_kb < 0:
        raise ValueError("mem_total_kb must be non-negative")
    if threshold_kb <= 0:
        raise ValueError("threshold_kb must be positive")
    return "slow" if mem_total_kb >= threshold_kb else "fast"


def node_class_record(
    meminfo_text: Optional[str] = None,
    threshold_kb: int = DEFAULT_THRESHOLD_KB,
    meminfo_path: str = DEFAULT_MEMINFO_PATH,
    include_affinity: bool = True,
) -> dict:
    """Build the node-class record for a job's result JSON.

    The record always contains ``node_class`` (one of
    :data:`GENERIC_CLASSES`), the measured ``mem_total_kb``, the decimal
    GB convenience value, the threshold and the human-readable rule.
    No site, node, vendor or path information is ever included.
    """
    if meminfo_text is None:
        meminfo_text = Path(meminfo_path).read_text(encoding="utf-8", errors="replace")
    total = mem_total_kb(meminfo_text)
    record = {
        "node_class": classify_node(total, threshold_kb),
        "mem_total_kb": total,
        "mem_total_gb_decimal": total / 1_000_000.0,
        "threshold_kb": threshold_kb,
        "rule": f"MemTotal_kb >= {threshold_kb} -> slow; otherwise fast",
    }
    if include_affinity and hasattr(os, "sched_getaffinity"):
        record["affinity_cpus"] = len(os.sched_getaffinity(0))
    return record


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Classify the current node from total memory (generic labels)."
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="print the full record as JSON (default: class label only)",
    )
    parser.add_argument(
        "--meminfo-file",
        default=None,
        help="read meminfo from this file instead of /proc/meminfo",
    )
    parser.add_argument(
        "--threshold-kb",
        type=int,
        default=DEFAULT_THRESHOLD_KB,
        help=f"classification threshold in kB (default {DEFAULT_THRESHOLD_KB})",
    )
    args = parser.parse_args(argv)

    text: Optional[str] = None
    if args.meminfo_file is not None:
        text = Path(args.meminfo_file).read_text(encoding="utf-8", errors="replace")
    record = node_class_record(meminfo_text=text, threshold_kb=args.threshold_kb)
    if args.json:
        print(json.dumps(record, indent=2, sort_keys=True))
    else:
        print(record["node_class"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
