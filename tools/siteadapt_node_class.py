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
- ``parse_meminfo`` remains lenient for exploratory callers; the production
  ``mem_total_kb`` path rejects ambiguous or malformed ``MemTotal`` records.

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
    python3 tools/siteadapt_node_class.py --units
"""

from __future__ import annotations

import argparse
import json
import os
import re
import stat
import sys
from typing import Optional

#: Default split between the two observed memory batches, in kB.
#: Observed: ~525_000_000 kB (fast batch) and ~592_000_000 kB (slow
#: batch); the threshold is the midpoint convention already used by the
#: in-repo collector, expressed in the kernel's native unit.
DEFAULT_THRESHOLD_KB = 560_000_000

#: Default location of the kernel memory report.
DEFAULT_MEMINFO_PATH = "/proc/meminfo"

#: Hard byte limit for production meminfo snapshots.  Real kernel reports are
#: only a few KiB; the cap prevents an accidental or hostile file from being
#: loaded in full merely to classify a node.
MAX_MEMINFO_BYTES = 1024 * 1024

#: The only class labels this module may emit (generic, site-free).
GENERIC_CLASSES = ("fast", "slow")

_MEMINFO_KEYS = ("MemTotal", "MemAvailable", "MemFree")


def read_meminfo_strict(
    path: str = DEFAULT_MEMINFO_PATH, max_bytes: int = MAX_MEMINFO_BYTES
) -> str:
    """Read a meminfo file with a hard byte cap and strict UTF-8 decoding.

    Regular files larger than ``max_bytes`` are rejected from descriptor
    metadata before any content is read.  Pseudo-files and files that grow
    after the metadata check are read in bounded chunks and rejected as soon
    as more than ``max_bytes`` bytes are observed.
    """
    if type(max_bytes) is not int:
        raise TypeError("max_bytes must be an integer")
    if max_bytes <= 0:
        raise ValueError("max_bytes must be positive")

    descriptor = os.open(path, os.O_RDONLY)
    try:
        metadata = os.fstat(descriptor)
        if stat.S_ISREG(metadata.st_mode) and metadata.st_size > max_bytes:
            raise ValueError(f"meminfo exceeds the {max_bytes}-byte limit")

        chunks: list[bytes] = []
        total = 0
        while total <= max_bytes:
            chunk = os.read(descriptor, min(64 * 1024, max_bytes + 1 - total))
            if not chunk:
                break
            chunks.append(chunk)
            total += len(chunk)
        if total > max_bytes:
            raise ValueError(f"meminfo exceeds the {max_bytes}-byte limit")
    finally:
        os.close(descriptor)

    try:
        return b"".join(chunks).decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError("meminfo must be valid UTF-8") from exc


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


def parse_mem_total_strict(text: str) -> int:
    """Return the unique positive integer ``MemTotal`` value in kB.

    Production evidence must not be derived from an ambiguous or malformed
    probe.  The accepted line has exactly three whitespace-separated fields,
    starts at column zero, uses the kernel's ``kB`` unit, and contains an
    unsigned decimal integer greater than zero.  Tabs between fields, trailing
    whitespace, and CRLF input are accepted.
    """
    if not isinstance(text, str):
        raise ValueError("meminfo text must be a string")
    candidates = [
        line for line in text.splitlines() if line.lstrip().startswith("MemTotal:")
    ]
    if not candidates:
        raise ValueError("MemTotal is unavailable")
    if len(candidates) != 1:
        raise ValueError("MemTotal must appear exactly once")

    line = candidates[0]
    if line != line.lstrip():
        raise ValueError("MemTotal line must start at column zero")
    parts = line.strip().split()
    if len(parts) != 3:
        raise ValueError("MemTotal line must contain exactly key, value, and unit")
    key, token, unit = parts
    if key != "MemTotal:":
        raise ValueError("MemTotal key is malformed")
    if unit != "kB":
        raise ValueError("MemTotal unit must be kB")
    if re.fullmatch(r"[0-9]+", token) is None:
        raise ValueError("MemTotal value must be an unsigned decimal integer")
    value = int(token)
    if value <= 0:
        raise ValueError("MemTotal value must be positive")
    return value


def mem_total_kb(text: str) -> int:
    """Return the strictly validated ``MemTotal`` (kB), or raise."""
    return parse_mem_total_strict(text)


def classify_node(
    mem_total_kb: int, threshold_kb: int = DEFAULT_THRESHOLD_KB
) -> str:
    """Classify a node from its total memory.

    ``mem_total_kb >= threshold_kb`` -> ``"slow"`` (the larger-memory,
    lower aggregate-bandwidth batch); otherwise ``"fast"``.
    """
    if type(mem_total_kb) is not int:
        raise TypeError("mem_total_kb must be an integer")
    if type(threshold_kb) is not int:
        raise TypeError("threshold_kb must be an integer")
    if mem_total_kb < 0:
        raise ValueError("mem_total_kb must be non-negative")
    if threshold_kb <= 0:
        raise ValueError("threshold_kb must be positive")
    return "slow" if mem_total_kb >= threshold_kb else "fast"


def memory_units(mem_total_kb: int) -> dict[str, int | float]:
    """Convert a kernel ``MemTotal`` value to explicit binary and decimal units.

    ``/proc/meminfo`` labels its 1024-byte unit as ``kB``.  The canonical
    conversion therefore treats the input as KiB: bytes = kB * 1024,
    GiB = kB / 1024**2, and decimal GB = kB * 1024 / 1e9.
    """
    if type(mem_total_kb) is not int:
        raise TypeError("mem_total_kb must be an integer")
    if mem_total_kb < 0:
        raise ValueError("mem_total_kb must be non-negative")
    return {
        "mem_total_kb": mem_total_kb,
        "mem_total_bytes": mem_total_kb * 1024,
        "mem_total_gib": mem_total_kb / (1024.0 * 1024.0),
        "mem_total_gb": mem_total_kb * 1024.0 / 1_000_000_000.0,
    }


def node_class_record(
    meminfo_text: Optional[str] = None,
    threshold_kb: int = DEFAULT_THRESHOLD_KB,
    meminfo_path: str = DEFAULT_MEMINFO_PATH,
    include_affinity: bool = True,
) -> dict:
    """Build the node-class record for a job's result JSON.

    The record always contains ``node_class`` (one of
    :data:`GENERIC_CLASSES`), the measured ``mem_total_kb``, the legacy
    ``mem_total_gb_decimal`` convenience value, the threshold and the
    human-readable rule.  No site, node, vendor or path information is ever
    included.  New callers that need unit-correct values should use
    :func:`memory_units`, because the kernel's ``kB`` unit is KiB.
    """
    if meminfo_text is None:
        meminfo_text = read_meminfo_strict(meminfo_path)
    total = mem_total_kb(meminfo_text)
    record = {
        "node_class": classify_node(total, threshold_kb),
        "mem_total_kb": total,
        # Legacy schema retained for compatibility.  The kernel's kB is KiB;
        # use memory_units() for explicit bytes/GiB/decimal-GB output.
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
    output = parser.add_mutually_exclusive_group()
    output.add_argument(
        "--json",
        action="store_true",
        help="print the full legacy-compatible record as JSON",
    )
    output.add_argument(
        "--class-only",
        action="store_true",
        help="print only the class label (the default)",
    )
    output.add_argument(
        "--units",
        action="store_true",
        help="print explicit bytes, GiB, and decimal GB as JSON",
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

    try:
        text: Optional[str] = None
        if args.meminfo_file is not None:
            text = read_meminfo_strict(args.meminfo_file)
        record = node_class_record(meminfo_text=text, threshold_kb=args.threshold_kb)
    except (OSError, ValueError) as exc:
        message = " ".join(str(exc).splitlines())
        print(f"error: {type(exc).__name__}: {message}", file=sys.stderr)
        return 2

    if args.units:
        print(json.dumps(memory_units(record["mem_total_kb"]), indent=2, sort_keys=True))
    elif args.json:
        print(json.dumps(record, indent=2, sort_keys=True))
    else:
        print(record["node_class"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
