"""Node-batch self-classification by total memory (generic, site-free).

Purpose
-------
CPU runners in this ecosystem come in memory batches whose aggregate
full-core memory bandwidth differs, so per-step timings are only
comparable *within* a batch.  Every remote job script must therefore
self-classify the node it landed on and record the class in its result
json (field ``node_class``) before any timing is taken.

This module is the single generic implementation of that rule:

* :func:`parse_meminfo`  -- parse ``MemTotal`` from ``/proc/meminfo``-style text
* :func:`classify_mem_total_gb` -- map total memory (GB) to a class name via bands
* :func:`probe`          -- one-shot probe returning the result dict
* CLI: ``python3 tools/theme_siteadapt_0101_0802_04_node_class.py --json``

Design constraints
------------------
* No site information: classes are named ``fast`` / ``slow`` / ``unknown``
  (band names are configurable); only total memory size is used.
* Pure stdlib; importable from a job script with no third-party deps.
* Deterministic: same input text -> same output dict.

Default bands (GB, ``[lo, hi)``) encode the two known runner batches of
the current CPU fleet; pass ``bands=`` to override for other fleets.
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Dict, Optional, Sequence, Tuple

__all__ = [
    "DEFAULT_BANDS",
    "parse_meminfo",
    "classify_mem_total_gb",
    "probe",
    "job_script_snippet",
    "main",
]

#: (class_name, lo_gb_inclusive, hi_gb_exclusive)
DEFAULT_BANDS: Tuple[Tuple[str, float, float], ...] = (
    ("fast", 480.0, 560.0),
    ("slow", 560.0, 640.0),
)

UNKNOWN_CLASS = "unknown"


def parse_meminfo(text: str) -> Optional[int]:
    """Return ``MemTotal`` in kB from ``/proc/meminfo``-style text, else None.

    Tolerates extra whitespace and a trailing unit token (``kB``).
    Returns None when the field is absent or the value is not an integer.
    """
    for line in text.splitlines():
        if line.lstrip().startswith("MemTotal:"):
            parts = line.split()
            if len(parts) >= 2:
                try:
                    return int(parts[1])
                except ValueError:
                    return None
    return None


def classify_mem_total_gb(
    mem_total_gb: float,
    bands: Sequence[Tuple[str, float, float]] = DEFAULT_BANDS,
) -> str:
    """Map total memory in GB to a class name.

    Bands are ``[lo, hi)``; the first matching band wins.  No match ->
    ``"unknown"``.  Negative or NaN input -> ``"unknown"``.
    """
    if mem_total_gb is None:
        return UNKNOWN_CLASS
    try:
        v = float(mem_total_gb)
    except (TypeError, ValueError):
        return UNKNOWN_CLASS
    if v != v or v < 0:  # NaN or negative
        return UNKNOWN_CLASS
    for name, lo, hi in bands:
        if lo <= v < hi:
            return name
    return UNKNOWN_CLASS


def probe(
    meminfo_path: str = "/proc/meminfo",
    bands: Sequence[Tuple[str, float, float]] = DEFAULT_BANDS,
) -> Dict[str, object]:
    """One-shot node probe.

    Returns a dict with keys ``node_class`` (str), ``mem_total_gb``
    (float rounded to 3 decimals, or None) and ``source``
    (``"meminfo"`` / ``"parse_failed"`` / ``"unavailable"``).
    Never raises for I/O problems.
    """
    try:
        with open(meminfo_path, "r", encoding="utf-8") as fh:
            text = fh.read()
    except OSError:
        return {
            "node_class": UNKNOWN_CLASS,
            "mem_total_gb": None,
            "source": "unavailable",
        }
    kb = parse_meminfo(text)
    if kb is None:
        return {
            "node_class": UNKNOWN_CLASS,
            "mem_total_gb": None,
            "source": "parse_failed",
        }
    gb = kb / (1024.0 * 1024.0)
    return {
        "node_class": classify_mem_total_gb(gb, bands),
        "mem_total_gb": round(gb, 3),
        "source": "meminfo",
    }


def job_script_snippet() -> str:
    """Generic shell snippet for remote job scripts (no site info).

    Drop this near the top of a job script; it writes ``work/node_class.json``
    which the job's result json should merge (field ``node_class``).
    """
    return (
        "# node self-classification (generic; run before any timing)\n"
        "mkdir -p work\n"
        "python3 - <<'PY' > work/node_class.json\n"
        "import json, sys\n"
        "sys.path.insert(0, 'tools')\n"
        "from theme_siteadapt_0101_0802_04_node_class import probe\n"
        "print(json.dumps(probe()))\n"
        "PY\n"
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Self-classify the current node by total memory."
    )
    parser.add_argument(
        "--meminfo",
        default="/proc/meminfo",
        help="path to a meminfo-style file (default: /proc/meminfo)",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="emit the probe dict as one line of JSON",
    )
    parser.add_argument(
        "--snippet",
        action="store_true",
        help="print the generic job-script snippet and exit",
    )
    args = parser.parse_args(argv)
    if args.snippet:
        sys.stdout.write(job_script_snippet())
        return 0
    result = probe(args.meminfo)
    if args.json:
        sys.stdout.write(json.dumps(result, ensure_ascii=False) + "\n")
    else:
        sys.stdout.write(
            "node_class=%s mem_total_gb=%s source=%s\n"
            % (
                result["node_class"],
                result["mem_total_gb"],
                result["source"],
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
