"""Node batch classification utility (SITE_ADAPT T05).

Reads ``/proc/meminfo`` and classifies the node into a batch category
based on total memory.  The classification threshold is chosen so that
the two known node families (``~525 GB`` and ``~592 GB``) are separated
with a comfortable margin.

Generic naming only — no site-specific identifiers.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

try:  # Support both ``python tools/...`` and package imports.
    from .siteadapt_node_class import parse_mem_total_strict, read_meminfo_strict
except ImportError:  # pragma: no cover - depends on the invocation style
    from siteadapt_node_class import parse_mem_total_strict, read_meminfo_strict

__all__ = [
    "node_batch_classify",
    "classify_from_meminfo_text",
    "node_batch_classify_strict",
    "classify_from_meminfo_text_strict",
]

#: Threshold in GB: nodes with ``MemTotal >= threshold_gb`` are classified
#: as the larger-memory batch (slower per-step wall time due to full-core
#: aggregate memory bandwidth saturation).
_THRESHOLD_GB: float = 550.0


def _parse_meminfo_text(text: str) -> int | None:
    """Extract ``MemTotal`` in kB from a ``/proc/meminfo`` dump.

    Returns ``None`` when the file is unreadable or ``MemTotal`` is absent.
    """
    m = re.search(r"^\s*MemTotal:\s+(\d+)\s+kB", text, re.MULTILINE)
    if m is None:
        return None
    return int(m.group(1))


def classify_from_meminfo_text(text: str) -> dict:
    """Classify a node from a ``/proc/meminfo`` text dump.

    Parameters
    ----------
    text : str
        Raw ``/proc/meminfo`` content (or a synthetic subset).

    Returns
    -------
    dict
        ``{"mem_total_gb": float | None, "node_class": str, "threshold_gb": float}``
        ``node_class`` is ``"fast_batch"`` when ``mem_total_gb < threshold``,
        ``"slow_batch"`` otherwise.  When ``mem_total_gb`` is ``None``,
        ``node_class`` is ``"unknown"``.
    """
    return _record_from_total(_parse_meminfo_text(text))


def _record_from_total(mem_kb: int | None) -> dict:
    if mem_kb is None:
        return {
            "mem_total_gb": None,
            "node_class": "unknown",
            "threshold_gb": _THRESHOLD_GB,
        }
    mem_gb = mem_kb / 1024.0 / 1024.0
    node_class = "slow_batch" if mem_gb >= _THRESHOLD_GB else "fast_batch"
    return {
        "mem_total_gb": round(mem_gb, 2),
        "node_class": node_class,
        "threshold_gb": _THRESHOLD_GB,
    }


def classify_from_meminfo_text_strict(text: str) -> dict:
    """Classify only from an unambiguous ``MemTotal`` record.

    The schema, binary-GB conversion, and class thresholds are identical to
    :func:`classify_from_meminfo_text`; malformed input raises ``ValueError``.
    """
    return _record_from_total(parse_mem_total_strict(text))


def node_batch_classify_strict(meminfo_path: str = "/proc/meminfo") -> dict:
    """Read ``meminfo_path`` and apply the strict parser."""
    text = read_meminfo_strict(meminfo_path)
    return classify_from_meminfo_text_strict(text)


def node_batch_classify(meminfo_path: str = "/proc/meminfo") -> dict:
    """Classify the current node by reading ``/proc/meminfo``.

    Parameters
    ----------
    meminfo_path : str
        Path to the ``/proc/meminfo`` file (default ``"/proc/meminfo"``).

    Returns
    -------
    dict
        Same schema as :func:`classify_from_meminfo_text`.

    Raises
    ------
    FileNotFoundError
        When ``meminfo_path`` does not exist.
    """
    path = Path(meminfo_path)
    if not path.exists():
        raise FileNotFoundError(f"meminfo file not found: {meminfo_path}")
    text = path.read_text(encoding="utf-8", errors="replace")
    return classify_from_meminfo_text(text)


def main(argv: list[str] | None = None) -> int:
    """CLI entry-point: classify current node and print JSON to stdout."""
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
    path = args.meminfo_file or "/proc/meminfo"
    try:
        if args.strict:
            result = node_batch_classify_strict(path)
        else:
            result = node_batch_classify(path)
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
