"""Node batch classification utility (SITE_ADAPT T05).

Reads ``/proc/meminfo`` and classifies the node into a batch category
based on total memory.  The classification threshold is chosen so that
the two known node families (``~525 GB`` and ``~592 GB``) are separated
with a comfortable margin.

Generic naming only — no site-specific identifiers.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

__all__ = ["node_batch_classify", "classify_from_meminfo_text"]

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
    mem_kb = _parse_meminfo_text(text)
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


def main() -> None:
    """CLI entry-point: classify current node and print JSON to stdout."""
    result = node_batch_classify()
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
