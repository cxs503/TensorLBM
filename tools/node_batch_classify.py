"""Node batch classifier utility.

Classify compute nodes into batches based on total memory read from
``/proc/meminfo``.  This is a generic utility used by remote job scripts
to record which batch a node belongs to (fast vs. slow) in performance
result JSONs.

Typical thresholds (arm64 CPU cluster):
- ``fast`` batch: total memory ~525 GB
- ``slow`` batch: total memory ~592 GB

The thresholds are conservative enough to avoid misclassification on
nodes with slightly different memory configurations.
"""

from __future__ import annotations

import re
from pathlib import Path

__all__ = ["node_batch_classify"]

# Memory thresholds in bytes (GiB → bytes)
# Fast batch range: ~500–550 GiB (covers ~525 GB nodes with headroom)
_FAST_LOWER = int(500 * 1024**3)
_FAST_UPPER = int(550 * 1024**3)
# Slow batch range: ~570–620 GiB (covers ~592 GB nodes with headroom)
_SLOW_LOWER = int(570 * 1024**3)
_SLOW_UPPER = int(620 * 1024**3)


def _read_memtotal(proc_path: str = "/proc/meminfo") -> int | None:
    """Read MemTotal from /proc/meminfo, return bytes or None."""
    try:
        text = Path(proc_path).read_text(encoding="utf-8")
    except (OSError, IOError):
        return None
    match = re.search(r"^MemTotal:\s+(\d+)\s+kB", text, re.MULTILINE)
    if match is None:
        return None
    return int(match.group(1)) * 1024  # kB → bytes


def node_batch_classify(
    memtotal_bytes: int | None = None,
    *,
    proc_path: str = "/proc/meminfo",
) -> dict:
    """Classify a node into a batch based on total memory.

    Parameters
    ----------
    memtotal_bytes : int or None
        Total memory in bytes.  If ``None``, read from ``proc_path``.
    proc_path : str
        Path to the meminfo file (default ``/proc/meminfo``).

    Returns
    -------
    dict
        ``{"node_class": "fast" | "slow" | "unknown", "memtotal_gb": float}``
        ``node_class`` is ``"fast"`` for ~525 GB nodes, ``"slow"`` for
        ~592 GB nodes, and ``"unknown"`` otherwise.
        ``memtotal_gb`` is the total memory in gibibytes (GiB).
    """
    if memtotal_bytes is None:
        memtotal_bytes = _read_memtotal(proc_path)

    if memtotal_bytes is None or memtotal_bytes <= 0:
        return {"node_class": "unknown", "memtotal_gb": 0.0}

    memtotal_gb = memtotal_bytes / (1024**3)

    if _FAST_LOWER <= memtotal_bytes <= _FAST_UPPER:
        node_class = "fast"
    elif _SLOW_LOWER <= memtotal_bytes <= _SLOW_UPPER:
        node_class = "slow"
    else:
        node_class = "unknown"

    return {"node_class": node_class, "memtotal_gb": round(memtotal_gb, 2)}
