"""NPZ baseline-block I/O for pytest-baseline-reference style regression.

Mirrors the upstream pylbm practice of committing small reference data
blocks (``tests/baseline`` / ``tests/reference``) that the test suite
compares against, so that a silent numerical regression in the solver
stack is caught by a plain ``pytest`` run instead of by a human eyeball.

A *baseline block* is a dict of named arrays plus a metadata header:

* ``meta``  – dict with ``case`` label, ``sha256`` of the payload,
  ``torch_version``, ``created_utc`` and the generating config.
* ``<field>`` – one numpy array per stored field (e.g. ``ux``, ``uy``,
  ``rho``), all with identical shape.

Design rules (kept identical to the upstream convention):

* A **missing** baseline file is a hard error (``FileNotFoundError``),
  never a silent skip: a regression test that cannot find its reference
  is broken, not "not applicable".
* The payload is fingerprinted with sha256 so a tampered or stale
  baseline is detectable from the report alone.
* Blocks are written with ``np.savez`` (uncompressed) – they are small
  (a few KB) and must stay diff-able in git.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

__all__ = [
    "BaselineBlockError",
    "block_sha256",
    "load_baseline_block",
    "save_baseline_block",
]


class BaselineBlockError(RuntimeError):
    """Raised when a baseline block is structurally invalid."""


def _payload_arrays(block: dict[str, Any]) -> dict[str, np.ndarray]:
    return {k: v for k, v in block.items() if k != "meta"}


def block_sha256(block: dict[str, Any]) -> str:
    """Deterministic sha256 over the payload arrays (name-sorted)."""
    h = hashlib.sha256()
    for name in sorted(_payload_arrays(block)):
        arr = np.ascontiguousarray(_payload_arrays(block)[name], dtype=np.float64)
        h.update(name.encode("utf-8"))
        h.update(str(arr.shape).encode("utf-8"))
        h.update(arr.tobytes())
    return h.hexdigest()


def save_baseline_block(
    path: str | Path,
    fields: dict[str, np.ndarray],
    case: str,
    config: dict[str, Any] | None = None,
) -> Path:
    """Write a baseline block to *path* (``.npz``).

    Args:
        path: Destination file path.
        fields: Named payload arrays (identical shape required).
        case: Human-readable case label stored in the header.
        config: Optional config dict stored in the header.

    Returns:
        The resolved destination path.
    """
    path = Path(path)
    arrays = {k: np.ascontiguousarray(np.asarray(v, dtype=np.float64)) for k, v in fields.items()}
    if not arrays:
        raise BaselineBlockError("baseline block has no payload arrays")
    shapes = {a.shape for a in arrays.values()}
    if len(shapes) != 1:
        raise BaselineBlockError(f"payload arrays must share one shape, got {shapes}")

    meta: dict[str, Any] = {
        "case": case,
        "fields": sorted(arrays),
        "shape": list(next(iter(shapes))),
        "config": config or {},
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "torch_version": _torch_version(),
    }
    meta["sha256"] = block_sha256({**arrays, "meta": meta})
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, meta=np.asarray(json.dumps(meta, sort_keys=True)), **arrays)
    return path


def _torch_version() -> str:
    try:
        import torch

        return torch.__version__
    except Exception:  # pragma: no cover - torch is a hard dep in practice
        return "unavailable"


def load_baseline_block(path: str | Path) -> dict[str, Any]:
    """Load a baseline block; **missing file is a hard error**."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"baseline block not found: {path} "
            "(a missing reference is a broken regression test, not a skip)"
        )
    with np.load(path, allow_pickle=False) as data:
        meta_raw = data["meta"]
        fields = {k: data[k] for k in data.files if k != "meta"}
    meta = json.loads(str(meta_raw))
    if not fields:
        raise BaselineBlockError(f"baseline block {path} has no payload arrays")
    shapes = {a.shape for a in fields.values()}
    if len(shapes) != 1:
        raise BaselineBlockError(f"payload arrays must share one shape, got {shapes}")
    actual = block_sha256({**fields, "meta": meta})
    if meta.get("sha256") and meta["sha256"] != actual:
        raise BaselineBlockError(
            f"baseline block {path} failed sha256 check: "
            f"header={meta['sha256'][:16]}… actual={actual[:16]}…"
        )
    return {"meta": meta, **fields}
