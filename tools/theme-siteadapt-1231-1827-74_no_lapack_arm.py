#!/usr/bin/env python3
"""Arm driver for the strong ``solver3d`` no-LAPACK import gate.

The driver runs **one** blocking arm in a **fresh interpreter** and prints a
single JSON document on stdout.  Running every arm in its own subprocess is
what keeps the gate free of session-level side effects: nothing is purged
from ``sys.modules`` in the process that runs the tests, so an unrelated test
that reads process-wide module or registry state cannot be disturbed.

Arms
----
``A0``  nothing blocked (control: the LAPACK-backed path is available).
``A1``  numpy LAPACK entry points blocked (the mask used by the audited gate).
``A2``  ``torch.linalg`` LAPACK entry points blocked.
``A3``  both blocked: only the pure-torch fallbacks can produce the MRT
        inverse and the numerical rank.
``A4``  rank-contract arm: no mask, but the rank helper is replaced by a stub
        returning a wrong rank, so the module-level contract must reject it.
``A5``  load-bearing arm: ``A3`` mask plus a stub that makes the pure-torch
        inverse raise, so the double-blocked import must fail.  This is the
        control that proves ``A3`` really depends on the fallback.

Counters
--------
``attempts``  every call to a LAPACK entry point (blocked or not).
``blocked``   calls that were intercepted and rejected.
``fallback``  calls into the pure-torch fallbacks (the witnesses).

Nothing in the repository is modified.  All paths in the output are
repository-relative or omitted.
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
import traceback
from typing import Any

# LAPACK-backed entry points.  ``norm`` is deliberately absent: it is an
# elementwise reduction, not a LAPACK routine.
NP_LAPACK = (
    "inv",
    "pinv",
    "solve",
    "lstsq",
    "svd",
    "qr",
    "eigh",
    "eig",
    "cholesky",
    "matrix_rank",
    "tensorsolve",
    "tensorinv",
)
TORCH_LAPACK = (
    "inv",
    "pinv",
    "solve",
    "lstsq",
    "svd",
    "svdvals",
    "qr",
    "eigh",
    "eig",
    "cholesky",
    "matrix_rank",
    "tensorsolve",
    "tensorinv",
)
# Public aliases that reach the same LAPACK routines without going through
# ``torch.linalg``; blocking them closes an obvious leak in the mask.
TORCH_ALIASES = ("inverse", "svd", "qr", "cholesky", "tensorsolve", "tensorinv")

FALLBACK_TARGETS = (
    ("tensorlbm.linalg_safe", "_inverse_f64_pure_torch", "inverse"),
    ("tensorlbm.linalg_safe", "_rank_f64_pure_torch", "rank_linalg_safe"),
    (
        "tensorlbm.theme_siteadapt_1230_0753_29_rank",
        "_singular_values_f64_pure_torch",
        "rank_svd",
    ),
    (
        "tensorlbm.theme_siteadapt_1230_0753_29_rank",
        "_column_norms_f64_pure_torch",
        "rank_column_norms",
    ),
)

RANK_MODULE = "tensorlbm.theme_siteadapt_1230_0753_29_rank"
RANK_HELPER = "rank_f64_robust"
TARGET_MODULE = "tensorlbm.solver3d"

ARMS: dict[str, dict[str, Any]] = {
    "A0": {"block_np": False, "block_torch": False},
    "A1": {"block_np": True, "block_torch": False},
    "A2": {"block_np": False, "block_torch": True},
    "A3": {"block_np": True, "block_torch": True},
    "A4": {"block_np": False, "block_torch": False, "rank_stub": 18},
    "A5": {"block_np": True, "block_torch": True, "inverse_stub": True},
}


def _bump(counters: dict[str, dict[str, int]], group: str, key: str) -> None:
    bucket = counters.setdefault(group, {})
    bucket[key] = bucket.get(key, 0) + 1


def _blocked_stub(counters: dict[str, dict[str, int]], key: str):
    def stub(*_args: Any, **_kwargs: Any) -> Any:
        _bump(counters, "attempts", key)
        _bump(counters, "blocked", key)
        raise RuntimeError(f"gate mask: {key} is unavailable in this arm")

    return stub


def _counting_wrapper(counters: dict[str, dict[str, int]], key: str, original: Any):
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        _bump(counters, "attempts", key)
        return original(*args, **kwargs)

    return wrapper


def _install_masks(counters: dict[str, dict[str, int]], block_np: bool, block_torch: bool) -> list[str]:
    import numpy as np
    import torch

    installed: list[str] = []
    for name in NP_LAPACK:
        if not hasattr(np.linalg, name):
            continue
        key = f"np.linalg.{name}"
        original = getattr(np.linalg, name)
        setattr(
            np.linalg,
            name,
            _blocked_stub(counters, key) if block_np else _counting_wrapper(counters, key, original),
        )
        installed.append(key)
    for name in TORCH_LAPACK:
        if not hasattr(torch.linalg, name):
            continue
        key = f"torch.linalg.{name}"
        original = getattr(torch.linalg, name)
        setattr(
            torch.linalg,
            name,
            _blocked_stub(counters, key) if block_torch else _counting_wrapper(counters, key, original),
        )
        installed.append(key)
    for name in TORCH_ALIASES:
        if not hasattr(torch, name):
            continue
        key = f"torch.{name}"
        original = getattr(torch, name)
        setattr(
            torch,
            name,
            _blocked_stub(counters, key) if block_torch else _counting_wrapper(counters, key, original),
        )
        installed.append(key)
    return installed


def _install_fallback_witnesses(counters: dict[str, dict[str, int]], inverse_stub: bool) -> list[str]:
    """Wrap the pure-torch fallbacks so their use is counted, not inferred."""
    installed: list[str] = []
    for module_name, attribute, label in FALLBACK_TARGETS:
        module = importlib.import_module(module_name)
        original = getattr(module, attribute)
        key = f"fallback.{label}"

        def wrapper(*args: Any, _original: Any = original, _key: str = key, **kwargs: Any) -> Any:
            _bump(counters, "fallback", _key)
            if inverse_stub and _key == "fallback.inverse":
                raise RuntimeError("gate stub: pure-torch inverse disabled in this arm")
            return _original(*args, **kwargs)

        setattr(module, attribute, wrapper)
        installed.append(f"{module_name}.{attribute}")
    return installed


def _install_rank_stub(counters: dict[str, dict[str, int]], value: int) -> str:
    module = importlib.import_module(RANK_MODULE)

    def stub(*_args: Any, **_kwargs: Any) -> int:
        _bump(counters, "stub", f"rank_stub->{value}")
        return value

    setattr(module, RANK_HELPER, stub)
    return f"{RANK_MODULE}.{RANK_HELPER}"


def _rank_pivoted(matrix: list[list[float]], rel_tol: float = 1e-9) -> tuple[int, float]:
    """LAPACK-free numerical rank by pivoted elimination.

    Returns ``(rank, smallest accepted pivot / largest entry)``.  The second
    value makes the check non-vacuous: a nearly singular matrix would produce
    a pivot ratio close to the threshold instead of an order-of-magnitude
    margin.
    """
    rows = [list(map(float, row)) for row in matrix]
    n_rows = len(rows)
    n_cols = len(rows[0]) if n_rows else 0
    scale = max((abs(value) for row in rows for value in row), default=0.0)
    if scale == 0.0:
        return 0, 0.0
    threshold = rel_tol * scale
    rank = 0
    min_pivot = float("inf")
    row = 0
    for col in range(n_cols):
        if row >= n_rows:
            break
        pivot = max(range(row, n_rows), key=lambda i: abs(rows[i][col]))
        if abs(rows[pivot][col]) <= threshold:
            continue
        rows[row], rows[pivot] = rows[pivot], rows[row]
        pivot_value = rows[row][col]
        min_pivot = min(min_pivot, abs(pivot_value) / scale)
        for i in range(row + 1, n_rows):
            factor = rows[i][col] / pivot_value
            if factor != 0.0:
                for j in range(col, n_cols):
                    rows[i][j] -= factor * rows[row][j]
        row += 1
        rank += 1
    return rank, (min_pivot if rank else 0.0)


def _contract(module: Any) -> dict[str, Any]:
    import numpy as np

    data = np.array(module._M_D3Q19_DATA, dtype=np.float64)
    inverse = np.array(module._M_D3Q19_INV_DATA, dtype=np.float64)
    identity = np.eye(data.shape[0], dtype=np.float64)
    rank, min_pivot = _rank_pivoted(data.tolist())
    return {
        "shape": [int(data.shape[0]), int(data.shape[1])],
        "inverse_shape": [int(inverse.shape[0]), int(inverse.shape[1])],
        "finite": bool(np.all(np.isfinite(data)) and np.all(np.isfinite(inverse))),
        "residual_right_max_abs": float(np.max(np.abs(data @ inverse - identity))),
        "residual_left_max_abs": float(np.max(np.abs(inverse @ data - identity))),
        "rank_pivoted": int(rank),
        "min_pivot_ratio": float(min_pivot),
        "collide_mrt3d_callable": bool(callable(getattr(module, "collide_mrt3d", None))),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", required=True, choices=sorted(ARMS))
    args = parser.parse_args(argv)
    spec = ARMS[args.arm]
    counters: dict[str, dict[str, int]] = {}
    result: dict[str, Any] = {
        "arm": args.arm,
        "mask": {
            "block_np": bool(spec.get("block_np")),
            "block_torch": bool(spec.get("block_torch")),
            "rank_stub": spec.get("rank_stub"),
            "inverse_stub": bool(spec.get("inverse_stub")),
        },
        "import_ok": False,
        "error_type": None,
        "error_message": None,
        "counters": counters,
        "contract": None,
    }

    installed = _install_masks(counters, bool(spec.get("block_np")), bool(spec.get("block_torch")))
    result["masked_entry_points"] = len(installed)

    try:
        result["fallback_witnesses"] = _install_fallback_witnesses(
            counters, bool(spec.get("inverse_stub"))
        )
        if spec.get("rank_stub") is not None:
            result["rank_stub_target"] = _install_rank_stub(counters, int(spec["rank_stub"]))
        module = importlib.import_module(TARGET_MODULE)
    except BaseException as exc:  # noqa: BLE001 - the failure is the measurement
        result["error_type"] = type(exc).__name__
        result["error_message"] = str(exc)[:400]
        result["traceback_tail"] = "".join(traceback.format_exception_only(type(exc), exc))[-400:]
    else:
        result["import_ok"] = True
        result["contract"] = _contract(module)

    json.dump(result, sys.stdout, sort_keys=True)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
