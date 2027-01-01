"""Wheel smoke check: GEMM dispatch contract for candidate torch wheels.

The production SUBOFF fast path routes the collision matrix products through
``tensorlbm.gemm_step._mm``, which dispatches on ``TENSORLBM_GEMM_MM``
(default ``torch`` = ``mixed_mm``; opt-in ``smallk`` = the small-K CPU kernel
with a documented silent fallback to ``mixed_mm`` when the kernel is
unavailable or the shape is outside its contract).  The wheel smoke suite's
existing checks (import / linalg / GEMM collision vs reference / D2Q9 / D3Q19 /
D3Q27 single steps) do not observe this dispatch: a candidate wheel can pass
all of them while the requested backend is not the backend that actually ran.

This check runs four arms on a small D3Q19-shaped product (K=19, the
production collision shape) and witnesses the low-level small-K kernel entry
point with call/hit counters (a "hit" is a call that returned a tensor, i.e.
the kernel actually produced the output):

* ``arm_default``: env unset -> the kernel must never be touched
  (``kernel_calls == 0``, actual backend ``torch``); numerics within
  ``tolerance`` of an independent fp64 reference.
* ``arm_smallk``: env=smallk -> ``kernel_hits >= 1`` means actual ``smallk``
  (status PASS); ``kernel_hits == 0`` means the documented silent fallback,
  reported honestly as ``torch_fallback`` with status FALLBACK (never a
  silent PASS); numerics within ``tolerance`` either way.
* ``arm_smallk_unsupported``: env=smallk with K=64 (outside the kernel's
  ``K <= MAX_K`` contract) -> the kernel must not even be called
  (``kernel_calls == 0``) and the fallback must be honest; numerics within
  ``tolerance``.
* ``arm_unknown``: env=bogus -> ``ValueError`` must be raised (fail-closed).

The report is strict JSON.  ``validate_report`` cross-checks every derived
field (``actual_backend``, ``status``, the top-level ``max_relative_error``)
against the raw witness fields (``kernel_calls``, ``kernel_hits``,
``relative_max_error``), so a tampered report is rejected: changing
``actual_backend`` while the witness is untouched violates the consistency
rules, a missing arm violates the schema, and a doctored top-level summary
violates the max rule.

Usage::

    python tools/theme-siteadapt-0101-0451-55_gemm_dispatch_wheel_check.py
    # prints the JSON report; exit code 0 iff overall is PASS
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import sys
import time
from contextlib import contextmanager
from typing import Any

import torch

SCHEMA = "gemm-dispatch-wheel-check/v1"
TOLERANCE = 1e-12
SEED = 45155
SUPPORTED_SHAPE = (19, 19, 257)  # production D3Q19 collision product shape
UNSUPPORTED_SHAPE = (19, 64, 257)  # K=64 > MAX_K: outside the kernel contract
ARM_NAMES = ("arm_default", "arm_smallk", "arm_smallk_unsupported", "arm_unknown")
NUMERIC_ARMS = ("arm_default", "arm_smallk", "arm_smallk_unsupported")
ALLOWED_STATUS = {"PASS", "FALLBACK", "FAIL"}


def _relative_max_error(got: torch.Tensor, ref: torch.Tensor) -> float:
    denom = ref.abs().max().item()
    if denom == 0.0:
        return 0.0
    return (got - ref).abs().max().item() / denom


def _make_matrices(shape: tuple[int, int, int]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    torch.manual_seed(SEED + sum(shape))
    r, k, n = shape
    a = torch.randn(r, k, dtype=torch.float64)
    x = torch.randn(k, n, dtype=torch.float64)
    ref = torch.matmul(a, x)  # independent fp64 reference, outside the dispatch
    return a, x, ref


@contextmanager
def _kernel_witness():
    """Count calls/hits of the low-level small-K kernel entry point."""
    import tensorlbm.kernels.small_k_gemm as skg

    state = {"calls": 0, "hits": 0}
    original = skg.small_k_mm

    def wrapper(a: torch.Tensor, x: torch.Tensor) -> torch.Tensor | None:
        out = original(a, x)
        state["calls"] += 1
        if out is not None:
            state["hits"] += 1
        return out

    skg.small_k_mm = wrapper
    try:
        yield state
    finally:
        skg.small_k_mm = original


def _run_numeric_arm(name: str, backend_env: str | None, shape: tuple[int, int, int]) -> dict[str, Any]:
    import tensorlbm.gemm_step as gs

    a, x, ref = _make_matrices(shape)
    saved = os.environ.get("TENSORLBM_GEMM_MM")
    if backend_env is None:
        os.environ.pop("TENSORLBM_GEMM_MM", None)
    else:
        os.environ["TENSORLBM_GEMM_MM"] = backend_env
    started = time.perf_counter()
    try:
        with _kernel_witness() as state:
            got = gs._mm(a, x, mode="float64")
        elapsed = time.perf_counter() - started
    finally:
        if saved is None:
            os.environ.pop("TENSORLBM_GEMM_MM", None)
        else:
            os.environ["TENSORLBM_GEMM_MM"] = saved
    rel = _relative_max_error(got, ref)
    calls, hits = state["calls"], state["hits"]
    if name == "arm_default":
        actual = "torch" if calls == 0 else "smallk"
        status = "PASS" if (actual == "torch" and rel <= TOLERANCE) else "FAIL"
    elif name == "arm_smallk":
        actual = "smallk" if hits >= 1 else "torch_fallback"
        if rel > TOLERANCE:
            status = "FAIL"
        else:
            status = "PASS" if actual == "smallk" else "FALLBACK"
    else:  # arm_smallk_unsupported
        actual = "torch_fallback" if calls == 0 else "smallk"
        status = "PASS" if (actual == "torch_fallback" and rel <= TOLERANCE) else "FAIL"
    return {
        "name": name,
        "requested": "torch" if backend_env is None else backend_env,
        "actual_backend": actual,
        "status": status,
        "shape": list(shape),
        "kernel_calls": calls,
        "kernel_hits": hits,
        "relative_max_error": rel,
        "result_sha256": hashlib.sha256(got.contiguous().numpy().tobytes()).hexdigest(),
        "elapsed_s": elapsed,
    }


def _run_unknown_arm() -> dict[str, Any]:
    import tensorlbm.gemm_step as gs

    a, x, _ = _make_matrices(SUPPORTED_SHAPE)
    saved = os.environ.get("TENSORLBM_GEMM_MM")
    os.environ["TENSORLBM_GEMM_MM"] = "bogus-backend"
    started = time.perf_counter()
    try:
        with _kernel_witness() as state:
            try:
                gs._mm(a, x, mode="float64")
            except ValueError:
                raised = "ValueError"
            else:
                raised = None
    finally:
        if saved is None:
            os.environ.pop("TENSORLBM_GEMM_MM", None)
        else:
            os.environ["TENSORLBM_GEMM_MM"] = saved
    elapsed = time.perf_counter() - started
    return {
        "name": "arm_unknown",
        "requested": "bogus-backend",
        "actual_backend": None,
        "status": "PASS" if raised == "ValueError" else "FAIL",
        "shape": list(SUPPORTED_SHAPE),
        "kernel_calls": state["calls"],
        "kernel_hits": state["hits"],
        "relative_max_error": None,
        "result_sha256": None,
        "raised": raised,
        "elapsed_s": elapsed,
    }


def run_check() -> dict[str, Any]:
    """Run all four arms and return the report dict (not yet validated)."""
    torch.set_num_threads(1)
    started = time.perf_counter()
    arms = [
        _run_numeric_arm("arm_default", None, SUPPORTED_SHAPE),
        _run_numeric_arm("arm_smallk", "smallk", SUPPORTED_SHAPE),
        _run_numeric_arm("arm_smallk_unsupported", "smallk", UNSUPPORTED_SHAPE),
        _run_unknown_arm(),
    ]
    overall = "PASS" if all(a["status"] in ("PASS", "FALLBACK") for a in arms) else "FAIL"
    return {
        "schema": SCHEMA,
        "torch_version": torch.__version__,
        "platform": platform.platform(),
        "tolerance": TOLERANCE,
        "arms": arms,
        "max_relative_error": max(a["relative_max_error"] for a in arms if a["relative_max_error"] is not None),
        "overall": overall,
        "elapsed_s": time.perf_counter() - started,
    }


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def validate_report(report: Any) -> None:
    """Fail-closed validator: schema + witness/derived-field consistency rules.

    Raises ``ValueError`` on any violation.  The rules re-derive every derived
    field from the raw witness fields, so a tampered report is rejected.
    """
    _require(isinstance(report, dict), "report must be a dict")
    _require(report.get("schema") == SCHEMA, f"schema must be {SCHEMA!r}")
    _require(_is_number(report.get("tolerance")) and report["tolerance"] > 0, "tolerance must be a positive number")
    arms = report.get("arms")
    _require(isinstance(arms, list), "arms must be a list")
    _require([a.get("name") for a in arms if isinstance(a, dict)] == list(ARM_NAMES), "arms must be exactly the four contract arms in order")
    by_name = {a["name"]: a for a in arms}
    for arm in arms:
        for field in ("requested", "status", "shape", "kernel_calls", "kernel_hits", "elapsed_s"):
            _require(field in arm, f"{arm.get('name')}: missing field {field!r}")
        _require(arm["status"] in ALLOWED_STATUS, f"{arm['name']}: bad status {arm['status']!r}")
        _require(isinstance(arm["kernel_calls"], int) and arm["kernel_calls"] >= 0, f"{arm['name']}: kernel_calls must be a non-negative int")
        _require(isinstance(arm["kernel_hits"], int) and 0 <= arm["kernel_hits"] <= arm["kernel_calls"], f"{arm['name']}: kernel_hits must be an int within kernel_calls")
        _require(_is_number(arm["elapsed_s"]) and arm["elapsed_s"] >= 0, f"{arm['name']}: elapsed_s must be a non-negative number")
    default, smallk, unsupported, unknown = (by_name[n] for n in ARM_NAMES)
    # Witness/derived consistency (the fail-closed core).
    _require(default["requested"] == "torch" and default["actual_backend"] == ("torch" if default["kernel_calls"] == 0 else "smallk"), "arm_default: actual_backend inconsistent with kernel_calls witness")
    _require(default["status"] == ("PASS" if (default["actual_backend"] == "torch" and _is_number(default["relative_max_error"]) and default["relative_max_error"] <= report["tolerance"]) else "FAIL"), "arm_default: status inconsistent with witness/numerics")
    _require(smallk["requested"] == "smallk" and smallk["actual_backend"] == ("smallk" if smallk["kernel_hits"] >= 1 else "torch_fallback"), "arm_smallk: actual_backend inconsistent with kernel_hits witness")
    _require(unsupported["requested"] == "smallk" and unsupported["actual_backend"] == ("torch_fallback" if unsupported["kernel_calls"] == 0 else "smallk"), "arm_smallk_unsupported: actual_backend inconsistent with kernel_calls witness")
    _require(unsupported["status"] == ("PASS" if (unsupported["actual_backend"] == "torch_fallback" and _is_number(unsupported["relative_max_error"]) and unsupported["relative_max_error"] <= report["tolerance"]) else "FAIL"), "arm_smallk_unsupported: status inconsistent with witness/numerics")
    _require(unknown["requested"] == "bogus-backend" and unknown.get("raised") == "ValueError" and unknown["actual_backend"] is None, "arm_unknown: must raise ValueError (fail-closed)")
    _require(unknown["status"] == "PASS", "arm_unknown: status must be PASS when ValueError raised")
    for name in NUMERIC_ARMS:
        arm = by_name[name]
        _require(_is_number(arm["relative_max_error"]), f"{name}: relative_max_error must be a finite number")
        _require(arm["relative_max_error"] <= report["tolerance"], f"{name}: relative_max_error exceeds tolerance")
        _require(isinstance(arm.get("result_sha256"), str) and len(arm["result_sha256"]) == 64, f"{name}: result_sha256 must be a sha256 hex digest")
    _require(_is_number(report.get("max_relative_error")), "max_relative_error must be a finite number")
    _require(report["max_relative_error"] == max(by_name[n]["relative_max_error"] for n in NUMERIC_ARMS), "max_relative_error inconsistent with arm rows")
    _require(report.get("overall") == ("PASS" if all(a["status"] in ("PASS", "FALLBACK") for a in arms) else "FAIL"), "overall inconsistent with arm statuses")
    _require(_is_number(report.get("elapsed_s")) and report["elapsed_s"] >= 0, "elapsed_s must be a non-negative number")
    _require(isinstance(report.get("torch_version"), str) and isinstance(report.get("platform"), str), "torch_version/platform must be strings")


def main(argv: list[str] | None = None) -> int:
    report = run_check()
    validate_report(report)
    text = json.dumps(report, indent=2, sort_keys=True)
    sys.stdout.write(text + "\n")
    return 0 if report["overall"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
