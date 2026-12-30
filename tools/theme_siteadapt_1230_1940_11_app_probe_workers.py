"""Spawnable fault-injection workers for the SME FP64 application witness probe."""

from __future__ import annotations

import json


def _run_benchmark_worker(rank, cfg, barrier, q, names, threads, enabled) -> None:
    from benchmarks import sme_f64_gemm_benchmark as benchmark

    benchmark._app_worker(rank, cfg, barrier, q, names, threads, enabled)


def legal_worker(rank, cfg, barrier, q, names, threads, enabled) -> None:
    """Run the unmodified application worker as a positive control."""
    _run_benchmark_worker(rank, cfg, barrier, q, names, threads, enabled)


def fault_worker(rank, cfg, barrier, q, names, threads, enabled) -> None:
    """Stop or poison selected GEMM writes after a declared call number.

    The fault specification is carried in ``cfg.tag`` so the spawnable worker
    needs no test-only parameter in the production benchmark API.
    """
    import torch

    spec = json.loads(cfg.tag)
    original_mm = torch.mm
    state = {"calls": 0}

    def faulty_mm(A, X, out=None, **kwargs):
        state["calls"] += 1
        call = state["calls"]
        target = spec["target"]
        selected = target == "both" or (
            target == "first" and call % 2 == 1
        ) or (
            target == "second" and call % 2 == 0
        )
        if selected and call > int(spec["stop_after"]):
            if spec["mode"] == "nonfinite":
                if out is None:
                    return original_mm(A, X, **kwargs)
                out.fill_(float("nan"))
            return True
        if out is None:
            return original_mm(A, X, **kwargs)
        return original_mm(A, X, out=out, **kwargs)

    torch.mm = faulty_mm
    try:
        _run_benchmark_worker(rank, cfg, barrier, q, names, threads, enabled)
    finally:
        torch.mm = original_mm


def nonfinite_report_worker(rank, cfg, barrier, q, names, threads, enabled) -> None:
    """Return a success-shaped worker record with an explicit false finite flag."""
    q.put({"rank": rank, "finite": False})


def missing_finite_report_worker(rank, cfg, barrier, q, names, threads, enabled) -> None:
    """Return a success-shaped worker record without the required finite flag."""
    q.put({"rank": rank})
