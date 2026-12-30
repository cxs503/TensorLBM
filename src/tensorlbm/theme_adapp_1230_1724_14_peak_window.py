"""Conservative peak-memory precheck for SUBOFF differentiable AD windows.

The legacy saved-tensor estimate is sufficient for plain forward graphs but
underestimates checkpointed windows because it omits the fixed backward and
replay workspace.  This module provides a drop-in ``fit_window`` with the same
signature as the legacy example and a peak model calibrated against real
forward/backward profiler measurements.
"""

from __future__ import annotations

import torch


_PLAIN_SAVED_FP32 = {
    ("eager", "split"): 768,
    ("gemm", "split"): 400,
    ("gemm", "packed"): 400,
}


def saved_per_cell(solver: str, form: str, checkpoint: bool) -> int:
    """Return conservative FP32 saved-tensor bytes per cell per step."""
    if checkpoint:
        return 76
    try:
        return _PLAIN_SAVED_FP32[(solver, form)]
    except KeyError as exc:
        raise ValueError(f"unsupported solver/form: {solver!r}/{form!r}") from exc


def peak_window_bytes(
    w: torch.Tensor, solver: str, form: str, window: int, checkpoint: bool
) -> int:
    """Return a conservative byte bound for one real AD forward/backward window.

    Plain graphs retain four population fields plus their saved intermediates.
    Checkpointed graphs retain fewer intermediates but need a larger fixed
    replay/backward workspace: sixteen fields for the eager kernel and twelve
    for GEMM, plus a small per-step replay allowance.  The constants are upper
    bounds from the accompanying real-window peak audit.
    """
    if isinstance(window, bool) or not isinstance(window, int) or window < 1:
        raise ValueError("window must be an integer >= 1")
    cells = w.numel()
    itemsize = w.element_size()
    field_bytes = cells * 19 * itemsize
    if not checkpoint:
        saved_bytes = saved_per_cell(solver, form, False) * cells * window * itemsize // 4
        return 4 * field_bytes + saved_bytes
    fixed_fields = 16 if solver == "eager" else 12
    replay_bytes_per_cell = 80 * itemsize // 4
    return fixed_fields * field_bytes + replay_bytes_per_cell * cells * window


def fit_window(cfg, w: torch.Tensor, solver: str, form: str, window: int, checkpoint: bool, budget: int) -> int:
    """Return the largest legacy-halving window whose peak bound is below budget.

    ``cfg`` is accepted for drop-in compatibility with the legacy example and
    is intentionally unused; the bound depends only on the population weight,
    solver route, window length, and checkpoint mode.
    """
    if isinstance(window, bool) or not isinstance(window, int):
        raise ValueError("window must be an integer")
    while window >= 1:
        if peak_window_bytes(w, solver, form, window, checkpoint) < budget:
            return window
        window //= 2
    return 0
