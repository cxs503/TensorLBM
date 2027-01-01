#!/usr/bin/env python3
"""Generic torch wheel smoke suite (T13).

Smoke-tests a candidate torch wheel before it is used for production runs.
Four item groups:

* import  -- tensorlbm, solver3d (lazy MRT build must not crash at import),
  linalg_safe, and the two GEMM kernel modules;
* linalg  -- ``inverse_f64`` identity residual and ``rank_f64`` on a
  full-rank / rank-deficient 19x19 matrix;
* gemm    -- small-K, SME-FP64 and portable FP64 GEMM routes checked against
  a ``torch.mm`` reference (relative error <= 1e-12).  An unavailable
  optional kernel is recorded as ``skip`` with the reason, so a silent
  fallback to a slower path becomes visible in the result json;
* step    -- one D3Q19 BGK step must conserve total mass (periodic
  streaming + collision mass invariance), and a short run must stay finite
  and bounded.

Every item is recorded with ``status`` in {pass, fail, skip}, a ``detail``
string and ``elapsed_s``.  Fail-closed: any ``fail`` item makes the overall
status ``fail`` and the process exit code 1; a harness error exits 2.
No node is pinned; the current node's batch class is self-classified from
total memory with generic thresholds and written to the result json as
``node_class``.

Usage (container micro smoke):
  PYTHONPATH=src python3 benchmarks/theme-siteadapt-0101-1820-79_wheel_smoke.py \
      --out work/wheel_smoke.json --grid 16 --steps 10
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import re
import sys
import time
from pathlib import Path
from typing import Any, Callable

REPO = Path(__file__).resolve().parents[1]
SRC = REPO / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

SCHEMA = "tensorlbm.siteadapt.t13-wheel-smoke/1"
GEMM_REL_TOL = 1e-12
INV_RESID_TOL = 1e-10
GEMM_SHAPE = (19, 19, 257)
STATUS = ("pass", "fail", "skip")


# ---------------------------------------------------------------------------
# node batch self-classification (generic; no node is ever pinned)
# ---------------------------------------------------------------------------


def _mem_total_bytes(meminfo_text: str) -> int | None:
    match = re.search(r"^MemTotal:\s+(\d+)\s+kB", meminfo_text, re.MULTILINE)
    if match is None:
        return None
    return int(match.group(1)) * 1024


def node_class(
    meminfo_text: str, *, slow_gb: float = 560.0, fast_gb: float = 400.0
) -> str:
    """Classify the current node batch from total memory.

    Generic rule (thresholds are decimal-GB heuristics, not node names):
    total >= ``slow_gb`` -> ``slow``; total >= ``fast_gb`` -> ``fast``;
    anything else or unreadable -> ``unknown``.
    """
    total = _mem_total_bytes(meminfo_text)
    if total is None:
        return "unknown"
    gb = total / 1e9
    if gb >= slow_gb:
        return "slow"
    if gb >= fast_gb:
        return "fast"
    return "unknown"


def _read_meminfo() -> str:
    try:
        return Path("/proc/meminfo").read_text(encoding="ascii")
    except OSError:
        return ""


# ---------------------------------------------------------------------------
# item runner
# ---------------------------------------------------------------------------


def _run_item(name: str, fn: Callable[[], tuple[str, str]]) -> dict[str, Any]:
    t0 = time.perf_counter()
    try:
        status, detail = fn()
        if status not in STATUS:
            status, detail = "fail", f"invalid status {status!r}"
    except Exception as exc:  # fail-closed: never crash the harness
        status, detail = "fail", f"exception: {type(exc).__name__}"
    return {
        "name": name,
        "status": status,
        "detail": str(detail)[:500],
        "elapsed_s": round(time.perf_counter() - t0, 6),
    }


# ---------------------------------------------------------------------------
# import items
# ---------------------------------------------------------------------------


def _import_item(module: str) -> tuple[str, str]:
    import importlib

    importlib.import_module(module)
    return "pass", f"import {module} ok"


# ---------------------------------------------------------------------------
# linalg items
# ---------------------------------------------------------------------------


def _linalg_inverse_item() -> tuple[str, str]:
    import numpy as np

    from tensorlbm.linalg_safe import inverse_f64

    rng = np.random.default_rng(20270101)
    w = rng.standard_normal((19, 19))
    a = w @ w.T + 19.0 * np.eye(19)
    a_inv = inverse_f64(a)
    resid = float(np.abs(a @ a_inv - np.eye(19)).max())
    ok = math.isfinite(resid) and resid <= INV_RESID_TOL
    return ("pass" if ok else "fail"), f"max|A@Ainv-I|={resid:.3e} (tol {INV_RESID_TOL:g})"


def _linalg_rank_item() -> tuple[str, str]:
    import numpy as np

    from tensorlbm.linalg_safe import rank_f64

    rng = np.random.default_rng(7)
    m = rng.standard_normal((19, 19))
    r_full = int(rank_f64(m))
    m_def = m.copy()
    m_def[18] = m_def[17]
    r_def = int(rank_f64(m_def))
    ok = r_full == 19 and r_def == 18
    return (
        "pass" if ok else "fail",
        f"rank(full)={r_full} (want 19), rank(deficient)={r_def} (want 18)",
    )


# ---------------------------------------------------------------------------
# gemm items
# ---------------------------------------------------------------------------


def _gemm_reference() -> tuple[Any, Any, Any]:
    import torch

    g = torch.Generator().manual_seed(20270101)
    k, m, n = GEMM_SHAPE
    a = torch.randn(k, m, generator=g, dtype=torch.float64)
    x = torch.randn(m, n, generator=g, dtype=torch.float64)
    ref = torch.mm(a, x)
    return a, x, ref


def _gemm_relative(out: Any, ref: Any) -> float:
    import torch

    num = float((out - ref).norm())
    den = max(float(ref.norm()), 1e-300)
    return num / den


def _gemm_small_k_item() -> tuple[str, str]:
    import torch

    from tensorlbm.kernels import small_k_gemm as smallk

    a, x, ref = _gemm_reference()
    out = smallk.small_k_mm(a, x)
    if out is None:
        return "skip", "small-K kernel unavailable on this wheel (returned None)"
    rel = _gemm_relative(out, ref)
    ok = math.isfinite(rel) and rel <= GEMM_REL_TOL
    return ("pass" if ok else "fail"), f"rel_err={rel:.3e} (tol {GEMM_REL_TOL:g})"


def _gemm_sme_item() -> tuple[str, str]:
    import torch

    from tensorlbm.kernels import sme_f64_gemm as sme

    if not sme.available():
        return "skip", f"SME FP64 kernel unavailable: {sme.last_error() or 'no build'}"
    a, x, ref = _gemm_reference()
    out = sme.sme_f64_mm(a, x)
    rel = _gemm_relative(out, ref)
    ok = math.isfinite(rel) and rel <= GEMM_REL_TOL
    return ("pass" if ok else "fail"), f"rel_err={rel:.3e} (tol {GEMM_REL_TOL:g})"


def _gemm_portable_item() -> tuple[str, str]:
    import torch

    from tensorlbm.kernels import sme_f64_gemm as sme

    a, x, ref = _gemm_reference()
    out = sme.portable_f64_mm(a, x)
    rel = _gemm_relative(out, ref)
    ok = math.isfinite(rel) and rel <= GEMM_REL_TOL
    return ("pass" if ok else "fail"), f"rel_err={rel:.3e} (tol {GEMM_REL_TOL:g})"


# ---------------------------------------------------------------------------
# single-step items (D3Q19 BGK, periodic)
# ---------------------------------------------------------------------------


def _bgk_init(n: int, seed: int, nu: float = 0.05, u0: tuple[float, float, float] = (0.02, 0.0, 0.0)):
    import torch

    from tensorlbm.d3q19 import equilibrium3d

    rho = torch.ones(n, n, n, dtype=torch.float64)
    ux = torch.full((n, n, n), u0[0], dtype=torch.float64)
    uy = torch.full((n, n, n), u0[1], dtype=torch.float64)
    uz = torch.full((n, n, n), u0[2], dtype=torch.float64)
    feq = equilibrium3d(rho, ux, uy, uz)
    g = torch.Generator().manual_seed(seed)
    p = torch.randn(19, n, n, n, generator=g, dtype=torch.float64)
    p = p - p.mean(dim=0, keepdim=True)  # zero per-cell mass perturbation
    return feq + 1e-6 * p


def _bgk_step(f, nu: float = 0.05):
    import torch

    from tensorlbm.d3q19 import C, equilibrium3d, macroscopic3d

    rho, ux, uy, uz = macroscopic3d(f)
    feq = equilibrium3d(rho, ux, uy, uz)
    omega = 1.0 / (3.0 * nu + 0.5)
    f = f + omega * (feq - f)
    c = C.to(f.device)
    for i in range(f.shape[0]):
        cx, cy, cz = int(c[i, 0]), int(c[i, 1]), int(c[i, 2])
        if cx or cy or cz:
            f[i] = torch.roll(f[i], shifts=(cx, cy, cz), dims=(2, 1, 0))
    return f


def _step_mass_item(grid: int, seed: int) -> tuple[str, str]:
    import torch

    f0 = _bgk_init(grid, seed)
    m0 = float(f0.sum())
    f1 = _bgk_step(f0)
    m1 = float(f1.sum())
    rel = abs(m1 - m0) / max(abs(m0), 1e-300)
    ok = bool(torch.isfinite(f1).all()) and rel <= 1e-12
    return ("pass" if ok else "fail"), f"1-step mass rel change={rel:.3e} (tol 1e-12)"


def _step_bounded_item(grid: int, seed: int, steps: int) -> tuple[str, str]:
    import torch

    from tensorlbm.d3q19 import macroscopic3d

    f = _bgk_init(grid, seed)
    for _ in range(steps):
        f = _bgk_step(f)
    if not bool(torch.isfinite(f).all()):
        return "fail", f"non-finite values after {steps} steps"
    rho, ux, uy, uz = macroscopic3d(f)
    u_max = float(torch.maximum(torch.maximum(ux.abs(), uy.abs()), uz.abs()).max() / rho.max())
    rho_min, rho_max = float(rho.min()), float(rho.max())
    ok = u_max <= 0.5 and 0.5 <= rho_min and rho_max <= 2.0
    return (
        "pass" if ok else "fail",
        f"{steps} steps: max|u|={u_max:.3e}, rho in [{rho_min:.6f}, {rho_max:.6f}]",
    )


# ---------------------------------------------------------------------------
# suite
# ---------------------------------------------------------------------------


def run_suite(
    *,
    grid: int = 16,
    steps: int = 10,
    seed: int = 20270101,
    slow_gb: float = 560.0,
    fast_gb: float = 400.0,
    meminfo_text: str | None = None,
) -> dict[str, Any]:
    """Run all smoke items and return the result dict (no exit code here)."""
    import torch

    if meminfo_text is None:
        meminfo_text = _read_meminfo()
    items = [
        _run_item("import.tensorlbm", lambda: _import_item("tensorlbm")),
        _run_item("import.solver3d", lambda: _import_item("tensorlbm.solver3d")),
        _run_item("import.linalg_safe", lambda: _import_item("tensorlbm.linalg_safe")),
        _run_item(
            "import.kernels.small_k_gemm",
            lambda: _import_item("tensorlbm.kernels.small_k_gemm"),
        ),
        _run_item(
            "import.kernels.sme_f64_gemm",
            lambda: _import_item("tensorlbm.kernels.sme_f64_gemm"),
        ),
        _run_item("linalg.inverse_f64_residual", _linalg_inverse_item),
        _run_item("linalg.rank_f64", _linalg_rank_item),
        _run_item("gemm.small_k_vs_torch", _gemm_small_k_item),
        _run_item("gemm.sme_vs_torch", _gemm_sme_item),
        _run_item("gemm.portable_vs_torch", _gemm_portable_item),
        _run_item("step.bgk_mass_conservation", lambda: _step_mass_item(grid, seed)),
        _run_item(
            "step.bgk_bounded", lambda: _step_bounded_item(grid, seed, steps)
        ),
    ]
    n_pass = sum(1 for it in items if it["status"] == "pass")
    n_fail = sum(1 for it in items if it["status"] == "fail")
    n_skip = sum(1 for it in items if it["status"] == "skip")
    return {
        "schema": SCHEMA,
        "torch_version": torch.__version__,
        "python": platform.python_version(),
        "machine": platform.machine(),
        "node_class": node_class(meminfo_text, slow_gb=slow_gb, fast_gb=fast_gb),
        "grid": grid,
        "steps": steps,
        "seed": seed,
        "items": items,
        "n_pass": n_pass,
        "n_fail": n_fail,
        "n_skip": n_skip,
        "overall": "pass" if n_fail == 0 else "fail",
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, help="result json path")
    parser.add_argument("--grid", type=int, default=16)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--seed", type=int, default=20270101)
    parser.add_argument("--mem-slow-gb", type=float, default=560.0)
    parser.add_argument("--mem-fast-gb", type=float, default=400.0)
    args = parser.parse_args(argv)
    try:
        result = run_suite(
            grid=args.grid,
            steps=args.steps,
            seed=args.seed,
            slow_gb=args.mem_slow_gb,
            fast_gb=args.mem_fast_gb,
        )
    except Exception as exc:
        print(f"wheel-smoke harness error: {type(exc).__name__}", file=sys.stderr)
        return 2
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(
        f"wheel-smoke overall={result['overall']} "
        f"pass={result['n_pass']} fail={result['n_fail']} skip={result['n_skip']} "
        f"node_class={result['node_class']} out={out}"
    )
    return 0 if result["overall"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
