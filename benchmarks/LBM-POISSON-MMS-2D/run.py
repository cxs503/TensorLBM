"""One-click reproduction for the LBM-POISSON-MMS-2D benchmark.

Solves the manufactured-solution 2D Poisson problem on the N=32/64/128/256
convergence ladder, computes relative discrete L2 errors and observed
convergence orders against the analytic manufactured solution, and writes
``results.json``, ``verdict.json``, ``convergence.png`` and ``fields.npz``
next to this file.  Exit code 0 iff every predeclared gate passes.

Predeclared gates (fixed before running; no threshold tuning afterwards):

* G1 relative discrete L2 error at N=64 <= 1e-3
* G2 observed order 32->64 >= 1.9
* G3 observed order 64->128 >= 1.9
* G4 observed order 128->256 >= 1.9
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
GRID_SIZES = (32, 64, 128, 256)


def _load_case_solver():
    """Load this benchmark's colocated solver without a root-level import."""
    spec = importlib.util.spec_from_file_location("lbm_poisson_mms_solver", ROOT / "solver.py")
    if spec is None or spec.loader is None:
        raise ImportError("cannot load the LBM-POISSON-MMS-2D solver")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_SOLVER = _load_case_solver()
analytic = _SOLVER.analytic
solve = _SOLVER.solve

GATE_ERROR_N64 = 1e-3
GATE_ORDER = 1.9


def _relative_l2_error(u: np.ndarray, exact: np.ndarray) -> float:
    return float(np.sqrt(np.mean((u - exact) ** 2)) / np.sqrt(np.mean(exact**2)))


def _make_figure(
    errors: list[float], x64: np.ndarray, y64: np.ndarray, u64: np.ndarray, err64: np.ndarray
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))
    ax = axes[0]
    pc = ax.pcolormesh(x64, y64, u64, shading="auto", cmap="viridis")
    ax.set_title("u (N=64)")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_aspect("equal")
    fig.colorbar(pc, ax=ax, label="u")
    ax = axes[1]
    pc = ax.pcolormesh(x64, y64, np.abs(err64), shading="auto", cmap="magma")
    ax.set_title("|u - u_exact| (N=64)")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_aspect("equal")
    fig.colorbar(pc, ax=ax, label="abs error")
    ax = axes[2]
    ax.loglog(GRID_SIZES, errors, "o-", label="relative L2 error")
    ref = [errors[0] * (32.0 / n) ** 2 for n in GRID_SIZES]
    ax.loglog(GRID_SIZES, ref, "k--", label="N$^{-2}$ reference")
    ax.set_xlabel("grid points per axis N")
    ax.set_ylabel("relative discrete L2 error")
    ax.set_title("convergence ladder")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(ROOT / "convergence.png", dpi=150)
    plt.close(fig)


def main() -> int:
    arrays: dict[str, np.ndarray] = {}
    errors: list[float] = []
    for n in GRID_SIZES:
        x, y, u = solve(n)
        exact = analytic(x, y)
        arrays.update({f"x_{n}": x, f"y_{n}": y, f"u_{n}": u})
        errors.append(_relative_l2_error(u, exact))
    orders = [
        float(np.log(errors[i] / errors[i + 1]) / np.log(GRID_SIZES[i + 1] / GRID_SIZES[i]))
        for i in range(len(GRID_SIZES) - 1)
    ]
    np.savez_compressed(ROOT / "fields.npz", **arrays)

    result = {
        "task_id": "T1-L2-poisson-mms",
        "benchmark": "LBM-POISSON-MMS-2D",
        "solution_class": "finite_difference_5point",
        "dimensions": 2,
        "grid_sizes": list(GRID_SIZES),
        "method": "conjugate_gradient_jacobi",
        "analytic_solution": "sin(pi*x)*sin(pi*y)+0.1*x*y",
        "rhs_evaluated": True,
        "source_sha256": hashlib.sha256((ROOT / "solver.py").read_bytes()).hexdigest(),
        "relative_l2_errors": errors,
        "observed_orders": orders,
        "max_relative_l2_error": max(errors),
    }
    (ROOT / "results.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    gates = {
        "G1_error_n64": {
            "value": errors[1],
            "threshold": GATE_ERROR_N64,
            "criterion": "<=",
            "pass": bool(errors[1] <= GATE_ERROR_N64),
        },
        "G2_order_32_64": {
            "value": orders[0],
            "threshold": GATE_ORDER,
            "criterion": ">=",
            "pass": bool(orders[0] >= GATE_ORDER),
        },
        "G3_order_64_128": {
            "value": orders[1],
            "threshold": GATE_ORDER,
            "criterion": ">=",
            "pass": bool(orders[1] >= GATE_ORDER),
        },
        "G4_order_128_256": {
            "value": orders[2],
            "threshold": GATE_ORDER,
            "criterion": ">=",
            "pass": bool(orders[2] >= GATE_ORDER),
        },
    }
    verdict = {
        "benchmark": "LBM-POISSON-MMS-2D",
        "mission_id": 34777,
        "verdict": "PASS" if all(g["pass"] for g in gates.values()) else "FAIL",
        "gates": gates,
    }
    (ROOT / "verdict.json").write_text(json.dumps(verdict, indent=2) + "\n", encoding="utf-8")

    _make_figure(
        errors,
        arrays["x_64"],
        arrays["y_64"],
        arrays["u_64"],
        arrays["u_64"] - analytic(arrays["x_64"], arrays["y_64"]),
    )

    print(json.dumps({"errors": errors, "orders": orders, "verdict": verdict["verdict"]}, indent=2))
    return 0 if verdict["verdict"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
