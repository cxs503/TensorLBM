from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from solver import analytic, solve

ROOT = Path(__file__).resolve().parent
arrays = {}
errors = []
for n in (32, 64):
    x, y, u = solve(n)
    exact = analytic(x, y)
    error = float(np.sqrt(np.mean((u - exact) ** 2)) / np.sqrt(np.mean(exact**2)))
    arrays.update({f"x_{n}": x, f"y_{n}": y, f"u_{n}": u})
    errors.append(error)
order = float(np.log(errors[0] / errors[1]) / np.log(2.0))
np.savez_compressed(ROOT / "fields.npz", **arrays)
result = {
    "task_id": "T1-L2-poisson-mms",
    "solution_class": "finite_difference_5point",
    "dimensions": 2,
    "grid_sizes": [32, 64],
    "method": "conjugate_gradient",
    "analytic_solution": "sin(pi*x)*sin(pi*y)+0.1*x*y",
    "rhs_evaluated": True,
    "source_sha256": hashlib.sha256((ROOT / "solver.py").read_bytes()).hexdigest(),
    "relative_l2_errors": errors,
    "observed_orders": [order],
    "max_relative_l2_error": max(errors),
}
(ROOT / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
print(json.dumps(result, indent=2))
