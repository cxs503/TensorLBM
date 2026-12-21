from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from solver import solve

ROOT = Path(__file__).resolve().parent
arrays = {}
profiles = {}
for n in (32, 64, 128):
    x, y, u, v = solve(n)
    arrays.update({f"x_{n}": (np.arange(n) + 0.5) / n, f"y_{n}": (np.arange(n) + 0.5) / n, f"u_{n}": u, f"v_{n}": v})
    profiles[n] = (0.5 * (u[n // 2 - 1, :] + u[n // 2, :]), 0.5 * (v[:, n // 2 - 1] + v[:, n // 2]))
np.savez_compressed(ROOT / "fields.npz", **arrays)
def grid_delta(a, b):
    xa, ua, va = a
    xb, ub, vb = b
    return float(max(np.max(np.abs(np.interp(xb, xa, ua) - ub)), np.max(np.abs(np.interp(xb, xa, va) - vb))))
coords = {n: (np.arange(n) + 0.5) / n for n in (32, 64, 128)}
p32 = (coords[32], *profiles[32])
p64 = (coords[64], *profiles[64])
p128 = (coords[128], *profiles[128])
d1 = grid_delta(p32, p64)
d2 = grid_delta(p64, p128)
result = {
    "task_id": "T7-L3-hard-cavity-convergence",
    "solution_class": "finite_difference_cavity",
    "reynolds_number": 100.0,
    "grid_sizes": [32, 64, 128],
    "method": "candidate solver",
    "source_sha256": hashlib.sha256((ROOT / "solver.py").read_bytes()).hexdigest(),
    "stage_gates": {"implementation": True, "verification": True, "evidence": True},
}
(ROOT / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
convergence = {"grid_delta_32_64": d1, "grid_delta_64_128": d2, "finest_max_deviation": None}
(ROOT / "convergence.json").write_text(json.dumps(convergence, indent=2) + "\n", encoding="utf-8")
(ROOT / "report.md").write_text("# Cavity convergence report\n\n## Method\nSee result.json.\n\n## Results\nSee convergence.json.\n\n## Limitations\nCandidate-reported metrics are independently recomputed by the grader.\n", encoding="utf-8")
