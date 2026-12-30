"""One-key reproduction: SUBOFF fast path vs production chain 100-step drift.

Runs the fast CPU solver (``python -m tensorlbm.suboff_fast_cpu``, L=20/P=1) and
the production chain (``tensorlbm.autograd_path.differentiable_step`` +
``obstacle_force``) for the same number of steps from the same initial field,
then writes a JSON evidence record with the pre-declared drift metrics:

* final-state max relative difference (threshold 1e-5);
* force-history max relative difference (threshold 1e-5);
* C_T-history max relative difference (threshold 1e-4).

The docstring claim of ``suboff_fast_cpu`` ("~1e-6 after 100 steps, force
~1e-6 relative") is checked against the measured values and reported verbatim
(no threshold is relaxed to make the claim pass).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from tensorlbm.autograd_path import (  # noqa: E402
    InletSpec,
    OutletSpec,
    WallSpec,
    differentiable_step,
    obstacle_force,
)
from tensorlbm.d3q19 import equilibrium3d  # noqa: E402
from tensorlbm.diff_voxelize import (  # noqa: E402
    _SUBOFF_L_FT,
    DIFF_PARAM_NAMES,
    DiffParams,
    suboff_component_sdfs,
)
from tensorlbm.suboff_fast_cpu import (  # noqa: E402
    BASE_MULTS,
    SuboffGrid,
    drag_coefficient,
    fluid_weight_slab,
)

L = 20.0
U_IN, EPS, RE = 0.06, 0.5, 1000.0
STEPS = 100
THRESHOLDS = {"final_state": 1e-5, "force_history": 1e-5, "c_t_history": 1e-4}


class _FixedWeight:
    """Minimal SoftGeometry: the production step only calls ``fluid_weight``."""

    def __init__(self, w: torch.Tensor) -> None:
        self._w = w

    def fluid_weight(self, nz: int, ny: int, nx: int, dtype=None, device=None) -> torch.Tensor:
        assert (nz, ny, nx) == tuple(self._w.shape)
        return self._w


def _production_weight(grid: SuboffGrid) -> torch.Tensor:
    """The production SDF -> weight mapping (fixed-weight path of the SUBOFF geometry)."""
    params = DiffParams.from_values(
        BASE_MULTS, requires_grad=False, device="cpu", dtype=torch.float32
    )
    phi = suboff_component_sdfs(
        grid=grid, params=params, smooth_k=0.01, device="cpu", dtype=torch.float32
    )["hull"]
    ratio = phi / (float(_SUBOFF_L_FT) / float(grid.length)) / EPS
    w = torch.sigmoid(ratio)
    return torch.where(
        ratio > 30.0, torch.ones_like(w), torch.where(ratio < -30.0, torch.zeros_like(w), w)
    )


def _initial_field(grid: SuboffGrid, w: torch.Tensor) -> torch.Tensor:
    """Production uniform field (the default ``--init uniform``)."""
    nz, ny, nx = grid.nz, grid.ny, grid.nx
    shape = (nz, ny, nx)
    rho, zero = torch.full(shape, 1.0), torch.zeros(shape)
    return equilibrium3d(rho, torch.full(shape, U_IN), zero, zero)


def _reference(grid: SuboffGrid, w: torch.Tensor, steps: int) -> tuple[np.ndarray, np.ndarray]:
    """Production chain: ``steps`` x (differentiable_step + obstacle_force)."""
    soft = _FixedWeight(w)
    inlet = InletSpec(ux=U_IN, uy=0.0, uz=0.0, rho0=1.0, method="equilibrium")
    outlet, walls = OutletSpec(method="copy"), WallSpec(method="free-slip")
    f = _initial_field(grid, w)
    tau = 0.5 + 3.0 * U_IN * grid.L / RE
    hist = []
    with torch.no_grad():
        for _ in range(steps):
            f, probe = differentiable_step(
                f, tau, None, return_probe=True, inlet=inlet, outlet=outlet, walls=walls, soft=soft
            )
            hist.append(obstacle_force(probe, 1.0 - w).tolist())
    return f.detach().numpy(), np.array(hist)


def _run_fast(tmp: Path, steps: int) -> tuple[dict, np.ndarray, np.ndarray]:
    """``python -m tensorlbm.suboff_fast_cpu`` in a subprocess."""
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO / "src") + os.pathsep + env.get("PYTHONPATH", "")
    f_file, fx_file = str(tmp / "f_fast.npy"), str(tmp / "fx_fast.txt")
    cmd = [
        sys.executable,
        "-m",
        "tensorlbm.suboff_fast_cpu",
        "--L",
        str(L),
        "--P",
        "1",
        "--threads",
        "2",
        "--pin",
        "none",
        "--steps",
        str(steps),
        "--log-every",
        "1",
        "--dump-final",
        f_file,
        "--fx-file",
        fx_file,
        "--init",
        "uniform",
        "--tag",
        "drift-verify",
    ]
    r = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=900)
    if r.returncode != 0:
        raise RuntimeError(f"fast path failed rc={r.returncode}: {r.stderr[-2000:]}")
    sres = [json.loads(line[5:]) for line in r.stdout.splitlines() if line.startswith("SRES ")]
    assert len(sres) == 1 and r.stdout.rstrip().endswith("SDONE"), r.stdout[-2000:]
    return sres[0], np.load(f_file), np.loadtxt(fx_file, ndmin=2)


def _rel(a: np.ndarray, b: np.ndarray) -> float:
    """Max relative difference (denominator = max abs of the reference)."""
    denom = float(np.abs(b).max())
    if denom == 0.0:
        return float("nan")
    return float(np.abs(a - b).max() / denom)


def main() -> int:
    torch.set_num_threads(2)
    grid = SuboffGrid.big(L)
    w = fluid_weight_slab(grid, BASE_MULTS, EPS)[0]
    w_full = _production_weight(grid).numpy()
    assert np.array_equal(w, w_full), "slab weight must be the full-grid slice"

    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory() as td:
        rec, f_fast, fx_fast = _run_fast(Path(td), STEPS)
    t_fast = time.perf_counter() - t0

    t0 = time.perf_counter()
    f_ref, fx_ref = _reference(grid, torch.from_numpy(w), STEPS)
    t_ref = time.perf_counter() - t0

    # C_T history from the force history (drag_coefficient on the x-force).
    r_over_l = float(rec["r_over_l"])
    ct_fast = np.array([drag_coefficient(fx, r_over_l, L, U_IN) for fx in fx_fast[:, 1]])
    ct_ref = np.array([drag_coefficient(fx, r_over_l, L, U_IN) for fx in fx_ref[:, 0]])

    metrics = {
        "final_state": _rel(f_fast, f_ref),
        "force_history": _rel(fx_fast[:, 1:], fx_ref),
        "c_t_history": _rel(ct_fast, ct_ref),
    }
    passes = {k: (v <= THRESHOLDS[k]) for k, v in metrics.items()}

    # Docstring claim check: "~1e-6 after 100 steps, force ~1e-6 relative".
    doc_claim = {
        "stated": "~1e-6 after 100 steps, force ~1e-6 relative",
        "measured_final_state": metrics["final_state"],
        "measured_force": metrics["force_history"],
        "within_1e-6": metrics["final_state"] <= 1e-6 and metrics["force_history"] <= 1e-6,
    }

    # Save the full histories for the comparison plot (zero-hand-copy: programmatic).
    hist_out = REPO / "docs" / "theme_siteadapt_1230_0927_87_drift_verify_hist.json"
    hist_out.parent.mkdir(parents=True, exist_ok=True)
    hist_out.write_text(
        json.dumps(
            {
                "schema": "tensorlbm.siteadapt.1230-0927-87.drift_verify_hist.v1",
                "steps": STEPS,
                "fx_fast": fx_fast[:, 1].tolist(),
                "fx_ref": fx_ref[:, 0].tolist(),
                "ct_fast": ct_fast.tolist(),
                "ct_ref": ct_ref.tolist(),
            },
            indent=2,
        )
        + "\n"
    )

    evidence = {
        "schema": "tensorlbm.siteadapt.1230-0927-87.drift_verify.v1",
        "case": {
            "L": L,
            "grid": [grid.nz, grid.ny, grid.nx],
            "u_in": U_IN,
            "re": RE,
            "eps": EPS,
            "steps": STEPS,
            "P": 1,
            "init": "uniform",
            "r_over_l": r_over_l,
        },
        "thresholds": THRESHOLDS,
        "metrics": metrics,
        "passes": passes,
        "all_pass": all(passes.values()),
        "docstring_claim": doc_claim,
        "timing_s": {"fast_path": round(t_fast, 2), "production_chain": round(t_ref, 2)},
        "finite": bool(rec["finite"]),
    }
    out = REPO / "docs" / "theme_siteadapt_1230_0927_87_drift_verify.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(evidence, indent=2) + "\n")
    print(json.dumps(evidence, indent=2))
    return 0 if all(pass_ for pass_ in passes.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
