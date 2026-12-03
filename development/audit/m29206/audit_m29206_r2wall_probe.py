"""Audit probe m29206: convergence trajectory of the R2 kernel wall arms at H=46.

Re-runs the two R2-kernel arms of scripts/xval_phasefield_mcmp_poiseuille_r2.py
arm D with a step ladder to test whether the 4000-step values are converged.
Writes runs/audit_m29206_r2wall_probe/results.json.
"""
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))
from tensorlbm.phasefield.soy_two_phase import SOYConfig, SOYTwoPhase  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "runs" / "audit_m29206_r2wall_probe"
OUT.mkdir(parents=True, exist_ok=True)

SIGMA, XI, GX = 0.01, 4.0, 1e-5
ny = 48
h = 0.5 * (ny - 2)


def run(legacy: bool, steps: int) -> dict:
    cfg = SOYConfig(ny=ny, nx=2, sigma=SIGMA, xi=XI, tau_a=1.0, tau_g=0.8,
                    Gx=GX, legacy_walls=legacy)
    s = SOYTwoPhase(cfg)
    s.set_planar(interface_y=1.0 + h)
    t0 = time.time()
    for _ in range(steps):
        s.step()
    res = s.poiseuille_error(s.layered_reference())
    return {"legacy_walls": legacy, "steps": steps, "l2_rel": res["l2_rel"],
            "linf_rel": res["linf_rel"], "u_max_sim": res["u_max_sim"],
            "u_max_ana": res["u_max_ana"], "wall_seconds": time.time() - t0}


def main() -> None:
    torch.set_num_threads(4)
    out = {"config": {"ny": ny, "H": ny - 2, "sigma": SIGMA, "xi": XI, "Gx": GX},
          "trajectory": []}
    for legacy in (True, False):
        for steps in (1000, 2000, 4000, 8000, 16000):
            r = run(legacy, steps)
            out["trajectory"].append(r)
            print(json.dumps(r), flush=True)
            (OUT / "results.json").write_text(json.dumps(out, indent=2))
    print("wrote", OUT / "results.json")


if __name__ == "__main__":
    main()
