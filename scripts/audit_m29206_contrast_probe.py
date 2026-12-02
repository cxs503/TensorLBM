"""Audit probe m29206: viscosity-contrast arm (nu_low:nu_up = 3:1) at the test
grid (ny=34, 4000 steps) and the largest ladder grid (ny=66, 6000 steps), to
check the mission's claimed 1.52% contrast error. Writes
runs/audit_m29206_contrast_probe/results.json.
"""
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tensorlbm.phasefield.soy_two_phase import SOYConfig, SOYTwoPhase  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs" / "audit_m29206_contrast_probe"
OUT.mkdir(parents=True, exist_ok=True)

SIGMA, XI, GX = 0.01, 4.0, 1e-5


def run(ny: int, steps: int) -> dict:
    cfg = SOYConfig(ny=ny, nx=2, sigma=SIGMA, xi=XI, tau_a=0.8, tau_b=1.4,
                    tau_g=0.8, Gx=GX)
    s = SOYTwoPhase(cfg)
    s.set_planar(interface_y=1.0 + 0.5 * (ny - 2))
    t0 = time.time()
    for _ in range(steps):
        s.step()
    ref = s.layered_reference()
    res = s.poiseuille_error(ref)
    return {"ny": ny, "H": ny - 2, "steps": steps, "l2_rel": res["l2_rel"],
            "linf_rel": res["linf_rel"], "u_max_sim": res["u_max_sim"],
            "u_max_ana": res["u_max_ana"], "wall_seconds": time.time() - t0}


def main() -> None:
    torch.set_num_threads(4)
    out = {"config": {"sigma": SIGMA, "xi": XI, "Gx": GX,
                      "tau_a": 0.8, "tau_b": 1.4, "contrast": "3:1"},
          "runs": []}
    for ny, steps in ((34, 4000), (66, 6000)):
        r = run(ny, steps)
        out["runs"].append(r)
        print(json.dumps(r), flush=True)
        (OUT / "results.json").write_text(json.dumps(out, indent=2))
    print("wrote", OUT / "results.json")


if __name__ == "__main__":
    main()
