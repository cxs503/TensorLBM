#!/usr/bin/env python3
"""Run the G7 production-solver arm (CAC2D, wall_phi_policy=wall_order) for the
four predeclared angles and write solver_rows.json next to the chunk rows.

One invocation per angle keeps each call inside the local short-test budget;
the final merge (run_chunk.py merge solver_rows.json) folds the rows into
summary.json and re-evaluates all gates.
"""
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "src"))

import torch  # noqa: E402

from tensorlbm.wetting.ladder import contact_two_impl  # noqa: E402

OUT = HERE / "runs_r6"
ANGLES = [60.0, 90.0, 110.0, 135.0]


def main():
    torch.set_num_threads(4)
    rows = []
    for th in ANGLES:
        t0 = time.time()
        s = contact_two_impl(th, "dirichlet", shape=(64, 64), radius=12.0, steps=2000)
        s["wall_time_s"] = time.time() - t0
        rows.append(s)
        print(f"[solver] theta_ref={th:6.1f}  psi_w={s['psi_wall_from_angle']:+.5f}  "
              f"got={s.get('theta_measured_deg', float('nan')):7.2f}  "
              f"err={s.get('err_pct', float('nan')):+7.2f}%  wall={s['wall_time_s']:.1f}s", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "solver_rows.json").write_text(json.dumps(rows, indent=2, sort_keys=True))
    print(f"[solver] wrote {OUT / 'solver_rows.json'}")


if __name__ == "__main__":
    main()
