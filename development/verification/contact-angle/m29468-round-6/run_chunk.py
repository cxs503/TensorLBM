#!/usr/bin/env python3
"""Chunked driver for the two_impl_contact_angle acceptance sweep.

The pool case runner does the whole 4x3 matrix in one process, which exceeds
the 120 s local short-test budget.  This driver runs ONE angle per invocation
(3 arms), appends the rows to rows.jsonl (resumable), and a final `merge`
step rebuilds summary.json / criteria.json / angles.csv / figures exactly as
run_case.main would (same functions, same payload schema).

Usage:
    python3 run_chunk.py one 90
    python3 run_chunk.py merge
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "benchmarks"))

import torch  # noqa: E402

from case_pool.two_impl_contact_angle.run_case import (  # noqa: E402
    ARMS,
    TwoImplConfig,
    evaluate_gates,
    figures,
    sweep,
    write_csv,
)

OUT = HERE / "runs_r6"
ROWS = OUT / "rows.jsonl"
ANGLES = [60.0, 90.0, 110.0, 135.0]


def done_angles():
    if not ROWS.exists():
        return set()
    out = set()
    for ln in ROWS.read_text().splitlines():
        if ln.strip():
            out.add(float(json.loads(ln)["theta_ref_deg"]))
    return out


def one(angle):
    import time
    torch.set_num_threads(4)
    t0 = time.time()
    rows = sweep(angles=[angle], arms=ARMS, cfg=TwoImplConfig(), max_iter=30000, radius=16.0, quick=False)
    OUT.mkdir(parents=True, exist_ok=True)
    with ROWS.open("a") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    with (OUT / "chunk_times.jsonl").open("a") as fh:
        fh.write(json.dumps({"angle": angle, "wall_time_s": time.time() - t0}) + "\n")
    for r in rows:
        print(f"[sweep] {r['arm']:16s} theta_ref={r['theta_ref_deg']:6.1f}  "
              f"got={r['theta_med_deg']:7.2f}  err={r['err_pct']:+7.2f}%  "
              f"spread={r['estimator_spread_deg']:5.2f} deg", flush=True)
    print(f"[chunk] angle {angle} done; remaining={sorted(set(ANGLES) - done_angles())}")


def merge(solver_rows=None):
    torch.set_num_threads(4)
    rows = [json.loads(ln) for ln in ROWS.read_text().splitlines() if ln.strip()]
    rows.sort(key=lambda r: (r["theta_ref_deg"], ARMS.index(r["arm"])))
    cfg = TwoImplConfig()
    mid = 90.0
    profiles = {f"{r['arm']} @{mid:g}": r["wall_row_psi"] for r in rows
                if abs(r["theta_ref_deg"] - mid) < 1e-9}
    gates = evaluate_gates(rows, solver_rows or None)
    figs = figures(rows, OUT / "figures", solver_rows or None, profiles)
    import time
    payload = {
        "anchor": "XVAL-LBM-TWO-INDEPENDENT-CONTACT-ANGLE-IMPLS",
        "case": "two_impl_contact_angle",
        "generated_by": "benchmarks/case_pool/two_impl_contact_angle/run_case.py (chunked via run_chunk.py)",
        "quick": False,
        "config": {"angles_deg": ANGLES, "arms": list(ARMS), "max_iter": 30000,
                   "radius": 16.0, "interface_width": cfg.interface_width,
                   "surface_tension": cfg.surface_tension, "ny": cfg.ny, "nx": cfg.nx,
                   "dtype": str(cfg.dtype), "threads": 4,
                   "solver": {"enabled": bool(solver_rows), "shape": "64x64",
                              "steps": 2000 if solver_rows else 0}},
        "reference": json.loads((REPO / "benchmarks/case_pool/two_impl_contact_angle/refs.json").read_text())["reference"],
        "rows": rows,
        "solver_arm": solver_rows or [],
        "gates": gates,
        "figures": [str(p.relative_to(OUT)) for p in figs],
        "wall_time_s": 0.0,
    }
    times = [json.loads(ln)["wall_time_s"] for ln in (OUT / "chunk_times.jsonl").read_text().splitlines() if ln.strip()] if (OUT / "chunk_times.jsonl").exists() else []
    payload["wall_time_s"] = sum(times)
    (OUT / "summary.json").write_text(json.dumps(payload, indent=2, sort_keys=True))
    (OUT / "criteria.json").write_text(json.dumps(gates, indent=2, sort_keys=True))
    write_csv(rows, OUT / "angles.csv")
    print(json.dumps({k: v for k, v in gates.items() if k != "G2_accuracy_vs_young"}, indent=2)[:1500])
    print(f"[merge] all_accepted={gates['all_accepted']}  rows={len(rows)}  solver={len(solver_rows or [])}")


if __name__ == "__main__":
    if sys.argv[1] == "one":
        one(float(sys.argv[2]))
    elif sys.argv[1] == "merge":
        sr = None
        if len(sys.argv) > 2 and sys.argv[2] != "-":
            sr = json.loads(Path(sys.argv[2]).read_text())
        merge(sr)
    elif sys.argv[1] == "status":
        print("done:", sorted(done_angles()), "remaining:", sorted(set(ANGLES) - done_angles()))
