#!/usr/bin/env python3
"""LBM-SPHERE-DRAG — build verdict.json from results.json (zero hand-copy).

Usage::

    python3 benchmarks/LBM-SPHERE-DRAG/make_verdict.py \
        --results runs/LBM-SPHERE-DRAG/results.json \
        --case benchmarks/LBM-SPHERE-DRAG/case.json \
        --out benchmarks/LBM-SPHERE-DRAG/verdict.json \
        --mission-id 30428 --round 1
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", required=True)
    ap.add_argument("--case", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--mission-id", type=int, required=True)
    ap.add_argument("--round", type=int, default=1)
    args = ap.parse_args()

    results = json.loads(Path(args.results).read_text())
    case = json.loads(Path(args.case).read_text())
    tol = float(case["tolerance"]["rel_tol"])

    ref_map = {int(r["re"]): r["value"] for r in case["ref"]}
    ref_out, got_out, err_out, ok_out = {}, {}, {}, {}
    all_ok = True
    for c in results["cases"]:
        re = int(c["Re"])
        ref = ref_map[re]
        got = c["got"]["Cd_MEM_last100"]
        err = abs(got - ref) / abs(ref)
        ok = (not c["diverged"]) and err <= tol
        all_ok = all_ok and ok
        ref_out[f"Cd_Re{re}"] = ref
        got_out[f"Cd_Re{re}"] = got
        err_out[f"Cd_Re{re}"] = round(err, 6)
        ok_out[f"Cd_Re{re}"] = ok

    verdict = "PASS" if all_ok else "FAIL"
    notes = []
    for c in results["cases"]:
        re = int(c["Re"])
        if c["diverged"]:
            notes.append(f"Re={re}: run diverged")
        if not ok_out[f"Cd_Re{re}"]:
            notes.append(
                f"Re={re}: |err|={err_out[f'Cd_Re{re}'] * 100:.2f}% > {tol * 100:.0f}%"
            )
    notes.append(
        "ref 核对: spec 原值 41.52 (Re=10) 为 10 倍小数点错位，核对值 4.151066；"
        "spec 原值 24.0 为 Stokes 极限 (Re->0)，不对应任一案例 Re，弃用。"
        "Schiller-Naumann: Cd=24/Re*(1+0.15*Re^0.687), Clift/Grace/Weber 1978 Ch.2。"
    )
    notes.append(
        "got = Ladd(1994) wet_node MEM（无偏置：solid 节点 post-streaming 种群，"
        "初态精确成对抵消，无 O(1/tau) 自由流背景），末 100 个采样均值（每 10 步一采样）；"
        "域=显式 pad=1.5 (4D)，横向 blockage 25%。"
        "R1 修正 (m30460)：mem_variant standard->wet_node + 显式 pad=1.5。"
    )

    verdict_doc = {
        "mission_id": args.mission_id,
        "round": args.round,
        "verdict": verdict,
        "ref": ref_out,
        "got": got_out,
        "rel_error": err_out,
        "tolerance": {"rel_tol": tol, "quantity": "Cd"},
        "repro_cmd": (
            "PYTHONPATH=src python3 benchmarks/LBM-SPHERE-DRAG/run.py "
            "--Re 10,50,100 --D 40,60,80 --method mem --out runs/LBM-SPHERE-DRAG"
        ),
        "artifacts": [
            "benchmarks/LBM-SPHERE-DRAG/case.json",
            "benchmarks/LBM-SPHERE-DRAG/run.py",
            "benchmarks/LBM-SPHERE-DRAG/make_verdict.py",
            "runs/LBM-SPHERE-DRAG/results.json",
        ]
        + [f"runs/LBM-SPHERE-DRAG/{c['case']}/forces.csv" for c in results["cases"]],
        "notes": " ".join(notes),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(verdict_doc, indent=2, ensure_ascii=False) + "\n")
    print(f"verdict={verdict} -> {out}")
    for k in sorted(err_out):
        print(f"  {k}: got={got_out[k]:.5f} ref={ref_out[k]:.5f} "
              f"err={err_out[k] * 100:+.2f}% ok={ok_out[k]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
