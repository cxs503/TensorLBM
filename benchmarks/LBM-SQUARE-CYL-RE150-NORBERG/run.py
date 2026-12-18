#!/usr/bin/env python3
"""LBM-SQUARE-CYL-RE150-NORBERG — 方柱绕流 Re=150 涡脱落（Cd + St 对标）。

benchmark 专项验证单（mission m33167, round 1）。

复用策略（不另起炉灶）：
- 求解/边界/测力/测频全链直接复用已验证案例
  ``benchmarks/verified/square_cylinder/run.py::run_case``（D2Q9 MRT +
  far_field_bc_2d + 10D sponge + Ladd 测力 + FFT 测 St，2026-09-29 在
  Re=100 双网格上对 2D 自由流数值簇验证通过）。
- 本脚本只做三件事：
  1) 把任务规格（case.json）映射为 run_case 参数（--periods→steps、
     --blockage→domain_y）；
  2) 固定 8 线程 CPU 口径（torch.set_num_threads）；
  3) 落盘 results.json（零手抄源，供 make_verdict.py 程序化生成 verdict）。

参考值（VERIFIED_TABLE 级，钉扎机审，见 case.json:reference_audit）：
- Cd = 1.41（arXiv 2411.03124v4 Table 1, Re=150, alpha=0, Present 列；
  Sohankar 1.41 / Yoon 1.40 交叉核对）
- St = 0.159（同表 Present 列；Sohankar 0.162）
容差：Cd rel_tol 0.10，St rel_tol 0.08。

用法（一键复现）：
    PYTHONPATH=src python3 benchmarks/LBM-SQUARE-CYL-RE150-NORBERG/run.py \
        --D 16 --re 150 --u-in 0.05 --periods 20 --blockage 20 \
        --out runs/lbm_square_cyl_re150_norberg
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "benchmarks"))
sys.path.insert(0, str(REPO / "benchmarks" / "verified" / "square_cylinder"))

import torch  # noqa: E402
from run import run_case  # noqa: E402  (benchmarks/verified/square_cylinder/run.py)

# 参考值与容差：唯一来源 = case.json（任务规格，已对照钉扎机审参考核对一致）。
CASE = json.loads((HERE / "case.json").read_text())
REF = {r["quantity"]: r["value"] for r in CASE["ref"]}
TOL = CASE["tolerance"]["per_quantity"]


def main() -> None:
    ap = argparse.ArgumentParser(
        description="square cylinder Re=150 vortex shedding (Norberg anchor)"
    )
    ap.add_argument("--D", type=int, default=16)
    ap.add_argument("--re", type=float, default=150.0)
    ap.add_argument("--u-in", type=float, default=0.05)
    ap.add_argument("--st-seed", type=float, default=0.16)
    ap.add_argument(
        "--periods",
        type=float,
        default=20.0,
        help="shedding periods to simulate; steps = periods / (st_seed*u_in/D)",
    )
    ap.add_argument(
        "--blockage",
        type=float,
        default=20.0,
        help="cross-stream height in D (20 -> blockage 1/20 = 5%%)",
    )
    ap.add_argument("--domain-x", type=float, default=40.0)
    ap.add_argument("--sponge-d", type=float, default=10.0)
    ap.add_argument("--warmup-frac", type=float, default=0.45)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--steps", type=int, default=None, help="override --periods")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--compile-mode", default="eager", choices=["eager", "default"])
    ap.add_argument("--out", default="runs/lbm_square_cyl_re150_norberg")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    device = torch.device(args.device)

    # 周期 → 步数：一个 St_seed 周期 = 1/(st_seed*u_in/D) 步
    period_steps = 1.0 / (args.st_seed * args.u_in / args.D)
    steps = args.steps if args.steps else int(round(args.periods * period_steps))

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    res = run_case(
        args.D,
        args.re,
        args.u_in,
        steps,
        device,
        compile_mode=args.compile_mode,
        warmup_frac=args.warmup_frac,
        out_path=str(out / f"case_D{args.D}.json"),
        series_path=str(out / f"series_D{args.D}.npz"),
        field_dump_path=str(out / f"field_D{args.D}.npz"),
        domain_x_d=args.domain_x,
        domain_y_d=args.blockage,
        sponge_d=args.sponge_d,
        st_seed=args.st_seed,
        ref_cd=REF["Cd"],
        ref_st=REF["St"],
    )
    wall = time.time() - t0

    # 逐量对照（零手抄：全部来自 run_case 返回的测量值）
    got_cd, got_st = res["cd"], res["st"]
    rel_cd = abs(got_cd - REF["Cd"]) / abs(REF["Cd"])
    rel_st = abs(got_st - REF["St"]) / abs(REF["St"]) if got_st is not None else None
    results = {
        "case_code": CASE["code"],
        "mission_id": 33167,
        "round": 1,
        "params": {
            **CASE["params"],
            "steps_effective": steps,
            "period_steps": period_steps,
            "domain_x_d": args.domain_x,
            "domain_y_d": args.blockage,
            "sponge_d": args.sponge_d,
            "warmup_frac": args.warmup_frac,
            "st_seed": args.st_seed,
            "threads": args.threads,
            "device": args.device,
            "compile_mode": args.compile_mode,
        },
        "ref": REF,
        "got": {"Cd": got_cd, "St": got_st, "st_crossing": res.get("st_crossing")},
        "rel_error": {"Cd": rel_cd, "St": rel_st},
        "tolerance": TOL,
        "within_tol": {
            "Cd": rel_cd <= TOL["Cd"],
            "St": (rel_st <= TOL["St"]) if rel_st is not None else False,
        },
        "verdict": "PASS"
        if (rel_cd <= TOL["Cd"] and rel_st is not None and rel_st <= TOL["St"])
        else "FAIL",
        "finite": res.get("finite", False),
        "elapsed_s": round(wall, 1),
        "solver_result": res,
    }
    (out / "results.json").write_text(json.dumps(results, indent=2))
    print(
        f"[LBM-SQUARE-CYL-RE150-NORBERG] Cd={got_cd:.4f} (ref {REF['Cd']}, rel {rel_cd:.4f}, "
        f"tol {TOL['Cd']}) St={got_st} (ref {REF['St']}, rel {rel_st}, tol {TOL['St']}) "
        f"-> {results['verdict']}  ({wall:.0f}s)",
        flush=True,
    )


if __name__ == "__main__":
    main()
