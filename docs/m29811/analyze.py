#!/usr/bin/env python3
"""Academy R1 recompute: lbm-cavity-ghia-re100.

Consumes the raw run outputs (run-<variant>.json, byte-identical copies of the
runner's runs/<tag>.json) and the machine-built Ghia (1982) transcription,
then evaluates the PRE-REGISTERED thresholds (registered 2026-12-03T08:10:00Z,
see metrics.json "thresholds" — verbatim, unmodified).

Writes:
  metrics.json   itemised pass/fail per pre-registered quantity
  curves/*.csv   computed vs reference centreline profiles (# header = source)
  figures/*.png  comparison plots (for the report)

No threshold is read from anywhere else; nothing here may be tuned after the
fact.  Reference values come only from
benchmarks/verified/cavity/re5000/reference/ghia_re5000_reference.json
(machine transcription of the paper's OCR text layer, sha256-pinned).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]  # worktree root
GHIA_JSON = REPO / "benchmarks/verified/cavity/re5000/reference/ghia_re5000_reference.json"

CASE_ID = "lbm-cavity-ghia-re100"
SOURCE_COMMIT = "a471bed839f566e1389ff62f505a07e2fbcca006"  # spec sourceCommit
WORKTREE_HEAD = "2c044cf8af54903b61943f2138f2bb1aa5a1474b"  # actual solver code

# ---------------------------------------------------------------------------
# pre-registered thresholds — VERBATIM from the mission spec (prereg block),
# registeredAt 2026-12-03T08:10:00Z.  DO NOT EDIT.
# ---------------------------------------------------------------------------
PREREG_THRESHOLDS = [
    {
        "unit": "fraction",
        "operator": "<=",
        "quantity": "u_centerline_max_dev = max|u_num-u_Ghia|/U_lid（Table I 17 点）",
        "rationale": "逐工况：W64 与 W128 均 3%。仓内归档 W64 实算 0.83%；3% 与 Academy 已发布案例的 3% 自标一致，且远低于 owner 15% 底线；Ghia 表为 65x65 FVM 解，与 LBM 离散不同，3% 覆盖离散族间系统差。",
        "threshold": 0.03,
    },
    {
        "unit": "fraction",
        "operator": "<=",
        "quantity": "u_min_rel = |u_min_num-u_min_Ghia|/|u_min_Ghia|",
        "rationale": "逐工况：W64 与 W128 均 5%。归档实算 -2.35%；极值点对壁面处理（Zou-He 顶盖 vs Ghia 多网格 FVM）敏感，5% 为极值量预注册容差。",
        "threshold": 0.05,
    },
    {
        "unit": "fraction",
        "operator": "<=",
        "quantity": "v_max_rel = |v_max_num-v_max_Ghia|/|v_max_Ghia|",
        "rationale": "逐工况：W64 与 W128 均 5%。归档实算 +2.57%。",
        "threshold": 0.05,
    },
    {
        "unit": "fraction",
        "operator": "<=",
        "quantity": "u_centerline_max_dev（Re=400 工况）",
        "rationale": "逐工况放宽：Re=400 边界层更薄，Ghia 65x65 表本身欠分辨（文献自述网格敏感性），5% 为预注册放宽值并须如实报告。",
        "threshold": 0.05,
    },
    {
        "unit": "fraction",
        "operator": "<=",
        "quantity": "u_min_rel（Re=400 工况）",
        "rationale": "同上，极值量再放宽至 8%，理由=参考表自身欠分辨。",
        "threshold": 0.08,
    },
]
PREREG_REGISTERED_AT = "2026-12-03T08:10:00Z"

VARIANTS = ["A_re100_W64", "A_re100_W128", "A_re400_W64"]


def load_ghia(re: int) -> dict:
    d = json.loads(GHIA_JSON.read_text())
    key = str(int(re))
    return {
        "re": float(re),
        "y": np.asarray(d["coords"]["u_y"], dtype=float),
        "u": np.asarray(d["u_columns"][key], dtype=float),
        "x": np.asarray(d["coords"]["v_x"], dtype=float),
        "v": np.asarray(d["v_columns"][key], dtype=float),
        "source": d["source"],
        "table": d["table"],
        "provenance": d["provenance"],
    }


def evaluate(variant: str, run: dict, ghia: dict) -> list[dict]:
    """Pre-registered quantities for one variant.  u/v profiles are already
    normalised by U_lid in the runner output."""
    y = np.asarray(run["profile"]["y"], dtype=float)
    u = np.asarray(run["profile"]["u"], dtype=float)
    x = np.asarray(run["profile"]["x"], dtype=float)
    v = np.asarray(run["profile"]["v"], dtype=float)
    re = int(run["spec"]["re"])

    u_at = np.interp(ghia["y"], y, u)
    v_at = np.interp(ghia["x"], x, v)

    u_cl_dev = float(np.abs(u_at - ghia["u"]).max())          # /U_lid already
    u_min_num = float(u.min())
    u_min_ref = float(ghia["u"].min())
    v_max_num = float(v.max())
    v_max_ref = float(ghia["v"].max())
    u_min_rel = abs(u_min_num - u_min_ref) / abs(u_min_ref)
    v_max_rel = abs(v_max_num - v_max_ref) / abs(v_max_ref)
    u_center = float(np.interp(0.5, y, u))
    v_center = float(np.interp(0.5, x, v))
    u_center_ref = float(np.interp(0.5, ghia["y"][::-1], ghia["u"][::-1]))
    v_center_ref = float(np.interp(0.5, ghia["x"][::-1], ghia["v"][::-1]))

    if re == 100:
        thr_cl, thr_umin, thr_vmax = 0.03, 0.05, 0.05
    else:  # Re=400 (pre-registered relaxed values)
        thr_cl, thr_umin, thr_vmax = 0.05, 0.08, None

    rows = []

    def add(quantity, value, ref, rel, op, thr):
        import math
        nan = isinstance(value, float) and math.isnan(value)
        if nan:
            passed = False if thr is not None else None
            rows.append({
                "variant": variant,
                "quantity": quantity,
                "value": None,
                "ref": ref,
                "relError": None,
                "operator": op,
                "threshold": thr,
                "passed": passed,
                "status": "diverged_nan",
            })
            return
        passed = None if thr is None else (value <= thr)
        rows.append({
            "variant": variant,
            "quantity": quantity,
            "value": value,
            "ref": ref,
            "relError": rel,
            "operator": op,
            "threshold": thr,
            "passed": passed,
        })

    add("u_centerline_max_dev", u_cl_dev, None, u_cl_dev, "<=", thr_cl)
    add("u_min_rel", u_min_rel, u_min_ref, u_min_rel, "<=", thr_umin)
    if thr_vmax is not None:
        add("v_max_rel", v_max_rel, v_max_ref, v_max_rel, "<=", thr_vmax)
    # informational anchors from the spec reference list (no pre-registered
    # threshold -> passed=None, reported for the record)
    add("u_center (u(0.5,0.5)/U_lid)", u_center, u_center_ref,
        abs(u_center - u_center_ref) / max(abs(u_center_ref), 1e-12), "info", None)
    add("v_center (v(0.5,0.5)/U_lid)", v_center, v_center_ref,
        abs(v_center - v_center_ref) / max(abs(v_center_ref), 1e-12), "info", None)
    return rows


def main() -> int:
    curves = HERE / "curves"
    figs = HERE / "figures"
    curves.mkdir(exist_ok=True)
    figs.mkdir(exist_ok=True)

    results: list[dict] = []
    runs_meta: dict = {}
    for variant in VARIANTS:
        p = HERE / f"run-{variant}.json"
        if not p.exists():
            print(f"MISSING {p}", file=sys.stderr)
            return 2
        run = json.loads(p.read_text())
        ghia = load_ghia(int(run["spec"]["re"]))
        results.extend(evaluate(variant, run, ghia))
        runs_meta[variant] = {
            "steps": run.get("steps"),
            "elapsed_s": run.get("elapsed_s"),
            "final_resid": run.get("final_resid"),
            "n_nodes": run.get("n_nodes"),
            "tau": run["spec"]["tau"],
            "tool_version": run.get("tool_version"),
        }
        # curves: computed vs reference on the runner's own node coordinates
        y = np.asarray(run["profile"]["y"])
        u = np.asarray(run["profile"]["u"])
        x = np.asarray(run["profile"]["x"])
        v = np.asarray(run["profile"]["v"])
        src = ghia["source"]
        (curves / f"u_centerline_{variant}.csv").write_text(
            f"# computed: TensorLBM D2Q9 MRT, {variant}, worktree HEAD {WORKTREE_HEAD}, "
            f"runner from spec sourceCommit {SOURCE_COMMIT}\n"
            f"# reference: {src}, Table I (u along x/L=0.5), machine transcription "
            f"ghia_re5000_reference.json (OCR sha256 3637ef9e...)\n"
            "y,computed_u_over_Ulid,reference_u_over_Ulid\n"
            + "\n".join(f"{yi:.6f},{ui:.6f},{gi:.6f}"
                        for yi, ui, gi in zip(y, u, np.interp(y, ghia["y"][::-1], ghia["u"][::-1])))
            + "\n")
        (curves / f"v_centerline_{variant}.csv").write_text(
            f"# computed: TensorLBM D2Q9 MRT, {variant}, worktree HEAD {WORKTREE_HEAD}, "
            f"runner from spec sourceCommit {SOURCE_COMMIT}\n"
            f"# reference: {src}, Table II (v along y/L=0.5), machine transcription "
            f"ghia_re5000_reference.json (OCR sha256 3637ef9e...)\n"
            "x,computed_v_over_Ulid,reference_v_over_Ulid\n"
            + "\n".join(f"{xi:.6f},{vi:.6f},{gi:.6f}"
                        for xi, vi, gi in zip(x, v, np.interp(x, ghia["x"][::-1], ghia["v"][::-1])))
            + "\n")

    graded = [r for r in results if r["passed"] is not None]
    passed = all(r["passed"] for r in graded) if graded else False

    metrics = {
        "caseId": CASE_ID,
        "sourceCommit": SOURCE_COMMIT,
        "worktreeHead": WORKTREE_HEAD,
        "commitMatch": False,
        "runAtUTC": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "preregisteredAt": PREREG_REGISTERED_AT,
        "thresholds": PREREG_THRESHOLDS,
        "results": results,
        "runs": runs_meta,
        "passed": passed,
        "notes": (
            "工作树 HEAD(2c044cf8a) != 规格 sourceCommit(a471bed83)：按任务令以工作树 HEAD 的求解器代码为准；"
            "入口 xval/XVAL-LBM-CAVITY/ 在 HEAD 中已不存在，从 a471bed83 原样抽出（仅适配 REPO_ROOT/sys.path 的 parents 索引，求解器零改动）。"
            "计算在集群节点执行（>10min 走 cluster_queue，不指定节点）。"
            "u_center/v_center 两行为规格 references 列表中的信息量，无预注册阈值（passed=null）。"
            "Re=400 工况预注册仅含 u_centerline_max_dev 与 u_min_rel 两项（v_max_rel 未预注册，不评）。"
        ),
    }
    (HERE / "metrics.json").write_text(json.dumps(metrics, indent=1, ensure_ascii=False))
    print(json.dumps({
        "passed": passed,
        "rows": [(r["variant"], r["quantity"], (round(r["value"], 5) if r["value"] is not None else None), r["threshold"], r["passed"]) for r in graded],
    }, indent=1))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
