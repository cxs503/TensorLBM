#!/usr/bin/env python3
"""LBM-CYL-RE200-VIVSIM-DOI (R1) — 后处理：verdict.json + 报告图（零手抄）。

从集群跑出的 run JSON / series npz / 场快照 npz 程序化生成：
  1. verdict.json —— 任务规定 schema（mission_id/round/verdict/ref/got/rel_error/
     tolerance/repro_cmd/artifacts/notes），数字全部注入自 run JSON；
  2. 报告图 —— Cd/Cl 时程 vs 参考线、涡量场云图（场快照为本地 x86 可视化跑，
     与集群 4 线程跑位级一致，见 verdict.notes）。

用法（仓根）::

    python3 benchmarks/LBM-CYL-RE200-VIVSIM-DOI/postprocess.py \
        --run runs/vivsim_re200_t4.json \
        --series runs/vivsim_re200_t4.npz \
        --field runs/field_step1200_local.npz \
        --figdir benchmarks/LBM-CYL-RE200-VIVSIM-DOI/figures
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]

# 参考值出处（零手抄）：haimingz/vivsim @ fb84b12 examples/2d/flow_pass_cylinder.py:83-84
# （仓内钉住副本 docs/board_audit/m17747/evidence/oss_flow_pass_cylinder.py:83-84），
# 口径 :197-198。三篇 DOI 平均，平均方式 OSS 未说明（已知局限）。
CD_REF = 1.389
CL_REF = 0.718
TOL = 0.15
MISSION_ID = 32057
ROUND = 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--series", required=True)
    ap.add_argument("--field", default="")
    ap.add_argument("--figdir", default=str(HERE / "figures"))
    ap.add_argument("--repro-cmd", default=(
        "PYTHONPATH=src python3 benchmarks/LBM-CYL-RE200-VIVSIM-DOI/run.py "
        "--D 16 --u 0.1 --threads 4 --out runs/vivsim_re200_t4.json "
        "--series runs/vivsim_re200_t4.npz"
    ))
    a = ap.parse_args()

    run = json.loads(Path(a.run).read_text())
    viv = run["vivsim"]
    got_cd = viv["cd_mean_last_half"]
    got_cl = viv["cl_peak_last_half"]

    finite = math.isfinite(got_cd) and math.isfinite(got_cl)
    if finite:
        rel_cd = abs(got_cd - CD_REF) / abs(CD_REF)
        rel_cl = abs(got_cl - CL_REF) / abs(CL_REF)
        verdict = "PASS" if (rel_cd <= TOL and rel_cl <= TOL) else "FAIL"
    else:
        rel_cd = float("nan")
        rel_cl = float("nan")
        verdict = "FAIL"

    verdict_doc = {
        "mission_id": MISSION_ID,
        "round": ROUND,
        "verdict": verdict,
        "ref": {
            "Cd_mean": CD_REF,
            "Cl_peak": CL_REF,
            "source": "haimingz/vivsim @ fb84b12 examples/2d/flow_pass_cylinder.py:83-84 "
                      "(CD_REF/CL_REF, 'averaged from' 3 DOIs: 10.1016/j.ijmecsci.2024.108961, "
                      "10.1016/j.camwa.2014.05.013, 10.1017/S0022112086003014); "
                      "caliber :197-198 (second half of force record)",
            "verified_against": "docs/board_audit/m17747/evidence/oss_flow_pass_cylinder.py:83-84 "
                                "(仓内钉住 OSS 副本，逐行核对一致，无需修正)",
        },
        "got": {
            "Cd_mean": got_cd,
            "Cl_peak": got_cl,
            "caliber": "cd_mean = mean(cd[TM//2:]), cl_peak = max(|cl[TM//2:]|) (vivsim 口径)",
            "window": viv["window"],
            "steps_done": run["runtime"]["steps_done"],
            "nan_at": run["runtime"]["nan_at"],
        },
        "rel_error": {
            "Cd_mean": rel_cd,
            "Cl_peak": rel_cl,
        },
        "tolerance": {
            "Cd_mean_rel_tol": TOL,
            "Cl_peak_rel_tol": TOL,
        },
        "repro_cmd": a.repro_cmd,
        "artifacts": [
            "runs/vivsim_re200_t4.json",
            "runs/vivsim_re200_t4.npz",
            "runs/vivsim_re200_t4.csv",
            "runs/vivsim_re200.json (32 线程默认跑，NaN@500，honest 记录)",
            "runs/diag_D16_u010_t4.json (集群 4 线程 1200 步诊断，与本地 x86 位级一致)",
            "runs/field_step1200_local.npz (本地 x86 场快照，可视化用)",
        ],
        "notes": "",  # 由调用方按结果填充
    }
    (HERE / "verdict.json").write_text(json.dumps(verdict_doc, indent=2, ensure_ascii=False))
    print(f"[postprocess] verdict={verdict} rel_cd={rel_cd} rel_cl={rel_cl}")

    # ---------------- figures ----------------
    figdir = Path(a.figdir)
    figdir.mkdir(parents=True, exist_ok=True)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    z = np.load(a.series)
    t, cd, cl = z["t"], z["cd"], z["cl"]
    t_phys = t * run["setup"]["u_in"] / run["setup"]["D"]  # 无量纲时间 t*U0/D

    fig, axes = plt.subplots(2, 1, figsize=(8, 7), sharex=True)
    axes[0].plot(t_phys, cd, lw=1.0, color="tab:blue")
    axes[0].axhline(CD_REF, color="tab:red", ls="--", lw=1.2,
                    label=f"CD_REF = {CD_REF} (vivsim DOI refs)")
    axes[0].axhline(CD_REF * (1 + TOL), color="tab:red", ls=":", lw=0.8)
    axes[0].axhline(CD_REF * (1 - TOL), color="tab:red", ls=":", lw=0.8,
                    label="±15% gate")
    axes[0].set_ylabel("Cd(t)")
    axes[0].set_title(
        f"2D cylinder Re=200, D=16, u=0.1, 30D×20D, MRT+sponge "
        f"(4 threads, {run['runtime']['steps_done']} steps)")
    axes[0].legend(loc="upper right", fontsize=8)
    axes[0].grid(alpha=0.3)

    axes[1].plot(t_phys, cl, lw=1.0, color="tab:green")
    axes[1].axhline(CL_REF, color="tab:red", ls="--", lw=1.2,
                    label=f"CL_REF = {CL_REF}")
    axes[1].axhline(-CL_REF, color="tab:red", ls="--", lw=1.2)
    axes[1].axhline(CL_REF * (1 + TOL), color="tab:red", ls=":", lw=0.8)
    axes[1].axhline(-CL_REF * (1 + TOL), color="tab:red", ls=":", lw=0.8,
                    label="±15% gate on |Cl|")
    axes[1].set_ylabel("Cl(t)")
    axes[1].set_xlabel("t·U0/D")
    axes[1].legend(loc="upper right", fontsize=8)
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(figdir / "force_timeseries_vs_ref.png", dpi=140)
    plt.close(fig)

    if a.field and Path(a.field).exists():
        fz = np.load(a.field)
        om = fz["vorticity"]
        step = int(fz["step"])
        fig2, ax = plt.subplots(figsize=(8, 5.5))
        im = ax.pcolormesh(om.T, shading="auto", cmap="RdBu_r",
                           vmin=-float(np.abs(om).max()), vmax=float(np.abs(om).max()))
        ax.add_patch(plt.Circle((10 * 16, 160), 8, fill=False, color="k", lw=1.2))
        ax.set_xlabel("x (lattice)")
        ax.set_ylabel("y (lattice)")
        ax.set_title(f"Vorticity snapshot, step {step} (local x86 viz run, "
                     f"bit-identical to 4-thread cluster run)")
        fig2.colorbar(im, ax=ax, label="ω (lattice units)")
        fig2.tight_layout()
        fig2.savefig(figdir / "vorticity_step1200.png", dpi=140)
        plt.close(fig2)

    print(f"[postprocess] figures -> {figdir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
