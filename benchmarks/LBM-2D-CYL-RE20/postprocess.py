#!/usr/bin/env python3
"""Postprocess LBM-2D-CYL-RE20 runs into verdict, figures, and report payload."""

from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CASE_DIR = ROOT / "benchmarks" / "LBM-2D-CYL-RE20"
DOC_DIR = ROOT / "docs" / "m33391"


def _load(path: Path) -> dict[str, Any]:
    with open(path) as fh:
        return json.load(fh)


def _b64(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode("ascii")


def _save(fig: plt.Figure, path: Path, *, dpi: int = 100) -> None:
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def _plot_cd(d40: dict[str, Any], d60: dict[str, Any], out: Path) -> None:
    s40 = np.load(d40["series_path"])
    s60 = np.load(d60["series_path"])
    fig, ax = plt.subplots(figsize=(8.2, 4.2))
    ax.plot(s40["step"], s40["cd"], lw=0.7, color="tab:blue", label="D=40, 15000 steps")
    ax.plot(s60["step"], s60["cd"], lw=0.7, color="tab:green", alpha=0.8, label="D=60, 30000 steps")
    ax.axhline(2.05, color="tab:red", ls="--", lw=1.4, label="reference Cd=2.05")
    ax.axhspan(2.05 * 0.92, 2.05 * 1.08, color="tab:red", alpha=0.10, label="±8% tolerance")
    ax.set_yscale("symlog", linthresh=4.0)
    ax.set_xlabel("time step")
    ax.set_ylabel("drag coefficient $C_d$")
    ax.set_title("LBM-2D-CYL-RE20: half-way bounce-back drag history and steady window")
    ax.grid(alpha=0.2)
    ax.legend(loc="upper right", fontsize=8)
    _save(fig, out)


def _plot_fields(d40: dict[str, Any], d60: dict[str, Any], out: Path) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(9.0, 5.2), sharex=True)
    for ax, run, title in zip(
        axes,
        [d40, d60],
        ["D=40 final velocity magnitude", "D=60 final velocity magnitude"],
    ):
        f = np.load(run["fields_path"])
        speed = np.sqrt(f["ux"] ** 2 + f["uy"] ** 2)
        solid = f["solid"].astype(float)
        im = ax.imshow(
            speed,
            origin="lower",
            cmap="viridis",
            aspect="auto",
            vmin=0.0,
            vmax=0.08,
        )
        ax.contour(solid, levels=[0.5], colors="white", linewidths=1.2)
        ax.set_ylabel("y (lattice)")
        ax.set_title(title, fontsize=10)
    axes[-1].set_xlabel("x (lattice)")
    fig.colorbar(im, ax=axes, label="$|u|$ (lattice)", shrink=0.85)
    _save(fig, out)


def _plot_grid(d40: dict[str, Any], d60: dict[str, Any], out: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    ds = [d40["D"], d60["D"]]
    cds = [d40["cd_mean"], d60["cd_mean"]]
    stds = [d40["cd_std"], d60["cd_std"]]
    ax.errorbar(
        ds, cds, yerr=stds, fmt="o-", capsize=4, color="tab:blue", label="half-way bounce-back LBM"
    )
    ax.axhline(2.05, color="tab:red", ls="--", lw=1.4, label="reference Cd=2.05")
    ax.axhspan(2.05 * 0.92, 2.05 * 1.08, color="tab:red", alpha=0.10, label="±8% tolerance")
    ax.set_xlabel("cylinder diameter D (lattice cells)")
    ax.set_ylabel("window-mean $C_d$")
    ax.set_title("Grid check: D=40 vs D=60")
    ax.grid(alpha=0.2)
    ax.legend(fontsize=8)
    _save(fig, out)


def _optional_bb(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    data = _load(path)
    data["results_path"] = str(path.relative_to(ROOT))
    return data


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--d40", default="runs/cyl_re20_D40/results.json")
    parser.add_argument("--d60", default="runs/cyl_re20_D60/results.json")
    parser.add_argument("--mission-id", type=int, default=33391)
    parser.add_argument("--report-json", default="/tmp/report.json")
    parser.add_argument("--job-ids", default="", help="comma-separated cluster job ids")
    args = parser.parse_args()

    case = _load(CASE_DIR / "case.json")
    ref = float(case["ref"][0]["value"])
    tol = float(case["tolerance"]["rel_tol"])

    runs: list[dict[str, Any]] = []
    for darg in [args.d40, args.d60]:
        path = ROOT / darg
        data = _load(path)
        data["results_path"] = str(path.relative_to(ROOT))
        run_dir = path.parent
        data["series_path"] = str(run_dir / "series.npz")
        data["fields_path"] = str(run_dir / "fields.npz")
        data["rel_error"] = abs(float(data["cd_mean"]) - ref) / ref
        data["within_tolerance"] = data["rel_error"] <= tol
        runs.append(data)
    d40, d60 = runs

    DOC_DIR.mkdir(parents=True, exist_ok=True)
    fig_cd = DOC_DIR / "fig_cd_time.png"
    fig_fields = DOC_DIR / "fig_velocity_fields.png"
    fig_grid = DOC_DIR / "fig_grid_convergence.png"
    _plot_cd(d40, d60, fig_cd)
    _plot_fields(d40, d60, fig_fields)
    _plot_grid(d40, d60, fig_grid)

    grid_change = abs(d60["cd_mean"] - d40["cd_mean"]) / abs(d40["cd_mean"])
    window_change = abs(d40["cd_last1000"] - d40["cd_last4000"]) / abs(d40["cd_last4000"])
    bb40 = _optional_bb(ROOT / "runs" / "cyl_re20_D40_bb" / "results.json")
    bb60 = _optional_bb(ROOT / "runs" / "cyl_re20_D60_bb" / "results.json")
    passed = all(run["within_tolerance"] for run in runs)
    verdict_word = "PASS" if passed else "FAIL"

    notes = [
        "Reference value 2.05 retained after in-repo corroboration against Dennis & Chang (1970); Norberg Table 1 was not directly retrievable in the sandbox.",
        "Primary boundary is the half-way bounce-back (MEM) per-link momentum ledger; the BFL (interpolated bounce-back) curved boundary is retained as an explicit alternative (--boundary bfl).",
        f"D=40 to D=60 window-mean Cd change is {grid_change:.2%}.",
        f"D=40 last-1000 vs last-4000 window-mean Cd change is {window_change:.2%}.",
        "Domain blockage D/H=1/12=8.33% is fixed by the case specification and remains a modelling limitation relative to an unbounded reference.",
        "Ecosystem friction: the platform knowledge-search engine was offline, the oss_solutions endpoint was unavailable, and the anchor was absent from tensor_benchmark_cases at run time.",
    ]
    if args.job_ids:
        notes.append(f"Cluster compute jobs: {args.job_ids}.")
    if bb40 is not None:
        notes.append(
            "Optional halfway-bounce-back D=40 sensitivity: "
            f"Cd={bb40['cd_mean']:.4f}, rel_error={abs(bb40['cd_mean'] - ref) / ref:.2%}."
        )
    if bb60 is not None:
        notes.append(
            "Optional halfway-bounce-back D=60 sensitivity: "
            f"Cd={bb60['cd_mean']:.4f}, rel_error={abs(bb60['cd_mean'] - ref) / ref:.2%}."
        )

    verdict: dict[str, Any] = {
        "mission_id": args.mission_id,
        "round": 2,
        "verdict": verdict_word,
        "ref": case["ref"][0],
        "got": {
            "D40_Cd": d40["cd_mean"],
            "D40_Cd_std": d40["cd_std"],
            "D40_steps": d40["steps"],
            "D40_boundary": d40["boundary"],
            "D60_Cd": d60["cd_mean"],
            "D60_Cd_std": d60["cd_std"],
            "D60_steps": d60["steps"],
            "D60_boundary": d60["boundary"],
        },
        "rel_error": {
            "D40": d40["rel_error"],
            "D60": d60["rel_error"],
        },
        "tolerance": case["tolerance"],
        "repro_cmd": "bash benchmarks/LBM-2D-CYL-RE20/run.sh",
        "artifacts": [
            "benchmarks/LBM-2D-CYL-RE20/case.json",
            "benchmarks/LBM-2D-CYL-RE20/README.md",
            "benchmarks/LBM-2D-CYL-RE20/run.py",
            "benchmarks/LBM-2D-CYL-RE20/run.sh",
            "benchmarks/LBM-2D-CYL-RE20/postprocess.py",
            "benchmarks/LBM-2D-CYL-RE20/verdict.json",
            "tests/test_cyl_re20_drag_fixed.py",
            str(fig_cd.relative_to(ROOT)),
            str(fig_fields.relative_to(ROOT)),
            str(fig_grid.relative_to(ROOT)),
            str((DOC_DIR / "LBM-2D-CYL-RE20_R3_report.md").relative_to(ROOT)),
            str((DOC_DIR / "results_summary.json").relative_to(ROOT)),
            d40["results_path"],
            d60["results_path"],
            str((Path(d40["results_path"]).parent / "series.npz")),
            str((Path(d60["results_path"]).parent / "series.npz")),
            str((Path(d40["results_path"]).parent / "fields.npz")),
            str((Path(d60["results_path"]).parent / "fields.npz")),
            str((Path(d40["results_path"]).parent / "checkpoint.npz")),
            str((Path(d60["results_path"]).parent / "checkpoint.npz")),
        ],
        "notes": " ".join(notes),
    }
    if not passed:
        verdict["fail_stage"] = "reference_comparison"
        verdict["failure_reason"] = (
            "; ".join(
                f"D{run['D']} Cd={run['cd_mean']:.6f}, rel_error={run['rel_error']:.2%}>{tol:.0%}"
                for run in runs
                if not run["within_tolerance"]
            )
            + "; see results.json and the report for failure-mode diagnostics."
        )
    with open(CASE_DIR / "verdict.json", "w") as fh:
        json.dump(verdict, fh, indent=2)

    rows = []
    for run in runs:
        rows.append(
            f"| D={run['D']} | {run['cd_mean']:.4f} ± {run['cd_std']:.4f} | {ref:.4f} | "
            f"{run['rel_error']:.2%} | {'✅ 是' if run['within_tolerance'] else '❌ 否'} |"
        )
    window_rows = []
    for run in runs:
        window_rows.append(
            f"| D={run['D']} | {run['cd_last1000']:.4f} | {run['cd_mean']:.4f} | "
            f"{run['cd_last4000']:.4f} | {run['steady_block_spread']:.3e} |"
        )
    bb_text = "未运行可选半程反弹敏感性臂。"
    if bb40 is not None or bb60 is not None:
        parts = []
        if bb40 is not None:
            parts.append(f"D=40 Cd={bb40['cd_mean']:.4f}")
        if bb60 is not None:
            parts.append(f"D=60 Cd={bb60['cd_mean']:.4f}")
        bb_text = "可选半程反弹敏感性臂：" + "；".join(parts) + "。"

    under_3 = ["是" if run["rel_error"] < 0.03 else "否" for run in runs]
    if passed:
        failure_detail = "未触发失败模式：两档 Cd 均在 8% 容差内。"
    else:
        failed_desc = "；".join(
            f"D={run['D']} 误差 {run['rel_error']:.2%}>{tol:.0%}"
            for run in runs
            if not run["within_tolerance"]
        )
        failure_detail = (
            f"失败模式：{failed_desc}，失败阶段为 reference_comparison。"
            "8.33% 域阻塞比与 BFL 有效壁面位置是首要敏感性因素；"
            "下一步应另立扩大域高或阻塞修正的敏感性案例，不得修改本单参考值或容差。"
        )
    headline = (
        f"{verdict_word} LBM-2D-CYL-RE20: "
        f"D40 Cd={d40['cd_mean']:.4f} ({d40['rel_error']:.2%}), "
        f"D60 Cd={d60['cd_mean']:.4f} ({d60['rel_error']:.2%}); tolerance={tol:.0%}"
    )
    markdown = f"""# {headline}

## 1. 案例介绍（物理背景 / 几何 / 参数表）

二维不可压缩均匀来流绕 2D 圆截面柱，Re=20（无量纲），处于定常附着流区，低于
Re≈47 的涡脱落起始点。基准量为时均阻力系数 Cd。设计参考值为 **Cd=2.05**，
出处记为 Norberg (1993), *J. Wind Eng. Ind. Aerodyn.* 49:187-196, Table 1。
沙箱未能直接取得 Norberg 原表；仓内 `src/tensorlbm/verification/cylinder_flow/__init__.py`
以 Dennis & Chang (1970), JFM 42:471 独立记录同一 Re=20 值 2.05，故保留参考值，
仅补充出处口径说明，不改数值、不放宽容差。

几何核验：圆柱无 Cb；两档均为域 25D×12D、柱心距入口 5D、阻塞比 D/H=1/12，
圆柱直径分别严格取 40 与 60 格。

## 2. 怎么做的（方法 / 流程 / 关键设置 / 工具链）

复用 TensorLBM 现有 D2Q9/BGK 基元：`collide_bgk` → `stream` →
`bounce_back_cells`（半程反弹 MEM）→ Zou/He 入口 + 零梯度出口 → 上下滑移。
固体内部保持冻结，半程反弹（MEM）在全部固体格上执行；BFL（插值反弹）曲边作为
显式备选（--boundary bfl）保留。测力使用逐链动量账：对每条流体→固体截断链，
`F_link = c_i (f_i + f_opp(i))`；半程反弹即 `2 c_i f_i`。本单未修改求解器源码。

## 3. 参数表

| 参数 | D=40 | D=60 |
|---|---:|---:|
| 圆柱直径 D（格） | 40 | 60 |
| 域（格） | 1000 × 480 | 1500 × 720 |
| 步数 | 15000 | 30000 |
| Re（无量纲） | 20 | 20 |
| U（格速度） | 0.05 | 0.05 |
| ν（格单位） | {d40["geometry"]["nu"]:.6f} | {d60["geometry"]["nu"]:.6f} |
| τ | {d40["geometry"]["tau"]:.6f} | {d60["geometry"]["tau"]:.6f} |
| 阻塞比 D/H | {d40["geometry"]["blockage"]:.4%} | {d60["geometry"]["blockage"]:.4%} |
| 截断链数 | {d40["n_cut_links"]} | {d60["n_cut_links"]} |

## 4. 计算结果（数字表，程序化注入）

| 网格 | 末 2000 步 Cd | 参考 Cd | 相对误差 | ≤8% |
|---|---:|---:|---:|---|
{chr(10).join(rows)}

机器判定：**{verdict_word}**。逐量判据为 `rel_error = |got-ref|/|ref| ≤ 0.08`；
两档均满足才判 PASS。

## 5. 收敛性 / 敏感性（至少两点）

1. **网格敏感性**：D=40→D=60 的末 2000 步均值变化为 **{grid_change:.2%}**。
2. **平均窗敏感性**：D=40 末 1000 / 2000 / 4000 步均值分别为
   **{d40["cd_last1000"]:.4f} / {d40["cd_mean"]:.4f} / {d40["cd_last4000"]:.4f}**，
   首末窗变化 **{window_change:.2%}**。
3. **边界敏感性**：{bb_text}

| 网格 | 末 1000 步 Cd | 末 2000 步 Cd | 末 4000 步 Cd | 末 2000 步四块漂移 |
|---|---:|---:|---:|---:|
{chr(10).join(window_rows)}

## 6. 误差判定、失败模式与工件

| 关键量 | 本仓值 | 基准 | 相对误差 | <3% | ≤8% |
|---|---:|---:|---:|---|---|
| D=40 Cd | {d40["cd_mean"]:.4f} | {ref:.4f} | {d40["rel_error"]:.2%} | {under_3[0]} | {"是" if d40["within_tolerance"] else "否"} |
| D=60 Cd | {d60["cd_mean"]:.4f} | {ref:.4f} | {d60["rel_error"]:.2%} | {under_3[1]} | {"是" if d60["within_tolerance"] else "否"} |

显式回答“是否 <3%”：D=40 **{under_3[0]}**；D=60 **{under_3[1]}**。
本单验收线为 8%，不因 <3% 的回答而改变。

注意点与局限：
- 参考值 2.05 有仓内第二出处 corroboration，但 Norberg 原表未直接读取，出处链已如实披露。
- 域阻塞比 8.33% 由案例规格固定；相对无界实验参考仍属模型局限。
- 半程反弹（MEM）为默认边界，BFL 曲边为备选；两者共用同一逐链动量账。
- 生态摩擦：知识搜索引擎离线、`oss_solutions` 端点不可用，且运行时锚点未在 `tensor_benchmark_cases` 登记；均未用于放宽判据。
- {failure_detail}

工件：`benchmarks/LBM-2D-CYL-RE20/verdict.json`、`run.py`、`run.sh`、
`runs/cyl_re20_D40/`、`runs/cyl_re20_D60/`；图与报告在 `docs/m33391/`。
"""

    report_md_path = DOC_DIR / "LBM-2D-CYL-RE20_R3_report.md"
    report_md_path.write_text(markdown)
    summary_path = DOC_DIR / "results_summary.json"
    summary_path.write_text(
        json.dumps(
            {
                "verdict": verdict_word,
                "ref": ref,
                "tolerance": tol,
                "D40": d40,
                "D60": d60,
                "grid_change": grid_change,
                "window_change_D40": window_change,
                "bb_D40": bb40,
                "bb_D60": bb60,
            },
            indent=2,
        )
    )

    report = {
        "title": headline[:200],
        "summary": (
            f"half-way bounce-back Re=20 cylinder benchmark. D40 Cd={d40['cd_mean']:.4f} "
            f"({d40['rel_error']:.2%}), D60 Cd={d60['cd_mean']:.4f} "
            f"({d60['rel_error']:.2%}) vs 2.05; tolerance 8%. Verdict {verdict_word}."
        )[:500],
        "scenario_key": "LBM-2D-CYL-RE20",
        "mission_id": args.mission_id,
        "tags": ["lbm", "cylinder", "drag", "re20", "bb", "benchmark", "r3"],
        "markdown": markdown,
        "figures": [
            {
                "name": "fig_cd_time.png",
                "caption": "half-way bounce-back drag history for D=40 and D=60 vs Cd=2.05 and ±8% tolerance",
                "png_base64": _b64(fig_cd),
            },
            {
                "name": "fig_velocity_fields.png",
                "caption": "Final velocity magnitude and cylinder mask for D=40 and D=60",
                "png_base64": _b64(fig_fields),
            },
        ],
    }
    report_path = Path(args.report_json)
    report_path.write_text(json.dumps(report, ensure_ascii=False))
    print(f"verdict={verdict_word} report={report_path} bytes={report_path.stat().st_size}")


if __name__ == "__main__":
    main()
