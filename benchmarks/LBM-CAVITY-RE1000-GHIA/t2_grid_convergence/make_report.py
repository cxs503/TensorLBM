#!/usr/bin/env python3
"""Build the six-section T2 report with every result injected from JSON."""
from __future__ import annotations

import base64
import io
import json
import shutil
from pathlib import Path

from PIL import Image, ImageOps

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
FINAL_JSON = HERE / "data/t2_grid_convergence.json"
DOC_DIR = REPO / "docs/m33497"


def figure_directory() -> Path:
    """Prefer newly generated figures, otherwise use the frozen docs copy."""
    local = HERE / "figures"
    return local if local.is_dir() else DOC_DIR / "figures"


def f(value: float, digits: int = 6) -> str:
    return f"{float(value):.{digits}f}"


def pct(value: float, digits: int = 3) -> str:
    return f"{float(value):.{digits}f}%"


def yn(value: bool) -> str:
    return "是" if bool(value) else "否"


def make_montage(final: dict) -> tuple[bytes, str]:
    """One compact PNG containing field maps and reference curves for the API."""
    fig_dir = figure_directory()
    names = ["centreline_u.png", "centreline_v.png", "velocity_magnitude_grids.png", "error_convergence.png"]
    thumbs = []
    for name in names:
        image = Image.open(fig_dir / name).convert("RGB")
        image.thumbnail((760, 520), Image.Resampling.LANCZOS)
        thumbs.append(ImageOps.pad(image, (760, 520), method=Image.Resampling.LANCZOS,
                                   color="white"))
    canvas = Image.new("RGB", (1520, 1040), "white")
    for i, image in enumerate(thumbs):
        canvas.paste(image, ((i % 2) * 760, (i // 2) * 520))
    canvas = canvas.quantize(colors=128, method=Image.Quantize.MEDIANCUT)
    buffer = io.BytesIO()
    canvas.save(buffer, format="PNG", optimize=True)
    payload = buffer.getvalue()
    # The reports endpoint has a conservative 250 KB whole-payload limit.
    if len(payload) > 120_000:
        canvas = canvas.resize((1140, 780), Image.Resampling.LANCZOS).quantize(colors=96)
        buffer = io.BytesIO()
        canvas.save(buffer, format="PNG", optimize=True)
        payload = buffer.getvalue()
    return payload, "T2 三档网格冻结结果：u/v 中线文献比较、场量云图与误差收敛。"


def main() -> None:
    final = json.loads(FINAL_JSON.read_text(encoding="utf-8"))
    grids = final["grids"]
    acc = final["acceptance"]
    conv = final["grid_convergence"]
    jobs_path = HERE / "data/cluster_jobs.json"
    jobs = json.loads(jobs_path.read_text(encoding="utf-8")) if jobs_path.exists() else {"jobs": {}}

    DOC_DIR.mkdir(parents=True, exist_ok=True)
    fig_dir = figure_directory()
    if fig_dir.resolve() != (DOC_DIR / "figures").resolve():
        shutil.copytree(fig_dir, DOC_DIR / "figures", dirs_exist_ok=True)
    (DOC_DIR / "evidence").mkdir(parents=True, exist_ok=True)
    shutil.copy2(jobs_path, DOC_DIR / "evidence/cluster_jobs.json")

    lines: list[str] = []
    lines.append("# W95 科研任务 T2：LBM 方腔 Re=1000 三档网格独立收敛")
    lines.append("")
    lines.append("**任务号：** 33497")
    lines.append(f"**最终判定：** **{acc['verdict']}**")
    lines.append(f"**求解器源码提交：** `{final['runner']['solver_source_commit']}`")
    lines.append(f"**run.py SHA-256（最终归档版）：** `{final['runner']['sha256']}`")
    executed_hashes = final["runner"].get("executed_runner_sha256", [])
    if executed_hashes and final["runner"]["sha256"] not in executed_hashes:
        lines.append(f"**集群执行版 run.py SHA-256：** `{', '.join(executed_hashes)}`")
        lines.append("")
        lines.append("归档版仅增加分析溯源/中点单调性报告字段并移除未使用导入/变量；数值求解与边界代码未改动。")
    lines.append("")
    lines.append("## 1. 案例介绍")
    lines.append("")
    lines.append("二维单位正方形盖驱动方腔，顶盖以物理速度 \(U_{lid}=1\) 运动，底/左/右为无滑移固定壁，雷诺数 \(Re=1000\)。采用 D2Q9 正则化 BGK 碰撞、固定壁半步反弹格式与 Zou/He 移动盖边界。外部锚为 Ghia, Ghia & Shin (1982), *J. Comput. Phys.* 48:385–412, Table II 的 Re=1000 中线速度表。")
    lines.append("")
    lines.append("| 项目 | 设置 |")
    lines.append("|---|---|")
    lines.append("| 几何 | 单位正方形，顶盖驱动 |")
    lines.append("| 网格 | 65²、129²、257² |")
    lines.append("| 碰撞 | 正则化 BGK |")
    lines.append("| 边界 | 固定壁半步反弹；顶盖 Zou/He |")
    lines.append("| 物理雷诺数 | 1000 |")
    lines.append("| 稳态残差阈 | < 1e-4 |")
    lines.append("| u-RMSE 阈 | < 5% \(U_{lid}\) |")
    lines.append("| 最大偏差阈 | < 5% \(U_{lid}\) |")
    lines.append("")
    lines.append("## 2. 方法、流程与工具链")
    lines.append("")
    lines.append("三档网格分别通过 TensorPlatform 计算队列递交到集群执行；每个作业使用单线程 CPU 以保证可复现。网格加密按 65²→129²→257²。求解器沿用仓库已验收的 `benchmarks/LBM-CAVITY-RE1000-GHIA/run.py`，本任务的 `benchmarks/LBM-CAVITY-RE1000-GHIA/t2_grid_convergence/run.py` 负责原始数组保存、独立复算、判据与冻结图。")
    lines.append("")
    lines.append("独立复算只读取每档 `profiles.npz` 中的原始 `y/x/u_cl/v_cl` 数组，用 NumPy 将物理中线插值到 Ghia 的 17 个站位，重新计算中点值、u/v RMSE、最大绝对偏差和相对误差；不读取旧报告的判据数字。坐标映射与边界条件使用同一套 `cavity_wall_planes` 墙平面配方。")
    lines.append("")
    lines.append("| 网格 | 集群作业 | 最少步数 | 硬上限 | 实际步数 | 墙钟时间 [s] | 最终残差 | 收敛 |")
    lines.append("|---:|---|---:|---:|---:|---:|---:|---|")
    for rec in grids:
        lines.append(f"| {rec['nx']}² | {jobs['jobs'].get('nx'+str(rec['nx']), 'n/a')} | {rec['requested_steps']} | {rec['max_steps']} | {rec['actual_steps']} | {f(rec['elapsed_s'], 1)} | {float(rec['last_resid']):.3e} | {yn(rec['converged'])} |")
    lines.append("")
    lines.append("## 3. 计算结果")
    lines.append("")
    lines.append("所有下表数字均由 `data/t2_grid_convergence.json` 程序化注入。RMSE 与最大偏差以 \(U_{lid}\) 归一；中点相对误差以文献值绝对值为分母。")
    lines.append("")
    lines.append("| 网格 | u(0.5,0.5) | u 中点相对误差 | v(0.5,0.5) | v 中点相对误差 | u-RMSE | v-RMSE | max-u | max-v | max 总体 |")
    lines.append("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for rec in grids:
        m = rec["metrics"]
        lines.append(f"| {rec['nx']}² | {f(m['u_mid'])} | {pct(m['u_mid_rel_error_pct'])} | {f(m['v_mid'])} | {pct(m['v_mid_rel_error_pct'])} | {pct(m['u_rmse_pct_of_Ulid'])} | {pct(m['v_rmse_pct_of_Ulid'])} | {pct(m['max_abs_dev_u_pct_of_Ulid'])} | {pct(m['max_abs_dev_v_pct_of_Ulid'])} | {pct(m['max_abs_dev_overall_pct_of_Ulid'])} |")
    lines.append("")
    max_recompute_diff = max(max(rec["independent_recompute_diff_vs_runner"].values()) for rec in grids)
    lines.append(f"独立复算与求解器原始度量的最大绝对差为 `{max_recompute_diff:.3e}`；三档复算一致性检查为 `{yn(acc['checks']['independent_recompute_match'])}`。")
    lines.append("")
    lines.append("## 4. 结果图")
    lines.append("")
    for name, caption in (
        ("centreline_u.png", "图 1. 三档网格 u 中线原始剖面与 Ghia et al. (1982) Table II。"),
        ("centreline_v.png", "图 2. 三档网格 v 中线原始剖面与 Ghia et al. (1982) Table II。"),
        ("velocity_magnitude_grids.png", "图 3. 三档网格冻结速度场云图，共用色标。"),
        ("error_convergence.png", "图 4. 由原始中线独立复算的网格加密误差。"),
        ("streamlines_finest.png", "图 5. 257² 冻结速度场流线。"),
    ):
        lines.append(f"![{caption}](figures/{name})")
        lines.append(caption)
        lines.append("")
    lines.append("## 5. 注意点与适用范围")
    lines.append("")
    lines.append("- 稳态残差定义为每 5000 步检查时刻的内部最大速度端点差；它不是全时间窗口内的逐步最大差。")
    lines.append("- 65² 采用格点 lid 速度 0.07，129²/257² 采用 0.06，以在固定物理 Re=1000 下满足正则化 BGK 的稳定下限；物理问题与归一化误差判据不变。")
    lines.append("- Ghia Table II 来自 129² 参考解；本任务将其作为外部锚，同时用三档 TensorLBM 网格检验离散误差是否随加密降低。")
    lines.append("- 结果为单精度 LBM 的稳态层流基准，不外推为湍流模型验证或工程许用值。")
    lines.append("- 原始 `profiles.npz` 与冻结 PNG 的 SHA-256 均记录在最终 JSON；`run.py`、参考 case、最终 JSON、CSV 与图的总哈希见 `SHA256SUMS`。")
    lines.append("")
    lines.append("## 6. 误差判定与逐项 <3% 回答")
    lines.append("")
    lines.append("| 判据 | 结果 |")
    lines.append("|---|---|")
    check_names = {
        "all_finite": "所有网格有限值",
        "all_steady_residual_lt_1e_4": "所有网格稳态残差 <1e-4",
        "all_u_rmse_lt_5pct": "所有网格 u-RMSE <5%",
        "all_max_abs_dev_lt_5pct": "所有网格最大偏差 <5%",
        "grid_refinement_monotonic": "网格加密误差单调不增",
        "independent_recompute_match": "原始数组独立复算一致",
    }
    for key, ok in acc["checks"].items():
        lines.append(f"| {check_names.get(key, key)} | {yn(ok)} |")
    lines.append("")
    lines.append("网格加密单调性按 u-RMSE、v-RMSE、max-u、max-v 和总体 max 五项定义：")
    lines.append("")
    lines.append("| 量 | 65² [%] | 129² [%] | 257² [%] | 单调 |")
    lines.append("|---|---:|---:|---:|---|")
    for key, vals in conv["values_pct"].items():
        lines.append(f"| {key} | {vals[0]:.6f} | {vals[1]:.6f} | {vals[2]:.6f} | {yn(conv['monotonic'][key])} |")
    lines.append("")
    lines.append(f"中点相对误差单调性（仅逐量报告，不参与预声明的剖面误差单调门）：u 中点 {yn(conv['midpoint_relative_error_monotonic']['u_mid_rel_error_pct'])}，v 中点 {yn(conv['midpoint_relative_error_monotonic']['v_mid_rel_error_pct'])}。v 中点相对误差在 257² 增大，此处如实保留，不粉饰为全量单调。")
    lines.append("")
    lines.append("逐量明确回答是否 <3%（该回答为报告要求，不改变上述 5% 验收阈）：")
    lines.append("")
    lines.append("| 量 | 65² | 129² | 257² |")
    lines.append("|---|---|---|---|")
    quantity_rows = [
        ("u 中点相对误差", "u_mid_rel_error_pct", "u_mid_relative_error"),
        ("v 中点相对误差", "v_mid_rel_error_pct", "v_mid_relative_error"),
        ("u-RMSE / Ulid", "u_rmse_pct_of_Ulid", "u_rmse_of_Ulid"),
        ("v-RMSE / Ulid", "v_rmse_pct_of_Ulid", "v_rmse_of_Ulid"),
        ("max-u / Ulid", "max_abs_dev_u_pct_of_Ulid", "max_abs_dev_u_of_Ulid"),
        ("max-v / Ulid", "max_abs_dev_v_pct_of_Ulid", "max_abs_dev_v_of_Ulid"),
        ("max 总体 / Ulid", "max_abs_dev_overall_pct_of_Ulid", "max_abs_dev_overall_of_Ulid"),
    ]
    for label, value_key, bool_key in quantity_rows:
        cells = []
        for rec in grids:
            value = rec["metrics"][value_key]
            ok = rec["metrics"]["lt_3pct"][bool_key]
            cells.append(f"{'是' if ok else '否'}（{pct(value)}）")
        lines.append(f"| {label} | {cells[0]} | {cells[1]} | {cells[2]} |")
    lines.append("")
    lines.append(f"**最终判定：{acc['verdict']}。** 失败项：{', '.join(acc['failed_checks']) if acc['failed_checks'] else '无'}。")
    markdown = "\n".join(lines) + "\n"
    (DOC_DIR / "report.md").write_text(markdown, encoding="utf-8")

    montage, caption = make_montage(final)
    payload = {
        "title": "W95 T2：LBM 方腔 Re=1000 三档网格独立收敛",
        "summary": f"65²/129²/257² 集群重跑并从原始中线数组独立复算；判定 {acc['verdict']}，失败项 {', '.join(acc['failed_checks']) if acc['failed_checks'] else '无'}。",
        "scenario_key": "lbm-cavity-ghia-re1000-t2-grid-convergence",
        "mission_id": 33497,
        "tags": ["TensorLBM", "Ghia1982", "Re1000", "grid-convergence", "independent-recompute"],
        "markdown": markdown,
        "figures": [{"name": "t2_report_montage.png", "caption": caption,
                     "png_base64": base64.b64encode(montage).decode("ascii")}],
    }
    encoded = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    if len(encoded) >= 250_000:
        raise RuntimeError(f"report payload too large: {len(encoded)} bytes")
    Path("/tmp/report.json").write_bytes(encoded)
    print(json.dumps({"report": str(DOC_DIR / 'report.md'), "payload_bytes": len(encoded),
                      "verdict": acc["verdict"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
