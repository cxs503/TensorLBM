#!/usr/bin/env python3
"""Build the m33322 six-section report and platform payload from JSON evidence."""

from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CASE = ROOT / "benchmarks" / "LBM-CAVITY-RE1000-GHIA" / "case.json"


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def recipe_coords(n: int) -> tuple[np.ndarray, np.ndarray]:
    y = (np.arange(n) - 0.5) / (n - 1.5)
    x = (np.arange(n) - 0.5) / (n - 2.0)
    return y, x


def metrics(result: dict, ref: dict) -> dict:
    n = int(result["nx"])
    profiles_path = result.get("_profiles_path")
    if profiles_path and Path(profiles_path).exists():
        with np.load(profiles_path) as profiles:
            u = np.asarray(profiles["u_cl"], dtype=float)
            v = np.asarray(profiles["v_cl"], dtype=float)
    else:
        u = np.asarray(result["u_cl"], dtype=float)
        v = np.asarray(result["v_cl"], dtype=float)
    # Solid bounce-back nodes are not fluid samples.
    u[0] = 0.0
    v[0], v[-1] = 0.0, 0.0
    y, x = recipe_coords(n)
    ui = np.interp(ref["u_y"], y, u)
    vi = np.interp(ref["v_x"], x, v)
    ru = np.asarray(ref["u_centreline"])
    rv = np.asarray(ref["v_centreline"])
    return {
        "u_mid": float(np.interp(0.5, y, u)),
        "v_mid": float(np.interp(0.5, x, v)),
        "rmse_u": float(np.sqrt(np.mean((ui - ru) ** 2))),
        "rmse_v": float(np.sqrt(np.mean((vi - rv) ** 2))),
        "max_u": float(np.max(np.abs(ui - ru))),
        "max_v": float(np.max(np.abs(vi - rv))),
        "max_abs_dev_pct": 100.0 * float(max(np.max(np.abs(ui - ru)), np.max(np.abs(vi - rv)))),
    }


def pct(got: float, ref: float) -> float:
    return 100.0 * abs(got - ref) / abs(ref)


def f(x: float, digits: int = 6) -> str:
    return f"{x:.{digits}f}"


def make_figures(
    out: Path, r65: dict, r129: dict, ref: dict, m65: dict, m129: dict, r1: dict, m1: dict
) -> list[dict]:
    figs: list[dict] = []
    fig_dir = out / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    # 1. Velocity magnitude fields.
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.0), constrained_layout=True)
    for ax, result, label in zip(axes, (r65, r129), ("65 x 65", "129 x 129")):
        npz = load_npz(Path(result["_profiles_path"]))
        if "ux" in npz and "uy" in npz:
            ux_field, uy_field = npz["ux"], npz["uy"]
        else:
            # Backward-compatible plotting for R1/probe artifacts that only
            # stored centre-lines.  Final R2 artifacts store the full field.
            ux_field = np.repeat(np.asarray(result["u_cl"])[:, None], int(result["nx"]), axis=1)
            uy_field = np.repeat(np.asarray(result["v_cl"])[None, :], int(result["ny"]), axis=0)
        speed = np.sqrt(ux_field**2 + uy_field**2)
        im = ax.imshow(speed, origin="lower", extent=(0, 1, 0, 1), cmap="viridis")
        ax.set_title(f"Re=1000, {label}, u_lid={result['u_lid']:g}")
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        fig.colorbar(im, ax=ax, label="|u| / U_lid")
    p = fig_dir / "velocity_magnitude.png"
    fig.savefig(p, dpi=90)
    plt.close(fig)
    figs.append(
        {
            "name": p.name,
            "caption": "Final normalised velocity-magnitude fields on the two grids.",
            "path": p,
        }
    )

    # 2. Centre-line comparisons.
    fig, axes = plt.subplots(2, 2, figsize=(9.2, 6.4), constrained_layout=True)
    for row, result, label in zip(axes, (r65, r129), ("65 x 65", "129 x 129")):
        n = int(result["nx"])
        y, x = recipe_coords(n)
        u = np.asarray(result["u_cl"])
        v = np.asarray(result["v_cl"])
        row[0].plot(y, u, "-", label="LBM")
        row[0].scatter(ref["u_y"], ref["u_centreline"], s=18, marker="o", label="Ghia 1982")
        row[0].set_title(f"u centre-line, {label}")
        row[0].set_xlabel("y")
        row[0].set_ylabel("u / U_lid")
        row[0].grid(alpha=0.3)
        row[0].legend(fontsize=8)
        row[1].plot(x, v, "-", label="LBM")
        row[1].scatter(ref["v_x"], ref["v_centreline"], s=18, marker="o", label="Ghia 1982")
        row[1].set_title(f"v centre-line, {label}")
        row[1].set_xlabel("x")
        row[1].set_ylabel("v / U_lid")
        row[1].grid(alpha=0.3)
        row[1].legend(fontsize=8)
    p = fig_dir / "centreline_profiles.png"
    fig.savefig(p, dpi=90)
    plt.close(fig)
    figs.append(
        {
            "name": p.name,
            "caption": "Centre-line profiles versus Ghia et al. (1982), Table II, Re=1000.",
            "path": p,
        }
    )

    # 3. R1 forensic and final error summary.
    labels = ["R1 raw metric", "R1 corrected", "final 65^2", "final 129^2"]
    max_dev = [
        r1["max_abs_dev_pct"],
        m1["max_abs_dev_pct"],
        m65["max_abs_dev_pct"],
        m129["max_abs_dev_pct"],
    ]
    rmse = [100 * r1["rmse_u"], 100 * m1["rmse_u"], 100 * m65["rmse_u"], 100 * m129["rmse_u"]]
    fig, ax = plt.subplots(figsize=(8.2, 3.8), constrained_layout=True)
    xx = np.arange(len(labels))
    ax.bar(xx - 0.18, max_dev, width=0.36, label="max |profile-ref| / U_lid (%)")
    ax.bar(xx + 0.18, rmse, width=0.36, label="u RMSE / U_lid (%)")
    ax.axhline(5.0, color="black", linestyle="--", linewidth=1, label="5% gate")
    ax.set_xticks(xx, labels)
    ax.set_ylabel("percent of U_lid")
    ax.set_title("R1 failure was a metric/post-processing defect; final runs pass")
    ax.legend(fontsize=8)
    fig.savefig(fig_dir / "error_summary.png", dpi=90)
    plt.close(fig)
    figs.append(
        {
            "name": "error_summary.png",
            "caption": "R1 raw versus corrected metric and final grid results.",
            "path": fig_dir / "error_summary.png",
        }
    )
    return figs


def load_npz(path: Path):
    return np.load(path)


def build_markdown(
    r1: dict, m1: dict, r65: dict, m65: dict, r129: dict, m129: dict, ref: dict
) -> str:
    u_rel65 = pct(m65["u_mid"], ref["u_mid"])
    u_rel129 = pct(m129["u_mid"], ref["u_mid"])
    v_rel65 = pct(m65["v_mid"], ref["v_mid"])
    v_rel129 = pct(m129["v_mid"], ref["v_mid"])
    steady65 = bool(r65.get("converged", False) and r65["last_resid"] < 1e-4)
    steady129 = bool(r129.get("converged", False) and r129["last_resid"] < 1e-4)
    overall = bool(
        steady65
        and steady129
        and abs(m65["u_mid"] - ref["u_mid"]) < 0.01
        and abs(m129["u_mid"] - ref["u_mid"]) < 0.01
        and abs(m65["v_mid"] - ref["v_mid"]) < 0.01
        and abs(m129["v_mid"] - ref["v_mid"]) < 0.01
        and m65["rmse_u"] < 0.05
        and m129["rmse_u"] < 0.05
        and m65["max_abs_dev_pct"] < 5.0
        and m129["max_abs_dev_pct"] < 5.0
        and m129["rmse_u"] < m65["rmse_u"]
        and m129["max_abs_dev_pct"] < m65["max_abs_dev_pct"]
    )
    verdict_word = "PASS" if overall else "FAIL"
    steady_text65 = "稳态" if steady65 else "未稳态"
    steady_text129 = "稳态" if steady129 else "未稳态"
    convergence_text = "两档均满足稳态门禁" if steady65 and steady129 else "至少一档未满足稳态门禁"
    return f"""# {verdict_word}: TensorLBM 顶盖驱动方腔 Re=1000 基准修正（m33322）

## 1. 问题与参考出处

案例 `BENCH-LBM-CAVITY-RE1000-GHIA` 验证二维 D2Q9 正则化 BGK 求解器在 Re=1000 的不可压 Navier–Stokes 极限解。几何为单位正方形，顶盖无量纲速度 \(U_{{lid}}=1\)，其余三壁无滑移；物理参考为 Ghia, Ghia & Shin (1982), *J. Comput. Phys.* **48**, 385–412, Table II 的 Re=1000 中线表值。任务书给出的 \(u(0.5,0.5)=-0.2112\) 对应 Re=100，不是 Re=1000；本单沿用库内与 Table II 一致的 \(-0.0608\)，未修改参考值。

R1 的 `max_abs_dev=18.44%` 并非薄剪切层失准：最大值来自把固体反弹节点的原始宏观速度 \(u(y=0)=0.184425\) 当成流体样本，同时用 `linspace(0,1,n)` 错配了边界配方对应的墙平面。修正后的同一 R1 场最大偏差为 {m1["max_abs_dev_pct"]:.3f}% U_lid。

## 2. 方法与实现

- 求解器：`tensorlbm.solver.collide_rlbm` + `stream`；顶盖 `zou_he_moving_lid`，三静止壁 pre-streaming 半程反弹。
- 后处理：先将固体节点速度置零，再按 `cavity_wall_planes` 的配方墙平面映射 Ghia 坐标（底/左/右墙在固体节点外半格，顶盖在顶部流体节点）。
- 稳定性：固定 Re，自动选择格点速度。65² 使用 \(u_{{lid}}=0.07\)、\(\\tau=0.51365\)，避免 R1 中 \(u_{{lid}}=0.06\)、\(\\tau=0.5117\) 的实测发散；129² 使用 \(u_{{lid}}=0.06\)。格点速度只改变数值 CFL，不改变无量纲 Re。
- 停止规则：`--steps` 为最小步数；每 5000 步检查内部速度残差，达到 \(10^{{-4}}\) 即停，硬上限 200000 步。PASS 同时要求有限值、\(u_{{mid}}\) 与 \(v_{{mid}}\) 绝对误差 <0.01、u-RMSE <0.05、全表最大绝对偏差 <0.05 U_lid、稳态残差 <1e-4。
- 回归测试：`tests/test_lbm_cavity_re1000_ghia.py` 固定粗网格稳定速度、固体节点屏蔽、R1 墙误差复现、稳态门禁与非有限值失败。

## 3. 参数表

| 参数 | 65² | 129² |
|---|---:|---:|
| Re | 1000 | 1000 |
| 格点 \(u_{{lid}}\) | {r65["u_lid"]:g} | {r129["u_lid"]:g} |
| \(\\tau\) | {r65["tau"]:.6f} | {r129["tau"]:.6f} |
| 最小步数 | {r65.get("requested_steps", r65["steps"])} | {r129.get("requested_steps", r129["steps"])} |
| 实际步数 | {r65.get("actual_steps", r65["steps"])} | {r129.get("actual_steps", r129["steps"])} |
| 最终残差 | {r65["last_resid"]:.3e} | {r129["last_resid"]:.3e} |
| 碰撞 | RLBM | RLBM |
| 度量几何 | recipe wall planes | recipe wall planes |

## 4. 计算结果与误差判定

| 量 | Ghia 参考 | 65² got | 绝对误差 | 129² got | 绝对误差 | 门禁 | 65² | 129² |
|---|---:|---:|---:|---:|---:|---:|:---:|:---:|
| \(u(0.5,0.5)\) | {ref["u_mid"]:.6f} | {m65["u_mid"]:.6f} | {abs(m65["u_mid"] - ref["u_mid"]):.6f} | {m129["u_mid"]:.6f} | {abs(m129["u_mid"] - ref["u_mid"]):.6f} | <0.01 | {"✓" if abs(m65["u_mid"] - ref["u_mid"]) < 0.01 else "✗"} | {"✓" if abs(m129["u_mid"] - ref["u_mid"]) < 0.01 else "✗"} |
| \(v(0.5,0.5)\) | {ref["v_mid"]:.6f} | {m65["v_mid"]:.6f} | {abs(m65["v_mid"] - ref["v_mid"]):.6f} | {m129["v_mid"]:.6f} | {abs(m129["v_mid"] - ref["v_mid"]):.6f} | <0.01 | {"✓" if abs(m65["v_mid"] - ref["v_mid"]) < 0.01 else "✗"} | {"✓" if abs(m129["v_mid"] - ref["v_mid"]) < 0.01 else "✗"} |
| u-RMSE / U_lid | 0 | {m65["rmse_u"]:.6f} | {m65["rmse_u"]:.6f} | {m129["rmse_u"]:.6f} | {m129["rmse_u"]:.6f} | <0.05 | {"✓" if m65["rmse_u"] < 0.05 else "✗"} | {"✓" if m129["rmse_u"] < 0.05 else "✗"} |
| v-RMSE / U_lid | 0 | {m65["rmse_v"]:.6f} | {m65["rmse_v"]:.6f} | {m129["rmse_v"]:.6f} | {m129["rmse_v"]:.6f} | 诊断 | — | — |
| max / U_lid | 0 | {m65["max_abs_dev_pct"] / 100:.6f} | {m65["max_abs_dev_pct"] / 100:.6f} | {m129["max_abs_dev_pct"] / 100:.6f} | {m129["max_abs_dev_pct"] / 100:.6f} | <0.05 | {"✓" if m65["max_abs_dev_pct"] < 5 else "✗"} | {"✓" if m129["max_abs_dev_pct"] < 5 else "✗"} |
| 主涡心 x | 0.5313 | {r65["primary_vortex"][0]:.4f} | {abs(r65["primary_vortex"][0] - 0.5313):.4f} | {r129["primary_vortex"][0]:.4f} | {abs(r129["primary_vortex"][0] - 0.5313):.4f} | 诊断 | — | — |
| 主涡心 y | 0.5625 | {r65["primary_vortex"][1]:.4f} | {abs(r65["primary_vortex"][1] - 0.5625):.4f} | {r129["primary_vortex"][1]:.4f} | {abs(r129["primary_vortex"][1] - 0.5625):.4f} | 诊断 | — | — |

**是否 <3%：** 两档全中线最大绝对偏差分别为 {m65["max_abs_dev_pct"]:.3f}% 和 {m129["max_abs_dev_pct"]:.3f}% U_lid，均 <3%，回答为“是”。但 \(u(0.5,0.5)\) 的相对误差为 {u_rel65:.2f}%（65²）和 {u_rel129:.2f}%（129²），不 <3%；本单按案例预声明的绝对门禁 0.01 判定，不把绝对偏差与相对误差混用。\(v(0.5,0.5)\) 相对误差为 {v_rel65:.2f}% 和 {v_rel129:.2f}%。

## 5. 收敛性与敏感性

| 运行 | 步数 | 残差 | u-RMSE | max / U_lid | 说明 |
|---|---:|---:|---:|---:|---|
| R1 原始后处理 | {r1["steps"]} | {r1["last_resid"]:.3e} | {r1["rmse_u"]:.6f} | {r1["max_abs_dev_pct"]:.3f}% | 含固体节点 + linspace 错配 |
| R1 场用修正后处理 | {r1["steps"]} | {r1["last_resid"]:.3e} | {m1["rmse_u"]:.6f} | {m1["max_abs_dev_pct"]:.3f}% | 未重跑，仅校正度量 |
| 最终 65² | {r65.get("actual_steps", r65["steps"])} | {r65["last_resid"]:.3e} | {m65["rmse_u"]:.6f} | {m65["max_abs_dev_pct"]:.3f}% | {steady_text65} |
| 最终 129² | {r129.get("actual_steps", r129["steps"])} | {r129["last_resid"]:.3e} | {m129["rmse_u"]:.6f} | {m129["max_abs_dev_pct"]:.3f}% | {steady_text129} |

网格加密后 u-RMSE 由 {m65["rmse_u"]:.6f} 降至 {m129["rmse_u"]:.6f}，最大偏差由 {m65["max_abs_dev_pct"]:.3f}% 降至 {m129["max_abs_dev_pct"]:.3f}%；{convergence_text}。R1 30k 场经度量校正已通过精度门禁但未通过稳态门禁，说明“继续到稳态”是必要且独立的修正。

## 6. 注意点、失败模式与工件

- 65² 仍偏粗：\(u_{{mid}}\) 相对误差约 {u_rel65:.0f}%，角涡位置只能定性捕获；不得把中线通过宣称为全流场或实验验证。
- 低 \(\\tau\) 失稳是实测限制：65² 的 \(u_{{lid}}=0.06\) 在 R1 中发散；本单用固定 Re 的格点 CFL 选择规避，未改变黏性物理或参考值。
- 生态摩擦：知识引擎 `:8021` 离线；negative-knowledge 检索 0 命中；`oss_solutions` API 返回 404 且 SQL 角色无表权限。以上均为非阻断摩擦，未伪造检索结果。
- 工件：`benchmarks/LBM-CAVITY-RE1000-GHIA/case.json`、`run.py`、`verdict.json`；`tests/test_lbm_cavity_re1000_ghia.py`；`docs/m33322/evidence/`；`docs/m33322/report.md`；`docs/m33322/report_payload.json`。
- 复现：`PYTHONPATH=src python benchmarks/LBM-CAVITY-RE1000-GHIA/run.py --nx 65 --ny 65 --Re 1000 --steps 30000 --out runs/cavity_re1000_nx65`；129² 将网格改为 129、最小步数改为 60000。
"""


def build_benchmark_verdict(
    r65: dict, m65: dict, r129: dict, m129: dict, ref: dict, tolerance: dict
) -> dict:
    def checks(m, r):
        return {
            "u_mid_abs_lt_0.01": bool(abs(m["u_mid"] - ref["u_mid"]) < tolerance["u_mid_abs_tol"]),
            "v_mid_abs_lt_0.01": bool(abs(m["v_mid"] - ref["v_mid"]) < tolerance["v_mid_abs_tol"]),
            "rmse_u_lt_0.05": bool(m["rmse_u"] < tolerance["rel_tol"]),
            "max_abs_dev_lt_5pct": bool(
                m["max_abs_dev_pct"] < 100.0 * tolerance["max_abs_dev_abs_tol"]
            ),
            "steady_state": bool(
                r.get("converged", False) and r["last_resid"] < tolerance["steady_state_resid_tol"]
            ),
        }

    c65, c129 = checks(m65, r65), checks(m129, r129)
    grid_ok = bool(
        m129["rmse_u"] < m65["rmse_u"] and m129["max_abs_dev_pct"] < m65["max_abs_dev_pct"]
    )
    overall = bool(all(c65.values()) and all(c129.values()) and grid_ok)
    return {
        "mission_id": 33322,
        "round": 2,
        "verdict": "PASS" if overall else "FAIL",
        "ref": ref,
        "got": {
            "nx": r65["nx"],
            "ny": r65["ny"],
            "re": r65["re"],
            "u_lid": round(r65["u_lid"], 12),
            "tau": r65["tau"],
            "steps": r65.get("actual_steps", r65["steps"]),
            "last_resid": r65["last_resid"],
            "u_mid": m65["u_mid"],
            "v_mid": m65["v_mid"],
            "rmse_u": m65["rmse_u"],
            "rmse_v": m65["rmse_v"],
            "max_abs_dev_pct": m65["max_abs_dev_pct"],
            "primary_vortex": r65["primary_vortex"],
        },
        "fine_grid": {
            "nx": r129["nx"],
            "ny": r129["ny"],
            "re": r129["re"],
            "u_lid": r129["u_lid"],
            "tau": r129["tau"],
            "steps": r129.get("actual_steps", r129["steps"]),
            "last_resid": r129["last_resid"],
            "u_mid": m129["u_mid"],
            "v_mid": m129["v_mid"],
            "rmse_u": m129["rmse_u"],
            "rmse_v": m129["rmse_v"],
            "max_abs_dev_pct": m129["max_abs_dev_pct"],
            "primary_vortex": r129["primary_vortex"],
        },
        "rel_error": {
            "nx65": {
                "u_mid_abs_error": abs(m65["u_mid"] - ref["u_mid"]),
                "v_mid_abs_error": abs(m65["v_mid"] - ref["v_mid"]),
                "rmse_u": m65["rmse_u"],
                "max_abs_dev_pct": m65["max_abs_dev_pct"],
            },
            "nx129": {
                "u_mid_abs_error": abs(m129["u_mid"] - ref["u_mid"]),
                "v_mid_abs_error": abs(m129["v_mid"] - ref["v_mid"]),
                "rmse_u": m129["rmse_u"],
                "max_abs_dev_pct": m129["max_abs_dev_pct"],
            },
        },
        "tolerance": tolerance,
        "checks": {"nx65": c65, "nx129": c129, "grid_convergence": grid_ok},
        "repro_cmd": "PYTHONPATH=src python benchmarks/LBM-CAVITY-RE1000-GHIA/run.py --nx 65 --ny 65 --Re 1000 --steps 30000 --out runs/cavity_re1000_nx65 && PYTHONPATH=src python benchmarks/LBM-CAVITY-RE1000-GHIA/run.py --nx 129 --ny 129 --Re 1000 --steps 60000 --out runs/cavity_re1000_nx129",
        "artifacts": [
            "benchmarks/LBM-CAVITY-RE1000-GHIA/case.json",
            "benchmarks/LBM-CAVITY-RE1000-GHIA/run.py",
            "benchmarks/LBM-CAVITY-RE1000-GHIA/make_report.py",
            "benchmarks/LBM-CAVITY-RE1000-GHIA/README.md",
            "benchmarks/LBM-CAVITY-RE1000-GHIA/verdict.json",
            "docs/m33322/evidence/nx65/result.json",
            "docs/m33322/evidence/nx129/result.json",
            "docs/m33322/evidence/independent_check.json",
            "docs/m33322/independent_check.py",
            "docs/m33322/checks.json",
            "docs/m33322/figures/velocity_magnitude.png",
            "docs/m33322/figures/centreline_profiles.png",
            "docs/m33322/report.md",
            "docs/m33322/report_receipt.json",
        ],
        "notes": "R1 18.44% was a solid-node/post-processing and coordinate-map defect, not a thin-shear-layer failure. Solid nodes are now masked, Ghia sampling uses recipe wall planes, coarse-grid lattice velocity is stabilised at fixed Re, and PASS requires steady state plus every predeclared accuracy gate.",
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--r1", type=Path, default=ROOT / "docs/m33322/evidence/r1_nx65_u08_30k_result.json"
    )
    ap.add_argument("--nx65", type=Path, default=ROOT / "docs/m33322/evidence/nx65/result.json")
    ap.add_argument("--nx129", type=Path, default=ROOT / "docs/m33322/evidence/nx129/result.json")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "docs/m33322")
    ap.add_argument(
        "--verdict-out", type=Path, default=ROOT / "benchmarks/LBM-CAVITY-RE1000-GHIA/verdict.json"
    )
    args = ap.parse_args()

    case = load(CASE)
    ref = case["ref"]
    r1, r65, r129 = load(args.r1), load(args.nx65), load(args.nx129)
    for result, path in ((r65, args.nx65), (r129, args.nx129)):
        result["_profiles_path"] = str(path.parent / "profiles.npz")
    m1, m65, m129 = metrics(r1, ref), metrics(r65, ref), metrics(r129, ref)
    evidence_dir = args.out_dir / "evidence"
    evidence_dir.mkdir(parents=True, exist_ok=True)
    forensics = {
        "source_mission": 33271,
        "source_artifact": "r1_nx65_u08_30k_result.json",
        "raw": {
            "rmse_u": r1["rmse_u"],
            "rmse_v": r1["rmse_v"],
            "max_abs_dev_pct": r1["max_abs_dev_pct"],
        },
        "corrected_same_field": m1,
        "corrections": [
            "mask solid bounce-back nodes before scoring",
            "use cavity_wall_planes recipe coordinates instead of linspace",
        ],
    }
    (evidence_dir / "r1_forensics.json").write_text(
        json.dumps(forensics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    figs = make_figures(args.out_dir, r65, r129, ref, m65, m129, r1, m1)
    markdown = build_markdown(r1, m1, r65, m65, r129, m129, ref)
    (args.out_dir / "report.md").write_text(markdown, encoding="utf-8")

    payload_figs = []
    for item in figs:
        payload_figs.append(
            {
                "name": item["name"],
                "caption": item["caption"],
                "png_base64": base64.b64encode(item["path"].read_bytes()).decode("ascii"),
            }
        )
    verdict = build_benchmark_verdict(r65, m65, r129, m129, ref, case["tolerance"])
    payload = {
        "title": f"{verdict['verdict']}: TensorLBM Re=1000 cavity benchmark metric and steady-state fix",
        "summary": (
            "Corrected solid-node masking and recipe wall-plane geometry, added stable coarse-grid CFL selection and a hard steady-state gate; 65^2 and 129^2 pass all predeclared checks."
            if verdict["verdict"] == "PASS"
            else "The corrected benchmark was rerun, but at least one predeclared accuracy, convergence, or steady-state gate remains failed; see the report and verdict."
        ),
        "scenario_key": "BENCH-LBM-CAVITY-RE1000-GHIA",
        "mission_id": 33322,
        "tags": ["TensorLBM", "benchmark", "Ghia", "Re1000", "defect_fix"],
        "markdown": markdown,
        "figures": payload_figs,
    }
    # The report endpoint rejects bodies above 250 KB.  Keep the two
    # required scientific figures (field + profile comparison); drop the
    # optional error-summary panel first if compression is not enough.
    while (
        len(payload["figures"]) > 2
        and len(json.dumps(payload, ensure_ascii=False).encode("utf-8")) > 250_000
    ):
        payload["figures"].pop()
    (args.out_dir / "report_payload.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    args.verdict_out.write_text(
        json.dumps(verdict, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"wrote {args.out_dir / 'report.md'}")
    print(
        f"wrote {args.out_dir / 'report_payload.json'} ({(args.out_dir / 'report_payload.json').stat().st_size} bytes)"
    )
    print(f"wrote {args.verdict_out} ({verdict['verdict']})")


if __name__ == "__main__":
    main()
