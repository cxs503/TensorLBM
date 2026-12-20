#!/usr/bin/env python3
"""Build the mission-33584 paper-style report payload from run artifacts."""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "runs/osc_cyl_cm_stokes_beta100"
DIAG = ROOT / "runs/m33584"
VERDICT = ROOT / "benchmarks/LBM-OSC-CYL-CM-STOKES-BETA100/verdict.json"


def read(path: Path) -> dict:
    return json.loads(path.read_text())


def png_b64(path: Path) -> str:
    im = Image.open(path).convert("RGB")
    im.thumbnail((1100, 1100))
    buf = io.BytesIO()
    im.save(buf, format="PNG", optimize=True)
    return base64.b64encode(buf.getvalue()).decode()


def main() -> None:
    v = read(VERDICT)
    d16 = read(RUN / "beta100_D16.json")
    d24 = read(RUN / "beta100_D24.json")
    box8 = read(DIAG / "box8/beta100_D24.json")
    bgk12 = read(DIAG / "bgk_D12/beta100_D12.json")
    guo = read(DIAG / "guo_exact_D12.json")
    mrt = read(DIAG / "mrt/mrt_D12.json")
    spin = read(DIAG / "spinup/spinup10_D12.json")
    spin24 = read(DIAG / "spinup/spinup10_D24.json")
    spin20 = read(DIAG / "spinup/spinup20_D24.json")
    initial24 = read(DIAG / "initial/initial_D24.json")

    g = v["got"]
    e = v["rel_error"]
    ref = v["ref"]["C_I"]
    sens = d24["cross_checks"]["window_and_harmonic_sensitivity"]
    sens_min = min(x["C_I"] for x in sens.values())
    sens_max = max(x["C_I"] for x in sens.values())

    markdown = rf"""# FAIL — LBM-OSC-CYL-CM-STOKES-BETA100 R1：C_I={g["C_I_E1_halfway"]:.6f} vs 精确非定常 Stokes {ref}（{100 * e["C_I_E1_halfway_vs_ref"]:.2f}%）

## ① 案例介绍（物理背景、几何、参考出处）

固定圆柱置于双周期 D2Q9 盒中，流体受均匀简谐体积力 \(a(t)=a_0\cos(\omega t)\) 驱动。从力历史一阶谐波提取与加速度同相的惯性力系数 \(C_I\)，对标精确非定常 Stokes 圆柱解，而非无粘势流极限 \(C_a=1\)。

参考值：Stokes (1851) 水动力函数
\(\Gamma=1+4K_1((1+i)k)/((1+i)kK_0((1+i)k))\)，\(k=\sqrt{{\pi\beta/2}}\)。本单复算 \(\beta=100\) 得 \(C_I={v["ref"]["exact_stokes_C_I"]:.12f}\)，与声明值 {ref} 一致；该参考已在 m31052 R2 四路独立复核。

| 参数 | 值 |
|---|---|
| D_input / D_halfway / D_area | {g["D_input"]} / {g["D_halfway"]:.6f} / {g["D_area"]:.6f} |
| 网格 | {d24["numerics"]["nx"]}×{d24["numerics"]["ny"]}，box=12D，双周期 |
| KC / β（名义） | 1.0 / 100（Re=100） |
| KC / β（实测 halfway） | {g["KC_halfway"]:.6f} / {g["beta_halfway"]:.6f} |
| u0 / Ma | {d24["case"]["u0"]} / {d24["numerics"]["Ma"]:.6f} |
| 周期 / 步数 | {d24["numerics"]["T_steps"]:.0f} / {g["n_steps"]} |
| 瞬态 / 测量窗 | 1.5 周期 / 3.0 整数周期 |
| 碰撞 / 边界 / 受力 | BGK + Guo；halfway bounce-back；E1 wet-node Ladd + E2 面力 |

## ② 怎么做的（方法、流程、关键设置、工具链）

1. 先按 R1 命令复现失败：集群作业 `cj14166` 得 \(C_I={g["C_I_E1_halfway"]:.10f}\)，与上轮逐位一致。
2. 定位阶段采用控制变量法：同一 D=24 轨迹比较 wet-node 与 legacy E1；同一 D=12 轨迹比较 shifted Guo 与精确动量 Guo；另跑 MRT、10 周期 spin-up、box=8D 和 KC=0.1 诊断臂。
3. 生产代码仅把 E1 改为仓内已验证的 `momentum_exchange_wet_node_2d`，并保留 legacy 全固体节点求和作为诊断。该改动消除一般曲面上固体内部链接的估计器缺陷，但本案例因固体内部分布每步置零，两种估计器在 production 轨迹上机器精度相等。
4. 回归测试 `tests/test_oscillatory_cylinder_force_estimator.py` 覆盖 wet-node 链接限制和 production 轨迹一致性；相关测试 23 passed。
5. 重算经集群队列递交，不指定节点；最终 D=16/24 作业 `cj14182`。所有数字由 JSON/NPZ 程序化注入。

## ③ 计算结果（数字表）

| 分辨率 / 控制臂 | C_I(E1,halfway) | 误差 vs {ref} | 说明 |
|---|---:|---:|---|
| D=16 | {d16["cross_checks"]["C_I_E1_halfway"]:.6f} | {100 * e["C_I_E1_halfway_D16_vs_ref"]:.2f}% | 分辨率交叉检查 |
| **D=24（主量）** | **{g["C_I_E1_halfway"]:.6f}** | **{100 * e["C_I_E1_halfway_vs_ref"]:.2f}%** | 超出 10% 容差 |
| D=24 legacy E1 | {g["C_I_E1_legacy_halfway"]:.6f} | {100 * abs(g["C_I_E1_legacy_halfway"] - ref) / ref:.2f}% | 与 wet-node 相同 |
| D=24 E2 面力 | {g["C_I_E2_halfway"]:.6f} | {100 * e["C_I_E2_halfway_vs_ref"]:.2f}% | 独立交叉检查 |
| D=24 area 直径 | {g["C_I_E1_area"]:.6f} | {100 * e["C_I_E1_area_vs_ref"]:.2f}% | 几何约定敏感性 |
| D=24 box=8D | {box8["cross_checks"]["C_I_E1_halfway"]:.6f} | {100 * e["D24_box8_vs_ref"]:.2f}% | 非声明盒，不能替代 |
| D=24 spin-up 10 周期 | {spin24["kpi"]["E1_mem_halfway"]["C_I"]:.6f} | {100 * e["D24_spinup10_vs_ref"]:.2f}% | 残差 {spin24["harmonic"]["E1_mem"]["resid_rel"]:.3f} |
| D=24 spin-up 20 周期 | {spin20["kpi"]["E1_mem_halfway"]["C_I"]:.6f} | {100 * e["D24_spinup20_vs_ref"]:.2f}% | 残差 {spin20["harmonic"]["E1_mem"]["resid_rel"]:.3f} |
| D=12 BGK | {bgk12["cross_checks"]["C_I_E1_halfway"]:.6f} | {100 * abs(bgk12["cross_checks"]["C_I_E1_halfway"] - ref) / ref:.2f}% | 便宜控制点 |
| D=12 精确动量 Guo | {guo["kpi"]["E1_mem_halfway"]["C_I"]:.6f} | {100 * abs(guo["kpi"]["E1_mem_halfway"]["C_I"] - ref) / ref:.2f}% | 与 BGK 差 2.6e-9 |
| D=12 MRT | {mrt["kpi"]["E1_mem_halfway"]["C_I"]:.6f} | {100 * e["D12_MRT_vs_ref"]:.2f}% | 未改善 |
| D=12 spin-up 10 周期 | {spin["kpi"]["E1_mem_halfway"]["C_I"]:.6f} | {100 * e["D12_spinup10_vs_ref"]:.2f}% | 残差 {spin["harmonic"]["E1_mem"]["resid_rel"]:.3f} |

主测量窗拟合残差 {g["fit_residual_rel"]:.6f}；窗/谐波阶敏感性区间 {sens_min:.6f}–{sens_max:.6f}；实测 \(a_0/a_{{0,nom}}={g["a0_measured"] / g["a0_nominal"]:.6f}\)。

## ④ 结果图

- `fig_force_history.png`：D=24 归一化 E1 力历史、2 阶谐波拟合、精确 Stokes 参考及测量窗。
- `fig_ci_comparison.png`：主量与各控制臂对比，阴影为 ±10% 通过带。
- `fig_geometry.png`：D=24 阶梯圆柱 mask 与 area/halfway 直径约定。

未附速度/涡量场云图：`run_arm` 的返回契约只保留力与盒均值动量历史，不保留场快照；本单判据是力系数而非场量，故以几何图、力历史与解析对比图替代，并在限制中明确说明。

## ⑤ 注意点（踩坑、局限、适用范围）

- **估计器假设被否定**：R1 的 +30.4% 不是 legacy 全固体节点求和造成。production 循环每步清零固体内部分布，wet-node 与 legacy 轨迹最大差约 \(1.8\times10^{{15}}\)。
- **受力/单位假设被否定**：精确动量 Guo 与 shifted Guo 的 D=12 \(C_I\) 差 \(2.6\times10^{{9}}\)；未加衰减的 unshifted Guo 会欠注入加速度，不能替代当前格式。
- **MRT 不是最小修复**：D=12 MRT 得 {mrt["kpi"]["E1_mem_halfway"]["C_I"]:.6f}，略高于 BGK，且改变声明模型。
- **spin-up 仍欠账**：20 周期只把 D=24 \(C_I\) 从 {g["C_I_E1_halfway"]:.6f} 降到 {spin20["kpi"]["E1_mem_halfway"]["C_I"]:.6f}（仍超容差，残差 {spin20["harmonic"]["E1_mem"]["resid_rel"]:.3f}）；仓内判据预测声明点需约 365 周期，非 2700 步可达。
- **初值不是修复杠杆**：相位平移的均匀流初值在 D=24 得 {initial24["kpi"]["E1_mem_halfway"]["C_I"]:.6f}，与静止初值仅差 1.6e-5；相关诊断钩子已回退。
- **参考适用性**：精确 Stokes 是线性、无对流惯性解；声明点为 Re=100、KC=1 的全 Navier–Stokes。参考算术正确，但其对本 regime 的适用性需 owner 裁决，不能静默替换。
- **生态摩擦**：knowledge_base 无 active TensorLBM 同域 capability；negative_knowledge_ledger 只有元数据失败条目；oss_solutions 有 Guo/TRT/IBM 通用条目，无本案例直接修复方案。

## ⑥ 误差判定（逐项，是否 <3%）

| 量 | 实测 | 基准 | 相对误差 | ≤10%? | ≤3%? |
|---|---:|---:|---:|:---:|:---:|
| C_I(E1,halfway) D=24 | {g["C_I_E1_halfway"]:.6f} | {ref} | {100 * e["C_I_E1_halfway_vs_ref"]:.2f}% | ✗ | ✗ |
| C_I(E1,halfway) D=16 | {g["C_I_E1_halfway_D16"]:.6f} | {ref} | {100 * e["C_I_E1_halfway_D16_vs_ref"]:.2f}% | ✗ | ✗ |
| C_I(E2,halfway) D=24 | {g["C_I_E2_halfway"]:.6f} | {ref} | {100 * e["C_I_E2_halfway_vs_ref"]:.2f}% | ✗ | ✗ |
| C_I(E1,area) D=24 | {g["C_I_E1_area"]:.6f} | {ref} | {100 * e["C_I_E1_area_vs_ref"]:.2f}% | ✗ | ✗ |

**是否 <3%：否。判定：FAIL（honest）。** 本轮排除了参考算术、E1 估计器、Guo 受力/单位和 MRT 碰撞作为主因；未改参考值、容差、几何、拟合窗或测试凑过。下轮建议先由 owner 裁决有限 Re/KC 参考适用性，或定义近线性、Stokes 层可分辨且 spin-up 可行性的新 regime。
"""

    figures = [
        {
            "name": "fig_force_history.png",
            "caption": "D=24 力历史、谐波拟合与精确 Stokes 参考",
            "png_base64": png_b64(RUN / "fig_force_history.png"),
        },
        {
            "name": "fig_ci_comparison.png",
            "caption": "主量与控制臂 C_I 对比及 ±10% 通过带",
            "png_base64": png_b64(RUN / "fig_ci_comparison.png"),
        },
        {
            "name": "fig_geometry.png",
            "caption": "D=24 阶梯圆柱几何与直径约定",
            "png_base64": png_b64(RUN / "fig_geometry.png"),
        },
    ]
    payload = {
        "title": f"FAIL: LBM-OSC-CYL-CM-STOKES-BETA100 R1 C_I={g['C_I_E1_halfway']:.6f} vs 1.1596",
        "summary": (
            f"Honest FAIL: D=24 C_I={g['C_I_E1_halfway']:.6f}, rel_err="
            f"{100 * e['C_I_E1_halfway_vs_ref']:.2f}% > 10%. Estimator, Guo forcing, MRT, "
            "spin-up and box controls do not close the gap; reference/tolerance unchanged."
        ),
        "scenario_key": "benchmark_verification",
        "mission_id": 33584,
        "tags": [
            "TensorLBM",
            "benchmark",
            "oscillatory-cylinder",
            "unsteady-Stokes",
            "honest-FAIL",
        ],
        "markdown": markdown,
        "figures": figures,
    }
    Path("/tmp/report.json").write_text(json.dumps(payload, ensure_ascii=False))
    print(
        json.dumps(
            {"title": payload["title"], "markdown_chars": len(markdown), "figures": len(figures)}
        )
    )


if __name__ == "__main__":
    main()
