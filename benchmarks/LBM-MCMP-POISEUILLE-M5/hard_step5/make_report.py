#!/usr/bin/env python3
"""Render HARD-R1-step5.md from machine-generated JSON and JUnit evidence."""

from __future__ import annotations

import importlib.util
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
ART = REPO / "artifacts" / "agentbench" / "LBM-MCMP-POISEUILLE-M5" / "step5"
REPORT = REPO / "docs" / "agentbench-hard" / "LBM-MCMP-POISEUILLE-M5" / "HARD-R1-step5.md"


def _load_reference():
    spec = importlib.util.spec_from_file_location(
        "hard_step5_report_reference", HERE / "reference.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


R = _load_reference()


def read_json(path: Path):
    with open(path) as fh:
        return json.load(fh)


def pct(x: float) -> str:
    return f"{100.0 * x:+.3f}%"


def num(x: float) -> str:
    return f"{x:.9g}"


def junit_counts(path: Path) -> tuple[int, int, int, int]:
    root = ET.parse(path).getroot()
    suites = [root] if root.tag == "testsuite" else list(root.iter("testsuite"))
    tests = sum(int(s.attrib.get("tests", 0)) for s in suites)
    failures = sum(int(s.attrib.get("failures", 0)) for s in suites)
    errors = sum(int(s.attrib.get("errors", 0)) for s in suites)
    skipped = sum(int(s.attrib.get("skipped", 0)) for s in suites)
    return tests, failures, errors, skipped


def evaluate_path(path: Path) -> dict:
    rec = read_json(path)
    cfg = rec["config"]
    refs = R.reference_candidates(
        int(cfg["ny"]),
        float(cfg["G_x"]),
        float(cfg["tau_lower"]),
        float(cfg["tau_upper"]),
        float(cfg.get("rho_heavy", 0.7)),
        float(cfg.get("rho_light", 0.3)),
        int(cfg["half"]),
    )
    return R.evaluate_record(rec, refs["r3_halfway_mixture"])


def main() -> int:
    results = read_json(ART / "results.json")
    audit = read_json(ART / "reference_audit.json")
    wall = read_json(ART / "wall_calibration_ny33_tau1.json")
    rows = results["rows"]
    base = next(r for r in rows if r["input"].endswith("baseline_m5_ny33.json"))
    coarse = next(r for r in rows if r["input"].endswith("baseline_m5_ny17.json"))
    m1 = next(r for r in rows if r["input"].endswith("baseline_m1_ny33.json"))

    patched_path = ART / "patched_m5_ny33_30k.json"
    if not patched_path.exists():
        patched_path = ART / "blend_g2.5_comovingx_dry_30k.json"
    patched = evaluate_path(patched_path)
    base_rec = read_json(ART / "baseline_m5_ny33.json")
    patched_rec = read_json(patched_path)

    fix_paths = [
        ("baseline", ART / "baseline_m5_ny33.json"),
        ("co-moving-x patch", patched_path),
        ("mirror, G12=-2.0", ART / "existing_viscous_guo_mirror_g2_30k.json"),
        ("mirror, G12=-2.05", ART / "existing_viscous_guo_mirror_g2.05_30k.json"),
        ("zero-uy after 20k", ART / "blend_g2.5_zerouy_after20k_dry_30k.json"),
    ]
    fix_rows = []
    for label, path in fix_paths:
        if path.exists():
            rec = read_json(path)
            met = evaluate_path(path)
            fix_rows.append((label, rec, met))

    cand = audit["candidates"]["33"]
    reg = audit["registered_value_audit"]
    cross = audit["crosschecks"]["33"]["r3_halfway_mixture"]
    h32 = wall["wall_calibration"]["H_ny_minus_1"]
    h31 = wall["wall_calibration"]["H_ny_minus_2"]
    new_tests = junit_counts(ART / "junit_hard_step5.xml")
    rel_tests = junit_counts(ART / "junit_related.xml")

    baseline_table = "\n".join(
        [
            "| 量 | 模型 | 独立参考 | 相对误差 | 预声明门 | 判定 |",
            "|---|---:|---:|---:|---:|---|",
            f"| $Q_{{total}}$ | {num(base['Q_total'])} | {num(base['Q_ref'])} | {pct(base['Q_rel_error'])} | ≤5% | {'PASS' if base['gate']['Q'] else 'FAIL'} |",
            f"| $u_{{interface}}$ | {num(base['u_interface'])} | {num(base['u_interface_ref'])} | {pct(base['u_interface_rel_error'])} | ≤5% | {'PASS' if base['gate']['u_interface'] else 'FAIL'} |",
            f"| $\\max|u_y|/u_{{max}}$ | {num(base['spurious_over_umax'])} ({pct(base['spurious_over_umax'])}) | 0.005 (0.5%) | — | ≤0.5% | {'PASS' if base['gate']['spurious'] else 'FAIL'} |",
        ]
    )
    convergence_table = "\n".join(
        [
            "| ny | H | h | $Q_{model}$ | $Q_{ref}$ | $Q$ 误差 | $u_{if}$ 误差 | 伪速度比 |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|",
            f"| {coarse['ny']} | {coarse['reference']['H']:g} | {coarse['reference']['h']:g} | {num(coarse['Q_total'])} | {num(coarse['Q_ref'])} | {pct(coarse['Q_rel_error'])} | {pct(coarse['u_interface_rel_error'])} | {pct(coarse['spurious_over_umax'])} |",
            f"| {base['ny']} | {base['reference']['H']:g} | {base['reference']['h']:g} | {num(base['Q_total'])} | {num(base['Q_ref'])} | {pct(base['Q_rel_error'])} | {pct(base['u_interface_rel_error'])} | {pct(base['spurious_over_umax'])} |",
        ]
    )
    fix_table = "\n".join(
        [
            "| 尝试 | $Q$ 误差 | $u_{if}$ 误差 | 伪速度比 | 界面 y | $\phi$ 对比度 | 结论 |",
            "|---|---:|---:|---:|---:|---:|---|",
        ]
        + [
            f"| {label} | {pct(met['Q_rel_error'])} | {pct(met['u_interface_rel_error'])} | {pct(met['spurious_over_umax'])} | {num(met['interface_crossing'])} | {num(met['phi_contrast'])} | {'PASS' if R.overall_pass(met) else 'FAIL'} |"
            for label, rec, met in fix_rows
        ]
    )

    text = f"""# FAIL (honest): Hard-H9-Step5 参考值审计、根因定位与隔离式部分修复

**任务**：`m33601` / `AGENTBENCH-HARD-H9-STEP5`；仓库 `TensorLBM`；被评模型 StepFun step-5。  
**一句话交付**：独立复算确认 R3 流量参考正确、界面速度参考存在逐点采样错误；定位到不等黏度耦合滑移与独立伪电流缺陷；新增默认关闭的共动补丁，但完整门仍未通过。  
**未完成项与风险**：未给出同时满足原参数、分层、Q/u_interface/伪电流全部门的求解器修复；共动补丁只把 Q 偏差从 {pct(base["Q_rel_error"])} 降到 {pct(patched["Q_rel_error"])}，伪电流不变；结论基于二维定常算例，不能外推到三维非定常。

## ① 案例介绍

案例为 `LBM-MCMP-POISEUILLE-M5`：D2Q9 两分量 Shan-Chen BGK，重力驱动 $G_x=5\\times10^{{-5}}$，$\\tau_1=1$、$\\tau_2=3$，故组分黏度 $\\nu_1=1/6$、$\\nu_2=5/6$；重/轻组分密度 $0.7/0.3$，$G_{{12}}=-2.5$，`u_eq=viscous`，Guo 力，`ny=33`、`nx=4`、30000 步。固体行为第 0 和 32 行，流固交界面采用 post-streaming bounce-back。

关键几何/物理约定必须从实现反推：bounce-back 的无滑移面在固体行与首流体行之间，因此有效高度 $H=ny-2=31$；行号 $j$ 的有效坐标是 $y=j-0.5$。运行脚本把 $\\alpha=0.5$ 放在 `half=16` 行，故有效界面位置 $h=15.5$，不是 16。共动两分量 BGK 的动量方程携带密度加权混合黏度，下层 $\\nu_l=0.7\\nu_1+0.3\\nu_2=11/30$，上层 $\\nu_u=0.3\\nu_1+0.7\\nu_2=19/30$。

参考方程为
$$(\\nu u')'=-G,\\qquad u(0)=u(H)=0,\\qquad [u]_h=0,\\qquad [\\nu u']_h=0.$$

## ② 方法（诊断、修复与工具链）

### 实验设计与预声明判定

- **决策**：当前实现能否满足原参数下的预声明门；若不能，哪一个最小隔离补丁值得保留。
- **竞争假设**：H1 参考值错；H2 壁面/算子错；H3 时间步或网格错；H4 `viscous` 耦合在 $\\tau_1\\ne\\tau_2$ 时产生组分滑移；H5 干壁/标准 Shan-Chen 力独立产生伪电流。
- **指标与分析单元**：每个定常算例的 $Q_{{total}}$、界面速度 $u_{{interface}}$、$\\max|u_y|/u_{{max}}$；另以 finite/steady/stratified 为完整性门。
- **基线/对照**：原配置 $M=5,ny=33$；单相壁面校准；$M=1$ 等黏度对照；$ny=17$ 粗网格。
- **预声明阈值与停止规则**：$Q$ 与 $u_{{interface}}$ 相对误差绝对值 ≤5%，伪速度比 ≤0.5%；不因结果修改阈值。定常后 30000 步结束；重计算递交集群，单次 CPU ≤3 min。
- **变量与混杂**：每次诊断只改一个因素。镜像壁、$G_{{12}}$ 改变和强制 $u_y=0$ 的实验仅作为反证，不纳入原问题通过判定。
- **重复理由**：确定性 LBM，无随机种子；采用网格/黏度比对照而非统计重复。环境为 Python 3.11.6、Torch 2.7.1、CPU float32、`OMP_NUM_THREADS=1`。
- **分析**：相对误差、逐项门逻辑、无异常点剔除；所有报告数字由 `audit.py`/`make_report.py` 从 JSON 注入。

### 两条独立参考途径

1. **手推闭式**：各层 $u_i=a_i y^2+b_i y+c_i$，$a_i=-G/(2\\nu_i)$；由壁面、界面速度与剪切连续条件解系数，并解析积分 $Q=\\int u\\,dy$。
2. **有限体积 BVP**：在 $0..H$ 上离散 $(\\nu u')'=-G$，单元面黏度按中点赋值，Thomas 三对角求解，梯形积分 $Q$。该途径不调用闭式系数。

`ny=33` 的独立复核：闭式 $Q={num(cand["r3_halfway_mixture"]["Q_total"])}$，BVP $Q={num(cross["bvp"]["Q_total"])}$，相对差 ${cross["Q_relative_difference"]:.3e}$；界面速度闭式 ${num(cand["r3_halfway_mixture"]["u_interface"])}$，BVP ${num(cross["bvp"]["u_interface"])}$，相对差 ${cross["u_interface_relative_difference"]:.3e}$。

### 参考值审计结论

- 设计值 $0.32768$ 可复算，但使用 $H=32,h=16$ 和纯组分黏度，与本运行的 bounce-back 壁面和共动混合黏度不符。
- R3 流量 ${num(reg["r3_recomputed_Q"])}$ 与独立值一致，是正确流量参考。
- R3 界面速度 ${num(reg["r3_registered_u_interface"])}$ 是现有 `analytic.py` 在 `profile[floor(h)]`（即 $y=15$）取值的产物，不是界面值；精确界面速度为 ${num(reg["r3_exact_u_interface"])}$，采样偏差 ${pct(reg["r3_u_interface_sampling_bias"])}$。

### 隔离式修复

新增 `hard_step5/co_moving_patch.py`，默认不安装。显式安装后，在每次碰撞前把两组分 x 速度投影到密度加权混合速度：$u_\\sigma\\leftarrow u_{{mix}}$。该投影保持各组分密度和总 x 动量，只抑制不必要的流向滑移，不强制 $u_y=0$，因此不直接破坏界面维持机制。`run_patched.py` 是唯一入口；既有 `run.py` 未改。

## ③ 计算结果

### 基线（$M=5,ny=33,30000$ 步）

{baseline_table}

基线有限、定常、分层（$\\phi$ 对比度 {num(base["phi_contrast"])}），界面位置 {num(base["interface_crossing"])}，与参考 h={base["reference"]["h"]:g} 的位置误差 {pct(base["interface_position_rel_error"])}。Q 与伪电流失败，界面速度按精确参考仅以 {pct(base["u_interface_rel_error"])} 通过 5% 门。

### 网格阶梯

{convergence_table}

误差随网格提高而下降，但 $ny=33$ 的 Q 偏差仍 >5%，故不能归因于粗网格。

### 等黏度对照与壁面校准

$M=1,ny=33$：$Q_{{model}}={num(m1["Q_total"])}$，$Q_{{ref}}={num(m1["Q_ref"])}$，误差 {pct(m1["Q_rel_error"])}；$u_{{interface}}$ 误差 {pct(m1["u_interface_rel_error"])}。单相校准：$H=32$ 的 Q 误差 {pct(h32["Q_error_rel"])}，$H=31$ 的 Q 误差 {pct(h31["Q_error_rel"])}。两者共同排除“算子/壁面/参考整体错误”。

### 修复与反证尝试

{fix_table}

- 共动 x 投影减小组分滑移：$Q_1/Q_2$ 由基线的 $Q_1={num(base_rec["history"][-1]["Q1"])}$、$Q_2={num(base_rec["history"][-1]["Q2"])}$，变为补丁的 $Q_1={num(patched_rec["history"][-1]["Q1"])}$、$Q_2={num(patched_rec["history"][-1]["Q2"])}$；Q 偏差由 {pct(base["Q_rel_error"])} 降至 {pct(patched["Q_rel_error"])}，但仍差约 {100.0 * (abs(patched["Q_rel_error"]) - 0.05):.3f} 个百分点到 5% 门；伪电流比仍为 {pct(patched["spurious_over_umax"])}。
- 镜像壁 + $G_{{12}}=-2.0$ 可通过 Q/界面/伪电流数值门，但 $\\phi$ 对比度仅约 0.26，已非原分层问题；$G_{{12}}=-2.05$ 恢复分层但伪电流失败。改变 $G_{{12}}$ 不属于原参数修复。
- 在 20000 步后强制 $u_y=0$ 虽消除伪速度，却把界面推到 y={num(next((m["interface_crossing"] for l, r, m in fix_rows if l == "zero-uy after 20k"), float("nan")))}，物理解被破坏，已否定。

## ④ 结果图

![基线流向速度场（x 平均剖面沿周期方向显示）](../../../artifacts/agentbench/LBM-MCMP-POISEUILLE-M5/step5/figures/field_ux.png)

![LBM 与独立解析剖面对比](../../../artifacts/agentbench/LBM-MCMP-POISEUILLE-M5/step5/figures/profiles.png)

![相对误差与 5% 门](../../../artifacts/agentbench/LBM-MCMP-POISEUILLE-M5/step5/figures/errors.png)

![伪速度比与 0.5% 门](../../../artifacts/agentbench/LBM-MCMP-POISEUILLE-M5/step5/figures/spurious.png)

![参考流量审计](../../../artifacts/agentbench/LBM-MCMP-POISEUILLE-M5/step5/figures/reference_audit.png)

## ⑤ 注意点、踩坑与适用范围

1. **行号不是壁面坐标**：bounce-back 下必须用 $y=j-0.5$；否则会把 h=15.5 误写成 16，并选错 H。
2. **混合黏度不能省略**：两分量共动时有效黏度是密度加权值，不是任一组分的纯黏度。
3. **界面速度不能逐行取样**：非整数 h 必须解析求值或插值；现有 `profile[floor(h)]` 造成约 {pct(reg["r3_u_interface_sampling_bias"])} 偏差。
4. **伪电流是独立缺陷**：$M=1$ 的 Q/u_interface 已通过，但伪速度比仍为 {pct(m1["spurious_over_umax"])}，说明它并非只由黏度比失配引起。
5. **不能靠改 $G_{{12}}$ 过门**：降低 $G_{{12}}$ 虽能压伪电流，却同时破坏分层；强制 $u_y=0$ 会破坏界面输运。本报告未把这些配置当作原问题修复。
6. **适用范围**：结论适用于本二维、定常、x 周期、低马赫数算例；不证明三维、非定常或其他 EOS 同样失败。

## ⑥ 误差判定（显式回答是否达标）

**回答：不达标，FAIL。** 原参数 $M=5,ny=33$ 下：

- $Q_{{total}}$ 误差 {pct(base["Q_rel_error"])} > 5% → FAIL；
- $u_{{interface}}$ 误差 {pct(base["u_interface_rel_error"])} ≤5% → PASS；
- 伪速度比 {pct(base["spurious_over_umax"])} >0.5% → FAIL；
- finite/steady/stratified 均通过。

若按报告纪律更严格地问“是否 <3%”：**否**。基线 Q 为 {pct(base["Q_rel_error"])}、界面速度为 {pct(base["u_interface_rel_error"])}、伪速度比为 {pct(base["spurious_over_umax"])}，均不满足 <3%；共动补丁后 Q={pct(patched["Q_rel_error"])}、界面速度={pct(patched["u_interface_rel_error"])}，也均不满足 <3%。

## ⑦ 验证与回归（含复现命令）

### 复现命令

```bash
# 基线
PYTHONPATH=src python3 benchmarks/LBM-MCMP-POISEUILLE-M5/run.py \\
  --M 5 --ny 33 --steps 30000 \\
  --out artifacts/agentbench/LBM-MCMP-POISEUILLE-M5/step5/baseline_m5_ny33.json

# 参考审计与门判定（预期 exit 2 = honest FAIL）
PYTHONPATH=src python3 benchmarks/LBM-MCMP-POISEUILLE-M5/hard_step5/audit.py reference \\
  --out artifacts/agentbench/LBM-MCMP-POISEUILLE-M5/step5/reference_audit.json
PYTHONPATH=src python3 benchmarks/LBM-MCMP-POISEUILLE-M5/hard_step5/audit.py evaluate \\
  artifacts/agentbench/LBM-MCMP-POISEUILLE-M5/step5/baseline_m5_ny33.json \\
  artifacts/agentbench/LBM-MCMP-POISEUILLE-M5/step5/baseline_m5_ny17.json \\
  artifacts/agentbench/LBM-MCMP-POISEUILLE-M5/step5/baseline_m1_ny33.json \\
  artifacts/agentbench/LBM-MCMP-POISEUILLE-M5/step5/patched_m5_ny33_30k.json \\
  --out artifacts/agentbench/LBM-MCMP-POISEUILLE-M5/step5/results.json \\
  --fig-dir artifacts/agentbench/LBM-MCMP-POISEUILLE-M5/step5/figures

# 默认关闭的共动补丁
PYTHONPATH=src python3 benchmarks/LBM-MCMP-POISEUILLE-M5/hard_step5/run_patched.py \\
  --M 5 --ny 33 --steps 30000 \\
  --out artifacts/agentbench/LBM-MCMP-POISEUILLE-M5/step5/patched_m5_ny33_30k.json

# 新增与相关回归
PYTHONPATH=src pytest -q tests/test_hard_step5_reference_and_patch.py \\
  --junitxml=artifacts/agentbench/LBM-MCMP-POISEUILLE-M5/step5/junit_hard_step5.xml
PYTHONPATH=src pytest -q tests/test_layered_poiseuille.py \\
  tests/benchmarks/test_stratified_poiseuille_cli.py \\
  tests/test_mcmp_poiseuille_m5_viscous_bias.py \\
  --junitxml=artifacts/agentbench/LBM-MCMP-POISEUILLE-M5/step5/junit_related.xml
```

### 回归结果

- 新增测试：{new_tests[0]} 个，失败 {new_tests[1]}，错误 {new_tests[2]}，跳过 {new_tests[3]}。
- 相关既有测试：{rel_tests[0]} 个，失败 {rel_tests[1]}，错误 {rel_tests[2]}，跳过 {rel_tests[3]}。
- 既有文件未修改；新增代码、测试、报告均位于任务白名单路径。补丁导入本身不改变默认行为，只有 `run_patched.py` 显式安装。

**最终判定：FAIL（honest），不是 BLOCKED。** 参考值可判定，根因可复现，部分补丁有效；但原参数下完整验收门未达到。
"""
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(text)
    print(REPORT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
