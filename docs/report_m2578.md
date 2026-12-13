# 补报报告：m2578 TensorLBM P9 空化气泡验证欠账

**任务 ID**: m2578
**补报日期**: 2026-12-13
**状态**: Honest FAIL (工件缺失 / EOS 缺口阻塞)

## 1. 案例介绍 (Case Intro)

*   **案例编号**: P9
*   **案例名称**: 空化气泡 (Cavitation Bubble)
*   **物理背景**: 研究空化气泡在液体中的动力学行为，参考 **Rayleigh-Plesset (RP) 理论** 作为基准。
*   **几何/参数**: 二维/三维气泡溃灭或振荡。原计划基于 Shan-Chen 多相流模型 (SCMP) 实现。
*   **参考基准**: RP 理论解析解。

## 2. 怎么做的 (Method)

*   **方法**: 基于 TensorLBM 的 Shan-Chen 伪势多相流模型 (SCMP) + 状态方程 (EOS)。
*   **流程**:
    1.  扫描 `benchmarks/matrix.md` 发现 P9 状态为 "缺口分析完成"，标记为 "cavitation（需先修 EOS 缺口）"。
    2.  查阅 `benchmarks/gaps.md` 确认阻塞原因：
        *   **G3**: `psi_cavitation` 默认耦合参数 `G=-5.5` 无麦克斯韦 (Maxwell) 共存态，导致液枝无法稳定。
        *   **G6**: 离散实测共存密度与连续 EOS Maxwell 值不一致。
    3.  原单 m2578 意图在修复 G3 后运行 P9 验证。
*   **工具链**: TensorLBM `src/tensorlbm/multiphase.py`, `src/tensorlbm/cavitation.py`。

## 3. 计算结果 (Results)

*   **关键数字**: **未留档 (Not Archived)**。
*   **说明**: 原单 m2578 工件目录未归档，无法提取数值结果。
*   **当前状态**: 根据 `benchmarks/matrix.md`，P9 尚未入库 `verified/`。
*   **EOS 缺口现状**:
    *   G3 已部分修复：默认 `G` 改为 `+1.0` (库约定)，`G<=0` 抛出 `ValueError`。
    *   G6 未修复：离散实测密度比与 Maxwell 理论值仍有偏差（如 ratio=10 档偏差 ~2-4%）。
    *   稳定性限制：`eos_maxwell` 报告 (m18366) 显示高密度比 (100:1, 1000:1) 在百步内塌缩，伪流 Ma 超标。

## 4. 结果图 (Figures)

*   **无**。
*   **理由**: 工件缺失，无运行数据可绘图。

## 5. 注意点 (Notes)

1.  **EOS 结构性限制**: SCMP 格式在高密度比下存在结构性限制，伪流 Ma 难以降至 0.05 以下 (实测 ~0.11-0.12)。
2.  **离散 vs 连续**: 连续 EOS 的 Maxwell 等面积解在离散 SC 格式下不是精确不动点，需使用离散实测值初始化。
3.  **验证阻塞**: P9 验证被 EOS 缺口 (G3/G6) 阻塞，尚未达到 "verified" 标准 (误差 ≤3%)。
4.  **工件缺失**: 原单 m2578 未保留运行工件，本报告基于代码库状态和缺口账本如实记录。

## 6. 误差判定 (Error Analysis)

*   **判定**: **无法判定 (N/A)**。
*   **原因**:
    1.  工件缺失，无计算结果可对比。
    2.  EOS 缺口 (G6) 未完全闭合，离散基准与理论基准存在系统性偏差。
    3.  原单声明 "P9 空化验证欠账"，如实保留 FAIL 结论。

---
**报告生成**: m31914 (补报 agent)
**证据来源**: `benchmarks/matrix.md`, `benchmarks/gaps.md`, `benchmarks/eos_maxwell/evidence/m18366/REPORT.md`
