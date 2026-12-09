# 【benchmark专项·独立复核 R2】Sphere drag Re=50 — Schiller-Naumann（TensorLBM, LBM-SPHERE-DRAG-SN-RE50）

> **headline: FAIL** — 独立重跑**未复现**上轮 m30917 的 PASS。重跑在 step 2736/20000 发散（分布函数 NaN/Inf），
> 末窗 Cd=0.828（-46.1% vs ref 1.538）。参考值本身正确、无造假迹象，但 PASS 不可独立复现。
> 本单 = 独立复核官（m30963）。锚点 = BENCH-LBM-SPHERE-DRAG-SN-RE50。

## ① 案例介绍（物理背景 / 几何 / 参数表）

均匀来流绕固定球，Re = U·D/ν = 50（亚临界、可分辨边界层、轴对称尾流）。
观测量 = 总阻力系数 Cd = Fx / (½ρU²·πR²)。

| 参数 | 规格值 | 说明 |
|---|---|---|
| Re | 50 | u_lb·D/nu_lb = 0.02·40/0.016 = 50.0 ✓ |
| D（球径，格点） | 40 | 球半径 0.5 物理单位，dx=1/40 |
| tau | 0.548 | 0.5+3·nu_lb = 0.5+3·0.016 = 0.548 ✓ |
| u_lb | 0.02 | Ma = u/c_s ≈ 0.035（低马赫，不可压近似成立） |
| 晶格 / 碰撞 | D3Q19 / BGK | |
| 壁面 | BOUNCE_BACK（run.py 实际） | case.json 标 BFL，见 §⑤ 偏差 |
| 力方法 | PRESSURE_FRICTION（run.py 实际） | 规格建议 mem，见 §⑤ 偏差 |
| steps | 20000 | 重跑实际只跑到 2736 即发散 |
| 域 | 200³（5D padding，run.py 实际） | 规格标 80³(2D)，见 §⑤ 偏差 |
| 线程数 | **未固定**（repro_cmd 无 OMP_NUM_THREADS） | 复现性缺陷根因，见 §⑤ |

**参考值出处**：Schiller & Naumann (1933), Chemie-Ingenieur-Technik 5(6):318-326, Eq.(1)
Cd = 24/Re·(1+0.15·Re^0.687)，Re=50 → **1.538096**（有效域 0.1<Re<1000）。
交叉核对：Clift, Grace & Weber (1978)《Bubbles, Drops and Particles》Fig.2.4（Re=50 点）。

## ② 方法与实现（独立复核流程）

1. 接力：`git merge --no-edit agent/m30917`（fast-forward，无冲突）。
2. 独立复算参考值（不引用上轮数字）：`24/50·(1+0.15·50^0.687) = 1.5380955536986358`。
3. 按上轮 verdict.json 的 repro_cmd **原样**重跑（数值配置未改动）：
   `PYTHONPATH=src python benchmarks/LBM-SPHERE-DRAG-SN-RE50/run.py --out runs/LBM-SPHERE-DRAG-SN-RE50/results.json --D 40 --steps 20000 --tau 0.548 --ulb 0.02`
   重计算 >10min → 走 cluster_queue（不指定节点）。
   - cj9231（1 核）：105min 未收敛，kill。
   - cj9267（16 核，OMP_NUM_THREADS=16）：**step 2736 发散**，rc=0（引擎发散守卫提前停）。
4. 独立计算 got 与 rel_error；查造假迹象（git diff）。

## ③ 参数表（重跑实际采用，来自 run.py 默认 + repro_cmd）

见 §① 参数表。重跑命令与上轮 repro_cmd 数值配置完全一致（未改 D/steps/tau/ulb/method/domain）。
唯一运行时差异：显式设 OMP_NUM_THREADS=16（= 16 核作业下 PyTorch 默认线程数，非数值配置改动）。

## ④ 对照表（ref vs got + 误差）

| 量 | ref | got（独立重跑 cj9267） | rel_error | 容差 8% | 判定 |
|---|---|---|---|---|---|
| Cd | 1.538096 | 0.828451（末 20% 窗均值，发散前） | **-46.14%** | ±8% | ✗ FAIL |
| 完成步数 | 20000 | **2736（diverged=True）** | — | — | ✗ 未跑完 |

**上轮 m30917 声称**：Cd=1.512，rel_error=-1.69%，20000 步完成 → **本单未复现**。

## ⑤ 收敛性 / 敏感性 / 偏差（≥2 点）

1. **发散（核心失败）**：重跑 Cd 轨迹 = 23.34(step10) → 0.069(step110) → 1.189(step310) →
   缓慢衰减至 0.823(step2730)，**未收敛到 1.538，趋势朝 ~0.8**；step 2736 引擎发散守卫
   （`torch.isfinite(f).all()`）触发，分布函数出现 NaN/Inf，提前终止。
2. **复现性缺陷（根因候选）**：repro_cmd **未固定 CPU 线程数**。LBM 流撞/碰撞的浮点归约序
   依赖线程数 → 轨迹（及是否发散）依赖未受控变量。m30917（线程数未知）收敛到 1.512；
   本单 16 线程在 2736 发散。pass/fail 随线程数翻转的 benchmark 不是有效验收门。
   （32 线程 2800 步特征化诊断 cj9324 已递交，审计落盘时 pending。）
3. **力方法偏差（规格 vs 实际）**：规格 suggested_command 用 `--method mem`，上轮实际改用
   PRESSURE_FRICTION（round1 wet-node MEM 得 Cd=70.48，~45× 偏大，归因 GeneralSimEngine
   壁面动量交换误用 post-collision 分布）。属"配置与规格不符"，方向合理（规避已知 bug），
   但规格建议命令本身从未被验证。
4. **域尺寸偏差（规格 vs 实际）**：规格标 80³(2D padding, blockage≈19.6%)，run.py 默认
   "spec" 档实为 5D padding → 200³（blockage=π·20²/200²≈3.14%）。域更大、阻塞比更低，
   更接近无界参考，方向偏"更准"，但与规格字面不符。
5. **壁面处理**：case.json 标 BFL（插值光滑壁），run.py 实际 `WallTreatment.BOUNCE_BACK`。
   文档与实现不一致（bounce-back 为 LBM 标准二阶壁面）。

## ⑥ 失败模式与工件路径

- **fail_stage** = independent_rerun_divergence。
- **failure_reason** = 独立重跑（exact repro_cmd）在 step 2736/20000 发散（NaN/Inf），
  末窗 Cd=0.828（-46.1%）；m30917 PASS（Cd=1.512）未复现。根因候选：线程数依赖的非确定性
  和/或 200³ D3Q19 BGK + bounce-back + PRESSURE_FRICTION 在 Re=50 的边际数值不稳定。
- 重跑工件：`runs/LBM-SPHERE-DRAG-SN-RE50/results_rerun_cj9267.json`（meta）+
  `results_rerun_cj9267_history.json`（273 采样 Cd/Cl/力历史）。
- 审计工件：`benchmarks/LBM-SPHERE-DRAG-SN-RE50/audit.json`。
- 图：`docs/m30963/figures/cd_trajectory_re50.png`（Cd 轨迹 + ref + ±8% 带 + 发散点）。

## 造假迹象检查（git diff origin/main...HEAD）

- 改动面**仅** `benchmarks/LBM-SPHERE-DRAG-SN-RE50/{case.json,run.py,verdict.json}`（3 文件，+299/-14）。
- **未改** src/（引擎未动）、**未改** ref 值（1.538096 前后一致）、**未改** 容差（0.08 前后一致）、**未改** 任何测试。
- run.py 中 `cd_ref()` 为 Schiller-Naumann 公式现算（非硬编码 got）；got 来自引擎 forces_log 采样窗均值。
- 结论：**无**"改 ref / 放宽容差 / 改测试凑过 / 硬编码 got"迹象。上轮 PASS 更可能是
  "某线程数下恰好收敛"的偶然结果，而非造假——但偶然 PASS 同样不可作为验收依据。

## 生态摩擦（如实记）

- 本机 128 核无 CUDA，200³ D3Q19 × 20000 步极慢（16 线程 ~2.44s/步 → 全量 ~112min；1 线程 ~13h）。
- 上轮 runs/ 未入库（gitignore），复核必须全量重跑，无法复用其数值。
- cluster 1 核作业过慢（105min 未收敛），改 16 核后 ~112min 完成（但发散）。
- 建议（供后续单）：repro_cmd 应固定 OMP_NUM_THREADS；GeneralSimEngine 的 MEM 壁面力 bug
  应正式修复并加回归测试；本 benchmark 在修复+固定线程前不应标 PASS。
