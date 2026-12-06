# 独立复核 R1 — LBM-SHAN-CHEN-TAU-MIX（anchor BENCH-LBM-SHAN-CHEN-TAU-MIX）

**Mission**: 30464（独立复核官）· **复核对象**: m30431 的 PASS 报告 · **Verdict**: **PASS**（独立复现）

## ① 问题 + ref 出处

**问题**：m30431 报告 TensorLBM 两组分 Shan-Chen 碰撞的**混合速度（τ 加权）方案**与
REF-OSS 公式及解析混合粘度一致（PASS，worst_rel_dev=2.65e-15）。本单不信任上轮报告，
独立复核：重跑、独立计算、核参考出处、查造假。

**ref 出处（两个独立来源，均仓内可查）**：
1. 平台 `oss_solutions` 转储
   `benchmarks/case_pool/oscillatory_cylinder_inertia/historical_survey/data/oss_solutions_dump.csv`
   行 **id=35**：`vel_mix=Σ(Vel*Rho/tau)/Σ(Rho/tau)`，repo
   `loliverhennigh/Lattice-Boltzmann-fluid-flow-in-Tensorflow`，tag
   `shan-chen-mcmp-tau-mixed-velocity`，`Domain.py:151-153`。
2. 前序交叉验证报告 `docs/XVAL-LBM-SHAN-CHEN-MCMP-TAU-MIXED-VELOCITY.md`（mission 18327）：
   独立转写同一公式 + Chapman-Enskog 连续统极限 `ν_eff=Σρ_kν_k/ρ, ν_k=c_s²(τ_k−0.5)`，
   channel 臂 PASS（ν 误差 0.007%）。

**ref 值 0.0 是「一致性」参考**（碰撞施加速度应等于公式=舍入级；总动量应守恒），
非「速度=0」——case.json/README 已明确。

## ② 方法与实现（独立复核路径）

1. **接力**：`git merge --no-edit agent/m30431`（fast-forward 语义，9 个新文件）。
2. **重跑**：`PYTHONPATH=src python benchmarks/LBM-SHAN-CHEN-TAU-MIX/run.py --out runs/lbm_shan_chen_tau_mix.json`
   （4.07s，40 例 = 8 臂 × 5 种子）→ **PASS**，worst_rel=2.65e-15，worst_mass=7.75e-16。
   与提交的 `verdict.json` **位等价**（除 runtime_s）——证明 verdict 是 run.py 真生成的，非硬编码。
3. **独立第二实现**（不 import run.py，公式用 numpy 重转写）：
   - `independent_check.py`（BGK 臂，20 例）：worst_rel=2.6492866508136334e-15（位等），worst_mass=6.72e-16；
   - `independent_check_trt.py`（TRT 臂，20 例，独立实现 TRT 碰撞）：worst_rel=2.0456389344620048e-15，
     worst_mass=7.753765530905641e-16（位等）。
4. **验收测试**：`tests/test_mcmp_tau_mixed_xval.py` → 12 passed, 1 skipped
   （含 `test_library_viscous_collision_imposes_ref_oss_velocity` max_rel_dev<1e-10、
   `test_momentum_conservation_of_coupling_modes` drift<1e-12）。

## ③ 参数表

| 轴 | 取值 | 说明 |
|---|---|---|
| collision | BGK, TRT | 单松弛 / 双松弛（TRT Λ=3/16，τ₋=½+Λ/(τ₊−½)） |
| tau_mixing | common, viscosity_weighted | τ₁=τ₂=1.0 / τ₁=1.0, τ₂=0.7 |
| density_ratio | 2, 10 | ρ₁/ρ₂ |
| seeds | 0–4 | 每臂 5 种子 |
| 网格 | 6×8 | 单步动量探针 |
| 精度 | float64 | 全链路 |

## ④ 对照表（ref vs got + 误差）

| 量 | ref | got（重跑） | 独立第二实现 | 误差 | 判定 |
|---|---|---|---|---|---|
| velocity_field（worst rel dev） | 0.0（一致性） | 2.649e-15 | 2.649e-15（BGK）/ 2.046e-15（TRT） | ~1e-15 | ✅ <3%（差 13 个量级） |
| mass_flux（worst drift） | 0.0（守恒） | 7.754e-16 | 7.754e-16 | ~1e-16 | ✅ <3% |

8 臂全部舍入级（~1e-15），无一超 3% 门。

## ⑤ 收敛性/敏感性（至少两点）

1. **种子敏感性**：5 种子 × 8 臂全部 ~1e-15，无种子依赖（worst 出现在
   BGK/viscosity_weighted/dr2/s4 = 2.649e-15，与其它种子同量级）。
2. **密度比敏感性**：dr=2 与 dr=10 的 worst_rel 同量级（2.65e-15 vs 1.71e-15），
   说明公式在强密度对比下仍精确成立（τ 加权不依赖密度比）。
3. **碰撞算子敏感性**：BGK 与 TRT 均舍入级；TRT 用 τ₋ 权重（动量松弛率）是
   REF-OSS 公式到 TRT 算子的正确推广——独立 TRT 实现确认动量守恒（7.75e-16）。

## ⑥ 失败模式与工件

- **造假检查**：`git diff origin/main HEAD` 仅 9 个新文件（benchmark 目录 + docs），
  零改动 src/tests/ref/容差；verdict.json 与重跑位等价（非硬编码）；独立第二实现复现同数。
- **未跑项**：多步时间演化（本单是单步动量探针；连续统行为由前序 XVAL channel 臂覆盖）、
  float32 臂（前序 XVAL 已覆盖）。
- **工件**：`benchmarks/LBM-SHAN-CHEN-TAU-MIX/audit.json`（本单）、
  `independent_check.py`、`independent_check_trt.py`、`runs/lbm_shan_chen_tau_mix.json`（零手抄源）。

**生态摩擦**：OSS 仓库在本沙箱不可达（前序报告已记），ref 公式以「转储+前序报告」双源确认，
非执行 OSS 代码——结论强度已在此限制内写明。

**判定**：**PASS**（独立复现，无造假迹象，ref 双源对得上）。
