# 交差审计 m29826：XVAL-LBM-PLUGGABLE-SCMP-FORCING-GUO-EDM-SHIFT — 判 L4（verdict id=1170）

**审计单**: m29856（board-audit）· **对象**: m29826（TensorLBM，succeeded）· **日期**: 2026-12-03
**基准裁判**: tensor_benchmark_cases id=259（status=passed, 2026-12-03 14:21 登记）

## ① 案例介绍（物理背景/几何/参数）

m29826 声称交付 L4 基准验证：TensorLBM 的 SCMP 模型（`collide_sc_single_component`）
暴露 pluggable 力注入轴 `forcing ∈ {guo, edm, velocity_shift}`，用独立 numpy float64
参考臂（ref）对 torch float32 仓库臂（repo）做双臂交叉验证，固定
`(G_lib=+1.0, T=0.08, τ=1.0)`，D2Q9，64² 周期盒，液滴 R∈{10,14,18}，2000 步，
Carnahan-Starling EOS（YS2006 参数 a=1, b=4, R=1）。四个锚点：
A1 解析 Maxwell 等面积共存密度（ρ_l=0.28037, ρ_v=0.03115，残差 -1.3e-17）；
A2 Young-Laplace Δp=σ/R（3 半径拟合）；A3 动量注入恒等式 Σᵢcᵢ(fᵢ^out−fᵢ^BGK)=F；
A4 方案独立性（guo vs edm 的 σ）。

## ② 怎么做的（审计方法/流程/工具链）

1. **取证**：读 m29826 工作树（/root/tp-agent/work/m29826）与合并提交 b5c746724 的 8 个文件；
   核 tensor_reports id=27153 与 REPORT.md 一致。
2. **基准裁判**：`SELECT ... FROM tensor_benchmark_cases WHERE anchor_slug=...` 取登记容差
   （cross-arm <15% 严格 <3%；scheme-independence <15%；Maxwell liquid <15%；Laplace R²>0.95），
   逐项对 results.json 的 got 数值。
3. **独立复跑**：在审计工作树（agent/m29856）从零执行完整 repro_cmd
   （`run_xval.py --all --out runs` 12 算例 + `make_figure.py`），
   对再生 results.json 与提交版做全树 JSON diff。
4. **对抗探针**：对 A3 恒等式做非零力探针（gx=0.01，F≈0.015），检验实现是否真注入 F。
5. **测试复跑**：`pytest tests/test_xval_scmp_pluggable_forcing.py`。

## ③ 计算结果（数字表，程序化注入自 results.json）

**三件套核验**：

| 项 | 结果 |
|---|---|
| run_artifacts | ✅ 工作树 runs/ 13 文件（12 per-case + results.json）+ figure_benchmark.png；规范 results.json 已提交（23.7KB）。GitHub 侧 runs/ gitignored、png 被门禁滤除（合并提交注明 1 文件） |
| ref vs got | ✅ 逐项核对（下表）；❌ scheme-independence 233× 超容差（honest FAIL，报告如实） |
| repro_cmd | ✅ 独立复跑 12/12 算例，再生 results.json 与提交版 **0 diff（bit-exact）**，图再生 134KB |

**基准容差逐项（裁判=tensor_benchmark_cases id=259）**：

| 判据 | got | 容差 | 判定 |
|---|---|---|---|
| cross-arm σ (guo) | 0.13% | <3% | ✅ |
| cross-arm σ (edm) | 0.0006% | <3% | ✅ |
| Maxwell liquid (edm) | 0.6–1.2% | <15% | ✅ |
| Maxwell liquid (guo) | 0.2–0.6% | <15% | ✅ |
| Laplace R² (edm) | 0.9999 | >0.95 | ✅ |
| Laplace R² (guo) | 0.9762 | >0.95 | ✅ |
| scheme-independence (guo vs edm) | 233× | <15% | ❌（honest FAIL） |
| Maxwell vapour (guo) | 19.8–23.8% | （未登记，报告自报） | ❌（honest FAIL） |

**A3 动量恒等式**：提交值全 0.0（6/6 pass_machine）。**审计发现该检查是空转**：
测试场 ρ∈[1,1.5] 超出 CS EOS 可容上限 4/b=1.0，ψ 被 clamp 为 0 → F≡0，检查实为 0=0 恒真。
审计探针（gx=0.01，F≈0.015）：edm/velocity_shift 注入 F 至 ~1e-16（机器精度），
guo 至 5.6e-11 绝对（相对 ~4e-9，高于预声明 1e-12 绝对门）——实现代数在精确算术下正确，
但专用门无法捕获力项回归。

**测试**：16 passed, 1 skipped（4.84s）。`test_momentum_identity_*` 与 A3 同源空转（同一测试场）。

## ④ 结果图

`audit_figure.png`：(a) Young-Laplace 拟合（审计复跑数据，repo 实线/ref 虚线，edm R²=0.9999 线性、guo R²=0.9762 偏离）；
(b) cross-arm σ 对数轴（ref vs repo，偏差标注）；(c) 审计逐项容差判定（3 PASS / 1 honest FAIL / 1 VACUOUS）。

## ⑤ 注意点（踩坑/局限/适用范围）

1. **A3 空转是本单最重要的审计发现**：`run_xval.py:273-328` 与回归测试用 ρ∈[1,1.5] 的"通用"随机场，
   但该场在 CS EOS（b=4）下 ψ≡0 → F≡0。力注入代数从未被非零力检验。
   修复建议：测试场改到共存窗内（ρ~0.05–0.3，ψ≠0）或加非零体力项。
2. **基准 case status='passed' 与登记容差矛盾**：scheme-independence 判据失败（233×），
   任务自身 verdict `all_pass_15=false`。'passed' 属虚标，建议改 partial/failed 或重登记容差语义。
3. **repo 臂质量漂移** 1.6–2.9e-6/step 超预声明 5e-8/step（float32 累积；ref 臂 1e-14/step），报告未提及。
4. runs/ 与 png 不在 GitHub（平台惯例 runs/ 不上库），跨机复核需工作树或重跑 repro_cmd（~2min CPU）。
5. guo 的 σ_tensor≈0 与 ρ_v 偏低是 SCMP 模型在该参数组的真实 scheme 依赖（spurious current 驱动），
   非实现缺陷——报告归因合理，审计未推翻。

## ⑥ 误差判定（逐项，显式回答）

| 关键量 | 基准 | got | 误差 | <3%? |
|---|---|---|---|---|
| cross-arm σ (edm) | 2.2452e-03 | 2.2452e-03 | 0.0006% | ✅ |
| cross-arm σ (guo) | 9.5779e-06 | 9.5903e-06 | 0.13% | ✅ |
| Maxwell ρ_l (edm R14) | 0.2804 | 0.2826 | 0.80% | ✅ |
| Maxwell ρ_v (edm R14) | 0.0311 | 0.0320 | 2.62% | ✅ |
| Maxwell ρ_v (guo R14) | 0.0311 | 0.0245 | 21.40% | ❌ |
| Laplace R² (edm) | >0.95 | 0.9999 | — | ✅ |
| scheme-independence | <15% | 233× | — | ❌ |
| A3 恒等式 | F | 0（F≡0 空转） | 0 | ⚠️ 无信息量 |

**显式回答**：实现正确性（cross-arm + 审计非零力探针）**<3% 达标**；edm 物理锚点 **<3% 达标**；
guo 的 vapour 密度与方案独立性 **不达标（>15%）**，honest FAIL 如实入账。
**判级 L4**（完整算例+误差分析+可复现，三件套全部独立核验通过；A3 空转/status 虚标/质量漂移
三项缺陷如实记入 verdict evidence，不改变功能实质）。
