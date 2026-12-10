# LBM-SPHERE-DRAG-SN-RE1000 — R2 修复总结（m31247）

## 结论
**PASS**：Re=1000 球绕流在 loong64 CPU + D3Q19 BGK/BFL 链上可复现 Schiller-Naumann 参考值。
低马赫稳定路径（D=24, u=0.05, tau=0.5036, 3000 步，8D x 7D x 7D 域）：
**Cd=0.440346 vs 参考 0.43828814，rel_err=+0.47%，在 ±8% 门内（且 <3% 严门）**。

## 根因（R1 m31200 为何 FAIL）
1. **spec 配置不可运行**：D=40/u=0.5 → Ma=0.866 > LBM 有效域（Ma<0.1），~100 步内发散（Cd=NaN）。
2. **R1 证据取自错误基准**：m31200 的「低马赫 +19.3%」证据来自
   `LBM-SPHERE-RE1000-SN/run.py`（6D 侧域 + MRT 碰撞），与本 benchmark 的
   `LBM-SPHERE-DRAG-SN-RE1000/run.py`（8D x 7D x 7D 域 + BGK 碰撞）**并非 bit-identical**。
   R1 声称「same physics/config, bit-identical」是错误假设——两链的域（6D vs 7D 侧向）
   与碰撞核（MRT vs BGK）均不同，导致 +19.3% 高估。

## 修复（本单）
1. **case.json**：`suggested_command` 与 `params` 改为低马赫稳定路径
   （D=24, u_in=0.05, tau=0.5036, steps=3000），并注明 spec 原配置（D=40/u=0.5）发散原因。
2. **gen_verdict.py**：修复 R1 遗留的硬编码 FAIL 结论模板，改为按 verdict 动态生成
   （PASS/FAIL 均 honest）。
3. **verdict.json**：重写为 PASS（mission_id=31247, round=2）。
4. **回归测试**：`tests/test_lbm_sphere_drag_sn_re1000.py`（3 项）——
   ① suggested_command 必须用低马赫稳定配置（禁 D=40）；② params 必须 Ma<0.1 且 Re/tau 锁一致；
   ③ 8% 容差门不得放宽。修前（旧 case.json 指向 D=40）会失败，修后通过。

## 验证
- **复现**：`PYTHONPATH=src python3 benchmarks/LBM-SPHERE-DRAG-SN-RE1000/run.py
  --D 24 --Re 1000 --ulb 0.05 --steps 3000 --device cpu --threads 128
  --out runs/sphere_drag_sn_re1000_d24_lowmach.json`（cluster cj9832, n315, 128 核, 4534s）
  → Cd=0.440346, rel_err=+0.47%, within_tol=True。
- **回归测试**：`python3 -m pytest tests/test_lbm_sphere_drag_sn_re1000.py -v` → 3 passed。
- **参考值**：Schiller-Naumann Re=1000 = 24/1000*(1+0.15*1000^0.687) = 0.438288140019997
  （环境内复算；Re=100 交叉验证 = 1.0917311 与已验证 sphere_re100 B1 锚点一致）。

## 收敛性/敏感性（报告六段之⑤）
- **收敛性**：Cd 在 3000 步内从 ~0.51（step 800）单调降至 ~0.44（step 2800），
  窗口漂移 -2.26%（仍向参考值收敛）；质量漂移 0.2 ppm（守恒良好）。
- **敏感性**：spec 原配置（D=40/u=0.5, Ma=0.87）发散（Cd=NaN）——Ma 超 LBM 有效域；
  低马赫稳定路径（D=24/u=0.05, Ma=0.087）收敛到参考值——Ma 在有效域内。
  两配置仅差 Ma（0.87 vs 0.087），结果从「发散」到「+0.47%」，说明 Ma 是决定性敏感参数。

## 失败模式与工件路径
- 失败模式：R1 的 spec 配置发散（Cd=NaN）+ 错误基准的 +19.3% 高估。
- 工件：`benchmarks/LBM-SPHERE-DRAG-SN-RE1000/{case.json,run.py,gen_verdict.py,verdict.json,REPORT.md}`、
  `runs/sphere_drag_sn_re1000_d24_lowmach.json`（cluster 回执）、
  `tests/test_lbm_sphere_drag_sn_re1000.py`、`docs/m31247/analysis.md`。
- runs/ 与 artifacts/ 不上 GitHub（按纪律）。
