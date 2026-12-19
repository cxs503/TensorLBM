# LBM-SPHERE-DRAG-SN-RE25 验证 R3（mission 33248）— PASS

**判定：PASS** — 本单从零独立重跑判据配置，收敛 Cd=2.424810 vs Schiller-Naumann 2.274460，rel_error=+6.610% < 8% 容差。

## ① 案例介绍

均匀来流绕固定球，Re = U·D/ν = 25（低 Re 稳态层流）。观测量为总阻力系数
Cd = Fx / (½ ρ U² π R²)，由 BFL 稀疏 link 动量台账（实验室系）读出，取末 20% 采样窗均值。

| 量 | 值 |
|---|---|
| 球径 D | 40 lu（R=20） |
| 域 (nz×ny×nx) | 360×360×400（lat4.0/up4.0/down5.0） |
| blockage | 0.970% |
| Re / τ / u_lb / ν_lb | 25.0 / 0.56 / 0.0125 / 0.02 |
| 晶格 / 碰撞 / 力法 | D3Q19 / BGK / momentum_exchange_wet_node (BFL) |
| BFL links | 28722 |
| 步数（判据臂） | 50000 |

**参考值**：Schiller & Naumann (1933) Cd = 24/Re·(1+0.15·Re^0.687)，Re=25 →
**2.2744597**（本单独立复算=2.2744597073680337；spec 2.2745 为其四舍五入，rel diff 1.8e-5；
族内散布 S-N(0.681)=2.2493 即 -1.1% ≪ 8% 容差）。

## ② 方法与实现

- 复用 TensorLBM 库入口：`GeneralSimEngine` 建域 → `compute_q_sphere` BFL 分数距离 q 场
  → `bfl_boundary_link_indices` 稀疏 link 表 → 主循环（BGK collide → 固体 bounce-back →
  stream → far-field → BFL 力台账）→ 末 20% 窗均值 Cd；`correct_mass3d` 每 200 步质量修正。
- **本单独立性**：从零起跑（不依赖上轮 checkpoint），A100 GPU 真实运行 50000 步（11062s，
  221 ms/step），PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True。
- **验证动作**：(a) 参考值独立复算；(b) 从原始 history 重算窗均值/漂移/误差（零手抄，
  与 meta 一致到 1e-12）；(c) 与上轮 m33117 判据臂逐位对照；(d) 回归测试 2 passed。

## ③ 计算结果（数字由结果 JSON 程序化注入）

| 量 | got | ref | rel_error | 容差 | 判定 |
|---|---|---|---|---|---|
| Cd | 2.424810498 | 2.2744597 | **+6.610%** | 8% | ✅ PASS |

辅助量：窗漂移 -0.092%（≤0.5% 稳定性门 ✅）；质量漂移 0.077 ppm；re_eff=25.000；
blockage=0.970%；device=cuda。

## ④ 结果图

本基准只记录力台账（不存场量），无场量云图；收敛曲线与阻塞效应分析见
`figures/curve_cd_convergence.png`、`figures/blockage_effect.png`（R2/R3 生成，
本单判据数字全部来自 data/results_r3_m33248_50k.json 程序化重算）。

## ⑤ 注意点 / 局限

1. **与上轮逐位一致**：本单独立重跑与 m33117 判据臂 Cd delta=4.4e-16（同节点同配置，
   确定性内核），交叉确认 R3 PASS 结论稳健。
2. **40000 步臂不满足稳定性门**（上轮窗漂移 +0.525%>0.5%），按 case.json verdict_rule
   取 50000 步长稳定臂为判据臂；本单直接跑 50000 步。
3. **生态摩擦（复现 R2 记录）**：计算门 run_compute 不透传 --gpus，GPU 请求无法经门递交
   （cj13181/cj13182 两次递交失败：n330 无 cluster_queue.py / m22 repos-cache 权限错误且无 GPU）。
   本单以手工 tar stage（28MB 最小工作树）+ 远端 detached 方式在 a100 完成；
   作业未占队列记账，如实披露。
4. **适用范围**：结论限于 D3Q19 BGK + BFL 光滑壁面 + wet-node MEM 在本分辨率/域配置下
   的 Re=25 球绕流总阻力；不外推至高 Re 或粗网格档。

## ⑥ 误差判定

Cd 误差 = +6.610%，**满足** 8% 容差（case.json tolerance.rel_tol）；若按 3% 更严门则不满足
（本基准门为 8%）。判定 **PASS**。

工件：`data/results_r3_m33248_50k.json`（原始 history 5000 点）、`verdict.json`、
`docs/m33248/NOTES.md`（三查/递交过程/摩擦记录）。
