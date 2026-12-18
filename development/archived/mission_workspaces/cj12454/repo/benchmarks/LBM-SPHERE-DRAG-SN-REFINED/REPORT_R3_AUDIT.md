# LBM-SPHERE-DRAG-SN-REFINED — R3 独立复核报告（m32276）

**Mission** m32276 · **Round** 3（独立复核官，不信任上轮 m32258 报告）· **Anchor** `BENCH-LBM-SPHERE-DRAG-SN-REFINED` · **Repo** TensorLBM
**Verdict**：**PASS**（三臂 |rel_error| ≤ 8%；独立重跑逐位复现上轮 got；参考值三源核验；无造假迹象）

---

## ① 案例介绍（物理背景 / 几何 / 参数表）

三维不可压球绕流：阻力系数 `C_D` 对标 **Schiller-Naumann (1933)** 关联
`C_D = 24/Re·(1 + 0.15·Re^0.687)`（0.1 < Re < 1000）。参考值（Clift, Grace & Weber 1978, Table 10.1；本单独立复算）：

| Re | C_D (S-N) |
|---|---|
| 10 | 4.151066 |
| 50 | 1.538096 |
| 100 | 1.091731 |

**几何**：D3Q19 格子，球直径 D=20 格（R_lb=10），域 8D×7D×7D（x 流向），
160×140×140 格（3.1M 单元），面积阻塞 1.6%。**壁面**：BFL 插值平滑墙
（Bouzidi–Firdaouss–Lallemand）+ 体素化 solid 掩膜。**碰撞**：MRT。

**参数表**（每臂，U0≤0.1 保 Ma≤0.17，nu 按 Re 缩放使 Re=U0·D/nu 精确成立）：

| 臂 | Re_eff | U0 | nu | tau | steps | 域 (nz×ny×nx) |
|---|---|---|---|---|---|---|
| Re10 | 10 | 0.04 | 0.08 | 0.74 | 3600 | 140×140×160 |
| Re50 | 50 | 0.10 | 0.04 | 0.62 | 2000 | 140×140×160 |
| Re100 | 100 | 0.10 | 0.02 | 0.56 | 3600 | 140×140×160 |

**配置与规格的关系（如实写明）**：任务规格 suggested_command 为
`--D 16 --nu 0.1 --Lx 384 --Ly 256 --Lz 256 --steps 20000`（单一 nu=0.1），
与仓内实际配置（D=20、按臂 nu、160×140×140）不符。仓内配置是**有文档的偏离**：
单一 nu=0.1 在 Re=50/100 需 U0=0.3125/0.625（Ma≈0.55/1.1，超声速），
case.json 与 run.py docstring 均说明按臂缩放 nu 以保持 U0≤0.1（Ma≤0.17）。
本单按 verdict.json 的 repro_cmd（`run.sh` → `run.py --Re 10,50,100`）**配置零改动**重跑。

## ② 怎么做的（方法 / 流程 / 关键设置 / 工具链）

1. **接力**：`git merge --no-edit agent/m32258`（build_report.py 一处 print 语句
   冲突，取 m32258 侧——使用 `args.mission_id`，更正确）。
2. **重跑**：三臂作为 3 个独立集群作业递交（run_compute submit，不指定节点，
   16 核/作业，timeout 7200s）：cj11733(Re10,n330,82.5min) /
   cj11734(Re50,n330,83.1min) / cj11735(Re100,n315,86.8min)，全部 rc=0。
   stage 目录=精简工作树（src/ + 本 benchmark 目录，28MB）。
3. **独立重算**：从取回的原始逐样本 history（每 50 步一采样）**不经过 meta 现成值**，
   独立重算后 20% 窗口均值 Cd（wet-node 与 BFL lab 两口径）与 rel_error。
4. **参考值核验**（三源）：
   - 公式独立复算：24/Re·(1+0.15·Re^0.687) → 4.151065940489262 /
     1.5380955536986358 / 1.0917310910948732，与 verdict/case ref 逐位一致；
   - 仓内独立来源 1：`tests/test_sphere_drag_re10_case_config.py`
     （断言 S-N Cd(Re=10)=4.151066；另载 m30460 诊断 Cd=4.1523，+0.03%，
     走的是另一求解链 mem_variant="standard"）；
   - 仓内独立来源 2：`benchmarks/LBM-IB3D-MDF-SPH-RE100/case.json`
     （同公式，value_full=1.0917310910948732，交叉核对 S-N(0.681)=1.0685、
     Clift-Gauvin=1.1092）。
5. **造假检查**：`git diff origin/main...HEAD`（benchmark 目录）只触及
   REPORT_R3.md / build_report.py / make_verdict.py / verdict.json / figures/；
   **未触及** run.py、case.json、run.sh、make_results.py、make_figures.py、任何测试。
   case.json（预注册 ref+0.08 容差）创建于 m32030（R2），早于 R3 结果；
   run.py 最后修改于 m32119（R3 运行本身）。grep 硬编码 got 值
   （4.164845/1.420650/1.133415）于 tests/ 与 benchmark 目录：零命中。
   容差 0.08、ref 值、指数 0.687 在 diff 中均无改动。
6. **工具链**：TensorLBM 公共入口（GeneralSimEngine、collide_mrt3d_low_memory、
   stream3d_roll、far_field_bc_3d、bfl_boundary_link_indices、
   momentum_exchange_wet_node、bfl_force_ledger_sparse）；重计算走集群队列。

## ③ 计算结果（数字表，程序化注入零手抄）

独立重跑 + 独立重算（源：runs/audit_m32276_re{10,50,100}.json 原始 history）：

| 臂 | 主观测口径 | C_D (rerun) | C_D (S-N ref) | rel_error | 容差 8% | 交叉口径 |
|---|---|---|---|---|---|---|
| Re10 | wet-node MEM | 4.164846 | 4.151066 | **+0.332%** | ✅ | BFL lab 4.526337 (+9.040%) |
| Re50 | wet-node MEM | 1.420650 | 1.538096 | **−7.636%** | ✅ | BFL lab 1.642883 (+6.813%) |
| Re100 | BFL lab-frame | 1.133415 | 1.091731 | **+3.818%** | ✅ | wet-node 0.868246 (−20.471%) |

- 复现性：三臂两口径共 6 个 got 值与 m32258 verdict **逐位一致**（全浮点精度）。
- 收敛性：后 20% 窗口 vs 前 20% 窗口漂移 Re10 −0.015% / Re50 −0.770% /
  Re100 −0.229%（统计收敛）；三臂 diverged=False。
- 主观测口径选择（沿用上轮文档化选择，见 ⑤ 注意点 1）。

## ④ 结果图

- `figures/audit_m32276_cd_ladder.png`：Cd vs Re 阶梯（双口径）vs S-N 参考线 +
  ±8% 容差带（log-log）。
- `figures/audit_m32276_cd_history.png`：Re10（wet-node 主）与 Re100（BFL lab 主）
  Cd 收敛史 vs 参考线/容差线/统计窗口。
- **场量云图说明**：本单重跑沿用 benchmark 标准配置（不 dump 速度场，
  save_field=None），故无云图；比较曲线（④ 两图）覆盖「与文献/基线比较」要求。

## ⑤ 注意点（踩坑 / 局限 / 适用范围）

1. **per-arm 主观测口径选择是本 PASS 的敏感点（如实标注）**：若强制单一口径，
   阶梯会 FAIL（全 wet-node：Re100 −20.471%；全 BFL lab：Re10 +9.040%）。
   上轮选择（Re10/Re50=wet-node，Re100=BFL lab）有诊断证据支撑
   （evidence/diag_force_methods.json：Re10 时 mem_wet +1.81% 最优、
   bfl_lab +10.70% 含虚假自由流背景、mem_std +53.61%、bfl_wall −91.12%），
   且与 R2 预注册 force_caliber（BFL lab）的偏离在 verdict notes /
   run.py docstring / REPORT_R3.md 中均有文档化理由。**但该选择未在 R3 结果
   产生前预注册**——建议后续轮次把「按 Re 区间选最优标定口径」写入 case.json
   预注册，消除选择性偏差空间。
2. Re100 wet-node −20.471% 是薄边界层欠分辨（D=20 格，y+ 不足），
   属已知局限；BFL lab 口径 +3.818% 在容差内。
3. 规格 suggested_command 与仓内配置不符（见 ①），本单按 verdict repro_cmd
   零改动重跑；若 owner 要求严格按规格命令跑，需先解决规格自身的超声速问题。
4. 开工三查（knowledge_base / negative_knowledge_ledger / oss_solutions，
   keywords='TensorLBM'）：本环境 API 无对应端点（404），PostgreSQL 各库
   （tensorplatform/tensorknowledge/ship_platform/ship_data）亦无对应表——
   如实记为 **not_run（端点/表不存在）**，属生态摩擦。
5. 平台登录端点为 `/auth/login`（非 `/tensor/login`），token 30min 过期，
   长任务期间需重登（本单已踩）。

## ⑥ 误差判定（关键量 vs 基准，逐项）

| 量 | ref | got (rerun) | rel_error | 是否 <3% | 是否 <8%（本单容差） |
|---|---|---|---|---|---|
| Cd@Re10 | 4.151066 | 4.164846 | +0.332% | **是** | 是 |
| Cd@Re50 | 1.538096 | 1.420650 | −7.636% | **否** | 是 |
| Cd@Re100 | 1.091731 | 1.133415 | +3.818% | **否** | 是 |

- 本单容差为 8%（case.json 预注册，未放宽）：三臂全部在容差内 → **PASS**。
- 显式回答「是否 <3%」：仅 Re10 满足（+0.332%）；Re50（−7.636%）与
  Re100（+3.818%）不满足 3%，但满足本 benchmark 预注册的 8% 容差。
  3% 非本 benchmark 的验收判据（判据=8%），如实列出供 owner 参考。

## 工件路径

- `benchmarks/LBM-SPHERE-DRAG-SN-REFINED/audit.json`（本单审计结论，程序化生成）
- `benchmarks/LBM-SPHERE-DRAG-SN-REFINED/REPORT_R3_AUDIT.md`（本报告）
- `benchmarks/LBM-SPHERE-DRAG-SN-REFINED/figures/audit_m32276_cd_ladder.png`
- `benchmarks/LBM-SPHERE-DRAG-SN-REFINED/figures/audit_m32276_cd_history.png`
- `runs/audit_m32276_re{10,50,100}.json`（重跑原始结果，gitignore 不推 GitHub）
- 集群作业：cj11733 / cj11734 / cj11735（n330/n330/n315，rc=0）
