# 交差审计 m18786 — XVAL-LBM-TWO-INDEPENDENT-CONTACT-ANGLE-IMPLS（第 2 轮）

**审计单**: m29223（board-audit，owner 2026-11-11 任务榜令：结榜交差核验，非重做）
**被审对象**: m18786（TensorLBM，status=succeeded，auto-approve dev_acceptance，2026-11-13）
**审计人**: board-audit（m29223，2026-12-02）
**基准裁判**: `tensor_benchmark_cases`（anchor_slug='XVAL-LBM-TWO-INDEPENDENT-CONTACT-ANGLE-IMPLS'）

---

## 1. 案例介绍（物理背景 / 几何 / 参数）

被审交付：同一扩散界面自由能 `f=(a/4)(psi^2-1)^2+(kappa/2)|grad psi|^2` 上的**两套互不共享代码的
壁面润湿实现**——壁面通量 `kappa d_n psi=(3/4)sigma cos(theta)(1-psi^2)`（neumann_flux 臂）与
纯几何 ghost `psi_ghost=psi_0+cot(theta)|d_t psi|`（geometric_ghost 臂，无壁面自由能），外加第三臂
壁面取值 Dirichlet。基准=解析 Young 律 `cos(theta)=(3psi_w-psi_w^3)/2`（Briant–Wagner–Yeomans
PRE 69 (2004) 031602；Jacqmin JCP 155 (1999) 96），由仓内数值自由能积分独立复核
（`test_young_law_from_first_principles`）。几何：2D 静滴（sessile cap），底壁=受试角，顶壁=中性
镜像；静态 Stokes 极限，唯一无量纲组 `xi/R`。参数表（predeclared.json，冻结）：

| 网格 | ny x nx | R | xi | sigma | 角度 |
|---|---|---|---|---|---|
| baseline | 56 x 80 | 16 | 3 | 0.05 | 45/70/90/110/135 |
| refined | 112 x 160 | 32 | 6 | 0.05 | 70/90/110 |
| fine_interface | 112 x 160 | 32 | 3 | 0.05 | 45 |
| xi 敏感性 | 56 x 80 | 16 | 2/4 | 0.05 | 70/110 |

预注册判据（predeclared.json，先于运行冻结）：可测行 |err| <= 15%（双估计器）；跨臂互差 <= 15%；
估计器一致性 10° 为标记项；可测性 apex>=2xi 且 circle_rms<=0.15xi。

## 2. 怎么做的（审计方法 / 流程 / 工具链）

1. **取证**：读 m18786 result（API /tensor/missions/18786）、报告 id 17507（六段+3 图）、
   合并提交 cbed64364（PR #2334）、后续整合提交 4535e7ee4（迁移至
   development/verification/contact-angle/round-2/）。
2. **基准裁判查询**：`SELECT case_name,metric,tolerance FROM tensor_benchmark_cases WHERE
   anchor_slug='XVAL-LBM-TWO-INDEPENDENT-CONTACT-ANGLE-IMPLS'` → **0 行**（该锚点未注册基准案）。
3. **独立重推**（docs/m29223/audit_m18786.py，零手抄）：从已提交 summary.json 的 34 行原始字段
   按 predeclared 规则逐行重推 measurable/pass 标志、逐臂聚合、跨臂互差，与记录值比对。
4. **测试复跑**：`python3 -m pytest tests/test_two_impl_contact_angle.py -q`（当前 main 7921816cb）。
5. **复现复跑**：`run_xval.py sweep --workers 8 && summarize` 递交集群（run_compute，stage_dir
   直送本工作树；作业 cj6951，节点 n330），取回 summary.json 与已提交版逐键比对。
6. **判级**：L0-L5 按功能实质；级别=功能实质，附百页报告不改变级别。

## 3. 计算结果（审计数字，程序化注入）

### 3.1 验收三件套核验

| 件 | 状态 | 证据 |
|---|---|---|
| run_artifacts | **部分** | summary.json（34 行）已提交（cbed64364）；逐行 `runs/<tag>/result.json` **从未入库**（cbed64364 文件清单无 runs/）；`figures/fig1-3.png` 在 cbed64364 存在，4535e7ee4 整合时**被丢弃**（现 main 无 round-2/figures/） |
| benchmark ref vs got | **裁判表空** | tensor_benchmark_cases 该锚点 0 行；ref=解析 Young 律（自推+首原理测试复核），got 见 3.2 |
| repro_cmd 可执行 | **确认** | 集群 cj6951 复跑 verdict=PASS/34 行，判据量一致至 ~1e-9；报告内旧路径 `xval/...` 已失效（4535e7ee4 迁移），新路径 `development/verification/contact-angle/round-2/run_xval.py` 可执行 |

### 3.2 独立重推 vs 记录（audit_findings.json）

- 34/34 行 measurable/pass 标志与 predeclared 规则**零不一致**（mismatches=[]）。
- 逐臂可测行/通过行：dirichlet 5/5、neumann_flux 10/10、geometric_ghost 10/10 —— 与记录一致。
- 逐臂 max err：8.74% / 9.35% / 6.43% —— 与记录一致（全部 <15%）。
- 跨臂互差（重推，取 (grid,theta) 全部可测行）：baseline 70° **3.44%**（记录表 0.96%）、
  110° **0.84%**（记录 0.74%）、135° 6.84%（一致）、refined 3.39%/0.00%/0.76%（一致）——
  全部 <15%，**verdict=PASS 复现成立**。
- 估计器 10° 一致性标记违例：dirichlet 90°（baseline+refined，11.17°）——与报告 §4 未勾选项
  自认一致（honest）。
- 重推 gate：`gate_rederived_pass = True`，与记录 verdict=PASS 一致。

### 3.3 测试复跑

`python3 -m pytest tests/test_two_impl_contact_angle.py -q` → **34 passed**（34.07 s，当前 main）。

### 3.4 集群复现（cj6951，n330，8 核，9.2 min）

`run_xval.py sweep --workers 8 && summarize`（stage_dir 直送本工作树 round-2 + src 子集）：
**AUDIT_REPRO_VERDICT PASS True 34** —— verdict=PASS、anchor_pass=True、34 行，与已提交
summary.json 一致。逐键比对（67 处差异全部非判据量）：

| 差异字段 | 行数 | 性质 |
|---|---|---|
| wall_seconds | 34 | 墙钟时间，机器相关（预期） |
| wall_angle_readback_deg | 30 | 诊断性壁面角回读，补角歧义（180-θ 对），非判据量 |
| theta_circle/circle_rms/estimator_gap | 1（row 30，th045 fine_interface，NOT_MEAS 行） | circle_rms 0.0→0.0026，该行两跑均 NOT_MEASURABLE，verdict 不受影响 |

全部判据量（theta_cap/theta_circle/err/measurable/pass/cross_arm diff_pct）两跑一致至 ~1e-9
（多进程调度浮点噪声）。**repro_cmd 可执行性：确认**（新路径；报告内旧 xval/ 路径已失效）。

## 4. 结果图

图 1（fig_audit_parity.png）：测量角 vs 规定角（三臂，可测行），由已提交 summary.json 程序化重建，
灰带=±15% 判据。原交付 fig1-3（场云图/parity/xi 敏感性）在 4535e7ee4 整合中丢失，未随迁移入库。

## 5. 注意点（踩坑 / 局限 / 适用范围）

1. **基准裁判表空**：该锚点在 tensor_benchmark_cases 无注册行，L4「基准验证」判据无表内裁判可依；
   参照同批 board-audit 先例（m21929/m21532：0 rows → L3/L2），本单判级封顶 L3。
2. **工件缺口**：逐行 result.json 从未入库、figures 被整合提交丢弃——报告 §6 引用的
   `runs/<tag>/result.json` 与 `figures/fig*.png` 在现 main 不可直接取证，只能靠 summary.json
   聚合值 + 复跑重建。
3. **跨臂表混配**：summary.json/REPORT §4 跨臂表 baseline 70°/110° 两行实际取自 xi=2 敏感性行
   （68.36/69.03、108.55/109.37），非预声明 baseline xi=3 行（63.65/66.05、107.69/108.60）；
   两种取法互差均 <15%，verdict 不受影响，属标注/聚合口径瑕疵。
4. **中位误差口径未声明**：记录 per-arm median（2.69/2.96/7.72）=逐行 max(err_cap,err_circ) 的
   中位（审计重推 pooled 口径为 0.99/1.34/6.80）；median 非判据量，max 与 pass 计数完全一致。
5. **强润湿不可测窗**：theta<=45° 在 xi/R=0.19 下帽形扁平不可测（预声明规则如实登记，非隐藏）。
6. **Dirichlet 臂 theta<90 失效**：壁面取值拉液层吞掉滴体积——模型局限，报告如实登记。
7. 集群 repos-cache/TensorLBM 快照（866438acc）与本工作树 main（7921816cb）分叉，缺 round-2 目录，
   首次复跑 cj6941 因此 rc=1（cd 失败）；改用 stage_dir 直送工作树子集后 cj6951 正常执行。

## 6. 误差判定（关键量 vs 基准，逐项）

基准=解析 Young 律（表内无注册案，原因见 §5.1）。可测行逐项误差（summary.json，零手抄）：

| 臂 | 可测行 | 全部 <15% | max err | 是否 <3% |
|---|---|---|---|---|
| neumann_flux | 10 | 是 | 9.35% | 否（中位 2.69% 口径下典型行 <3%，最差行 9.35%） |
| geometric_ghost | 10 | 是 | 6.43% | 否（中位 2.96% 口径下典型行 <3%，最差行 6.43%） |
| dirichlet | 5 | 是 | 8.74% | 否（中位 7.72%，仅 theta>=90 侧） |
| 跨臂互差 | 7 角点 | 是 | 6.84% | 否（最大 6.84%） |

**显式回答「是否 <3%」**：不全部 <3%——典型行（中位）<3%，最差可测行 9.35%（neumann_flux
135° 面积估计器）；owner 判据 <15% 全部满足。honest 登记：theta<=45 不可测窗、Dirichlet 臂
theta<90 失效窗。

## 7. 判级与落表

**判级：L3（系统集成）**。

- L2 满足：真代码（487 行实现 + 244 行测试），输入→计算→输出闭环，34 测试复跑全绿。
- L3 满足：模块经 `src/tensorlbm/wetting/__init__.py:70-71` 导出为库能力，`ladder.py:297`
  实际调用（psi_wall_from_angle）；缺陷修复落在库函数 `contact_angle_from_field`
  （wall_order_parameter_2d.py:605-617，补角符号）；xval 矩阵+预注册判据+汇总器构成完整验证面。
- L4 不满足：tensor_benchmark_cases 该锚点 0 行——「基准验证」无表内裁判；run_artifacts 逐行
  工件未入库（仅聚合 summary.json）。级别=功能实质，不因报告质量上调。

落表：`INSERT INTO tensor_maturity_verdicts (repo, scope, mission_id, level, evidence, verdict_by)
VALUES ('TensorLBM', 'm18786 XVAL-LBM-TWO-INDEPENDENT-CONTACT-ANGLE-IMPLS', 29223, 3, '<JSON>',
'board-audit')`。
