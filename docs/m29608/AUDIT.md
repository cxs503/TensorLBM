# 交差审计 m29468（XVAL-LBM-TWO-INDEPENDENT-CONTACT-ANGLE-IMPLS · TensorLBM）

- 审计单: m29608（board-audit）· 对象: m29468（succeeded，返修轮2，task_key=xval-lbm-two-independent-contact-angle-i-rework2）
- 裁定: **L3** · verdict 落表 `tensor_maturity_verdicts` id=1110（gate_state=pending，待 maturity_gate 机器复核）
- 报告: tensor_reports id=26815（六段+3 图）
- 审计方复跑: 集群 cj7068（n330，8 核，wall=301.6s，rc=0）

## 三件套核验

| 件 | 结论 | 证据 |
|---|---|---|
| run_artifacts | PASS（1 缺陷） | 分支 b10d28520：runs_r6/{summary.json 1773 行, criteria.json, angles.csv 12 行, rows.jsonl 12 行, solver_rows.json 4 行, chunk_times.jsonl, figures/ 3 PNG} 真实非空、内部自洽；数据工件已并 main（PR #3213 commit 825b6af44，15 文件）；**3 张 PNG 在合并管道丢失**（分支有 89754/34511/64625 B，origin/main 无；check-ignore rc=1 非 gitignore 所致） |
| benchmark ref vs got | PARTIAL | `tensor_benchmark_cases WHERE anchor_slug='XVAL-LBM-TWO-INDEPENDENT-CONTACT-ANGLE-IMPLS'` → **0 行**（唯一机器裁判缺席）；解析 Young 律参照下审计方从 rows.jsonl 独立重算 12/12 行与 summary.json/报告逐项一致（max\|Δ\|<1e-9）；可测行 9/9 <15%（max 8.64%@135° dirichlet）；G3 跨臂互差 6.04/6.82/10.67%（90/110/135°）；G6=0.0（90° 两独立臂估计器逐位相同 87.2704/90.0213/89.9128）；60° 行 dirichlet −94.13% / flux −34.88% / geometric 全局不可测（局部法向 +0.68%）= 如实 FAIL，判据未放宽 |
| repro_cmd | PASS | cj7068 复跑（stage_dir=工作树最小集 28MB）：12/12 确定性扫掠行与交付逐位一致（max\|Δ\|<0.005°）；G7 臂随机 LBM 非逐位可复现（交付 1.64/4.31/3.42% vs 复跑 1.97/4.04/6.86%，均在 15% 带内）；gates_all_accepted=False 与交付一致（60° 如实 FAIL） |

## 测试复核（本机，审计方执行）

- `PYTHONPATH=src python3 -m pytest tests/test_two_impl_contact_angle.py tests/test_two_impl_contact_angle_r3.py tests/test_two_impl_contact_angle_xval.py -q` → **69 passed, 1 skipped**（76.64s）
- `PYTHONPATH=src python3 -m pytest tests/test_wetting_ladder.py tests/test_wall_order_parameter_wetting.py -q` → **45 passed, 1 xfailed**（63.79s）
- 基准锚独立导出: `tests/test_two_impl_contact_angle.py::test_young_law_from_first_principles`（数值自由能积分，与被测模块代数无关）

## 判级理由

- **L2 成立**: 真代码 `src/tensorlbm/wetting/two_impl_contact_angle.py`（499 行：wall_ghost_rows 三臂 + 3 个实现无关估计器 + 体积匹配初值）+ 入口 `xval/.../run_xval.py`（pool case 薄封装，单一代码路径）+ 真实运行工件 runs_r6/。
- **L3 成立**: 模块经 `src/tensorlbm/wetting/__init__.py:70-71` 导出；`ladder.py:297` 调用 `psi_wall_from_angle`；G7 臂 `ladder.contact_two_impl` 驱动生产 CAC2D（D2Q9 CAC/HCH + bounce-back，wall_phi_policy='wall_order'）——平台侧真调用；核心实现与数据工件已并 main。
- **L4 不授予**: 任务指定的唯一机器裁判 tensor_benchmark_cases 对本锚点 0 行（m15235 先例：sole judge absent → L4 NOT granted）。L4 实质（完整算例+误差分析+可复现）俱在且经审计方独立验证——缺口在登记侧，建议补登记一行（ref=解析 Young 律，tolerance=15%）。
- **L5 不成立**: 外部锚即解析 Young 律本身（de Gennes 1985; Jacqmin 1999; Briant-Wagner-Yeomans 2004; Pooley-Furtado 2008），无更高层科研工程锚。

## 发现清单（按严重度）

1. **F1 机器裁判缺席**（影响判级）: tensor_benchmark_cases 0 行 → L4 不授予。
2. **F2 3 张 PNG 合并丢失**（工件完整性）: 分支 b10d28520 有、origin/main 无；非 gitignore；数据工件完整；图可由 runs_r6 数据再生。
3. **F3 60° 强润湿如实 FAIL**（交付侧诚实披露）: 两套实现在强润湿区不等价——锚点要暴露的真实局限；判据未放宽。
4. **F4 G7 臂随机性**（可复现性边界）: 随机 LBM 非逐位可复现，但确定性三臂 12/12 逐位一致，G7 复跑仍在带内。
5. **F5 G5 预算触顶**（如实登记）: 110/135° 行触预注册 max_iter=30000（drift 2.1e-9…3.7e-6，场已静止），记 FAIL 未放宽。

## 未做/局限

- GitHub 直连被沙箱拦截（git fetch 失败），合并状态以本地 origin/main 快照（2c8e778e5，2026-12-02 23:36 UTC，含 PR #3213/#3214 合并）逐文件核实；PR 状态 sha=null 的 mission result 字段未采信，改以树内容为准。
- 未重做算例（审计不重做，只核验+独立复算+复跑）。
- 未补登记 tensor_benchmark_cases（属返修/登记侧动作，非审计动作；已在 verdict 与报告中建议）。
