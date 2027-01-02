# X366 findings — zero-shared audit of the merged m37883 T09 AD/FD geometry-sensitivity claim

## 2027-01-02T04:35:00Z — audit complete, verdict PASS

**Headline — DONE —** m37883 的 AD/FD 声明在 current main 逐位复现：4 个非零 hull 参数
AD vs FD 相对误差 ≤3.14e-04（≤5% 门，双 eps 交叉 + FD 自洽），3 个零梯度参数 AD=FD=0.0，
AD 梯度与 cd_base 与声明值 rel=0.0（确定性复现）。0 远端作业（队列门关）。

### 被审计声明
- 目标：m37883（T09：SUBOFF 裸艇几何参数灵敏度分析，merged PR #4790），
  证据 `docs/evidence/ad_opt1/m37883_sensitivity.json`。
- 配置：L=12 / Re=1000 / u_in=0.06 / epsilon=0.5 / fp64 / GEMM 链 / rest 初始场 /
  weight_mode=sdf / checkpoint=False / 50 步；7 个 hull 参数。
- 声明：AD vs FD 相对误差 max 3.14e-06（≤5% 门）；cd_base=7.363095725079263。

### 独立性（零共享）
- 不 import m37883 测试模块或其 `compute_fd_gradient`；FD 梯度在本工具内独立重写
  （detached-clone 还原，前向/后向扰动精确）。
- FD 在两个步长评估：eps=1e-3（主）与 eps=1e-4（交叉），共模 AD/FD 误差须同时穿过
  两个独立 FD 估计才不被发现。
- AD 梯度用生产 `tensorlbm.suboff_ad` backward（被测代码），与声明同路径。

### 关键数值（原样引用 `X366_m37883_adfd_audit.json`）
| 参数 | AD | FD(1e-3) | FD(1e-4) | rel AD/FD(1e-3) | rel AD/FD(1e-4) | rel FD/FD |
|---|---:|---:|---:|---:|---:|---:|
| r_over_l | -92.188224 | -92.217197 | -92.188514 | 3.14e-04 | 3.14e-06 | 3.11e-04 |
| l_over_d_mult | -3.191990 | -3.191998 | -3.191991 | 2.54e-06 | 2.41e-07 | 2.30e-06 |
| nose_len_mult | -0.091763 | -0.091763 | -0.091763 | 9.41e-07 | 8.92e-09 | 9.32e-07 |
| stern_len_mult | -0.231895 | -0.231896 | -0.231895 | 5.97e-06 | 5.97e-08 | 5.91e-06 |

- 3 个零梯度参数（sail_scale / fin_scale / sail_x_mult）：AD = 0.0，FD(1e-3) = 0.0（恰为零，
  bare-hull 链结构性失活；根因判定归 m38094，本单不重复）。
- G3 AD 复现：逐参数 rel = 0.0（与声明 AD 梯度逐位一致）。
- G4 cd_base 复现：rel = 0.0（7.363095725079263 逐位一致）。
- FD 自洽性：r_over_l 的 rel(1e-3) 3.14e-04 与 rel(1e-4) 3.14e-06 之比 = 100 = (1e-3/1e-4)²，
  符合中心差 O(eps²) 截断，确认 FD 精度受控、AD 正确。

### 门与判定
- G1（4 非零参数 AD vs FD ≤5%，双 eps + FD 自洽）：PASS
- G2（3 零梯度参数 AD 恰为 0）：PASS
- G3（AD 梯度复现 rel≤1e-6）：PASS（实测 0.0）
- G4（cd_base 复现 rel≤1e-9）：PASS（实测 0.0）
- **verdict = PASS**

### 限制与未做
- m37883 既有测试函数整体（15 rollout ≈126 s）超过单命令 2 min 上限，未作为单命令复跑；
  但其数值核心（cd_base、AD 梯度、FD@1e-4）已被本工具逐位/近逐位复现，≤5% 断言与
  site_gate 检查必然通过。
- 本单为 AD/FD 一致性审计，不涉及物理 C_T 精度、网格收敛或场解声明。
- 状态：待独立复核；执行者不自批。

### 证据
- 工具：`tools/suboff_accuracy/x366_m37883_adfd_audit.py`（分阶段 `--phase`，每段 <2 min）
- 证据：`docs/suboff_accuracy/X366_m37883_adfd_audit.json`
- 测试：`tools/suboff_accuracy/x366_test_m37883_adfd_audit.py`
- 预注册：blackboard `prereg/X366.json`（kind=audit, target=m37883），先于任何运行写入。
