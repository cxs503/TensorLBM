# X353 — 独立零共享审计 X351 壁面 y+ 适用性 fail-open（含修复提案缺陷）

**Headline — DONE —** X351 三项主张全部独立复现（代码门控 fail_open=True、4/4 归档越界签名、反例测试 8/8 绿）；**但 X351 的 FIX_DIFF 修复提案不完整**：门被插在 `if return_wall_diagnostics:` 块内，而该参数默认 `False`，故默认路径仍 fail-open。

## 审计对象
X351（m37977，PR #4776，已合并）：壁面模型 y+ 适用性检查 fail-open 静态审计 + 最小 fail-closed 修复提案（FIX_DIFF + 8 反例测试）。

## 方法（零共享）
不 import X351 任何工具。独立 grep + AST 解析当前 main 源码；独立逐字解析 4 个归档 JSON；把 X351 的 FIX_DIFF 打到**临时副本**（不改工作树）后用 AST 定位门落点；子进程复跑 X351 的 8 项反例测试。0 求解器运行、0 远端作业（CPU 队列门 PENDING 486>200 关闭）。

## 关键数字（全部来自 `docs/suboff_accuracy/X353_x351_wall_yplus_audit.json`）

### X351 三项主张 — 全部独立确认
| 主张 | X351 | X353 独立复现 | 确认 |
|---|---|---|---|
| (a) 代码门控 fail_open（admitted 计算但未在 Guo 前作门） | True | True（`admitted` 条件行 = []，Guo 门在 `if apply_wall_stress:` line 1370） | ✅ |
| (b) 4/4 归档 y+ 越界 [30,5000] 且 max_rej=0.0 | 4/4 | 4/4（数值逐字一致） | ✅ |
| (c) 反例测试 8/8 绿 | 8/8 | 8 passed / 0 failed, rc=0 | ✅ |

归档 y+ 值（独立提取，与 X351 逐字一致）：
- S0-A1: y_min=5.8850 y_max=15064.6 max_rej=0.0 → 签名成立
- S0-A1-G0: y_min=10.7223 y_max=23145.7 max_rej=0.0 → 签名成立
- S0-A3: y_min=10.1172 y_max=25823.3 max_rej=0.0 → 签名成立
- S0-A5: y_min=8.8892 y_max=16762.5 max_rej=0.0 → 签名成立

### X353 关键发现 — 修复提案不完整（material defect）
把 X351 的 FIX_DIFF 应用到 `wall_model.py` 临时副本后，AST 定位：
- `raise WallYPlusApplicabilityError` 落在函数 `bfl_wall_function_3d` 的 **line 1510**；
- 其外层 If 块为 **`if return_wall_diagnostics`（line 1401–1620）**；
- `return_wall_diagnostics` 的签名默认值 = **`False`**。

**结论**：X351 的 fail-closed 门只在 `return_wall_diagnostics=True` 时可达。默认路径（`return_wall_diagnostics=False`，即绝大多数生产调用）下，y+ 适用性检查根本不被计算，Guo forcing 无条件施加 → **默认路径仍 fail-open**。修复只关闭了「显式请求诊断」这一条路径，对默认（最常见）路径无效，且会给出「已 fail-closed」的虚假安全感。

生产代码现状佐证：`wall_model.py` 全文 `admitted` 仅出现在 1 处注释（line 1253），无任何 `admitted` 条件门；`y_plus_summary` 仅在 `if return_wall_diagnostics:` 块内计算（line 1493）。

## 对 X351 测试面的补充观察（非阻塞）
- X351 的 8 项测试**没有**把 FIX_DIFF 真正打到生产代码上验证行为翻转：只孤立测试 `check_wall_yplus_applicability` 函数 + 文本扫描 + 归档签名 + diff 形式检查。本单补上了「FIX_DIFF 落点 + 默认路径覆盖」这一缺失维度。
- X351 的代码门控审计是朴素文本扫描（找 `if admitted`/`if not admitted`/`if *.admitted`），本单用 AST 做了更严格的等价判定（结论一致）。

## 完整修复应满足（供后续修复单参考，本单不改既有文件）
1. 在**默认路径**也计算 y+ 适用性判定（或把 Guo forcing 的施加与 `admitted` 绑定），使 `return_wall_diagnostics=False` 时越界同样 fail-closed；
2. 或明确把 y+ 适用性检查文档化为「opt-in」（默认不检查、不声称 fail-closed），避免虚假安全感；
3. 补一个「FIX_DIFF 打到真实代码 + 默认路径越界臂 raise / 在界臂通过」的行为翻转测试。

## 限制
- 静态 + AST 审计，未运行求解器，未产生新 C_T。
- y+ 值逐字读自归档记录，未重算 y+ 分布。
- FIX_DIFF 只打到临时副本，生产源码树未改。
- 本单不判定「默认路径 fail-open 是否可接受」——那是设计决策，留给协调官/异模型验证单。

状态：待独立复核。证据：`docs/suboff_accuracy/X353_x351_wall_yplus_audit.json`、`tools/suboff_accuracy/x353_audit_x351_wall_yplus_fix.py`。
