# X296 — X119 确认算预算规划器工件 current main 重建（验证欠账跟进 X289）

Lane: X296（kind=verification_debt_followup；target=X119 db4fcfd81 / X289 m37421）。
性质：静态证据重建，**0 求解器步、0 远端作业、0 GPU、0 节点·小时**。不产生物理 C_T，无精度声明。

## 2026-12-31T13:20:00Z — 重建完成，5/5 门通过

### 1 案例介绍（对象与判准）
- 对象：X119 确认算预算规划器（`tools/suboff_accuracy/x119_confirm_budget.py`，commit db4fcfd81，
  2026-12-29 合并）。它是 SP1 确认算的输入：协调官按 SP1 预算表派确认算。
- 背景（X289 审计，m37421 已合并）：规划器把 `src/tensorlbm/suboff_fast_cpu.py` 的源 sha256
  绑进工件 `docs/suboff_accuracy/X119_confirm_budget.json`。该源在 X119 提交后被 6 个 commit 修改
  （2026-12-30/31，330 插入/38 删除），committed 工件的 `evidence_rows[0].current_source_sha256`
  陈旧 → `x119_confirm_budget.py --check` 在 current main **rc=1**。X289 明确「SP1 派发前必须重建工件
  并用当前源重测 L=240 吞吐」，但**重建本身无人做**。
- 判准（X119 冻结）：协议最小 = 2 热身 + 8 采样流经块 = 10 流经；L=240 需 240000 步；5 流经被拒。

### 2 怎么做的（方法/流程）
一键工具 `tools/suboff_accuracy/x296_x119_evidence_regen.py`（子进程复用 X119 规划器，零重实现，
再生工件与规划器自身写出逐字节一致）：
1. **复现陈旧**：`x119_confirm_budget.py --check`（committed 工件）→ rc=1（反例，复现 X289）。
2. **再生工件**：规划器 write 模式 → 新文件 `docs/suboff_accuracy/X296_x119_regen.json|.md`
   （不碰既有 X119 文件）。
3. **验证再生工件**：`--check --output X296_x119_regen.json --markdown X296_x119_regen.md` → rc=0。
4. **验证 fail-closed 保持**：`summary.validated_cheapest=null`、`n_selection_eligible=0`、
   `status=NO_VALIDATED_CHEAPEST_PATH`、row0 `source_hash_match=false`（measured≠current 源哈希）。
5. **产出最小补丁**：committed X119 两文件 → 再生 X296 两文件的 unified diff →
   `docs/suboff_accuracy/X296_x119_regen.patch`；`git apply --check` → rc=0（供协调官决定合入路径）。

### 3 计算结果（数字表，程序化注入自 X296_x119_evidence_regen.json，零手抄）
| 门 | rc | 期望 | 判定 |
|---|---|---|---|
| 复现陈旧（committed --check） | 1 | 1 | PASS |
| 再生工件（write 模式） | 0 | 0 | PASS |
| 再生工件 --check | 0 | 0 | PASS |
| fail-closed 保持 | — | 4 子项全真 | PASS |
| 补丁 git apply --check | 0 | 0 | PASS |

- **all_gates_pass=true（5/5）**。
- 唯一字段差（committed → 再生）：`evidence_rows[0].current_source_sha256`
  committed=`c79f7579b185927f…` → 再生=`c31f41977cff8a7e…`（源在 X289 之后又移动：
  X289 记录 current=`ef5e70c3f607…`，本单 current=`c31f41977cff…`）。
- 补丁规模：**564 字节、2 hunk**（JSON 1 + MD 1），仅哈希字段变化；吞吐数（s/step=0.615219、
  wall=41.0146 h、0/5 可入选、validated_cheapest=null）**不变**——规划器读原始吞吐证据，
  仅源哈希绑定漂移。
- fail-closed 保持：row0 `measured_source_sha256=ce56c58e1ca18398…` ≠
  `current_source_sha256=c31f41977cff8a7e…` → 行仍不可入选（**重建未把陈旧吞吐洗成当前源证据**）。

### 4 结果图
无场量云图/比较曲线：本单为静态证据重建，0 求解器步、无任何场量或时间序列可绘（已声明理由）。
数字表（§3）即本单全部定量产出。

### 5 注意点（踩坑/局限/适用范围）
- **点时修复**：再生工件的 `current_source_sha256` 绑定本单运行时的源哈希；`suboff_fast_cpu.py`
  再移动后 `--check` 会再次 FAIL（fail-closed 设计，非 bug）。补丁是「当前 commit 处」的修复，
  合入后若源再动需重跑本工具。
- **未重测吞吐**：L=240 吞吐（0.615219 s/step）是对旧源测的，对新源**不可引用**；本单只把工件
  与当前源对齐，`validated_cheapest` 保持 null。真正的确认算派发前须远端重测 L=240 吞吐
  （当前队列门关 PENDING>200，留给协调官派）。
- **测试抓出工具自身缺陷**：首版 `verify_fail_closed` 用 `payload.get("validated_cheapest")`（顶层
  无此键，`.get` 返回 None → 空真通过）；测试 `test_regen_payload_is_valid_planner_output` 以
  `KeyError` 暴露，已改为 `payload["summary"]["validated_cheapest"]` 并复跑 8/8 通过。
- 独立性限制：同一执行者重建同一工件；待异模型独立复核。

### 6 误差判定
本单不产生物理 C_T，无「相对实验/基准误差」可判；「是否 <3%」不适用（静态证据重建，无精度声明）。
工程指标移动：SP1 确认算输入工件 `--check` 由 FAIL(rc=1) → PASS(rc=0)，确认算派发就绪度 +1 前置项。

## 证据
- 工具：`tools/suboff_accuracy/x296_x119_evidence_regen.py`
- 测试：`tools/suboff_accuracy/x296_test_x119_evidence_regen.py`（8 passed / 0 failed / 0 skipped）
- 证据 JSON：`docs/suboff_accuracy/X296_x119_evidence_regen.json`
- 再生工件：`docs/suboff_accuracy/X296_x119_regen.json|.md`
- 补丁：`docs/suboff_accuracy/X296_x119_regen.patch`（git apply --check rc=0）
- 状态：待独立复核。
