# X346 findings — Independent audit of X52's AFF-8 reference contamination

## 2027-01-01T14:20:00Z — X346 独立审计 X52 基准工件 AFF-8 参考值污染

### 审计对象
X52 (2026-12-29) 发现：4/4 当前 `LBM-SUBOFF-BENCH` bare-hull 原始工件的 `result.ct_reference=0.003667`（AFF-8 附体构型值），而 case 选择的是 `BARE_HULL`（AFF-1 裸艇）。

### 零共享独立复算
- **4/4 solver_runs JSON 文件**的 `result.ct_reference` 全部等于 **0.003667**（AFF-8 值）：
  - S0-A1: ct_reference=0.003667
  - S0-A1-G0: ct_reference=0.003667
  - S0-A3: ct_reference=0.003667
  - S0-A5: ct_reference=0.003667
- **case.json** 声明 `solver_hull_type: BARE_HULL`（AFF-1 裸艇）
- **solver_run.py 代码路径**：
  - 第 177 行注释说明 `ct_reference=0.003667` 是 AFF-8 值
  - 第 186 行已改为动态计算：`ct_reference = rt_n / (0.5 * rho * v_ms * v_ms * wsa)`
  - 第 199 行将动态计算值传入 `SuboffWallModelLesConfig`
  - 第 181-184 行有 hull_type 检查（BARE_HULL 必须匹配）

### 结论
- **X52-F1 缺陷在工件层面仍然存在**：4/4 归档工件的 ct_reference 仍为 AFF-8 值 0.003667
- **代码层面已修复**：solver_run.py 已从硬编码改为从 anchor registry (P1) 动态计算
- **修复进度**：代码修复已完成，但已归档工件未更新（需要重新运行 solver 生成新工件）
- **影响**：所有基于这些工件的误差计算都使用了错误的参考值（AFF-8 而非 AFF-1），导致系统性偏差

### 数字证据
- 工件 ct_reference 与 AFF-8 值偏差：0.0%（完全匹配）
- 工件 ct_reference 与 AFF-1 主锚值 (0.003142) 偏差：+16.6%
- 代码路径 ct_reference 计算：动态公式 `RT_N / (0.5 * rho * V^2 * WSA)`，与 P1 路径一致

### 限制
- 0 求解器步、0 远端作业、0 GPU
- 仅静态审计，未重新运行 solver 生成新工件
- 独立复核待异模型验证

### 文件
- `docs/suboff_accuracy/X346_x52_audit.json` — 完整结果
- `tools/suboff_accuracy/x346_x52_audit.py` — 验证脚本
