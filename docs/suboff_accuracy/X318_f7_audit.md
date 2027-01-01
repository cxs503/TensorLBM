# X318 findings — 独立审计 X308 F7 缺陷（blanket A1 参考值偏差）

## 2026-12-31T23:58:00Z — 容器内零共享审计（0 求解器步、0 远端、0 GPU）

**处置：CONFIRMED** — X308 F7 缺陷独立复现，A3/A5 构型 blanket A1 参考值偏差与 X308 报告一致。

- prereg `prereg/X318.json`（kind=audit, target=X308 F7）先于任何运行写入；HYPOTHESES.jsonl 已追加。
- 零共享：自写 Ct 复算（引用 refs_lock.json 的 rho/WSA/kn_to_ms + Table 14 原始数据），不 import X308/X144 模块。

### 关键数字（全部来自 docs/suboff_accuracy/X318_f7_audit.json）

**refs_lock 参数：**
- rho = 1000.0 kg/m³
- WSA = 5.998 m²
- kn_to_ms = 0.514444

**A1 锚点 Ct（5.92 kn）：**
- 计算值：0.003142066271
- A1 字面量：0.003142
- 相对差：2.109e-05（X305 F3 已记录）

**F7 验证（A3 11.84 kn）：**
- 计算 Ct：0.002991973288
- X308 声称 Ct：0.002991973287928694
- Ct 相对差：0.00e+00（bit-exact）
- 计算偏移：+5.014307%
- X308 声称偏移：+5.014%
- 偏移相对差：6.11e-05

**F7 验证（A5 16.0 kn）：**
- 计算 Ct：0.002839277855
- X308 声称 Ct：0.002839277854784622
- Ct 相对差：3.05e-16（bit-exact）
- 计算偏移：+10.661942%
- X308 声称偏移：+10.662%
- 偏移相对差：5.48e-06

**artifact ct_reference 值：**
- S0-A3：artifact.ct_reference = 0.003667（AFF-8 默认值，非 A1 字面量）
- S0-A5：artifact.ct_reference = 0.003667（AFF-8 默认值，非 A1 字面量）

### X308 F7 主张核查

| 主张 | 结果 | 严重度 |
|---|---|---|
| A3 Ct = 0.002991973287928694 | **确认**（bit-exact） | — |
| A5 Ct = 0.002839277854784622 | **确认**（bit-exact） | — |
| A3 偏移 +5.014% | **确认**（+5.014307%） | 高 |
| A5 偏移 +10.662% | **确认**（+10.661942%） | 高 |
| A5 偏移 > 5% 主门 | **确认**（+10.662% >> 5%） | 高 |

### 对 SP1 的意义

- X308 F7 是 high severity 缺陷：A5 构型（16.0 kn）的 blanket A1 参考值偏差 +10.662%，远超 5% 主门。
- 当前 artifact 的 ct_reference = 0.003667（AFF-8 默认值），比 A1 字面量 0.003142 还大 16.7%。
- X52 fix 将 ct_reference 改为 0.003142（A1 字面量），但 A3/A5 的 per-anchor Ct 分别是 0.002992/0.002839，所以 0.003142 对 A3/A5 仍然是错误的参考值。
- 修复方向：每个 artifact 应使用其 own anchor speed 对应的 per-anchor Table 14 Ct 作为 ct_reference，而非 blanket A1 字面量。

### 预注册对照（prereg/X318.json）

- predicted_sign（A3/A5 reference_error_pct > 0 when computed with blanket A1 literal）：**成立**（+5.014%/+10.662%）。
- predicted_magnitude（A3 offset ~+5.0%, A5 offset ~+10.7%）：**成立**（+5.014%/+10.662%）。
- falsification_condition（A3/A5 ct_reference matches registry within 1%）：**未触发**（Ct rel diff = 0.00e+00，但 artifact ct_reference = 0.003667 ≠ per-anchor Ct）。

### 限制

- 未做：修复提案（F7 修复走 Q6 新单）。
- 无 C_T 精度主张、无自批（待独立复核）。
- 证据：docs/suboff_accuracy/X318_f7_audit.json。

### 所有 bare hull Ct 值（供参考）

| 速度 (kn) | 阻力 (N) | Ct | 偏移 from A1 |
|---|---|---|---|
| 5.92 | 87.40 | 0.003142066271 | -0.0021% |
| 10.00 | 242.2 | 0.003051556815 | +2.9638% |
| 11.84 | 332.9 | 0.002991973288 | +5.0143% |
| 13.92 | 451.5 | 0.002935800943 | +7.0236% |
| 16.00 | 576.9 | 0.002839277855 | +10.6619% |
| 17.99 | 697.0 | 0.002713424693 | +15.7946% |
