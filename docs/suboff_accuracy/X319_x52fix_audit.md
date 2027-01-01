# X319 — 独立对抗审计：已合并的 AFF-8 默认参考值修复（X52 F1）

- 日期：2027-01-01（UTC）；执行：X319 车道（kind: audit，target: m36924）
- 性质：零求解器静态审计（0 solver steps、0 远端作业）；无 C_T 精度主张，仅参考值口径与守卫行为。
- 证据：`docs/suboff_accuracy/X319_x52fix_audit.json`（本文件全部数字由该 JSON 程序化注入，零手抄）。
- 预注册：blackboard `prereg/X319.json`（先于本审计任何运行）。

## 1 被审计对象
X52 审计定谳 F1（major）：runner dataclass 默认 `ct_reference=0.003667` 是全附体（AFF-8）锚点值，
裸艇（AFF-1）基准若缺省即继承错构型参考。已合并修复（m36924）= (a) `SuboffWallModelLesConfig.validate()`
加 fail-closed 守卫（BARE_HULL + 与 0.003667 在 rel_tol=1e-3 内 → ValueError）；(b) 裸艇基准
`solver_run.py` 显式传 per-anchor Table 14 configuration-1 参考值。X52 原 disposition 明确
"independent review pending"——本单即该独立复核。

## 2 独立复算（Part A，绕过生产代码路径）
从仓内原始转录（refs_lock.json 的 WSA/rho/kn_to_ms/Lmax/nu + Table 14 configuration 1 裸艇力值）
独立复算 per-anchor 参考：

| 锚点 | V (m/s) | RT (N) | C_T 复算 | Re_L 复算 |
|---|---|---|---|---|
| A1 | 3.045508 | 87.4 | 0.003142066270531305 | 1.16473e+07 |
| A3 | 6.091017 | 332.9 | 0.002991973287928694 | 2.32945e+07 |
| A5 | 8.231104 | 576.9 | 0.002839277854784622 | 3.14791e+07 |

- 冻结主锚 Re_L=1.1647e7 / C_T_exp=0.003142：A1 复算 Re_L 相对差 2.276e-05（<1e-3 通过）；
  C_T 绝对差 6.627e-08（冻结值 0.003142 是精确值 4 位有效数字舍入，半末位 5e-7 内通过）。
- 生产推导链输入（solver_run.py `anchor_speed_mps`）与原始转录逐锚点一致（rel_tol 1e-12）：True。
- 与 results.json P1（Table 14 verbatim 路径）交叉核对：3/3 锚点 rel_diff = 0.0（逐位一致）。

## 3 守卫探针（Part B，预声明突变表 M0–M7）
直接对 dataclass 探针（不经 solver_run.py，排除「另一构造路径绕过守卫」的可能）：

| 突变 | 构型 | ct_reference | 预期 | 实测 | 一致 |
|---|---|---|---|---|---|
| M0 | BARE_HULL | 0.003667 | raise | raise | 是 |
| M1 | BARE_HULL | 0.003142 | pass | pass | 是 |
| M2 | FULL | 0.003667 | pass | pass | 是 |
| M3 | BARE_HULL | 0.00366883 | raise | raise | 是 |
| M4 | BARE_HULL | 0.00367433 | pass | pass | 是 |
| M5 | BARE_HULL | 0 | pass | pass | 是 |
| M6 | BARE_HULL | nan | raise | raise | 是 |
| M7 | BARE_HULL | -1e-09 | raise | raise | 是 |

8/8 与预声明一致。M4（rel_tol 外 0.2%）放行是 tripwire 语义的已知边界（守卫是绊线不是白名单），
已在预注册中声明，不构成缺陷。

## 4 工件隔离（Part C）
- 4/4 归档 solver_runs 工件（S0-A1 / S0-A1-G0 / S0-A3 / S0-A5）`/result/ct_reference` = 0.003667，
  确认为修复前历史记录（如实保留，不改写历史）。其相对正确 per-anchor 参考的偏差：
  A1 +16.71%、A3 +22.56%、A5 +29.15%（复现 m36924 头条 +16.71%/+22.56%/+29.1%）。
- 现行消费者 results.json / verdict.json：数值字段等于 0.003667 的命中 = 0（字符串提及仅为文档说明，允许）。

## 5 判决
**PASS（待独立复核；执行者不自批）**——m36924 修复 fail-closed 成立：
(1) per-anchor AFF-1 参考独立复算与冻结锚、生产链、results.json P1 三方一致；
(2) 守卫对 BARE_HULL+0.003667（含 rel_tol 内邻域）拒绝、对正确裸艇参考与合法 FULL 用法放行、
    对非有限/负值拒绝；(3) 错构型参考仅存在于 4 个归档工件且未被现行误差计算引用。
反例测试（`x319_test_x52fix_audit.py`，11 passed）含突变判别力证明：模拟移除守卫（patch isclose
tripwire）后 M0 探针由 raise 翻转为 pass，证明该测试套件能检出「守卫被移除」突变。

## 6 限制
- 静态审计：未运行求解器，不主张任何 C_T 精度或定常性。
- M4 边界（rel_tol 外 0.2% 的错构型值可过 validate）为 tripwire 语义的已知缺口；若需白名单语义
  应另立假设（本单不扩大范围）。
- 独立复核（异模型）未做。
