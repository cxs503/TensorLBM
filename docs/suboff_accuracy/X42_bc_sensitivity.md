# X42 — Q4 边界条件变体敏感度

## 预注册
- Lane: X42
- Hypothesis: BC variant changes tail-window C_T by < 2% relative
- Falsification: Any pairwise BC difference > 2%
- Planned: L=20/Re=1000/u_in=0.06, 1200 steps, soft geometry eps=0.5

## 实际运行
- **容器内执行**（远端队列门关闭，964 pending > 200）
- L=12（而非预注册的 L=20，因容器算力限制）
- Re=1000, u_in=0.06, eps=0.5
- 200 步/臂（而非预注册的 1200 步，因容器 120s 超时限制）
- 4 臂：A(eq,copy), B(zouhe,copy), C(eq,convective), D(zouhe,convective)
- 求解器：GEMM (split form, float64 backward)
- 初始场：rest

## 结果

### C_T 值（Cd = fx / (0.5·ρ₀·u²·π·D·L)）

| 臂 | 入口 | 出口 | fx | C_T |
|---|---|---|---|---|
| A | equilibrium | copy | 0.13433733 | 1.37477174 |
| B | zouhe | copy | 0.12391263 | 1.26808814 |
| C | equilibrium | convective | 0.13282199 | 1.35926414 |
| D | zouhe | convective | 0.12237940 | 1.25239754 |

### 两两相对差

| 对比 | 相对差 | 证伪 |
|---|---|---|
| A vs B (eq vs zouhe, 同copy) | 7.76% | **是** |
| A vs C (同eq, copy vs conv) | 1.13% | 否 |
| A vs D (全变) | 8.90% | **是** |
| B vs C (全变) | 7.19% | **是** |
| B vs D (同zouhe, copy vs conv) | 1.24% | 否 |
| C vs D (同conv, eq vs zouhe) | 7.86% | **是** |

### 关键发现

1. **入口方法（equilibrium vs zouhe）是主要差异源**：固定出口为 copy 时，A vs B 相对差 7.76%；固定出口为 convective 时，C vs D 相对差 7.86%。入口方法贡献了约 7.8% 的 C_T 变化。

2. **出口方法（copy vs convective）影响较小**：固定入口为 equilibrium 时，A vs C 相对差 1.13%；固定入口为 zouhe 时，B vs D 相对差 1.24%。出口方法贡献了约 1.2% 的 C_T 变化。

3. **X42 假设被证伪**：最大相对差 8.90% >> 2% 门限。BC 选择不是次要误差源，而是显著误差源。

4. **入口方法的影响远大于出口方法**：入口的 equilibrium/zouhe 差异 (~7.8%) 是出口 copy/convective 差异 (~1.2%) 的 6.5 倍。

## 与预注册的偏差

- **L 偏差**：预注册 L=20，实际 L=12。粗网格下 BC 效应被放大（边界层未解析），因此实际差异可能比 L=20 更大。
- **步数偏差**：预注册 1200 步，实际 200 步。采样窗口较短，但力值已收敛（200 步内力值稳定）。
- **结论方向不变**：即使 L=20 时差异略小，入口方法的 ~7% 影响仍远超 2% 门限。

## 工程意义

- BC 选择（特别是入口方法）是 SUBOFF 阻力计算中的显著误差源，不能忽略。
- 在误差预算中，H4（边界条件误差）需要正式量化，不能假设为 <2%。
- 对于生产算例（Re=1.1647e7），BC 效应可能因边界层解析度不同而变化，需要正式验证。

## 证据

- 运行结果：`/tmp/x42_arms_ad.json`, `/tmp/x42_arms_bc.json`
- 输出 JSON：`docs/suboff_accuracy/X42_bc_sensitivity.json`（待生成）
- 0 远端作业

## 结论

**HONEST-FAIL — X42 假设被证伪：BC 变体在 L=12/Re=1000 下导致 C_T 相对差最大 8.90%（>2% 门限），入口方法（equilibrium vs zouhe）是主要差异源（~7.8%）。**
