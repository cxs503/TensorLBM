# X179 — X110 嵌套 AMR 质量漂移证据门对抗审计

## 1 案例与判准

审计对象为 X110 的 20 个嵌套 AMR 案例、3 个周期对照与 4 组派生比较。判准不是重跑求解器，而是检查归档摘要是否由原始质量/阶段史唯一确定。
预注册预测：X110 `--check` 至少假接受 10/12 类语义变异；X179 严格门拒绝 12/12，并接受原始件与 4/4 合法控件。

## 2 方法

不执行任何求解器步。先严格解析 JSON，拒绝重复键与非有限数；再由初始/最终质量、六条阶段史和周期对照史独立复算全部可派生量；最后逐类变异并实际调用 X110 CLI。
严格门同时绑定目标工件哈希、工具哈希、提交标识、输入哈希、冻结设置、案例因子、比较派生量和 X110 的机理阈值。

## 3 计算结果

独立复算：案例 20/20，周期对照 3/3，比较 4/4，派生值 346 个；最大相对误差 `2.263e-15`，最大绝对误差 `6.505e-19`。

变异结果：X110 假接受 **12/12**，X179 拒绝 **12/12**；合法控件接受 **4/4**。预测确认=`true`。

| 变异类 | 被破坏的绑定 | X110 rc | X179 接受 | X179 拒绝原因 |
|---|---|---:|---:|---|
| `case_initial_mass_rebind` | initial/final mass | 0 | 否 | case raw-summary binding failed: root_mass_delta |
| `case_final_mass_rebind` | initial/final mass | 0 | 否 | case raw-summary binding failed: root_mass_delta |
| `raw_collision_history_rebind` | coarse collision history | 0 | 否 | case raw-summary binding failed: coarse_advance_mass_delta |
| `raw_stream_history_rebind` | coarse stream history | 0 | 否 | case raw-summary binding failed: coarse_advance_mass_delta |
| `raw_restriction_history_rebind` | restriction history | 0 | 否 | case raw-summary binding failed: restriction_rounding_mass_delta |
| `raw_replacement_history_rebind` | outer replacement history | 0 | 否 | case raw-summary binding failed: outer_restriction_replacement_mass_delta |
| `raw_reflux_history_rebind` | outer reflux history | 0 | 否 | case raw-summary binding failed: outer_reflux_mass_delta |
| `raw_residual_history_rebind` | reflux residual history | 0 | 否 | case raw-summary binding failed: reflux_mass_residual_sum |
| `comparison_baseline_rebind` | comparison baseline | 0 | 否 | comparison 1 raw-case binding failed: baseline_drift_rel |
| `comparison_collision_drift_rebind` | comparison collision drift | 0 | 否 | comparison 1 raw-case binding failed: collision_fp64_drift_rel |
| `periodic_history_rebind` | periodic history | 0 | 否 | periodic float32 raw-summary binding failed: max_mass_drift_rel |
| `periodic_final_mass_rebind` | periodic initial/final mass | 0 | 否 | periodic float32 raw-summary binding failed: mass_drift_rel |

| 合法控件 | X110 rc | X179 接受 |
|---|---:|---:|
| `untouched` | 0 | 是 |
| `deep_copy` | 0 | 是 |
| `reversed_cases` | 0 | 是 |
| `reversed_comparisons` | 0 | 是 |

## 4 结果解释

X110 的原始数值工件可通过独立复算，但其证据门只检查部分摘要阈值，不检查原始质量、阶段史、输入/工具哈希与跨案例比较绑定。因此 `--check` 返回 0 不能证明工件语义完整。
本审计没有否定 X110 的原始机理结论；它否定的是用现有 `--check` 作为下游证据完整性证明。

## 5 注意点与适用范围

- 未运行求解器，未重跑 X110 的 200 步案例；结论限于归档工件的语义绑定与证据门。
- 合法控件中的案例/比较反序用于证明严格门按身份而非位置判断；原始件顺序不变。
- 严格门是参考实现，不修改 X110 生产工具或既有测试。
- 涉及船舶工程的计算不替代专业审查与签审。

## 6 误差判定与处置

本单无实验阻力基准，故「是否 <3%」不适用；这里报告的是语义复算误差与变异检出率。独立复算最大相对误差为 `2.263e-15`，低于预注册 `1e-12`；12/12 预声明变异被严格门拒绝。

处置：**请求修改 X110 证据门**。在修复并经独立复核前，下游误差预算应直接绑定本严格门或等效语义校验，不能只引用 X110 `--check`。

状态：**待独立复核**。
