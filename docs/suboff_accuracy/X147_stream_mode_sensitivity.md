# X147 — SUBOFF 流式方法 (slice vs roll) 对 C_T 的敏感度

- LANE: X147 · 主题 SUBOFF · T01 误差预算跟进（板上「开放」）
- scenario: suboff · serves: pending-card（SUBOFF 主锚 C_T 相对实验偏差 —— 数值方法误差预算项）
- 预注册: `prereg/X147.json`（盲预测先行，created_at 2026-12-30T05:07:33Z）
- 证据: `docs/suboff_accuracy/X147_stream_mode_sensitivity.json`（一键复现 `tools/suboff_accuracy/x147_stream_mode_sensitivity.py`）

## 假设（预注册）
`slice` 与 `roll` 是同一 D3Q19 格子玻尔兹曼流式的等价实现；在 L=40/Re=1000/u_in=0.06/P=1/60 步
SUBOFF 裸艇微型算例上，两臂 C_T（解析湿面积归一化 S/L²=0.315764851302）相对差 ≤1e-6。
证伪条件：相对差 >1e-6 → 标记为流式实现缺陷/边界处理差异候选。

## 实验（区分实验，单变量）
同一算例仅切换 `SuboffFastConfig.stream` 一个变量（`slice` vs `roll`），各跑 1 次。
固定：L=40、Re=1000、u_in=0.06、P=1、steps=60、warm=0、eps=0.5、init=uniform。
网格 [nz,ny,nx]=[84,84,240]，n_cells=1,693,440。容器微型（L≤60、几十步），合规。

## 结果（原样引用自 JSON，零手抄）
| 臂 | fx_mean_tail | C_T | 尾窗 (min/mean/max) | 定常 |
|---|---:|---:|---|---|
| slice | 0.565313… | 1.7927086216334212 | 见 JSON | 未定常(微型尾窗, 仅 6 步) |
| roll  | 0.565313… | 1.7927086216334212 | 见 JSON | 未定常(微型尾窗, 仅 6 步) |

- C_T(slice) = 1.7927086216334212
- C_T(roll)  = 1.7927086216334212
- abs_diff   = 0.0
- rel_diff   = 0.0  （≤ 1e-6 判据）
- **equivalent = True**

## 判定
两臂 C_T **逐位相同**（rel_diff=0.0），预注册「等价」假设**成立**（负结果入账）：
流式实现（slice vs roll）**不是** SUBOFF 主锚 C_T 的误差源。`stream` 参数在 L=40 分辨率下
对总阻力无影响，可从误差预算的「数值方法」项中排除。

## 口径与局限
- 只报总力 C_T；归一化用解析湿面积 S/L²=0.315764851302（与 examples/suboff_experimental_resistance.py 一致）。
- 绝对 C_T=1.79 是 Re=1000、60 步未定常微型算例的值，**不**对标主锚 Re=1.1647e7 实验值 0.003142；
  本单只裁决两臂**相对差**，绝对值无主锚资格。
- 两臂均「未定常」（微型尾窗仅 6 步，不作正式定常判定）；相对差判定不受定常性影响（两臂同配置同步数）。
- 结论口径：偏差 + 参考资格说明；**禁「验证通过」**；工程验收留给异模型验证单。

## 误差预算落点
为 SUBOFF 主锚 C_T 误差预算的「数值方法」项补一个已排除源：流式实现 slice/roll 等价（rel_diff=0.0 @ L=40）。
待独立复核。
