# DONE — T08 cumulative strict gate rejects 16/16 residual semantic false accepts; 4/4 controls accepted

## 1. 案例介绍

T08 CPU GEMM 微基准为 SUBOFF 生产快速路径提供吞吐回归证据。既有 raw-JSON 严格门拒绝重复键和部分精确类型违规，但内核状态对象、输出 dtype、数值容差和 18 行路由矩阵仍可能通过较宽松的 legacy 自洽检查。本单只审计证据门，不运行物理算例，也不修改基准阈值。

- 场景：`infra-for:suboff`
- 服务指标：`pending-card`，移动“语义非法性能报告假接受率”和“合法报告接受率”
- Canonical 工件：18 行（12 available / 6 unavailable），threads=1、repeats=7、warmup=2

## 2. 怎么做

新增累积门依次执行：

1. 既有 raw-JSON 严格加载与精确类型检查；
2. 既有独立审计器的完整语义契约（内核状态键、machine_class、dtype、容差、kernel availability、18 行矩阵、控制表与摘要）；
3. 仅在两份报告均无问题时调用原跨运行回归评估器。

预声明 16 个单概念反例和 4 个合法控件。所有结果由程序写入 JSON，源文件 SHA256 一并绑定。

## 3. 计算结果

| 指标 | 结果 |
|---|---:|
| Canonical 累积门状态 | ACCEPT / PASS |
| 现行严格门假接受 | 16/16 |
| 累积门拒绝 | 16/16 |
| 合法控件接受 | 4/4 |
| 新增 pytest | 30 passed |
| 相关 T08 回归套件 | 224 passed |

### 反例逐项结果

| 反例 | 现行严格门 | 累积门 |
|---|---|---|
| `missing_small_k_sve` | ACCEPT | REJECT |
| `extra_small_k_flag` | ACCEPT | REJECT |
| `missing_sme_f64_enabled` | ACCEPT | REJECT |
| `missing_sme_f64_available` | ACCEPT | REJECT |
| `extra_sme_f64_flag` | ACCEPT | REJECT |
| `extra_kernel` | ACCEPT | REJECT |
| `invalid_machine_class` | ACCEPT | REJECT |
| `fp64_dtype_mismatch` | ACCEPT | REJECT |
| `bf16_dtype_mismatch` | ACCEPT | REJECT |
| `fp64_tolerance_mismatch` | ACCEPT | REJECT |
| `bf16_tolerance_mismatch` | ACCEPT | REJECT |
| `small_k_availability_conflict` | ACCEPT | REJECT |
| `order_index_cycle` | ACCEPT | REJECT |
| `route_order_rotation` | ACCEPT | REJECT |
| `swap_same_group_rows` | ACCEPT | REJECT |
| `swap_cross_group_rows` | ACCEPT | REJECT |

### 合法控件逐项结果

| 控件 | 累积门 |
|---|---|
| `null_git_sha` | ACCEPT |
| `alternate_timestamp` | ACCEPT |
| `alternate_seed` | ACCEPT |
| `alternate_machine_class` | ACCEPT |

## 4. 结果图

本单是纯 JSON 证据门审计，没有物理场量、解析解或性能曲线，因此不生成云图/曲线图；反例与控件表即完整结果载体。未用占位图冒充计算结果。

## 5. 注意点

- 累积门复用既有独立语义审计器，避免第三套阈值或矩阵定义；
- 合法控件证明 `git_sha=null`、另一时间戳、另一 seed、另一 machine_class 仍被接受，未收紧 schema 未禁止的合法自由度；
- `python -O` 下语义变异仍返回 `INVALID`，校验不依赖 `assert`；
- 本单未跑远端吞吐，未跑 SUBOFF 物理算例，未做异模型独立复核；
- same-process 变异审计不能证明报告中的原始计时真实发生，只能证明证据合同与语义一致性。

## 6. 误差判定

本单没有物理量或实验基准，**“是否 <3%”不适用**，不作物理精度声明。工程证据指标为：预声明 16/16 残余假接受被消除，4/4 合法控件保持接受；相关测试 224/224 通过。结论为**待独立复核**，不能自证工程可用。

## 7. 复跑

```bash
python3 tools/theme_siteadapt_1230_1729_21_t08_cumulative_strict_gate.py --check
python3 -m pytest -q tests/test_theme_siteadapt_1230_1729_21_t08_cumulative_strict_gate.py
```

机器可读证据：`theme_siteadapt_1230_1729_21_results.json`、`theme_siteadapt_1230_1729_21_verdict.json`。
