# theme-adapp-1231-0711-57 — T13 AD 性能 micro 基准

## 具体任务
为 TensorLBM 可微 LBM 碰撞路径（BGK / MRT / cumulant）创建 CI 友好的 micro 基准模块，含 JSON 结果 schema 与回归守卫测试。

## 为什么值得做
- AD 梯度正确性是 SUBOFF 形状优化→阻力预测链的上游门
- 性能回归（如 streaming 路径被替换为低效实现）常伴随数值退化
- 现有 performance 模块只覆盖 eager MRT hot path，缺少 AD 路径的 CI 级回归守卫
- 本单产出可直接集成到 CI pipeline，≤10 s 跑完

## 去重检查
- 查了 `/root/tp-agent/themes/CLAIMS.jsonl` 最近 60 条：T13 未被认领
- 查了仓内 `tests/` 中 AD 相关测试：`test_differentiable_step_equivalence.py`（前向等价性）、`test_stream_autograd.py`（streaming 性能）、`test_ad_fd_harness_theme_adapp_1230_1152_55.py`（AD vs FD 交叉验证）——均无性能 micro 基准
- 查了 `src/tensorlbm/performance/`：只有 `d3q19_mrt.py`（eager MRT），无 AD 路径基准

## 验收
- 新增文件：`src/tensorlbm/performance/ad_benchmarks.py` + `ad_contracts.py`
- 新增测试：`tests/test_theme_adapp_1231_0711_57_ad_perf_micro.py`
- pytest 全过（≥8 断言，含 schema 验证 + 正向/反向时间测量 + 回归门）
- 容器内 ≤10 s 跑完
- site_gate=[]

## 工程成熟化映射
- scenario: `infra-for:suboff`
- serves: `pending-card — SUBOFF 主锚 C_T 相对实验偏差（AD 梯度正确性是形状优化→阻力预测链上游；性能回归常伴随数值退化，micro 基准提供 CI 级回归守卫）`

## 预算
- 远端机时：0（容器内完成）
- 墙钟：≤30 min（含测试运行）
