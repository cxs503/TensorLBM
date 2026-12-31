# T01 nose_len_mult AD/FD 偏差审计

## 具体任务
审计 #3978 L=120 报告中 nose_len_mult 参数 AD vs FD 相对误差 5.18% 的偏差，在 L=12 小尺度下复现该偏差并验证梯度存在性。

## 为什么值得做
- #3978 是 SUBOFF 形状优化确认算的关键证据，nose_len_mult 是 7 个几何参数之一
- L=120 报告 nose_len_mult AD/FD 相对误差 5.18%，超过 1% 容差
- 该偏差可能影响形状优化的梯度方向，进而影响 C_T 优化结果
- 工程成熟化目标：SUBOFF 主锚 C_T 相对实验偏差（几何优化确认算的参数优先级输入）

## 去重检查
- CLAIMS.jsonl 最近 60 条：无重复（m37274 是 T09 Re 依赖，m37295 是 T12 1D 热方程，m37302 是 T13 CI 回归门）
- 仓内近 30 条提交：无重复
- 未合并 PR：无重复
- 已有相关代码：theme-adapp-1230-1900-00_suboff_ad_sensitivity.py 只测试 3 个参数（r_over_l, l_over_d_mult, stern_len_mult），未测试 nose_len_mult

## 验收
- 新增 tools/theme_adapp_1231_0440_01_nose_len_mult_audit.py + tests/test_theme_adapp_1231_0440_01_nose_len_mult_audit.py
- L=12 下 nose_len_mult AD vs FD 相对误差 < 1e-3（fp64）
- 梯度非零且量级与 L=120 同方向
- pytest >= 8 通过
- site_gate=[]

## 预算
- 容器内微算例（L=12, 10 步, fp64）
- 0 远端作业
- 墙钟 < 5 min
