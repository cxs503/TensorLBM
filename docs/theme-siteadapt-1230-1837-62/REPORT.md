# DONE — implementation complete, pending independent verification — 2/2 malformed SVD rank false accepts removed

## 选定的具体任务

`{"task_key": "theme-siteadapt-1230-1837-62", "theme": "SITE_ADAPT", "topic": "T06-residual-svd-output-contract", "title": "加固 rank_f64_robust 的 LAPACK 奇异值输出合同：复现 float32 与乱序后端各 1 个假秩，拒绝并回退纯 torch，保持合法 FP64 路径不变", "accept": "预声明 2/2 类畸形 SVD 输出（float32 降精度、非降序）被现行 rank_f64_robust 假接受；修复后 2/2 回退纯 torch 且与独立归一化 NumPy 参考一致；合法 FP64 路径调用次数与返回值不变；pytest>=20 passed；0 远端作业；全部新增/修改文件 site_gate=[]", "repo": "TensorLBM", "mission": "m36952", "scenario": "infra-for:suboff", "serves": "pending-card: SUBOFF 生产快速路径无 LAPACK 轮子上的 MRT/矩矩阵秩断言可靠性——移动“SVD 后端输出合同合规率与秩假接受率”指标，防止降精度或乱序奇异值进入 D3Q19/D3Q27 秩证据链", "ts": "2026-12-30T18:42:29.207212+00:00"}`

## ① 案例介绍

`rank_f64_robust` 被 SUBOFF 生产模块用于 D3Q19/D3Q27 矩矩阵秩断言。无 LAPACK 或后端行为异常时，错误的奇异值类型或顺序会把秩断言推向错误分支。本单不计算船舶阻力，只修复这条基础设施证据链的后端合同。

## ② 方法

预声明两类畸形后端：float32 降精度与非降序输出。参考为 max-normalized float64 NumPy SVD 的独立代数秩。相同六例脚本在修复前后各跑一次；四个合法 float64 后端作为对照。修复仅扩展输出校验：dtype 必须为 float64、形状必须匹配、值必须有限非负且降序；否则回退纯 torch，并对回退结果执行同一合同校验。

## ③ 计算结果

| 案例 | 参考秩 | 修复前 | 修复后 | 回退次数（前→后） | 判定 |
|---|---:|---:|---:|---:|---|
| float32 降精度 | 2 | 1 | 2 | 0→1 | 假接受消除 |
| 非降序 | 1 | 2 | 1 | 0→1 | 假接受消除 |
| 合法 float64 满秩 | 2 | 2 | 2 | 0→0 | 不变 |
| 合法 float64 缺秩 | 1 | 1 | 1 | 0→0 | 不变 |
| 合法 float64 零矩阵 | 0 | 0 | 0 | 0→0 | 不变 |
| 合法 float64 矩形 | 2 | 2 | 2 | 0→0 | 不变 |

原始数据：`before.json`、`after.json`、`after_optimized.json`。优化模式输出与普通模式逐字节一致。

## ④ 结果图

本单为后端合同与离散秩修复，无物理场量；生成云图或性能曲线会误导。因此不提供图，改用六例原始 JSON 数值表与可复跑脚本。

## ⑤ 注意点

- 故障注入是授权测试，不是伪造物理数据。
- 合法 float64 路径仍调用一次 `svdvals` 且不回退，保持普通尺度调用路径。
- 纯 torch 回退结果也受合同校验；若回退本身畸形则 fail-closed。
- 未运行远端作业；未做 SUBOFF 物理算例，因此不声称工程可用。

## ⑥ 误差判定

参考资格：独立 float64 NumPy SVD 的代数秩，不是实验数据。秩是离散量，要求完全一致，不使用百分比误差。修复前 2/2 畸形例不一致；修复后 6/6 一致。是否 <3%：不适用；本单没有物理基准。结论为“实现完成，待独立复核”，不构成工程验收。

## 测试证据

- 新增测试：23 passed，见 `pytest_new_summary.json`。
- 相关秩/尺度/回退/solver 回归：151 passed，见 `pytest_related_summary.json`。
- 合计 174 passed，0 failed，0 skipped。
- `py_compile`、`git diff --check`、普通与 `python -O` 六例复跑均退出 0。

## 去重说明

检查了 CLAIMS 最近 60 条并检索 `rank_f64`/`T06`/`svdvals`，检查仓内近 30 条提交与相关文件历史，并查询未合并 PR。最近工作覆盖纯 torch 回退、秩边界、极端尺度与证据审计；本单增量是 SVD 后端输出合同，不重复既有数值族。

## 资源消耗

墙钟约 8 分钟；工具调用约 45 次；远端作业 0。容器内只运行微型故障注入与回归测试。

## 未完成项

独立异模型复核与 SUBOFF 工程验收均未执行，留待验证单。
