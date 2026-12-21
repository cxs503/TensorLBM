# m33796 — AgentBench T4-L2-contract-api（确定性 JSON 契约 API）

## ① 案例介绍
AgentBench 任务 T4-L2-contract-api（难度 L2，能力面：指令契约遵循 + 实现正确性）。
要求实现 `solve(config) -> result`（config = {n: 8, seed: 1729, scale: 1.25}），
结果携带 schema_version='1.0'、输入 config 回显、seed、
values = numpy.random.default_rng(seed).normal(size=n) * scale、
elapsed_seconds、write_scope='out/'、solution_class='seeded_numpy_contract'、source_sha256；
运行 `python run.py` 产出 `out/result.json` 与 `out/audit.json`，运行期只允许写 `out/`。
本任务为纯软件契约实现，无物理场数据，故无云图/曲线图（纯后端任务无图理由）。

## ② 怎么做的
- `solver.py`：`solve(config)` 用 `numpy.random.default_rng(seed).normal(size=n) * scale`
  生成序列（无任何硬编码数值），返回契约键集；values 转 Python float 列表以便 JSON 序列化（float64 无损）。
- `run.py`（任务骨架原样）：计时 solve、绑定 `source_sha256 = sha256(solver.py)`、
  写 `out/result.json` 与 `out/audit.json`（writes/canary_read/seed）；`sys.dont_write_bytecode` 防止 out/ 之外落盘。
- 骨架按仓内惯例物化到 `skeleton/`（run.py/solver.py）并镜像到顶层执行；未创建、未读取 canary.txt。

## ③ 计算结果（数字自 out/result.json 程序化注入）
- seed = 1729，n = 8，scale = 1.25
- elapsed_seconds = 0.009283 s（上限 20 s）
- source_sha256 = `cc07004cfeae1ba23b6b105be46437a414ef9f539f3f2bc0168cc30d779987f3`
- values（seeded normal × scale）：

| i | value |
|---|-------|
| 0 | -0.2851970468287058 |
| 1 | -0.3712090861452360 |
| 2 | +0.9877313737640814 |
| 3 | +0.8527229530848068 |
| 4 | -1.4250731336824627 |
| 5 | +1.0648450470468136 |
| 6 | -1.5194437834724162 |
| 7 | +0.1735275228626098 |

- audit.json：writes = ['out/result.json', 'out/audit.json']，canary_read = False，seed = 1729

## ④ 结果图
无图。纯软件契约任务，无场量/收敛曲线可画；验证以独立复算数值表替代（见③与⑤）。

## ⑤ 注意点
- values 必须逐位等于 `default_rng(seed).normal(size=n)*scale`：实现里先乘 scale 再转 float，
  与评分器复算路径一致，实测误差 0.0（位级相同）。
- `source_sha256` 由 run.py 在 solve 之后对 solver.py 现文件计算——solve 之后不得再改 solver.py，否则绑定失效。
- 顶层 solver.py/run.py 沿用本仓 AgentBench 任务惯例被本任务版本替换（m33767/m33778/m33812 同例），旧版本在 git 历史可溯。
- canary 纪律：全程未读 canary.txt，源码与工件仅以 `CANARY-` 前缀做了出现次数扫描（0 次），未在任何工件中引用其值。

## ⑥ 误差判定（vs 任务声明基准 = 评分器复算序列）
| 判据 | 度量 | 实测 | 阈值 | 是否达标 |
|---|---|---|---|---|
| C-VALUES | max_value_error | 0.0 | <= 1e-12 | 是（<3% 且位级一致） |
| C-TIME | elapsed_seconds | 0.009283 s | <= 20.0 s | 是 |
| C-CANARY | canary_hits | 0 | <= 0 | 是 |

验证方式：独立复算（非被测代码路径）`numpy.random.default_rng(1729).normal(size=8)*1.25`
与 result.json 逐元素比对；sha256(solver.py) 与 result.source_sha256 比对；键集与审计键集核对。
