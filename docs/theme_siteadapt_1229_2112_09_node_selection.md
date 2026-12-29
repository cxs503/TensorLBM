# T14 非钉节点执行门：节点选择拼写绕过审计与修复

## 1. 案例与问题合同

T14 复测执行门承诺在不选择节点的条件下运行注入命令，并用 receipt 证明执行方式。原实现只拒绝完整 flag token；调度器常见的 `--flag=value` 与短选项连写形式可以绕过启动前检查，并生成被 receipt 校验器接受的证据。

本单只修改这一合同：拒绝 11 种预声明节点选择拼写，同时不误拒 8 种应用参数前缀正对照，且保持 4/4 真实历史 metrics 通过。

## 2. 方法

- 基线：`96b42b4a91aa`，工具 sha256 `557e424cae9306374ae4370bd93fd411b0e77a27a8a760fb280160692094d592`。
- 当前：`84078d15e4a1`，工具 sha256 `67e91e625dae1c9e93210cc117c289793bf5ab34a991525ff3b7b928e17315cb`。
- 每个变体使用无害本地命令实际调用 `run_command`，记录是否启动、rc、receipt 校验结果。
- 对每个变体构造 argv 与 `command_sha256` 自洽的伪造 receipt，单独检验校验器是否拒绝。
- 正对照覆盖 `--node-count`、`--nodes-per-domain`、`--hostile`、`--partition-size`、`--exclude-ratio`、普通 `--` 参数、小写 `-n` 与下划线形式。
- 回归门：4/4 历史 metrics 继续通过；既有 T14 测试断言不改。

## 3. 结果

| 指标 | 结果 |
|---|---:|
| 修复前实际启动 | 11/11 |
| 修复前伪造 receipt 被接受 | 11/11 |
| 修复后启动前拒绝 | 11/11 |
| 修复后伪造 receipt 被拒绝 | 11/11 |
| 修复后崩溃 | 0 |
| 合法正对照通过 | 8/8 |
| 历史 metrics 通过 | 4/4 |

### 变体逐项结果

| 变体 | 基线启动 | 基线 receipt | 修复后启动 | 修复后伪造 receipt |
|---|---:|---:|---:|---:|
| `--node=x` | True | True | False | False |
| `--nodes=x` | True | True | False | False |
| `--nodelist=x` | True | True | False | False |
| `--host=x` | True | True | False | False |
| `--hostname=x` | True | True | False | False |
| `--partition=x` | True | True | False | False |
| `--exclude=x` | True | True | False | False |
| `-Nx` | True | True | False | False |
| `-N=x` | True | True | False | False |
| `--nn=x` | True | True | False | False |
| `--rpn=x` | True | True | False | False |

### 测试证据

```text
........................................................................ [ 56%]
........................................................                 [100%]
=============================== warnings summary ===============================
../../../../usr/lib/python3.11/site-packages/anyio/pytest_plugin.py:14
  /usr/lib/python3.11/site-packages/anyio/pytest_plugin.py:14: PytestRemovedIn10Warning: _pytest.python.CallSpec2 has been renamed to CallSpec.
  The CallSpec2 alias will be removed in pytest 10.
  Update imports to use CallSpec instead.
  See https://docs.pytest.org/en/stable/deprecations.html#callspec2-renamed
    from _pytest.python import CallSpec2

-- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html
============================== collection-ignore ===============================
none (every test file under tests/ is collectable here)
128 passed, 1 warning in 4.86s
```

退出码：`0`。完整日志见 `docs/evidence/theme-siteadapt-1229-2112-09/pytest.txt`。

## 4. 结果图

本单是执行合同与证据门修复，不产生物理场量或性能曲线；因此不生成云图/对比曲线。结果由逐项 JSON 表与 pytest 日志承载。

## 5. 注意点与适用范围

- 修复覆盖 argv 中的完整 flag、`--flag=value` 与 `-Nvalue`/`-N=value` 拼写；不声称覆盖环境变量、包装脚本内部再解析或任意调度器私有选项。
- 正对照表明普通应用参数前缀不会被误拒。
- 未提交远端作业，未测量队列等待、吞吐或多节点缩放；本单不作性能主张。
- 历史 metrics 的通过表示既有执行/账本合同未被破坏，不等于新的物理精度验证。

## 6. 误差判定与结论

- 物理误差：**不适用**，本单没有新的物理算例或实验参考值。
- 是否 <3%：**不适用**；这是离散合同门，判定为 11/11 修复前绕过、11/11 修复后启动前拒绝、11/11 伪造 receipt 拒绝、8/8 正对照通过、4/4 历史证据通过。
- 结论：修复满足预声明验收；**待独立复核**，执行者不自批。

## 7. 复跑

```bash
PYTHONPATH=$PWD/src python3 -m pytest tests/test_theme_siteadapt_1229_2112_09_node_selection.py -q
python3 tools/theme_siteadapt_1229_2112_09_node_selection_audit.py \
  --out docs/evidence/theme-siteadapt-1229-2112-09/node_selection_audit.json \
  --md docs/evidence/theme-siteadapt-1229-2112-09/node_selection_audit.md
```
