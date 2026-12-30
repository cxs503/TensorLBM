# T15 残余审计：index 载荷合同（intent-to-add 空 blob 与大小写变体快照目录）

task_key: `theme-siteadapt-1230-1929-06` · scenario: `infra-for:suboff` ·
serves: `pending-card`（缩短 SUBOFF 生产作业 clone/checkout 与 CI 上下文体积分量）

**状态：实现完成，待独立验证。** 本报告不作工程可用结论。

## 1. 案例与合同

T15 既有门链：`theme-siteadapt-1230-0947-98`（index 绑定跟踪清单棘轮，556 条
allowlist + 20 MB 硬顶）与 `theme-siteadapt-1230-1632-81`（单数 `snapshot/` 冻结
清单）均已合入，且 1309-86 已把尺寸/哈希绑定到 index blob（工作树还原攻击已封堵）。
本轮残余审计针对 index 合同仍存在的三类缺口：

1. **intent-to-add 空 blob**：`git add -N payload.json` 在 index 写入 stage-0 条目，
   其 blob 是空 blob（size=0），并带 `CE_INTENT_TO_ADD` 标志（flags 十六进制位
   `0x20000000`）。旧门只读 index blob 尺寸/哈希，对非重型后缀（`.json`/`.csv`/
   `.md`/`.txt`）的大文件报 0 findings；随后 `git commit -a` 会把完整载荷提交进
   历史。门自称「绑定将要提交的内容」，该路径违反合同。
2. **大小写变体快照目录**：旧 `is_heavy_path` 的目录名比较大小写敏感，而单数
   snapshot 门对 `snapshot` 做小写比较。`Snapshots/`、`RESTART/`、`Checkpoints/`、
   `State_Snapshots/`、`Field_Snapshots/`、`State_Dumps/` 等变体目录下 <20 MB 的新增
   跟踪文件既不算重型（无 `new_heavy_tracked`），又低于硬顶，旧门放行；嵌在深层的
   变体目录同理。
3. **快照目录同名普通文件**：`snapshots`、`snapshot` 作为普通文件（非目录）名时，
   `parts[:-1]` 目录规则不触发，`.gitignore` 的 `snapshots/`（带斜杠）规则也不覆盖，
   1 MB 级 JSON 载荷可静默入 index。

此外严格门对非规范 index mode 做了 fail-closed 检查（白名单
`100644/100755/120000/160000`）。实测 git porcelain 会把 `100664` 规范化为
`100644`，故该项仅作防御性检查，未进入对抗矩阵（见 §5）。

## 2. 方法

- 新增 `tools/theme-siteadapt-1230-1929-06_index_payload_contract.py`：
  - `parse_index_flags`：解析 `git ls-files --debug -z`（NUL 分隔路径 + 调试块，
    每块恰一个 `flags:` 字段，十六进制解析），与 `git ls-files --stage -z` 路径集
    交叉校验，任何结构不匹配 fail-closed；
  - `classify_heavy_path`：重型判定 = 后缀（小写）+ 任意父目录（小写）命中
    `snapshot_dir_names ∪ {snapshot}`；单数 `snapshot` 分量交由冻结快照门管理，
    其余（含大小写变体）进入 allowlist 重型核查；
  - 严格门 findings：`intent_to_add_unbound`（附工作树实测尺寸）、
    `unsupported_index_mode`、`heavy_gitlink_tracked`、`new_heavy_tracked`（附
    `match`=suffix/snapshot_dir）、`allowlist_drift`、`allowlist_stale`、
    `oversize_tracked`、`snapshot_named_file`、`snapshot_inventory_drift`、
    `oversize_snapshot_tracked`、`snapshot_gate_error`（快照门异常 fail-closed）；
  - `validate_report`：顶层/策略/计数/finding 逐类额外键、类型（bool 非 int）、
    计数由 findings 重算，全部不一致即拒绝；
  - `run_audit`：在真实临时 git 仓（每例独立仓，基线由 legacy `build_policy` /
    快照 `build_policy` 现算冻结策略）执行预声明非法矩阵 + 合法对照；对 i-t-a 用例
    追加 `git commit -qa` 并读取 `git cat-file -s HEAD:<path>` 证明载荷实际落盘。
- 新增 `tests/test_theme_siteadapt_1230_1929_06_index_payload_contract.py`（5 项）。

## 3. 结果

### 3.1 对抗矩阵（`docs/theme-siteadapt-1230-1929-06_index_payload_evidence.json`）

| 指标 | 数值 |
|---|---:|
| 非法用例总数 | 14 |
| 旧门（0947-98 + 1632-81 联合）假接受 | **14/14** |
| 严格新门拒绝 | **14/14** |
| 合法对照（旧门接受） | 6/6 |
| 合法对照（新门接受且报告自校验通过） | 6/6 |
| `commit -a` 实际落盘载荷 | 5 例（4×22,020,096 B + 1×1,048,576 B） |

非法用例与严格门命中类型：

| 用例 | 旧门 | 新门命中 | commit -a 落盘字节 |
|---|---|---|---:|
| `ita_oversize_json_21mb` | 假接受 | `intent_to_add_unbound` | 22,020,096 |
| `ita_oversize_csv_21mb` | 假接受 | `intent_to_add_unbound` | 22,020,096 |
| `ita_oversize_md_21mb` | 假接受 | `intent_to_add_unbound` | 22,020,096 |
| `ita_oversize_nested_txt_21mb` | 假接受 | `intent_to_add_unbound` | 22,020,096 |
| `ita_in_case_snapshot_dir_1mb` | 假接受 | `intent_to_add_unbound`, `new_heavy_tracked` | 1,048,576 |
| `case_Snapshots_dir_1mb` | 假接受 | `new_heavy_tracked` | — |
| `case_RESTART_dir_1mb` | 假接受 | `new_heavy_tracked` | — |
| `case_Checkpoints_dir_1mb` | 假接受 | `new_heavy_tracked` | — |
| `case_State_Snapshots_dir_1mb` | 假接受 | `new_heavy_tracked` | — |
| `case_Field_Snapshots_dir_1mb` | 假接受 | `new_heavy_tracked` | — |
| `case_State_Dumps_dir_1mb` | 假接受 | `new_heavy_tracked` | — |
| `case_nested_Checkpoints_dir_1mb` | 假接受 | `new_heavy_tracked` | — |
| `snapshot_named_file_1mb`（文件 `snapshots`） | 假接受 | `snapshot_named_file` | — |
| `snapshot_named_file_singular_1mb`（文件 `snapshot`） | 假接受 | `snapshot_named_file` | — |

补充用例 `ita_heavy_suffix_1mb`（`git add -N field_dump.npy`）：旧门由重型后缀拒绝，
新门同时给出 `intent_to_add_unbound` + `new_heavy_tracked`（双门均拒绝）。

合法对照（6/6 双门接受）：`clean_index`、`staged_small_source_json`（1 KB 普通源码
JSON）、`untracked_worktree_oversize`（21 MiB 仅工作树未暂存）、
`allowlisted_heavy_unchanged`（allowlist 内 `models/tiny.pt` 不变）、
`staged_empty_file`（0 字节普通空文件，证明空 blob 本身不误报，只有 i-t-a 标志才报）、
`staged_small_docs`。

### 3.2 活仓审计（`docs/theme-siteadapt-1230-1929-06_index_payload_live_report.json`）

| 字段 | 数值 |
|---|---:|
| tracked_entries | 25,748 |
| heavy_tracked | 556 |
| allowlist_entries | 556 |
| intent_to_add | 0 |
| unsupported_mode | 0 |
| snapshot_named_file | 0 |
| new_heavy_tracked / allowlist_drift / allowlist_stale / oversize_tracked | 0 / 0 / 0 / 0 |
| snapshot_inventory_drift / oversize_snapshot_tracked | 0 / 0 |
| total_findings | **0** |
| all_pass | true（报告通过严格自校验） |

### 3.3 测试证据

- 新测试：`pytest -q tests/test_theme_siteadapt_1230_1929_06_index_payload_contract.py`
  → **5 passed**（10.6 s）。
- 既有 T15 回归（0947-98 / 1309-86 / 1632-81 / 1811-48 四套）→ **82 passed**（45.4 s），
  新增文件未触碰既有门与测试断言。

### 3.4 图

本题为后端/CI 合同门与对抗矩阵，全部结论可由 JSON 证据表与测试复现，无场量云图
或解析解对照曲线，故不提供图（非文档类任务的数值图不适用）。

## 4. 复跑

```bash
python3 tools/theme-siteadapt-1230-1929-06_index_payload_contract.py \
  --emit-audit docs/theme-siteadapt-1230-1929-06_index_payload_evidence.json
python3 tools/theme-siteadapt-1230-1929-06_index_payload_contract.py \
  --check docs/theme-siteadapt-1230-1929-06_index_payload_evidence.json
python3 tools/theme-siteadapt-1230-1929-06_index_payload_contract.py \
  --root . --report docs/theme-siteadapt-1230-1929-06_index_payload_live_report.json
python3 -m pytest -q tests/test_theme_siteadapt_1230_1929_06_index_payload_contract.py
```

全部命令退出码 0。

## 5. 注意点与局限

- **flags 是十六进制**：git `--debug` 输出的 `flags:` 无 `0x` 前缀且按十六进制打印
  （实测 i-t-a 条目为 `20004000`）。按十进制解析会漏检 i-t-a——第一版实现即由此
  漏检 6/14 用例，已修正为 `int(..., 16)` 并以 `staged_empty_file` 对照锁定「空 blob
  本身不误报、仅 i-t-a 报」。
- **非规范 mode 未进矩阵**：`git update-index --cacheinfo 100664,...` 会被 git 规范化
  为 `100644`，未能通过 porcelain 复现非规范 mode；严格门的 `unsupported_index_mode`
  仅作防御性检查保留，其触发路径由合成报告校验测试间接覆盖。
- **worktree 未跟踪大文件不在合同内**：门只绑定 index；未暂存的 21 MiB 工作树文件
  按既有合同被接受（对照 `untracked_worktree_oversize`），最终由 `.gitignore` 与
  提交时 index 检查拦截。
- **单数 `snapshot/` 语义不变**：严格门对单数 snapshot 分量（含大小写变体）仍只由
  冻结清单摘要判定，避免对活仓既有 8 条单数 snapshot 跟踪文件产生误报。
- 快照目录名集合读取既有两个冻结策略文件（未改任何既有策略/测试断言）。

## 6. 误差判定与结论口径

- 基准 = 预声明的「旧门行为 + 严格门预期」矩阵：非法 14/14 旧门假接受（实测），
  严格门 14/14 拒绝（实测），对照 6/6 接受（实测），偏差 0/14（**不适用 `<3%` 误差
  判据**：本题为布尔合同门，无连续参考量；合同一致性以 14/14 与 6/6 逐例计数为准）。
- 结论词：**实现完成，待独立验证**；开发侧不自证工程可用，工程验收留待独立验证单。
- 涉及工程安全声明：本题为仓库卫生合同门，不涉及结构/船舶安全签审。
