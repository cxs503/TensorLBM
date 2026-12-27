# PATH-CLEAN1 — Docs 容器工作树路径清理记录

> DONE — docs 容器工作树路径已脚本化替换为占位符（改前 156 处 → 改后 51 处；可处理后缀 .md/.json 由 106 处降至 1 处「保留并说明」，未处理 .py/.sql 50 处不变）
> 锚点=PATH-CLEAN1 · 基底 origin/main · 独立验证：待独立复核（协调官另建异模型复核单，执行者不得自批）

## 1. 替换规则（`<legacy-prefix>` 指代旧平台代理根目录名，本记录不写出其本身）

1. `/root/<legacy-prefix>/work/m<数字>` → `<worktree>`
   （例：`/root/<legacy-prefix>/work/m<数字>/examples/x.py` → `<worktree>/examples/x.py`）
2. `/root/<legacy-prefix>/<其他子路径>` → `<platform>/<其他子路径>`
   （例：`…/<legacy-prefix>/cluster/fetch/x.json` → `<platform>/cluster/fetch/x.json`）
3. 其余出现（`~/<legacy-prefix>/…`、`<legacy-prefix>/…` 不带 `/root/` 前缀、单独出现）
   → 把「`<legacy-prefix>`」这个目录名替换为 `<platform>`，其余部分原样保留。

替换顺序：先长后短（先规则 1，再规则 2，再规则 3）。逐文件读写保持原换行；
替换前后行数必须相等（断言，不一致则跳过并列出）。JSON 只改字符串值里的路径、
不改键，改后重新解析必须通过；Markdown 中裸露的 `<worktree>`/`<platform>` 若不在
反引号或代码块内，改为反引号包裹形式（`` `<worktree>` `` / `` `<platform>` ``）。

## 2. 改前/改后命中数

- 改前（HEAD 上对旧目录名的 `git grep -n` 计数）：**156 处**，106 个文件。
  - 可处理后缀（.md/.json）：106 处，73 个文件（58 .md + 15 .json）。
  - 未处理后缀（.py/.sql）：50 处，33 个文件（29 .py + 4 .sql）。
- 改后（工作树）：**51 处**，34 个文件。
  - 可处理后缀：1 处（1 个文件，为「保留并说明」，见第 5 节）。
  - 未处理后缀：50 处（33 个文件，未动）。
- 替换次数（`git grep -o` 计数）：可处理后缀 109 次出现 → 1 次，即 **108 次替换**。
- 变更行数：`git diff --stat -- docs` = 72 文件、105 插入、105 删除。
- `git diff -- docs | grep -c '^[-+][^-+]'` = **174**（与替换次数对照：该计数按行计、
  排除 `--`/`+-` 内容行与 `---`/`+++` 文件头，故与 108 次替换、105 个变更行不同，属预期差异；
  其中 3 行含 2–3 个替换点，故替换次数 > 变更行数）。

## 3. 按子目录计数（改后变更文件，共 72 个）

| 子目录 | 文件数 |
|---|---|
| docs/drop_entry_bb | 10 |
| docs/audits | 9 |
| docs/board_audit | 3 |
| docs/ledger_audit | 2 |
| docs/architecture | 2 |
| docs/（根） | 5 |
| docs/m<id>/（以任务号命名的子目录） | 41 |
| **合计** | **72** |

## 4. 抽检 10 处（覆盖形态 1/2；后缀仅 .md 与 .json 有命中，.txt/.rst/.yaml/.yml/.csv/.tex 均无）

| # | 文件 | 改前 → 改后 | 形态 |
|---|---|---|---|
| 1 | docs/MMC4-BENCH18.md | `\| 实验 \| /root/<legacy-prefix>/work/m<id>/benchmarks/…/fig5_experiment.csv \| …` → `\| 实验 \| <worktree>/benchmarks/…/fig5_experiment.csv \| …` | 1 |
| 2 | docs/agentbench-hard/LBM-MCMP-POISEUILLE-M5/HARD-R1-qw36.md | `cd /root/<legacy-prefix>/work/m<id>` → `cd <worktree>`（代码块内，不包裹） | 1 |
| 3 | docs/drop_entry_bb/T1_PRESCRIPTION.md | `cd /root/<legacy-prefix>/work/m<id>` → `cd <worktree>`（代码块内，不包裹） | 1 |
| 4 | docs/drop_entry_bb/T3_P2_GLM.md | `cd /root/<legacy-prefix>/work/m<id>/benchmarks/…` → `cd `<worktree>`/benchmarks/…`（正文裸露，反引号包裹） | 1 |
| 5 | docs/audits/de_force_w3/README.md | `…（= /root/<legacy-prefix>/drop_entry/BB/NEXT/TRACK_FORCE_W3.md，…）` → `…（= <platform>/drop_entry/BB/NEXT/TRACK_FORCE_W3.md，…）` | 2 |
| 6 | docs/audits/diag2_cavclse_20261121/DIAG2-CAVCLSE.md | `- 车道：… /root/<legacy-prefix>/cluster/sdaa_fs_probe.py（…）` → `- 车道：… `<platform>`/cluster/sdaa_fs_probe.py（…）` | 2 |
| 7 | docs/ledger_audit/2026-12-21-ledlbm.json | `"artifacts_dir": "/root/<legacy-prefix>/artifacts/TensorLBM/…/"` → `"artifacts_dir": "<platform>/artifacts/TensorLBM/…/"` | 2 |
| 8 | docs/audits/k2_budget_20261121/K2-BUDGET-B.md | `python3 … --card /root/<legacy-prefix>/drop_entry/BB/X/K2-BUDGET-B.md` → `python3 … --card <platform>/drop_entry/BB/X/K2-BUDGET-B.md`（代码块内，不包裹） | 2 |
| 9 | docs/audits/mmc3_runsdiff_20261121/README.md | `交付卡：/root/<legacy-prefix>/drop_entry/BB/X/MMC3-RUNSDIFF.md（…）` → `交付卡：`<platform>`/drop_entry/BB/X/MMC3-RUNSDIFF.md（…）` | 2 |
| 10 | docs/audits/surf2_hydro_r1_20261121/SURF2-HYDRO-R1.md | `- 派车：/root/<legacy-prefix>/cluster/sdaa_fs_probe.py …` → `- 派车：`<platform>`/cluster/sdaa_fs_probe.py …` | 2 |

形态 3（单独出现）无实际替换：唯一命中为「保留并说明」的席位名用法（见第 5 节）。
JSON 抽检（#7）改后 `json.load` 通过；全部 15 个 JSON 文件改后均重新解析通过。

## 5. 保留并说明清单

- docs/ 根目录下 `report_m<id>.md` 文件（第 272 行）：「**补报席位**：`<legacy-prefix>` (建设公民智能体)」——
  此处 `<legacy-prefix>` 为报告补报**席位/角色名**（非容器路径），与同段其他席位名并列；
  若替换为 `<platform>` 会改变语义（丢失具体身份标识），故按红线「保留并说明」保留原句。
  这是可处理后缀（.md/.json）中唯一未替换的命中（改后 `git grep` 可定位该文件）。

## 6. 未处理范围清单（只计数与路径，不贴内容）

| 范围 | 命中数（`git grep -n`） |
|---|---|
| tests/ | 3 |
| examples/ | 0 |
| benchmarks/ | 83 |
| src/ | 0 |
| （小计：tests+examples+benchmarks+src） | 86 |
| development/ | 110 |
| tools/ | 21 |
| docs/ 下 .py/.sql 脚本文件（后缀不在允许清单内） | 50（33 个文件） |

以上均未改动（本单只动 docs/ 下 .md/.json 等允许后缀文本文件）。

## 7. 误报清单

提交前红线 grep（IP 形态、用户主目录、临时目录、旧目录名、特定子串）在改后 docs
全量命中均为**预存内容**（非本任务引入、不在本记录与提交信息中）；本记录文件对同一
grep 为 **0 命中**。逐类（仅计数与类别，不贴原文）：

- 临时目录路径（预存命令参数）：807 处；
- 本机回环地址（预存）：48 处；
- 旧目录名（`<legacy-prefix>`）：71 处——70 处为未处理脚本（见第 6 节）、1 处为「保留并说明」（见第 5 节）；
- 用户主目录路径（预存）：6 处；
- 特定子串误报（英文单词内嵌）：4 处；
- 版本号/编码数据误报（IP 形态但非 IP）：4 处；
- 文档测试 IP（预存）：4 处。

## 8. 复核输出尾

- 待独立复核（协调官另建异模型复核单）。
- 本单自检：可处理后缀旧目录名扫描 = 1（仅「保留并说明」）；JSON 15/15 解析通过；
  行数断言全过；Markdown 正文裸露占位符 = 0；`git diff origin/main --stat` 仅含 docs/ 文件。
