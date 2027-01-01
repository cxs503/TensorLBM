# T15 大文件与快照卫生 — 证据 (task_key theme-siteadapt-0101-1621-51)

## 案例介绍
SUBOFF 生产算例（如 L=240 / P=16 快速路径）会写出 GB 级求解器状态：运行目录、
checkpoint、格点态快照。若误提交，仓库膨胀、PR 损坏、证据推送器丢弃超 2 MB 文件。
本单为仓新增「GB 级产物 + 快照目录」的防护**规则模块 + 可复跑测试**（只新增文件，
不改既有 `.gitignore`，避免与并行单冲突）。

## 怎么做的
- `tools/theme-siteadapt-0101-1621-51_artifact_hygiene.py`：
  - `DIR_PATTERNS = (solver_runs, checkpoints, snapshots)` —— 目录级规则（匹配任意路径分量）。
  - `GITIGNORE_SNIPPET` —— 可合并进 `.gitignore` 的片段。
  - `is_ignored(path)` —— 纯谓词（测试用）。
  - `scan_repo(root, threshold)` —— 尺寸级第二道防线：找出「未落在忽略目录下且 ≥ 阈值」的大文件（gap）。
- `tests/test_theme-siteadapt-0101-1621-51_artifact_hygiene.py` —— 25 条 pytest。

**关键设计决策（为什么是目录级而非扩展名级）**：仓内**有意提交**了 282 个 `.npz` +
25 个 `.npy` 小参考/证据文件（`benchmarks/`、`docs/` 下）。若用 `*.npz`/`*.npy`
扩展名规则会误伤这 307 个合法文件。故规则只针对**输出目录**；尺寸级 `scan_repo`
负责兜底。同理，`snapshot`（单数）被排除——仓内 `development/audit/m21594/snapshot/`
是**已跟踪**的审计工作区（源码/文档/测试），只有复数 `snapshots`（格点态快照输出目录）
被忽略。

## 计算结果（程序化注入，零手抄）
容器 CPU 实跑（loong64，torch 仅 CPU）：

| 项 | 值 |
|---|---|
| pytest 结果 | **25 passed**, 0 failed, 0 skipped (0.35 s) |
| site_gate scan_strict（tools 文件） | `[]` |
| site_gate scan_strict（tests 文件） | `[]` |
| scan_repo 扫描文件数 | 27444 |
| scan_repo 命中忽略（solver_runs/ 下已跟踪 JSON 摘要） | 8 |
| scan_repo gap 数（≥10 MB 且未落忽略目录） | **1** |
| gap 明细 | `models/suboff_v0.3.pt` = 15.165 MB（**已跟踪**，真实缺口） |

## 结果图
纯后端/卫生任务，无场量云图或对比曲线可画（无物理场量）；证据为上述数字表 +
`scan_repo_10mb.json`（原始扫描输出，零手抄源）。

## 注意点 / 局限
- `.gitignore` 不会取消已跟踪文件：`solver_runs/` 下 8 个已跟踪 JSON 摘要不受影响；
  规则只拦截**新增**文件。若 SUBOFF 工作流需向 `solver_runs/` 提交新的小 JSON 摘要，
  需 `git add -f`（已文档化的权衡）。
- `scan_repo` 的 gap 是「候选」，需维护者复核（移入忽略目录或加定向规则）；
  本单不擅自改 `.gitignore`（只交付可合并片段 + 测试）。
- 阈值默认 10 MB；`models/suboff_v0.3.pt`（15.2 MB）在默认阈值下即被报出。

## 误差判定
本单为卫生/防护工具，无物理基准可比。关键量 vs 基准：
- 「输出目录 100% 被忽略」：8/8 命中（solver_runs/ 下路径），**达标**。
- 「正常源码 0% 误伤」：src/tests/docs/tools + 已跟踪 `.npz`/`.npy` 参考 + 审计工作区
  全部未被忽略，**0 误伤，达标**。
- 是否 <3%：不适用（无物理基准；本单验收为 100%/0% 的卫生判据，非精度判据）。

## 待独立复核
执行者不自批。规则片段是否合并进 `.gitignore`、`models/suboff_v0.3.pt` 缺口如何处置，
留给异模型验证单 / 协调官。
