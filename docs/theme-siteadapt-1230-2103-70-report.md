# DONE — implementation complete, pending independent verification — T11 raw gate rejects 12/12 evidence omissions

## 选定具体任务（CLAIMS 登记行原文）

```json
{"task_key":"theme-siteadapt-1230-2103-70","theme":"SITE_ADAPT","topic":"T11-residual-raw-evidence-and-provenance","title":"T11 残余：复现软/硬对照累积门省略 raw 证据与来源字段仍假接受，交付 raw 强制、单次非阻塞读取与来源/命令身份严格门","accept":"预声明 12 类证据/来源变异；现行 audit_cumulative 对 12/12 假接受；新 raw gate 12/12 拒绝且 canonical raw bundle 与 4/4 合法控件接受；pytest>=20 passed；一键 mutations --check rc=0；0 远端；site_gate=[]","repo":"TensorLBM","mission":"m37066","scenario":"infra-for:suboff","serves":"pending-card: SUBOFF 主锚 C_T 相对实验偏差与确认算吞吐证据——移动软/硬壁面对照 raw 证据存在性、文件身份与运行来源绑定指标，防止无原始力史/SRES 或伪造来源的 C_D 比值进入壁面误差预算","ts":"2026-12-30T21:07:14.461615+00:00"}
```

## 1. 案例介绍

T11 比较同一 SUBOFF 母体 SDF 构造的软几何臂与硬无滑移臂，并以尾窗力计算 `C_D_soft/C_D_hard`。既有累积合同门已冻结验收阈值并绑定 SRES/力史 schedule，但 `audit_cumulative` 的 `evidence_dir` 是可选的：省略该参数时，原始力史、SRES、stderr 及其哈希完全不被检查；此外，运行来源字段和命令模板也不参与判定。

本单不重复 L=60 物理比值测量，而是审计这一残余证据合同缺陷。场景为 `infra-for:suboff`，服务于 pending-card 的「SUBOFF 主锚 C_T 相对实验偏差与确认算吞吐证据」：防止没有原始力史/SRES 或来源字段缺失的软/硬 `C_D` 比值进入壁面处理误差预算。本交付不替代船舶工程专业审查或签审。

## 2. 方法

### 2.1 预注册实验设计

- 决策：既有 T11 累积门是否应在未提供 raw 证据时继续 PASS，以及是否应忽略运行来源/命令身份。
- 基线/对照：既有 `audit_cumulative`；新 raw gate；canonical raw bundle 与 4 类合法控件。
- 假设：至少一类高影响证据省略可被旧门假接受；raw 强制、安全读取和来源/命令校验可将其拒绝且不拒绝合法控件。
- 预声明阈值：12 类单概念变异全部复现旧门假接受，新门全部拒绝；4/4 合法控件接受；不调整任何物理容差。
- 变量与混淆：变异分别覆盖来源字段、时间戳、命令模板、外部墙钟、stderr 大小、硬链接、证据根符号链接和完全省略证据目录；每个案例只改一个概念。
- 停止规则：任一漏拒或合法控件误拒即实现失败；不把合成合同控件当作物理算例。

### 2.2 实现

新增 `benchmarks/theme-siteadapt-1230-2103-70-soft-hard-raw-gate.py`：

1. `evidence_dir` 改为 raw gate 的强制参数；省略即 FAIL。
2. 证据根通过 `O_DIRECTORY|O_NOFOLLOW|O_NONBLOCK` 原子打开；raw 文件通过目录 fd 与 `O_NOFOLLOW|O_NONBLOCK` 单次打开，`fstat` 要求常规文件、单链接且 ≤5 MiB。
3. 从同一份字节负载核对 SHA-256、stderr 字节数、力史步号与尾窗统计、SRES 对象，避免“先哈希后重新打开”的竞态。
4. 冻结 `solver_module`，检查来源哈希格式、Python 版本字段、时区时间戳顺序、外部墙钟和 canonical 命令模板。
5. 保留既有累积门的物理与身份判定；任一门 FAIL 即 raw gate FAIL。

## 3. 计算结果

| 检查 | 结果 | 证据 |
|---|---:|---|
| 旧门假接受 | 12/12 | `mutations.json` |
| 新 raw gate 拒绝 | 12/12 | `mutations.json` |
| 漏拒 | 0 | `mutations.json` |
| 合法控件接受 | 4/4 | `mutations.json` |
| 新增测试 | 31 passed / 0 failed / 0 skipped | `pytest-new.json` |
| 既有 T11 回归 | 73 passed / 0 failed / 0 skipped | `pytest-regression.json` |
| canonical raw audit | PASS | `canonical-verdict.json` |

### 12 类预声明变异

| 变异 | 旧门 | 新 raw gate |
|---|---|---|
| missing_solver_module | PASS | FAIL |
| missing_solver_source_sha256 | PASS | FAIL |
| missing_script_sha256 | PASS | FAIL |
| missing_python | PASS | FAIL |
| missing_utc_start | PASS | FAIL |
| missing_utc_end | PASS | FAIL |
| missing_command_template | PASS | FAIL |
| negative_wall_time | PASS | FAIL |
| stderr_size_mismatch | PASS | FAIL |
| hardlinked_fx | PASS | FAIL |
| symlink_evidence_root | PASS | FAIL |
| evidence_omitted | PASS | FAIL |

### 4 类合法控件

| 控件 | 新 raw gate |
|---|---|
| canonical | PASS |
| json_roundtrip | PASS |
| copied_directory | PASS |
| nonempty_stderr | PASS |

## 4. 结果图

本单是证据合同与文件系统安全审计，没有 dump 速度、压力或涡量场，因此场量云图不适用；也没有新的实验或文献物理参考曲线。结果采用原始力史/SRES/stderr、JSON 数值表和变异记录呈现，未用示意图替代物理证据。

## 5. 注意点与独立性限制

- 旧门在 `evidence_dir=None` 时跳过全部 raw 校验；这是本单复现的核心缺陷。
- 旧门接受硬链接和证据根符号链接；新门分别通过 `st_nlink` 与原子 no-follow 目录打开拒绝。
- 新门对 raw 文件只读取一次，哈希、力史分析和 SRES 解析使用同一字节负载，降低替换竞态。
- 来源 SHA-256 字段目前只做格式与存在性检查，不绑定历史源码快照；不得将其表述为“源码内容已验证”。
- canonical 与合法控件是合同测试夹具，不是物理测量；本单没有运行 L=60、8000 步软/硬物理对照。
- 本单由同一模型族执行，且与既有 T11 实现共享仓库上下文，不构成异模型独立复核。
- 未运行：远端性能测量、工程验收卡落地后的目标 id 回填、异模型独立验收。

## 6. 误差判定与处置

- 合同检出率：旧门假接受 12/12，新门拒绝 12/12，漏拒 0；合法控件误拒 0/4。
- 物理参考资格：本单没有实验/文献 `C_D` 参考；硬无滑移臂仅是数值基线，不能用于宣称绝对阻力精度。
- 是否 <3%：**不适用**。本单衡量证据合同缺陷检出，不是物理误差；不得把 100% 变异检出率误写成 `C_D` 误差 <3%。
- 处置：实现完成，待独立复核；不自行宣布工程可用。建议独立验证单只拿工件与预注册标准，重跑 12 类变异并检查 safe-read 实现。

## 实际命令与退出码

```text
$ PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 -m pytest -q tests/test_theme-siteadapt-1230-2103-70-soft-hard-raw-gate.py
exitcode=0

$ PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 -m pytest -q tests/test_theme-siteadapt-1229-1609-71-soft-hard.py tests/test_theme-siteadapt-1229-1754-52-soft-hard-audit.py tests/test_theme-siteadapt-1230-1913-89-soft-hard-contract.py
exitcode=0

$ PYTHONPATH=src python3 benchmarks/theme-siteadapt-1230-2103-70-soft-hard-raw-gate.py mutations --output docs/theme-siteadapt-1230-2103-70-evidence/mutations.json --check
exitcode=0

$ PYTHONPATH=src python3 benchmarks/theme-siteadapt-1230-2103-70-soft-hard-raw-gate.py audit --result docs/theme-siteadapt-1230-2103-70-evidence/canonical/result.json --evidence-dir docs/theme-siteadapt-1230-2103-70-evidence/canonical --output docs/theme-siteadapt-1230-2103-70-evidence/canonical-verdict.json
exitcode=0
```

## 去重说明

查了 `CLAIMS.jsonl` 中 T11 相关 m36838（L=24 小尺度物理对照）、m36981（16 类阈值/运行身份累积门）、m37058（可微壁面力 AD 证据门）；仓内提交 a9951e131/4cbdf4cf3（未合入分支的 T11 复跑脚本）、c4bcff3cd/93131603c（已合入累积合同门）；近 30 条提交；GitHub open PR 4551/4448/4443/4400/4329。本单增量是 raw 证据强制、安全单次读取、来源/命令身份，不重复物理比值测量或既有 16 类身份变异。

## 资源消耗与完成度

- 任务墙钟：约 7.2 分钟（从 CLAIMS 登记到报告生成）。
- 容器测试墙钟：新增 31 passed, 1 warning in 0.80s；既有 T11 回归 73 passed, 1 warning in 57.07s。
- 远端作业：0；核数/waited_s/wall_s/rc 均不适用。
- 工具调用数：未独立自动计量，不虚报。
- 完成度：合同实现与容器测试=已实测；L=60 物理对照=未做；异模型独立复核=未做。执行者不得自批，待独立复核。
