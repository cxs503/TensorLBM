# 验证欠账：m37940 SME F64 GEMM 分派（`gemm_step._mm_out`）零共享独立复核

- task_key: `theme-suboff-0101-2039-12` · scenario: `infra-for:suboff` · serves: `pending-card`（SUBOFF 主锚 C_T 相对实验偏差——生产快速路径 GEMM 分派在确认算关键路径上）
- 对象：已合并 m37940 / PR #4786 给 `tensorlbm.gemm_step._mm_out` 增加的 SME FP64 GEMM 分派（opt-in `TENSORLBM_SME_F64_GEMM=1`，经 `kernels.sme_f64_gemm.try_sme_f64_mm_out`，不可用则回退 `torch.mm`）。
- 方法：零共享独立复核。参考值 = 本脚本内独立计算的 `torch.mm(a, x)`（不复用原改动任何 helper）；容器内微型（无远端，队列门 PENDING 445>200 已关）。
- 环境：loongarch64（非 arm64，无 SVE/SME），torch 2.7.1。`feature_status.available=false`（reasons: not arm64 / SVE·SME absent from cpuinfo·getauxval）→ 本主机 SME 内核不可用，opt-in 路径必然走回退。

## 结果（数字原样引自证据 JSON，零手抄）

### 1+2. 默认 / opt-in(回退) 路径对 `torch.mm` 逐位一致（5/5 形状）

| 形状 (M,K,N) | 默认 max\|Δ\| | 默认逐位 | opt-in `try_sme` 返回 | opt-in max\|Δ\| | opt-in 逐位 |
|---|---:|---|---|---:|---|
| [19,19,19] | 0.0 | true | False | 0.0 | true |
| [512,19,256] | 0.0 | true | False | 0.0 | true |
| [19,512,19] | 0.0 | true | False | 0.0 | true |
| [1024,32,1024] | 0.0 | true | False | 0.0 | true |
| [26244,19,64]（生产型：多胞元×19 D3Q19 方向） | 0.0 | true | False | 0.0 | true |

结论：默认路径数值不变（逐位一致）；opt-in 在无 SME 主机上 `try_sme_f64_mm_out` 正确返回 False 且回退结果逐位一致——**回退语义正确，未改变默认数值**。

### 3. 守卫（5/5）

| 检查 | 结果 |
|---|---|
| out 与 a 存储重叠（同张量） | ValueError |
| out 与 x 存储重叠（同张量） | ValueError |
| out 与 a 部分重叠（宽缓冲右半） | ValueError |
| out 形状错 (19,20) vs 期望 (19,19) | RuntimeError |
| 非重叠对照（正确性） | 逐位一致 true |

### 4. `.bak` 卫生审计（缺陷确认）

- `src/tensorlbm/gemm_step.py.bak-m37940` 存在，1457 行。
- `git hash-object` = `7e351f10aa719d343953553a465edbb54bfaf780` == 合并前 blob `7e351f10a`（逐字节一致）。
- 当前 `gemm_step.py` blob = `97d477f5c…`（合并后），`.bak` ≠ 当前文件。
- **判定：该 `.bak` 是合并前旧版的陈旧备份，被误提交进仓库——仓库卫生缺陷**（应删除；本单只新增文件，不代删，留协调官处置）。

## 误差判定
本单为数值路径等价性/守卫/卫生复核，非物理量：关键判据「默认与回退路径对 `torch.mm` 逐位一致」= max|Δ| 0.0（5/5 形状），**是否 <3%：不适用（逐位一致，误差为 0）**。`.bak` 缺陷为定性判定（blob 哈希逐字节比对）。

## 测试证据
- 验证器：`PYTHONPATH=$PWD/src python3 tools/theme_suboff_0101_2039_12_m37940_sme_f64_verify.py` → `all_pass=true`，RC=0。
- 测试：`tests/test_theme_suboff_0101_2039_12_m37940_sme_f64.py` 5 项（默认逐位 / opt-in 回退逐位+内核不可用 / 守卫 / .bak 陈旧备份 / all_pass 旗标）→ **passed=5 failed=0 skipped=0**。
- 证据 JSON：`docs/suboff_accuracy/theme_suboff_0101_2039_12_m37940_sme_f64_verify.json`（零手抄源）。

## 注意点 / 局限
- 本容器无 SME，故只验证了「无 SME → 回退」分支；SME 可用主机上的快路径数值（`try_sme_f64_mm_out` 返回 True 时）未在本单覆盖（需 arm64+SME 主机，留异模型验证单）。
- 形状集含生产型 (26244,19,64)，但未绑定某一具体 SUBOFF 算例的碰撞矩阵（零共享，不引生产工件）。
- 执行者不得自批：以上为独立复核证据，**待独立复核**。
