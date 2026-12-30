# X207 — 生产快速路径 GEMM 后端等价性（生产忠实算例）

## 2026-12-30T16:48:08+00:00 — 容器内等价性完成（无远端作业）

**Headline — DONE —** 生产快路径 `suboff_fast_cpu`（P=1、L=20、50 步、软几何 eps=0.5 + 入口/出口/侧边界 + 控制体力观测）在 `TENSORLBM_GEMM_MM=torch`（默认，=torch.mm 直连）与 `=smallk`（small-K GEMM 内核）两臂下**逐位一致**：力史最大相对差 0.0e+00、末态 19 种群最大相对差 0.0e+00、C_T 末值相对差 0.0e+00（均 ≤1e-6 门）。smallk 内核对两个碰撞乘积形状（P@f: 4×19@19×N；M@packed: 19×29@29×N）均 `supported=true`、`build_info.available=true`，即 worker 进程实际走 small-K 内核而非 torch 回退。

### 关键数字（全部来自 `docs/suboff_accuracy/X207_fastpath_gemm.json`）
- 等价性：fx_max_rel=0.0e+00、pop_max_rel=0.0e+00、ct_rel=0.0e+00、n_force_samples=11。
- 计时（同作业 A/B，容器 loong64 CPU）：torch 45.899 ms/步 vs smallk 28.288 ms/步，相对差 38.4%（smallk 更快；吞吐差异不作等价判据，只记账）。
- 严格门：生产忠实性门 pass=True（eps>0.1、力史非空、力非零、计时非零）；反例门 3/3 拒绝（周期无几何 eps=1e-6 / 恒真计时 ms=0 / 缺力观测），合法臂 pass=True。
- smallk 内核：P@f supported=True、M@packed supported=True、build_info.available=True、last_error=None。

### 与 X198 的增量
X198 的探针是「周期无几何 + 恒真计时」（X205 对抗审计指出），不能证明生产路由等价。本单用**生产忠实算例**（软几何 + 真实边界 + 力观测）重做等价性，并加严格门拒绝三类反例。结论：smallk 后端与 torch 后端在生产忠实算例上逐位一致，X198 的等价性声明在本算例上成立（但 X198 的探针本身不足以证明）。

### 限制
- 容器 loong64 CPU，smallk 内核未启用 SVE/SME/NT-store 优化变体（build_info 全 false），计时只反映基线路径；快批/慢批超算上的计时不可比。
- L=20、50 步微型算例，非主锚 Re=1.1647e7；等价性是算子级（碰撞乘积）的，不依赖 Re。
- 逐位一致（0.0）是 fp32 下 small-K 内核与 torch.mm 的舍入路径恰好一致的结果；若内核或 torch 版本变化，需重跑。
- 状态：待独立复核；未运行远端算例、未申请远程机时。

### 证据
- `docs/suboff_accuracy/X207_fastpath_gemm.json`（本文件数字源）
- `tools/suboff_accuracy/x207_fastpath_gemm.py`（一键复现：`python3 tools/suboff_accuracy/x207_fastpath_gemm.py`）
- 预注册：`prereg/X207.json`（先于运行写入）；HYPOTHESES.jsonl 追加 audit 行（target=X198）。
