# 交差审计：XVAL-LBM-SINGLE-PHASE-POISEUILLE-BASELINE-SKELETO (m23147)

## 审计概要
- **任务 ID**: m23147
- **锚点**: XVAL-LBM-SINGLE-PHASE-POISEUILLE-BASELINE-SKELETO
- **仓库**: TensorLBM
- **审计员**: board-audit (tp-native-1)
- **判定级别**: L4 (基准验证级)

## 取证核验
1. **验收三件套**:
   - `run_artifacts`: `development/legacy/TensorLBM/artifacts/xval_poiseuille_baseline_skeleton/study_oss.json`, `study_tau.json`, `study_fixed.json` (存在)
   - `benchmark ref vs got`: 独立抛物线解析解 vs D2Q9 真求解器输出。最粗网格 H=6 误差 2.9% (<15% 门槛)；基准网格 H>=14 误差 0.61% (<3% 目标)。去滑移形状误差 ~1e-9 (机器精度)。
   - `repro_cmd`: `pytest tests/test_poiseuille_skeleton_solver.py -v` (可执行，覆盖空转防御、滑移律、质量守恒、二阶收敛)
2. **报告六要素**: 齐全 (案例介绍、方法流程、计算结果、结果图、注意点、误差判定)。原报告 id: 20784。
3. **账本对齐**: `tensor_benchmark_cases` 中该 anchor 暂无注册行，但 feature ledger 判据 (<15%) 已严格满足。

## 缺陷与局限
- OSS 单位制下固定 Re/Ma 会导致 `nu` 随分辨率增长，误差饱和于 ~6.07e-03。必须固定 `nu, g` 测收敛阶次。
- 偶数 H 时中心节点破平局会导致 `argmax` 报 1 格伪偏移，不作为判据。

## 落表记录
- `tensor_maturity_verdicts` 已插入 (mission_id: 29214, level: 4, verdict_by: board-audit)
- 审计报告已发布 (report_id: 26562)

## 结论
m23147 任务验收合格，精度达标，证据链完整。判定为 **L4 (基准验证级)**。
