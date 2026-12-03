# 交差审计 m18450: XVAL-LBM-TERNARY-DOUBLE-WELL-WITH-HARMONIC-LAMBDA

**审计单**: m29219 (board-audit) · 仓 TensorLBM · 2026-12-02
**被审对象**: mission 18450 (succeeded, PR #2314 merged, 后经 PR #3002 迁移至 benchmarks/cross_validation/ternary_double_well/)
**锚点**: XVAL-LBM-TERNARY-DOUBLE-WELL-WITH-HARMONIC-LAMBDA (AminZar69/CudaPhaseField, DOI 10.1016/j.camwa.2022.01.005)

## 三件套核验

| 检查项 | 状态 | 证据 |
|---|---|---|
| run_artifacts 文件 | ✅ 在位 | benchmarks/cross_validation/ternary_double_well/evidence/2026-11-25-cpu.json (8 判据全过) |
| benchmark ref vs got | ✅ 在容差内 | 全场化学势 max_rel_err=2.40e-16 vs tol 1e-10; 逐点=0; lambda=0 |
| repro_cmd 可执行 | ✅ 亲跑通过 | `OMP_NUM_THREADS=1 ... python benchmarks/.../run_xval.py --out ...` → ALL PASS, 逐位一致 |

## 基准裁判 (tensor_benchmark_cases)

**0 行** — 该 anchor 未在平台基准台账登记。基准判据（唯一裁判）为空，L4 无法由平台确认。

## 报告六段

- ① 案例介绍 ✅ (物理模型/公式)
- ② 方法 ✅
- ③ 结果 ✅ (数字表)
- ④ 结果图 ❌ (原交付无图; 本审计补图 artifacts/m29219/ternary_double_well_checks.png)
- ⑤ 注意点 ✅ (部分)
- ⑥ 误差判定 ⚠️ (有误差表但无显式 <3% 回答)
- **tensor_reports 无该 mission 行** (report_id 空)

## 判级

**L2** (独立功能实现: 真代码 293 行, 输入→计算→输出, 与 OSS 公式机器精度一致)

- L2 证据: impl_files ✅ / entry ✅ / run_artifacts ✅
- L3 缺: integration_callers (无主求解器引用)
- L4 缺: benchmark (tensor_benchmark_cases 0 行未登记) + 报告六段不齐
- L1 缺: tests (无 pytest)

## 落表

verdict id=1015 (TensorLBM / m18450 / L2 / board-audit), gate_state=pending
