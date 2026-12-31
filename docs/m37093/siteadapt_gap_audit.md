# SITE_ADAPT T01-T16 覆盖度与验证欠账盘点（theme-siteadapt-1230-2135-97）

生成时间(UTC): 2026-12-31T04:52:44.674602+00:00
计数: COVERED=16 PARTIAL=0 VERIFICATION_DEBT=0 GAP=0
提交级验证欠账(pending independent verification 命中): 6

| 主题 | 状态 | 源文件 | 测试 | 提交证据 |
|---|---|---|---|---|
| T01 3D 核无 LAPACK 可导入 | COVERED | src/tensorlbm/solver3d.py; src/tensorlbm/linalg_safe.py | test_no_lapack_import.py; test_solver3d.py; test_theme-siteadapt-1230-1815-50_no_lapack | 3 |
| T02 SME FP64 GEMM 基准打捞 | COVERED | benchmarks/sme_f64_gemm_benchmark.py | test_sme_f64_gemm.py; test_theme-siteadapt-1229-2004-60_sme_f64_benchmark_audit; test_theme-siteadapt-1230-0126-67_sme_timing_contract | 3 |
| T03 BF16 GEMM 算子等价性 | COVERED | benchmarks/sme_bf16_gemm_benchmark.py; benchmarks/portable_bf16_fp64_gemm_history | test_sme_bf16_gemm.py; test_theme-adapp-1230-0019-40_bf16_bound; test_theme-adapp-1230-1024-11_bf16_long_horizon; test_theme-siteadapt-1230-2104-76_bf16_collision_bound | 4 |
| T04 多节点快速路径诊断 | COVERED | tools/theme-siteadapt-1229-1651-07_multinode_request_audit.py; tools/theme-siteadapt-1230-1136-47_multinode_diag.py | test_theme-siteadapt-1229-1651-07_multinode_request_audit; test_theme-siteadapt-1229-1651-07_multinode_smoke | 0 |
| T05 节点批次自判工具 | COVERED | tools/t05_node_batch_detect.py; tools/siteadapt_node_class.py | test_t05_node_batch_detect.py; test_siteadapt_node_class.py; test_theme-siteadapt-1229-1931-28-node-class-contract | 0 |
| T06 linalg_safe 纯 torch 回退 | COVERED | src/tensorlbm/linalg_safe.py | test_theme-siteadapt-1230-1642-87-t06-linalg-fallback-consistency; test_linalg_jacobi_finalize_seam | 2 |
| T07 混合精度稳定性 | COVERED | benchmarks/portable_bf16_fp64_gemm_history | test_theme-adapp-1230-1024-11_bf16_long_horizon; test_theme-adapp-1230-1335-01_bf16_evidence_audit | 4 |
| T08 FP64/混合精度吞吐回归表 | COVERED | benchmarks/lbm_micro_gemm_bench.py | test_lbm_micro_gemm_bench.py | 14 |
| T09 作业产物卫生 | COVERED | tools/theme-siteadapt-1229-1538-54_artifact_pack.py; tools/theme-siteadapt-1229-2219-59_pack_source_guard.py | test_theme-siteadapt-1229-1538-54_artifact_pack; test_theme-siteadapt-1229-2219-59_pack_source_guard | 3 |
| T10 GEMM 路径与 eager/向量化一致性 | COVERED | src/tensorlbm/gemm_collision.py; src/tensorlbm/gemm_step.py | test_theme-siteadapt-1230-1842-71_gemm_path_consistency; test_gemm_step.py | 2 |
| T11 壁面模型基础对照 | COVERED | benchmarks/suboff_fast_cpu_node.py | test_suboff_fast_cpu_node_smoke.py | 9 |
| T12 线程/NUMA 指南泛化 | COVERED | benchmarks/theme_siteadapt_1230_1640_96_blas_bind_micro.py | test_theme-siteadapt-1230-1640-96_blas_bind_micro | 5 |
| T13 轮子冒烟套件 | COVERED | tools/theme-siteadapt-1230-1249-77_d3q19_wheel_smoke.py; tools/theme-siteadapt-1230-2114-83_d3q27_wheel_smoke.py | test_theme-siteadapt-1230-1249-77_d3q19_wheel_smoke; test_theme-siteadapt-1230-2114-83_d3q27_wheel_smoke | 1 |
| T14 整机混合算力示范设计 | COVERED | tools/theme-siteadapt-1230-1929-02_t14_snapshot_gate.py | test_theme-siteadapt-1230-1929-02_t14_snapshot_gate | 7 |
| T15 大文件与快照卫生 | COVERED | tools/theme-siteadapt-1230-1632-81_snapshot_ratchet.py; tools/theme-siteadapt-1230-0947-98_repo_hygiene_ratchet.py | test_theme-siteadapt-1230-1632-81_snapshot_ratchet; test_theme-siteadapt-1230-0947-98_repo_hygiene_ratchet; test_theme-siteadapt-1230-1309-86_index_ratchet | 2 |
| T16 GEMM 接进 SUBOFF 生产快速路径 | COVERED | src/tensorlbm/gemm_step.py; benchmarks/suboff_common_gemm_dispatch_history | test_suboff_common_gemm_matrices.py; test_suboff_fast_cpu_node_smoke.py | 14 |

## 验证欠账（pending independent verification）
- T02 SME FP64 GEMM 基准打捞: 源文件标记=False, 提交级命中=1
- T11 壁面模型基础对照: 源文件标记=False, 提交级命中=3
- T14 整机混合算力示范设计: 源文件标记=False, 提交级命中=2

## 说明
- 本表由 tools/theme-siteadapt-1230-2135-97_gap_audit.py 扫描工作树生成，可复跑。
- 状态为审计快照；'COVERED' 表示源+测试+提交证据齐备，不代表独立验收通过。
