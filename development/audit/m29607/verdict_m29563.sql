-- m29563 交差核验（board-audit, mission 29607）
-- 锚点: XVAL-LBM-FUSED-PUSH-PULL-AA-PATTERN
-- 独立核验: ① 复跑 repro_cmd（run_m29563.py, rc=0, 数值与工件一致）
--           ② verify.py 机器裁判 VERDICT PASS（6 arms/2 ladders/2 controls）
--           ③ tensorbench_results 3 行实证（cj7043, 全部 passed）
--           ④ 报告六段齐全（tensor_reports id=26748, 3 图内嵌）
BEGIN;
INSERT INTO tensor_maturity_verdicts
    (repo, scope, mission_id, level, evidence, verdict_by)
VALUES (
    'TensorLBM',
    'm29563 XVAL-LBM-FUSED-PUSH-PULL-AA-PATTERN',
    29607,
    4,
    '{
      "impl_files": [
        "src/tensorlbm/fused_push_pull.py:122 (class FusedPushPullStepper; 上游 gpu_stream_collide_save 逐行转写, 非占位)",
        "src/tensorlbm/fused_push_pull.py:193 (def step -> FusedStepStats)",
        "src/tensorlbm/solver.py:633 (STEP_KERNELS=(\"ab\",\"fused_push_pull\"))",
        "src/tensorlbm/solver.py:675-676 (kernel==\"fused_push_pull\" 分派到 FusedPushPullStepper)",
        "src/tensorlbm/aa_fused_push_pull.py:127 (fused_push_pull_step, AA 变体含 halfway bounce-back/Guo 力)"
      ],
      "entry": [
        "benchmarks/verified/fused_push_pull_aa_pattern/evidence/m29563/run_m29563.py (一条命令产出全部工件, 已复跑 rc=0)",
        "benchmarks/verified/fused_push_pull_aa_pattern/run.py (物理阶梯)",
        "benchmarks/verified/fused_push_pull_aa_pattern/ordering_audit.py (非退化保真+算子序审计)"
      ],
      "run_artifacts": [
        "benchmarks/verified/fused_push_pull_aa_pattern/result.json (JSON, 229 行, 6 arms/2 ladders/2 controls)",
        "benchmarks/verified/fused_push_pull_aa_pattern/ordering_audit.json (JSON, 130 行, fidelity/ordering/rough 臂)",
        "benchmarks/verified/fused_push_pull_aa_pattern/figures/fig1_error_vs_grid.png (57KB)",
        "benchmarks/verified/fused_push_pull_aa_pattern/figures/fig2_fields.png (51KB)",
        "benchmarks/verified/fused_push_pull_aa_pattern/figures/fig3_conservation.png (67KB)",
        "benchmarks/verified/fused_push_pull_aa_pattern/figures/fig4_ordering.png (46KB)",
        "benchmarks/verified/fused_push_pull_aa_pattern/evidence/m29563/run_stdout.txt (30 行, 含 rc=0 记录)",
        "benchmark 机器裁判: benchmarks/verified/fused_push_pull_aa_pattern/verify.py -> VERDICT PASS (rc=0)"
      ],
      "tests": [
        "tests/test_fused_push_pull_ordering_audit.py (10 passed, 本机复跑)",
        "tests/test_fused_push_pull_xval.py (24 passed 含 integration, 本机复跑)",
        "tests/test_fused_push_pull_integration.py (同上)"
      ],
      "integration_callers": [
        "from .fused_push_pull import FusedPushPullStepper (src/tensorlbm/fused_push_pull.py)",
        "kernel=\"fused_push_pull\" (src/tensorlbm/solver.py:633/675)",
        "tensorlbm.fused_push_pull (模块导入路径)"
      ],
      "benchmark": {
        "case": "2d_taylor_green_decay_d2q9_bgk_fused_push_pull_vs_ab",
        "ref_vs_got": [
          {"metric": "tg_ux_rel_l2_grid64", "ref": "closed-form TG", "got": 0.0011212279241876186, "rel": "0.1121%", "tolerance": "<3%", "pass": true},
          {"metric": "tg_uy_rel_l2_grid64", "ref": "closed-form TG", "got": 0.0011212279241885413, "rel": "0.1121%", "tolerance": "<3%", "pass": true},
          {"metric": "nu_inverted_from_energy_decay", "ref": 0.16666666666666666, "got": 0.16678527010145242, "rel": "0.0712%", "tolerance": "<3%", "pass": true},
          {"metric": "fidelity_max_abs_vs_upstream_cuda_port", "ref": 0.0, "got": 0.0, "rel": "bitwise (atol 1e-13)", "pass": true},
          {"metric": "equivalence_state", "ref": "<1e-12", "got": 3.331e-16, "pass": true},
          {"metric": "cross_arm_velocity", "ref": "<1e-10", "got": 3.066e-14, "pass": true},
          {"metric": "mass_drift", "ref": "<1e-12", "got": 2.65e-14, "pass": true},
          {"metric": "convergence_order", "ref": ">=1.0", "got": [2.063, 2.182], "pass": true},
          {"metric": "control_nu_bias_25pct", "ref": ">=15%", "got": "32.39%", "pass": true},
          {"metric": "control_mirror_we_initial", "ref": ">=15%", "got": "193.65%", "pass": true}
        ],
        "platform_recompute": "tensorbench_results 3 行 (tg_ux_peak/tg_uy_peak/nu_from_energy_decay, cluster_job_id=7043, 全部 passed, 最佳 rel_error 7.116e-04)"
      },
      "repro_cmd": "python benchmarks/verified/fused_push_pull_aa_pattern/evidence/m29563/run_m29563.py (本机复跑 rc=0, 23:24:02Z, 数值与工件逐项一致)",
      "external_anchor": "benchmarks/verified/fused_push_pull_aa_pattern/evidence/m17839/ref/PROVENANCE.json (lbm-principles-practice/code ch.13 gpu_stream_collide_save, MIT, sha256 快照)",
      "head_commit": "db9da18c0da74b5ceaaa27d11c130cde1333e8ef (agent/m29563)",
      "audit_notes": "独立核验: ①复跑 repro ②verify.py 机器裁判 ③tensorbench_results ④报告六段。全部通过。L4 判据=完整算例+误差分析+可复现, 全部满足; 非退化审计(平衡初值恒等式退化修复+上游逐位保真+算子序量化)为 L4 之上的科研增量, 但功能实质仍为基准验证, 不虚标 L5。"
    }'::jsonb,
    'board-audit'
);
COMMIT;
