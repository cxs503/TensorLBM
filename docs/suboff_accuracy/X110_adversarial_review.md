# X110 adversarial review — nested-AMR float32 mass drift

## Reviewed artifacts and independence

- Reviewed code commit: `1c0b6d54b6ed7` (diagnostic harness and tests only).
- Raw evidence: `docs/suboff_accuracy/X110_nested_mass_root_cause.json`, SHA-256 `03984b218c25ad1f1f040757decd84d978e6695564080544cad4d8a942015a14`.
- Rendered report: `docs/suboff_accuracy/X110_nested_mass_root_cause.md`, SHA-256 `2b23e2c8b602bbfe5f39bdcd098e3fa4e5cbc02029bd21cb9fbcd94b164c9ee1`.
- Tool SHA-256: `57ea1ce2103df8179f07b6aeade79e3680db2c735aa6af0f2ee1bdbff0c5dec5`.
- Independence limitation: this is a same-executor adversarial self-review. No second model or human independently reproduced the bundle; final disposition remains **待独立复核**.

## Scope and checks performed

- Reconstructed the execution path from production `NestedStaticBlockAMR3D`, `StaticBlockAMR3D._restrict_physical`, `apply_face_local_reflux`, and D3Q27 `collide_mrt27`/`mrt_relax`.
- Ran 20 real solver cases: levels 1–4 × five arms × 200 root steps, plus three 200-step periodic controls.
- Verified exact stage closure for every case: root mass delta = coarse advance + outer restriction replacement + outer reflux, residual `0.0`.
- Ran 37 pytest checks, including six evidence mutations that must be rejected.
- Ran `--check`: `PASS`, zero failures.
- Ran strict site scans on all added repository files: `[]`.
- Compared the four baseline drifts against the archived X91 raw values: relative difference `0.0` in 4/4 cases.

## Severity-ranked findings

### High — default float32 MRT collision is the dominant mass-error source

- Evidence: the no-AMR periodic float32 control drifts `1.328476420180187e-6` in 200 steps; streaming mass delta is exactly `0.0`. In all four baseline AMR cases, coarse collision contributes `93.38%–97.16%` of the net root mass delta.
- Reproduction: run `PYTHONPATH=src python3 tools/suboff_accuracy/x110_nested_mass_root_cause.py --output /tmp/x110.json --markdown /tmp/x110.md`, then inspect `periodic_controls.float32` and baseline `coarse_collision_fraction_of_root_delta`.
- Affected scope: any long-horizon float32 use of the default non-fused D3Q27 MRT path, with or without AMR.
- Remediation: evaluate the existing `fused=True` relaxation-matrix path or an explicit conserved-moment projection in a separate production-change task, then rerun full SUBOFF resistance accuracy. Do not silently tighten only the AMR gate.

### Medium — the predeclared restriction-dominant hypothesis is falsified

- Evidence: FP64 restriction changes the four baseline drifts by `+0.92%`, `+8.72%`, `-2.40%`, and `-8.82%`; none approaches the predeclared 80% reduction.
- Reproduction: compare `baseline_drift_rel` with `restrict_fp64_drift_rel` in `comparisons`.
- Affected scope: proposals to fix the X91 drift by changing only restriction precision.
- Remediation: remove restriction precision as the primary hypothesis; retain it only as a secondary rounding contributor.

### Medium — the existing fused float32 path is a strong remedy candidate, not yet a production fix

- Evidence: FP32 fused collision reduces AMR drift by `95.65%–98.42%`; the periodic fused control drifts `4.8687250110821536e-9` versus `1.328476420180187e-6` for the default path.
- Reproduction: compare `collision_fused_ratio` across the four levels and `periodic_controls.float32_fused`.
- Limitation: fused GEMM roundoff varied between the local probe and queued run, although the reduction remained above 95%. No production default was changed.
- Remediation: benchmark fused/default speed and full-scale C_T before adopting the fused path.

### Low — reflux precision is not the dominant source in this workload

- Evidence: FP64 reflux changes drift by `0.00%` in 4/4 cases because the production reflux already computes corrections in float64 before casting.
- Reproduction: compare `baseline_drift_rel` with `reflux_fp64_drift_rel`.
- Remediation: no reflux-only change is justified by this bundle.

### Low — a pre-existing float32 test uses an unreachable absolute threshold

- Evidence: `tests/test_nested_static_block_amr.py::test_three_level_mrt_step_remains_finite_and_conservative` reports `11 passed, 1 failed`; the failure is `6.796869759758317e-06 < 2e-11` on an absolute reflux residual in float32.
- The reviewed commits do not modify `src/` or `tests/`; this is not a regression from X110.
- Remediation: handle the threshold semantics in a separate test-maintenance task; X110 intentionally leaves existing assertions unchanged.

## Checks not run

- Full-scale AFF-1 SUBOFF resistance, C_T, stationarity CI95, and flow-through-time validation.
- GPU or multi-node throughput benchmarking.
- Production adoption of the fused path or any mass-projection fix.
- Independent reproduction by another executor.

## Overstated claims check

- The bundle does **not** claim a C_T improvement, a SUBOFF accuracy pass, or a production fix.
- The mechanism claim is bounded to the 8³ periodic micro-workload and 200 root steps.
- The fused remedy is a candidate supported by >95% drift reduction, not a validated drop-in replacement.

## Disposition

**Approve with notes for merging the diagnostic harness and evidence.** Request changes for any downstream claim that X110 improves SUBOFF C_T or closes the AFF-1 accuracy gate without a separate full-scale run. Independent review remains pending.
