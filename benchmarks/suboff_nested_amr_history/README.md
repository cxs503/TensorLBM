# SUBOFF nested AMR integration, wall, observer and resistance historical campaign

Nested/SUBOFF four-level geometry, allocation, SGS, wall exchange, startup, population health and resistance histories. Receipts span different versions, configurations, devices and time windows; retain every rejection and diagnostic-only result. Raw remote checkpoints/inputs are not independently recovered; no claim of a current or verified resistance result.

**Current acceptance: not evaluated.** This is historical discovery, not a new validation.

Current related source paths are present in this checkout; they are **not** asserted to be the exact source of every historical run. External/raw run or checkpoint retrieval is not verified. The original record is the authority for its own conditions, thresholds, units, observations and status. Missing status fields are left undeclared.

The [health log comparator](compare_nested_health_logs.py) aligns real records at
common root steps. Run from the checkout root:

```bash
PYTHONPATH=src python benchmarks/suboff_nested_amr_history/compare_nested_health_logs.py baseline.log candidate.log --output outputs/nested-health.json
```

The [placement ledger](../../docs/architecture/migrations/suboff-nested-health-comparator-2026-12-14.json) records the original CLI and the CPU log comparison.

The [startup assessor](assess_nested_startup.py) reads a nested AMR result JSON.
From the checkout root, run:

```bash
PYTHONPATH=src python benchmarks/suboff_nested_amr_history/assess_nested_startup.py result.json --output outputs/startup-assessment.json
```

The [assessor migration ledger](../../docs/architecture/migrations/suboff-nested-startup-assessor-2026-12-14.json) records the two CPU placement checks.

The [population health inspector](inspect_nested_suboff_checkpoint.py) and
[wall-exchange inspector](inspect_nested_suboff_wall_checkpoint.py) read a nested
AMR checkpoint. The [surface-pressure inspector](inspect_suboff_surface_pressure_checkpoint.py)
reads a bare-hull static AMR checkpoint with schema v8. From the checkout root, run

```bash
python benchmarks/suboff_nested_amr_history/inspect_nested_suboff_checkpoint.py nested.pt --output outputs/nested-health.json
python benchmarks/suboff_nested_amr_history/inspect_nested_suboff_wall_checkpoint.py nested.pt --output outputs/nested-wall.json
PYTHONPATH=src python benchmarks/suboff_nested_amr_history/inspect_suboff_surface_pressure_checkpoint.py static-v8.pt --output outputs/static-pressure.json
```

The [checkpoint inspector migration ledger](../../docs/architecture/migrations/suboff-checkpoint-inspectors-2026-12-15.json)
records the original paths, both checkpoint schemas and the CPU command comparisons.

The [gradient SGS inspector](inspect_nested_gradient_sgs_checkpoint.py) reads WALE
or Vreman checkpoints. The [Smagorinsky inspector](inspect_nested_smagorinsky_checkpoint.py)
reads the matching nested checkpoint. The [static force observer](inspect_suboff_checkpoint.py)
reports closure and partial resistance from a static AMR checkpoint.

```bash
PYTHONPATH=src python benchmarks/suboff_nested_amr_history/inspect_nested_gradient_sgs_checkpoint.py wale.pt --output outputs/nested-gradient-sgs.json
PYTHONPATH=src python benchmarks/suboff_nested_amr_history/inspect_nested_smagorinsky_checkpoint.py smagorinsky.pt --output outputs/nested-smagorinsky.json
python benchmarks/suboff_nested_amr_history/inspect_suboff_checkpoint.py static-v8.pt --output outputs/static-force.json
```

The [SGS and force-inspector migration ledger](../../docs/architecture/migrations/suboff-sgs-force-inspectors-2026-12-15.json)
records the original commands and CPU checkpoint comparisons.

Related registry IDs (not aliases): `benchmarks/pending/suboff_hybrid`, `benchmarks/pending/suboff_highre_resistance`.

| Original record | Registry role | Recorded status | Recorded physical validation |
| --- | --- | --- | --- |
| [amr-crossing-link-reflux-pulse-r1.json](../../docs/evidence/amr-crossing-link-reflux-pulse-r1.json) | results | pulse_admitted_suboff_pending | not declared |
| [grid-quality-lattice-unit-correction-r1.json](../../docs/evidence/grid-quality-lattice-unit-correction-r1.json) | evidence | corrected_and_regression_tested | not declared |
| [suboff-l120-aff8-low-memory-allocation-r1.json](../../docs/evidence/suboff-l120-aff8-low-memory-allocation-r1.json) | results | allocation_admitted_physics_not_assessed | false |
| [suboff-nested-gradient-sgs-defaults-rejected-r1.json](../../docs/evidence/suboff-nested-gradient-sgs-defaults-rejected-r1.json) | results | rejected | not declared |
| [suboff-nested-gradient-sgs-periodic-boundary-rejected-r1.json](../../docs/evidence/suboff-nested-gradient-sgs-periodic-boundary-rejected-r1.json) | results | rejected_before_physical_assessment | not declared |
| [suboff-nested-gradient-sgs-unmasked-solid-rejected-r1.json](../../docs/evidence/suboff-nested-gradient-sgs-unmasked-solid-rejected-r1.json) | results | rejected_before_physical_assessment | not declared |
| [suboff-nested-l120-interface-instability-rejected-r1.json](../../docs/evidence/suboff-nested-l120-interface-instability-rejected-r1.json) | results | rejected | not declared |
| [suboff-nested-l150-interface-instability-rejected-r1.json](../../docs/evidence/suboff-nested-l150-interface-instability-rejected-r1.json) | results | rejected | not declared |
| [suboff-nested-l150-re2k-startup-r1.json](../../docs/evidence/suboff-nested-l150-re2k-startup-r1.json) | results | startup_stability_pass | not declared |
| [suboff-nested-l90-bidirectional-transfer-rejected-r1.json](../../docs/evidence/suboff-nested-l90-bidirectional-transfer-rejected-r1.json) | results | rejected | not declared |
| [suboff-nested-l90-continuation-startup-r1.json](../../docs/evidence/suboff-nested-l90-continuation-startup-r1.json) | results | startup_stability_pass | not declared |
| [suboff-nested-l90-crossing-link-reflux-rejected-r1.json](../../docs/evidence/suboff-nested-l90-crossing-link-reflux-rejected-r1.json) | results | rejected | not declared |
| [suboff-nested-l90-expanded-wall24-rejected-r1.json](../../docs/evidence/suboff-nested-l90-expanded-wall24-rejected-r1.json) | results | rejected | not declared |
| [suboff-nested-l90-expanded-wall32-rejected-r1.json](../../docs/evidence/suboff-nested-l90-expanded-wall32-rejected-r1.json) | results | rejected | not declared |
| [suboff-nested-l90-injection-rejected-r1.json](../../docs/evidence/suboff-nested-l90-injection-rejected-r1.json) | results | rejected | not declared |
| [suboff-nested-l90-kinetic-filter-w2s10-rejected-r1.json](../../docs/evidence/suboff-nested-l90-kinetic-filter-w2s10-rejected-r1.json) | results | rejected | not declared |
| [suboff-nested-l90-kinetic-filter-w4s02-rejected-r1.json](../../docs/evidence/suboff-nested-l90-kinetic-filter-w4s02-rejected-r1.json) | results | rejected | not declared |
| [suboff-nested-l90-no-wall-stress-rejected-r1.json](../../docs/evidence/suboff-nested-l90-no-wall-stress-rejected-r1.json) | results | rejected | not declared |
| [suboff-nested-l90-regularized-prolongation-rejected-r1.json](../../docs/evidence/suboff-nested-l90-regularized-prolongation-rejected-r1.json) | results | rejected | not declared |
| [suboff-nested-l90-slow-re-ramp-rejected-r1.json](../../docs/evidence/suboff-nested-l90-slow-re-ramp-rejected-r1.json) | results | rejected | not declared |
| [suboff-nested-l90-smagorinsky-sensitivity-step2400-r1.json](../../docs/evidence/suboff-nested-l90-smagorinsky-sensitivity-step2400-r1.json) | results | numerically_healthy_not_physically_admitted | not declared |
| [suboff-nested-l90-split-wall-rejected-r1.json](../../docs/evidence/suboff-nested-l90-split-wall-rejected-r1.json) | results | rejected | not declared |
| [suboff-nested-l90-v3-rejected-r1.json](../../docs/evidence/suboff-nested-l90-v3-rejected-r1.json) | results | rejected | not declared |
| [suboff-nested-v10-l90-rejected-r1.json](../../docs/evidence/suboff-nested-v10-l90-rejected-r1.json) | results | rejected | not declared |
| [suboff-nested-v13-no-inlet-sponge-rejected-r1.json](../../docs/evidence/suboff-nested-v13-no-inlet-sponge-rejected-r1.json) | results | rejected_population_health_floor | false |
| [suboff-nested-v14-crosses-v32-failure-window-r1.json](../../docs/evidence/suboff-nested-v14-crosses-v32-failure-window-r1.json) | results | completed_stable_stationary_but_inaccurate | false |
| [suboff-nested-v19-sgs-audit-step900-r1.json](../../docs/evidence/suboff-nested-v19-sgs-audit-step900-r1.json) | evidence | not declared | not declared |
| [suboff-nested-v20-equivalent-l90-12k-wall-audit-r1.json](../../docs/evidence/suboff-nested-v20-equivalent-l90-12k-wall-audit-r1.json) | evidence | diagnostic_only | false |
| [suboff-nested-v20-l90-integration-r1.json](../../docs/evidence/suboff-nested-v20-l90-integration-r1.json) | results | continued_not_physically_admitted | not declared |
| [suboff-nested-v20-l90-longtime-sensitivity-r1.json](../../docs/evidence/suboff-nested-v20-l90-longtime-sensitivity-r1.json) | results | integration_stability_pass_physical_validation_rejected | not declared |
| [suboff-nested-v20-sgs-audit-step1500-r1.json](../../docs/evidence/suboff-nested-v20-sgs-audit-step1500-r1.json) | evidence | not declared | not declared |
| [suboff-nested-v20-sgs-audit-step2400-r1.json](../../docs/evidence/suboff-nested-v20-sgs-audit-step2400-r1.json) | evidence | not declared | not declared |
| [suboff-nested-v20-sgs-audit-step5250-r1.json](../../docs/evidence/suboff-nested-v20-sgs-audit-step5250-r1.json) | evidence | not declared | not declared |
| [suboff-nested-v20-sgs-audit-step600-r1.json](../../docs/evidence/suboff-nested-v20-sgs-audit-step600-r1.json) | evidence | not declared | not declared |
| [suboff-nested-v21-sgs-audit-step2400-r1.json](../../docs/evidence/suboff-nested-v21-sgs-audit-step2400-r1.json) | evidence | not declared | not declared |
| [suboff-nested-v21-sgs-audit-step600-r1.json](../../docs/evidence/suboff-nested-v21-sgs-audit-step600-r1.json) | evidence | not declared | not declared |
| [suboff-nested-v22-sgs-audit-step2400-r1.json](../../docs/evidence/suboff-nested-v22-sgs-audit-step2400-r1.json) | evidence | not declared | not declared |
| [suboff-nested-v23-equivalent-l90-3k-wall-audit-r1.json](../../docs/evidence/suboff-nested-v23-equivalent-l90-3k-wall-audit-r1.json) | evidence | diagnostic_only | false |
| [suboff-nested-v23-equivalent-l90-3k-wall-audit-r2.json](../../docs/evidence/suboff-nested-v23-equivalent-l90-3k-wall-audit-r2.json) | evidence | diagnostic_only | false |
| [suboff-nested-v23-equivalent-l90-3k-wall-audit-r3.json](../../docs/evidence/suboff-nested-v23-equivalent-l90-3k-wall-audit-r3.json) | evidence | diagnostic_only | false |
| [suboff-nested-v23-natural-kbc-integration-r1.json](../../docs/evidence/suboff-nested-v23-natural-kbc-integration-r1.json) | results | continued_as_diagnostic_not_physically_admitted | not declared |
| [suboff-nested-v23-natural-kbc-longtime-rejected-r1.json](../../docs/evidence/suboff-nested-v23-natural-kbc-longtime-rejected-r1.json) | results | rejected_at_population_health_floor | not declared |
| [suboff-nested-v23-surface-pressure-observer-rejected-r1.json](../../docs/evidence/suboff-nested-v23-surface-pressure-observer-rejected-r1.json) | results | surface_pressure_reconstruction_rejected | false |
| [suboff-nested-v25-re500k-short-rejected-r1.json](../../docs/evidence/suboff-nested-v25-re500k-short-rejected-r1.json) | results | integration_stable_short_force_result_rejected | false |
| [suboff-nested-v28-gradient-sgs-audit-step300-r1.json](../../docs/evidence/suboff-nested-v28-gradient-sgs-audit-step300-r1.json) | evidence | not declared | not declared |
| [suboff-nested-v28-gradient-sgs-audit-step600-r1.json](../../docs/evidence/suboff-nested-v28-gradient-sgs-audit-step600-r1.json) | evidence | not declared | not declared |
| [suboff-nested-v29-gradient-sgs-audit-step300-r1.json](../../docs/evidence/suboff-nested-v29-gradient-sgs-audit-step300-r1.json) | evidence | not declared | not declared |
| [suboff-nested-v29-gradient-sgs-audit-step600-r1.json](../../docs/evidence/suboff-nested-v29-gradient-sgs-audit-step600-r1.json) | evidence | not declared | not declared |
| [suboff-nested-v30-gradient-sgs-audit-step600-r1.json](../../docs/evidence/suboff-nested-v30-gradient-sgs-audit-step600-r1.json) | evidence | not declared | not declared |
| [suboff-nested-v30-re200k-12k-rejected-r1.json](../../docs/evidence/suboff-nested-v30-re200k-12k-rejected-r1.json) | results | physical_candidate_rejected | false |
| [suboff-nested-v30-step6000-wall-persistence-r1.json](../../docs/evidence/suboff-nested-v30-step6000-wall-persistence-r1.json) | evidence | diagnostic_only | false |
| [suboff-nested-v30-wale100-rejected-r1.json](../../docs/evidence/suboff-nested-v30-wale100-rejected-r1.json) | results | rejected | not declared |
| [suboff-nested-v31-vreman100-rejected-r1.json](../../docs/evidence/suboff-nested-v31-vreman100-rejected-r1.json) | results | rejected_at_population_health_floor | not declared |
| [suboff-nested-v32-natural-kbc-root-failure-r1.json](../../docs/evidence/suboff-nested-v32-natural-kbc-root-failure-r1.json) | results | rejected_root_level_population_failure | not declared |
| [suboff-nested-v33-cs010-longtime-rejected-r1.json](../../docs/evidence/suboff-nested-v33-cs010-longtime-rejected-r1.json) | results | rejected_physical_validation | false |
| [suboff-nested-v34-v36-link-force-decomposition-r1.json](../../docs/evidence/suboff-nested-v34-v36-link-force-decomposition-r1.json) | results | conservative_force_pass_physical_component_labels_rejected | false |
| [suboff-nested-wall-exchange-scaling-r1.json](../../docs/evidence/suboff-nested-wall-exchange-scaling-r1.json) | evidence | future_nested_campaign_corrected | not declared |
| [suboff-surface-pressure-observer-candidates-rejected-r1.json](../../docs/evidence/suboff-surface-pressure-observer-candidates-rejected-r1.json) | results | candidate_observers_rejected_for_suboff_admission | not declared |
| [suboff-v12-aff8-four-level-l90-preflight-r1.json](../../docs/evidence/suboff-v12-aff8-four-level-l90-preflight-r1.json) | results | geometry_admitted_conservative_probe_rejected_bounded_probe_queued | false |
| [suboff-v12-four-level-force-aggregation-rejected-r1.json](../../docs/evidence/suboff-v12-four-level-force-aggregation-rejected-r1.json) | results | rejected_and_restarted | false |
| [suboff-v12-four-level-l120-memory-preflight-r1.json](../../docs/evidence/suboff-v12-four-level-l120-memory-preflight-r1.json) | results | single_gpu_rejected_multigpu_candidate | false |
| [suboff-v12-four-level-l90-3k-rejected-r1.json](../../docs/evidence/suboff-v12-four-level-l90-3k-rejected-r1.json) | results | integration_pass_physical_accuracy_rejected | false |
| [suboff-v12-four-level-l90-allocation-rejected-r1.json](../../docs/evidence/suboff-v12-four-level-l90-allocation-rejected-r1.json) | results | rejected_before_timestep_one | false |
| [suboff-v12-four-level-l90-step750-integration-r1.json](../../docs/evidence/suboff-v12-four-level-l90-step750-integration-r1.json) | results | target_reynolds_crossed_partial_wall_activation | false |
| [suboff-v17-chunked-memory-calibration-r1.json](../../docs/evidence/suboff-v17-chunked-memory-calibration-r1.json) | results | allocation_and_numerical_path_pass | false |
| [suboff-v23-compiled-step750-throughput-r1.json](../../docs/evidence/suboff-v23-compiled-step750-throughput-r1.json) | results | step750_partial_gate_passed | false |
| [suboff-v23-re200k-l90-3k-rejected-r1.json](../../docs/evidence/suboff-v23-re200k-l90-3k-rejected-r1.json) | results | integration_pass_physical_and_time_convergence_rejected | false |
| [suboff-v23-re200k-step1500-components-r1.json](../../docs/evidence/suboff-v23-re200k-step1500-components-r1.json) | results | target_reynolds_reached_statistics_not_converged | false |
| [suboff-v23-v29-wall-exchange-ab-final-r1.json](../../docs/evidence/suboff-v23-v29-wall-exchange-ab-final-r1.json) | results | rejected | false |
| [suboff-v23-v29-wall-exchange-ab-step1500-r1.json](../../docs/evidence/suboff-v23-v29-wall-exchange-ab-step1500-r1.json) | results | target_reynolds_checkpoint_scaled_exchange_rejected_by_yplus | false |
| [suboff-v28-scaled-wall-allocation-r1.json](../../docs/evidence/suboff-v28-scaled-wall-allocation-r1.json) | results | allocation_clearance_and_one_step_gate_passed | false |
| [suboff-v8-equivalent-l150-rejected-r1.json](../../docs/evidence/suboff-v8-equivalent-l150-rejected-r1.json) | results | single_grid_rejected | not declared |
| [suboff-v9-l120-32k-longtime-rejected-r1.json](../../docs/evidence/suboff-v9-l120-32k-longtime-rejected-r1.json) | results | rejected_nonstationary_legacy_wall_source | false |
| [suboff-v9-l120-single-grid-rejected-r1.json](../../docs/evidence/suboff-v9-l120-single-grid-rejected-r1.json) | results | single_grid_rejected | not declared |
| [suboff-wall-exchange-yplus-policy-r1.json](../../docs/evidence/suboff-wall-exchange-yplus-policy-r1.json) | evidence | measured_yplus_gate_replaces_universal_flat_plate_ratio | false |
| [wall-traction-source-moment-audit-r1.json](../../docs/evidence/wall-traction-source-moment-audit-r1.json) | evidence | corrected_and_regression_tested | not declared |

Original blob and SHA-256: [migration/ownership ledger](../../docs/architecture/migrations/engineering-evidence-ownership-2026-12-01.json).

## V3, V4 and V12 launchers

The V3 equivalent-level, V4 continuation and V12 four-level L90 launchers
live in [tools](tools/). Existing callers in `scripts/` still use their published
commands. The [migration ledger](../../docs/architecture/migrations/suboff-nested-launcher-chain-2026-12-30.json) records the original
files, compatibility commands, and hardware and checkpoint requirements.

## Scaled-level, allocation and compiled-Re launchers

The V10, V11, V13, V16, V23, V24 and V29 entry points and the generic compiled
Reynolds pilot are in [tools/](tools/). The existing positional arguments and
environment overrides still apply. CPU preflight imports the checkout package
without starting the solver. For example, from the repository root:

```bash
TENSORLBM_PREFLIGHT_ONLY=1 TENSORLBM_PYTHON=python3 \
  bash benchmarks/suboff_nested_amr_history/tools/run_suboff_nested_v23_re200k_compiled_l90.sh L90 0
```

The [follow-up migration ledger](../../docs/architecture/migrations/suboff-nested-launcher-followup-2027-01-01.json)
maps each former command to its current path and pins the original bytes.
The V30 continuation entry point stays in `scripts/` until its original V23
checkpoint and restart environment are available.

The V17, V20, V21, V22 and V28 allocation and compile probes use the same
[Benchmark launcher directory](tools/). With `TENSORLBM_PREFLIGHT_ONLY=1`
and `TENSORLBM_PYTHON` set to a CPU Python interpreter, they verify the
checkout import without creating a result directory or running the solver.
Omit the optional waiting PID for a standalone preflight. The
[allocation launcher ledger](../../docs/architecture/migrations/suboff-nested-allocation-launchers-2027-01-01.json)
lists the original paths and the two retained dependency schedulers.

### Early equivalent-level and gradient-SGS launchers

The [V6](tools/run_suboff_v6_equivalent_level.sh),
[V7](tools/run_suboff_v7_equivalent_level.sh),
[V8](tools/run_suboff_v8_equivalent_level.sh) and
[V9](tools/run_suboff_v9_equivalent_level.sh) launchers and the
[L90 gradient-SGS pilot](tools/run_suboff_nested_l90_gradient_sgs_pilot.sh)
use the same checkout-root resolution and original production arguments.
CPU import preflight uses `TENSORLBM_PREFLIGHT_ONLY=1` and an explicit
`TENSORLBM_PYTHON`. Omit the optional wait PID for a standalone check.
The [early AMR launcher ledger](../../docs/architecture/migrations/suboff-early-amr-launchers-2027-01-01.json)
records the former commands and source fingerprints.
