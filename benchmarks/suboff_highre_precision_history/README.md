# SUBOFF high-Re viscosity/precision and runtime path historical gates

High-Re collision viscosity weight precision and mixed FP32/FP64 runtime gates at registered Reynolds numbers. Keep native float32 rejection and corrected/mixed precision admission distinct. A viscosity, allocation or throughput gate is not a resistance accuracy result.

**Current acceptance: not evaluated.** This is historical discovery, not a new validation.

Current related source paths are present in this checkout; they are **not** asserted to be the exact source of every historical run. External/raw run or checkpoint retrieval is not verified. The original record is the authority for its own conditions, thresholds, units, observations and status. Missing status fields are left undeclared.

Related registry IDs (not aliases): `benchmarks/pending/suboff_highre_resistance`, `campaign:collision_viscosity_precision_history`.

| Original record | Registry role | Recorded status | Recorded physical validation |
| --- | --- | --- | --- |
| [natural-kbc-tensor-tau-compile-r1.json](../../docs/evidence/natural-kbc-tensor-tau-compile-r1.json) | results | kernel_and_full_step_gates_passed_longtime_pending | false |
| [suboff-physical-re-collision-viscosity-exact-weights-admitted-r1.json](../../docs/evidence/suboff-physical-re-collision-viscosity-exact-weights-admitted-r1.json) | results | mixed_precision_physical_re_exact_weights_admitted | false |
| [suboff-re1m-collision-viscosity-precision-gate-r1.json](../../docs/evidence/suboff-re1m-collision-viscosity-precision-gate-r1.json) | results | float32_storage_compute_rejected_mixed_fp64_compute_admitted | false |
| [suboff-re1m-mixed-precision-runtime-pilot-admitted-r1.json](../../docs/evidence/suboff-re1m-mixed-precision-runtime-pilot-admitted-r1.json) | results | runtime_path_admitted | false |
| [suboff-re2m-collision-viscosity-mixed-admitted-r1.json](../../docs/evidence/suboff-re2m-collision-viscosity-mixed-admitted-r1.json) | results | mixed_precision_re2m_schedule_admitted | false |
| [suboff-re4m-collision-viscosity-exact-weights-admitted-r1.json](../../docs/evidence/suboff-re4m-collision-viscosity-exact-weights-admitted-r1.json) | results | mixed_precision_re4m_exact_weights_admitted | false |
| [suboff-re4m-collision-viscosity-mixed-rejected-r1.json](../../docs/evidence/suboff-re4m-collision-viscosity-mixed-rejected-r1.json) | results | superseded_legacy_float32_weight_precision_rejected | false |
| [suboff-re8m-collision-viscosity-exact-weights-admitted-r1.json](../../docs/evidence/suboff-re8m-collision-viscosity-exact-weights-admitted-r1.json) | results | mixed_precision_re8m_exact_weights_admitted | false |
| [suboff-v37-native-float32-re1m-rejected-r1.json](../../docs/evidence/suboff-v37-native-float32-re1m-rejected-r1.json) | results | numerically_healthy_physical_reynolds_rejected | false |

Original blob and SHA-256: [migration/ownership ledger](../../docs/architecture/migrations/engineering-evidence-ownership-2026-12-01.json).

The shared [viscosity schedule CLI](../../tools/assess_collision_viscosity_schedule.py) runs the tracked
operator audit. The [placement ledger](../../docs/architecture/migrations/collision-viscosity-schedule-cli-placement-2026-12-16.json) records the path
change and the reduced CPU compatibility run.

Assessment commands and original paths are listed in the [assessor placement ledger](../../docs/architecture/migrations/force-assessor-placement-2026-12-27.json).

The [V45 launch gate](tools/run_suboff_v45_after_physical_re_flat_plate.sh)
requires an admitted V6 flat-plate convergence assessment and the exact-weight
collision viscosity certificate before it starts the existing SUBOFF
mixed-precision runner. Both input paths and the former command are recorded in
the [launcher migration ledger](../../docs/architecture/migrations/flat-plate-launcher-placement-2026-12-27.json).

The [mixed-precision SUBOFF launcher](tools/run_suboff_mixed_precision_long.sh)
accepts a Reynolds tier and a physical CUDA GPU UUID. Tier-specific wrappers
live alongside it. The [placement ledger](../../docs/architecture/migrations/suboff-mixed-precision-launchers-2026-12-29.json) records
the previous paths, caller chain, and shell-level verification. The historical
GPU campaigns require their original local inputs and runtime environment.

The [Re1M pilot](tools/run_suboff_mixed_precision_re1m_pilot.sh) and the V40–V44
queue commands live with the case. The [queue migration ledger](../../docs/architecture/migrations/suboff-mixed-precision-queue-placement-2026-12-29.json)
lists the old commands, required admission inputs and destination paths.

The [Re2M–Re4M certificate launcher](tools/run_suboff_exact_weight_viscosity_certificates.sh)
takes the predecessor audit PID. The [Re8M–physical Reynolds launcher](tools/run_suboff_high_re_viscosity_frontier.sh)
takes the Re4M certificate PID. Both reject an unrelated running process before
starting the shared viscosity audit. The [launcher placement ledger](../../docs/architecture/migrations/suboff-viscosity-certificate-launchers-2027-01-01.json)
records the former paths, process dependencies and shell-level checks.

The [V37-to-Re2M launcher](tools/run_suboff_v37_then_re2m.sh) checks the
predecessor process and published run's health criteria before queueing
the Re2M run. The [migration ledger](../../docs/architecture/migrations/nested-amr-launchers-and-t03-claim-placement-2027-01-01.json)
records the original command, prerequisite results, and runtime limits.
