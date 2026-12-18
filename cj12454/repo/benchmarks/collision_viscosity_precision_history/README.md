# Collision-matrix and recovered-viscosity historical software/numerical audit

Historical collision operator cross-validation, recovered molecular viscosity, gradient SGS and high-Re limiting audits. These are method/operator diagnostics, not a hull/flow scientific acceptance.

**Current acceptance: not evaluated.** This is historical discovery, not a new validation.

Current related source paths are present in this checkout; they are **not** asserted to be the exact source of every historical run. External/raw run or checkpoint retrieval is not verified. The original record is the authority for its own conditions, thresholds, units, observations and status. Missing status fields are left undeclared.

| Original record | Registry role | Recorded status | Recorded physical validation |
| --- | --- | --- | --- |
| [collision-matrix-cross-validation-r1.json](../../docs/evidence/collision-matrix-cross-validation-r1.json) | results | not declared | not declared |
| [collision-viscosity-audit-r1.json](../../docs/evidence/collision-viscosity-audit-r1.json) | results | not declared | not declared |
| [collision-viscosity-gradient-sgs-audit-r1.json](../../docs/evidence/collision-viscosity-gradient-sgs-audit-r1.json) | results | molecular_viscosity_recovery_admitted | not declared |
| [collision-viscosity-high-re-limit-r1.json](../../docs/evidence/collision-viscosity-high-re-limit-r1.json) | results | not declared | not declared |

Original blob and SHA-256: [migration/ownership ledger](../../docs/architecture/migrations/engineering-evidence-ownership-2026-12-01.json).

The shared [viscosity schedule CLI](../../tools/assess_collision_viscosity_schedule.py) runs the tracked
operator audit. The [placement ledger](../../docs/architecture/migrations/collision-viscosity-schedule-cli-placement-2026-12-16.json) records the path
change and the reduced CPU compatibility run.
