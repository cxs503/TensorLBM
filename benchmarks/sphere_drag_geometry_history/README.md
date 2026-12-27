# Sphere Re=100 wall geometry and force-convergence historical campaign

Different historical Re=100 sphere grid, inlet/domain, collision and BFL observer investigations. Earlier admitted R9/R12/R15 does not validate later projected-pressure candidates or current code; distinct from AMR route and octree cases.

**Current acceptance: not evaluated.** This is historical discovery, not a new validation.

Current related source paths are present in this checkout; they are **not** asserted to be the exact source of every historical run. External/raw run or checkpoint retrieval is not verified. The original record is the authority for its own conditions, thresholds, units, observations and status. Missing status fields are left undeclared.

Related registry IDs (not aliases): `benchmarks/verified/sphere_re100`, `benchmarks/verified/sphere_drag_bfl`.

| Original record | Registry role | Recorded status | Recorded physical validation |
| --- | --- | --- | --- |
| [bfl-link-fraction-and-reconstruction-correction-r1.json](../../docs/evidence/bfl-link-fraction-and-reconstruction-correction-r1.json) | evidence | common_geometry_and_population_reconstruction_corrected | false |
| [farfield-vs-channel-cd-comparison.json](../../docs/evidence/farfield-vs-channel-cd-comparison.json) | evidence | not declared | not declared |
| [natural-kbc-sphere-r9-cross-collision-r1.json](../../docs/evidence/natural-kbc-sphere-r9-cross-collision-r1.json) | results | nonlinear_collision_fidelity_admitted | not declared |
| [sphere-cross-validation-r1.json](../../docs/evidence/sphere-cross-validation-r1.json) | results | not declared | not declared |
| [sphere-domain-and-inlet-sensitivity-r1.json](../../docs/evidence/sphere-domain-and-inlet-sensitivity-r1.json) | results | domain_convergence_and_boundary_factorial_pass_no_inlet_r15_queued | false |
| [sphere-v10-projected-linear-r9-rejected-r1.json](../../docs/evidence/sphere-v10-projected-linear-r9-rejected-r1.json) | results | rejected | false |
| [sphere-v4-bounded-natural-kbc-convergence-r1.json](../../docs/evidence/sphere-v4-bounded-natural-kbc-convergence-r1.json) | results | spatial_convergence_pass_physical_reference_rejected | false |
| [sphere-v4-bounded-natural-kbc-interim-r1.json](../../docs/evidence/sphere-v4-bounded-natural-kbc-interim-r1.json) | results | r9_r12_complete_r15_active | false |
| [sphere-v7-no-inlet-r9-r12-r15-convergence-r1.json](../../docs/evidence/sphere-v7-no-inlet-r9-r12-r15-convergence-r1.json) | results | grid_and_reference_validation_admitted | true |
| [sphere-v9-corrected-bfl-r15-interim-r1.json](../../docs/evidence/sphere-v9-corrected-bfl-r15-interim-r1.json) | results | fine_member_admitted_convergence_pending | false |
| [sphere-v9-corrected-bfl-r9-interim-r1.json](../../docs/evidence/sphere-v9-corrected-bfl-r9-interim-r1.json) | results | coarse_member_admitted_convergence_pending | false |
| [sphere-v9-corrected-bfl-r9-r12-r15-convergence-admitted-r1.json](../../docs/evidence/sphere-v9-corrected-bfl-r9-r12-r15-convergence-admitted-r1.json) | results | admitted | true |

Original blob and SHA-256: [migration/ownership ledger](../../docs/architecture/migrations/engineering-evidence-ownership-2026-12-01.json).

Assessment commands and original paths are listed in the [assessor placement ledger](../../docs/architecture/migrations/force-assessor-placement-2026-12-27.json).

The four [V10 diagnostic launchers](tools/) live alongside the case. Their
[commands and dependencies](../../docs/architecture/migrations/sphere-projected-pressure-launcher-placement-2026-12-28.json)
are recorded for forensic replay. The preserved R9 rejection limits the
projected-pressure observer to forensic and manufactured checks.
