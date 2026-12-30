# Cylinder Re=100 reference, grid and causal-intervention historical campaign

Historical cylinder reference-provenance, domain/grid sequence and collision/Mach interventions; reference conflicts and admitted causal pairs are not physical-validation promotion. Separate from the maintained DFG and tutorial cases.

**Current acceptance: not evaluated.** This is historical discovery, not a new validation.

Current related source paths are present in this checkout; they are **not** asserted to be the exact source of every historical run. External/raw run or checkpoint retrieval is not verified. The original record is the authority for its own conditions, thresholds, units, observations and status. Missing status fields are left undeclared.

Related registry IDs (not aliases): `benchmarks/case_pool/cylinder_drag_re100`, `benchmarks/pending/cylinder_re100_dfg`, `cylinder_re100`.

| Original record | Registry role | Recorded status | Recorded physical validation |
| --- | --- | --- | --- |
| [bfl-link-fraction-and-reconstruction-correction-r1.json](../../docs/evidence/bfl-link-fraction-and-reconstruction-correction-r1.json) | evidence | common_geometry_and_population_reconstruction_corrected | false |
| [cylinder-planar-collision-reduction-audit-r1.json](../../docs/evidence/cylinder-planar-collision-reduction-audit-r1.json) | evidence | dimensional_reduction_mismatch_isolated_and_exact_mode_added | false |
| [cylinder-planar-curved-wall-equivalence-r2.json](../../docs/evidence/cylinder-planar-curved-wall-equivalence-r2.json) | evidence | end_to_end_operator_equivalence_admitted | false |
| [cylinder-planar-viscosity-audit-r1.json](../../docs/evidence/cylinder-planar-viscosity-audit-r1.json) | results | registered_float32_viscosity_admitted | false |
| [cylinder-re100-henderson-reference-admitted-r2.json](../../docs/evidence/cylinder-re100-henderson-reference-admitted-r2.json) | evidence | primary_numeric_reference_admitted | false |
| [cylinder-re100-reference-provenance-conflict-r1.json](../../docs/evidence/cylinder-re100-reference-provenance-conflict-r1.json) | evidence | numeric_reference_conflict_unresolved_fail_closed | false |
| [cylinder-v4-domain-w20-w30-interim-r1.json](../../docs/evidence/cylinder-v4-domain-w20-w30-interim-r1.json) | results | superseded_by_completed_three_domain_assessment | false |
| [cylinder-v4-domain-w20-w30-w40-r9-63k-assessment-r1.json](../../docs/evidence/cylinder-v4-domain-w20-w30-w40-r9-63k-assessment-r1.json) | results | not declared | false |
| [cylinder-v4-r9-r12-r15-grid-convergence-r1.json](../../docs/evidence/cylinder-v4-r9-r12-r15-grid-convergence-r1.json) | results | not declared | false |
| [cylinder-v4-r9-r12-r15-r18-convergence-rejected-r1.json](../../docs/evidence/cylinder-v4-r9-r12-r15-r18-convergence-rejected-r1.json) | results | numerically_healthy_physical_validation_rejected | false |
| [cylinder-v5-natural-kbc-r9-collision-hypothesis-rejected-r1.json](../../docs/evidence/cylinder-v5-natural-kbc-r9-collision-hypothesis-rejected-r1.json) | results | numerically_healthy_physical_validation_rejected | false |
| [cylinder-v6-low-mach-hypothesis-rejected-r1.json](../../docs/evidence/cylinder-v6-low-mach-hypothesis-rejected-r1.json) | results | causal_pair_admitted_compressibility_hypothesis_rejected | false |
| [cylinder-v7-planar-collision-hypothesis-rejected-r1.json](../../docs/evidence/cylinder-v7-planar-collision-hypothesis-rejected-r1.json) | results | causal_pair_admitted_planar_collision_hypothesis_rejected | false |
| [farfield-vs-channel-cd-comparison.json](../../docs/evidence/farfield-vs-channel-cd-comparison.json) | evidence | not declared | not declared |

Original blob and SHA-256: [migration/ownership ledger](../../docs/architecture/migrations/engineering-evidence-ownership-2026-12-01.json).

## Pair-assessment tools

The [tools](tools/) compare two compatible cylinder-run JSON artifacts. The
[placement ledger](../../docs/architecture/migrations/cylinder-pair-assessors-placement-2026-12-13.json)
records the documented command inputs, original checksums and a
[short CPU replay](evidence/cli-compatibility-2026-12-13/). The two short-run
pairs were rejected by the original gates.

The V8 streamwise-clearance launcher, its sphere-R9 queue entry and its V7/V8
assessment watcher live in [tools](tools/). The
[launcher placement ledger](../../docs/architecture/migrations/cylinder-v8-launcher-placement-2026-12-28.json)
records the original commands and checksums. CUDA and the matching original V7
and V8 result files are required for a full campaign and assessment.

## V4 grid and domain controls

The [domain-width launcher](tools/run_cylinder_v4_domain_width.sh),
[equivalent-level launcher](tools/run_cylinder_v4_equivalent_level.sh) and
[R18 assessment command](tools/run_cylinder_v4_r18_convergence_assess.sh) are
registered with this campaign. The [placement ledger](../../docs/architecture/migrations/cylinder-v4-launcher-placement-2026-12-30.json)
records the original revisions and commands. The GPU launches require CUDA.
The assessment needs the original matching R9, R12, R15 and R18 result JSON
files, which are absent from the tracked tree.
