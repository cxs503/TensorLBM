# AMR sphere route and coarse/fine-block historical investigation

Re=100 sphere AMR route / placement comparison against uniform-grid controls, separate from the octree shell P3 and uniform-grid formal cases. Both original summaries say measured_candidate and physical_validation=false. The original source JSONs in referenced run paths are not independently recovered.

**Current acceptance: not evaluated.** This is historical discovery, not a new validation.

Current related source paths are present in this checkout; they are **not** asserted to be the exact source of every historical run. External/raw run or checkpoint retrieval is not verified. The original record is the authority for its own conditions, thresholds, units, observations and status. Missing status fields are left undeclared.

Related registry IDs (not aliases): `campaign:octree_sphere_drag_history`, `benchmarks/pending/sphere_re100`.

| Original record | Registry role | Recorded status | Recorded physical validation |
| --- | --- | --- | --- |
| [amr-sphere-all-routes-r1.json](../../docs/evidence/amr-sphere-all-routes-r1.json) | results | measured_candidate | false |
| [amr-sphere-drag-validation-r1.json](../../docs/evidence/amr-sphere-drag-validation-r1.json) | results | measured_candidate | false |

Original blob and SHA-256: [migration/ownership ledger](../../docs/architecture/migrations/engineering-evidence-ownership-2026-12-01.json).

## Historical consolidation commands

The two Python tools in [tools/](tools/) consolidate AMR sphere result JSON
supplied on the command line with `--output` pointing to a scratch file.
They include fixed historical reference values and campaign conclusions.
Use the [placement ledger](../../docs/architecture/migrations/amr-sphere-consolidators-placement-2026-12-13.json)
for the original checksums and the [CPU CLI input](evidence/cli-compatibility-2026-12-13/cpu-probe.json)
for a short path-compatibility replay. The recorded campaign still needs its original GPU inputs.
