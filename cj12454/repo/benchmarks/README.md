# Benchmark definitions and acceptance evidence

Find the [published case manuals and downloads](../docs/benchmarks/tutorials/README.md).
Use `python tools/benchmark_registry.py --find-asset couette` to search tracked
paths in benchmarks, docs, development, xval and packaged verification refdata,
including files outside the case registry. Use `--owner-of <exact-tracked-path>`
to see explicit case IDs and association roles, Git blob identity, and separately
the nearest case-directory membership. `--case <exact-tracked-path>` retrieves
all associated case records; shared evidence can refer to more than one case.

Start with [STATUS.md](STATUS.md) and the individual case's report. Lifecycle folders
already exist; their names alone are not independent proof of physical validity.

- `validation_matrix/`: the nine-case validation matrix (registry, criteria,
  reference provenance gate, CI-tier cases, generated three-level table).
- [model_units/](model_units/README.md): analytic regression cases used by the
  generated model-unit CI matrix.
- [soil_water_air_capillary/](soil_water_air_capillary/README.md): evolved
  capillary-pressure, planar-wetting and two-phase-volume checks with explicit
  resolution studies and independent displacement references. The recorded
  numerical verdicts and remaining soil/air-model limits are case-specific.
- `pending/`: incomplete validation or unresolved acceptance blockers.
- `verified/`: a recorded acceptance claim whose scope, source revision, references
  and metrics must be checked before reuse.
- `archived/`: historical evidence and superseded campaigns; retain the reason.

Keep the runner, versioned configuration, references, thresholds, curated results
and report traceable by a stable benchmark ID. Distinguish analytic checks,
internal consistency, external experimental validation and performance measurements.
Never upgrade status solely because a runner exits zero or a directory was moved.

New raw runs go to ignored output locations. Large data should have versioned
external storage, SHA-256, a retrieval command and generating provenance. Do not
externalize existing fixtures until consumers can retrieve and validate them.

Use `python tools/benchmark_registry.py --case couette_2d` from the repository
root to look up tracked runners, local references, results and tutorial downloads.
Each case variant also lists tracked files under its own `evidence/` directory,
including nested run logs and figures. The registry records these paths in
`evidence` and keeps the existing `results` field for case result inputs.
Use `--case matrix:ship_resistance_suboff` to retrieve the matrix definition,
reference provenance, reproduction command and archived comparison for that case.
A missing comparison is returned as null.
Use `--case xval:ludwig_fe_stress` to find the analytic criteria, both CLI paths, the archived result and the dated CPU replay.
Register cross-validations under `benchmarks/cross_validation/<case>/benchmark_case.json`; case IDs retain the `xval:` prefix.
Use `--asset-index` to export all Git-tracked benchmark files with their object IDs.
Each entry distinguishes explicit case links (including `evidence` and
manifest files) from membership in the nearest registered case directory.
Use `--evidence-index` for the full search-root inventory plus explicitly linked
tracked files elsewhere, including manuals, reference arrays and audit data.
Its `case_links` list records the exact roles of each association and
`untracked_declarations` reports legacy declarations with no Git index entry.
Files with neither association remain listed and counted by directory; this is
an unattributed inventory, not a claim that all such files need a case.
Neither index is a scientific verdict or proof of external data availability. See the
[evidence-index governance ledger](../docs/architecture/migrations/evidence-owner-lookup-2026-11-28.json). Standalone campaigns use `benchmarks/<name>/benchmark_case.json`
and can be queried as `--case campaign:<name>`, for example `campaign:dam_break_ritter`.
Use `--json` to export all records from the published tutorial catalogue, the validation matrix and
the immediate lifecycle/case-pool directories, and explicitly registered campaigns and cross-validations. The registry
lists available evidence and leaves current acceptance unevaluated. Canonical cross-validation archives may explicitly declare a `historical_evidence_gap` with missing original result paths, an empty results list and retained audit evidence. Their `cross_validation.evidence_state` is `historical_incomplete`; ordinary declared cases still require an actual result. A recovered tracked result requires reviewing the gap declaration.
See the
[test/benchmark map](../docs/architecture/test_and_benchmark_map.md),
[layout policy](../docs/architecture/repository_layout.md) and
[migration candidates](../docs/architecture/migration_manifest.csv).

The [historical engineering evidence index](../development/verification/engineering_evidence_history/README.md) organizes the original published cylinder, sphere, flat-plate, channel, collision, SUBOFF and checkpoint receipts into distinct historical campaign scopes. Their current acceptance remains unevaluated.
