# X52 AFF-1/AFF-8 reference-isolation audit

**Disposition:** FAIL (reference isolation); independent review pending.

## Scope and method

This is a read-only provenance audit of tracked JSON and the benchmark configuration constructor. It enumerates numerical anchor candidates, binds each to an RFC 6901 pointer, classifies the nearest configuration context, and independently cross-checks the candidate count with the JSON decoder's numeric-token count. Mission/job path segments are redacted and bound by SHA-256. No solver step, remote job, C_T accuracy claim, or stationarity claim is made.

## Source chain

- Case hull type: `BARE_HULL` (AFF1).
- Constructor: `benchmarks/LBM-SUBOFF-BENCH/solver_run.py:176`.
- `ct_reference` explicitly supplied: `False`.
- Unsafe bare-hull override: `True`.

| runner class | hull default | reference default | reference family |
|---|---|---:|---|
| `SuboffWallModelLesConfig` | `FULL` | 0.003667 | AFF8 |
| `SuboffAMRWallModelConfig` | `FULL` | 0.003667 | AFF8 |

## Results

| metric | value |
|---|---:|
| tracked JSON scanned | 6498 |
| files with candidates | 52 |
| numerical candidates | 316 |
| decoder target tokens | 316 |
| missed candidates | 0 |
| unclassified candidates | 0 |
| configuration mismatches | 36 |
| non-comparable diagnostic references | 6 |
| current benchmark raw mismatches | 4 |
| known anchor-register conflicts | 4 |
| propagated documentation mismatches | 20 |
| JSON parse errors | 7 |
| parse errors with target tokens | 0 |

### Classification counts

| classification | count |
|---|---:|
| `AFF1_REFERENCE` | 96 |
| `AFF1_UNLABELED_REFERENCE` | 65 |
| `AFF8_REFERENCE` | 41 |
| `AFF8_UNLABELED_REFERENCE` | 33 |
| `CONFIGURATION_MISMATCH` | 36 |
| `NONCOMPARABLE_DIAGNOSTIC_REFERENCE` | 6 |
| `NUMERIC_COLLISION` | 39 |
| `UNCLASSIFIED` | 0 |

## Findings

### F1 — major: Bare-hull constructor inherits the AFF-8 runner reference

The benchmark selects BARE_HULL but omits ct_reference, so the runner keeps its AFF-8 default.

Affected scope: new runs using the benchmark constructor without an explicit reference

### F2 — major: Archived bare-hull runner artifacts retain the AFF-8 reference

4/4 current benchmark raw artifacts declare BARE_HULL and ct_reference=0.003667.

Affected scope: runner reference_error_pct only; published primary errors use AFF-1 references

### F3 — major: Anchor register labels an AFF-8-valued row as AFF-1

4 C_T pointer(s) in dtrc-suboff-1989.json conflict with their hull_configuration declaration.

Affected scope: downstream consumers that do not honor the file's existing cross-family-conflict quarantine

### F4 — moderate: The runner reference mismatch propagates into derived audit tables

20 derived documentation pointer(s) retain the AFF-8 value under an AFF-1 run context.

Affected scope: SP0/X02-style inventory and source-selection tables

### F5 — info: Tracked JSON documents with parse errors

7 parse error(s); 0 contain target-number tokens.

Affected scope: coverage is fail-closed only when a parse-error file contains a target token

## Mismatch pointers

| path | pointer | value | declared family | value family |
|---|---|---:|---|---|
| `benchmarks/LBM-SUBOFF-BENCH/solver_runs/S0-A1-G0.json` | `/result/ct_reference` | 0.0036670000000000001 | AFF1 | AFF8 |
| `benchmarks/LBM-SUBOFF-BENCH/solver_runs/S0-A1.json` | `/result/ct_reference` | 0.0036670000000000001 | AFF1 | AFF8 |
| `benchmarks/LBM-SUBOFF-BENCH/solver_runs/S0-A3.json` | `/result/ct_reference` | 0.0036670000000000001 | AFF1 | AFF8 |
| `benchmarks/LBM-SUBOFF-BENCH/solver_runs/S0-A5.json` | `/result/ct_reference` | 0.0036670000000000001 | AFF1 | AFF8 |
| `benchmarks/anchors/dtrc-suboff-1989.json` | `/anchor_points/6/C_T` | 0.0036669035696661042 | AFF1 | AFF8 |
| `benchmarks/anchors/dtrc-suboff-1989.json` | `/anchor_points/6/recompute/C_T_from_RT` | 0.0036669035696661042 | AFF1 | AFF8 |
| `benchmarks/anchors/dtrc-suboff-1989.json` | `/anchor_points/6/recompute/C_T_decimal` | 0.0036669035696661047 | AFF1 | AFF8 |
| `benchmarks/anchors/dtrc-suboff-1989.json` | `/anchor_points/6/recompute/registered_C_T` | 0.0036669035696661055 | AFF1 | AFF8 |
| `development/archived/mission_workspaces/<job>/repo/benchmarks/LBM-SUBOFF-BENCH/solver_runs/S0-A1-G0.json` | `/result/ct_reference` | 0.0036670000000000001 | AFF1 | AFF8 |
| `development/archived/mission_workspaces/<job>/repo/benchmarks/LBM-SUBOFF-BENCH/solver_runs/S0-A1.json` | `/result/ct_reference` | 0.0036670000000000001 | AFF1 | AFF8 |
| `development/archived/mission_workspaces/<job>/repo/benchmarks/LBM-SUBOFF-BENCH/solver_runs/S0-A3.json` | `/result/ct_reference` | 0.0036670000000000001 | AFF1 | AFF8 |
| `development/archived/mission_workspaces/<job>/repo/benchmarks/LBM-SUBOFF-BENCH/solver_runs/S0-A5.json` | `/result/ct_reference` | 0.0036670000000000001 | AFF1 | AFF8 |
| `development/archived/mission_workspaces/<job>/repo/benchmarks/anchors/dtrc-suboff-1989.json` | `/anchor_points/6/C_T` | 0.0036669035696661042 | AFF1 | AFF8 |
| `development/archived/mission_workspaces/<job>/repo/benchmarks/anchors/dtrc-suboff-1989.json` | `/anchor_points/6/recompute/C_T_from_RT` | 0.0036669035696661042 | AFF1 | AFF8 |
| `development/archived/mission_workspaces/<job>/repo/benchmarks/anchors/dtrc-suboff-1989.json` | `/anchor_points/6/recompute/C_T_decimal` | 0.0036669035696661047 | AFF1 | AFF8 |
| `development/archived/mission_workspaces/<job>/repo/benchmarks/anchors/dtrc-suboff-1989.json` | `/anchor_points/6/recompute/registered_C_T` | 0.0036669035696661055 | AFF1 | AFF8 |
| `docs/suboff_accuracy/SP0_inventory.json` | `/records/15/C_T_ref` | 0.0036670000000000001 | AFF1 | AFF8 |
| `docs/suboff_accuracy/SP0_inventory.json` | `/records/15/run_candidates/0/C_T_ref` | 0.0036670000000000001 | AFF1 | AFF8 |
| `docs/suboff_accuracy/SP0_inventory.json` | `/records/15/run_candidates/0/field_provenance/C_T_ref/0/value` | 0.0036670000000000001 | AFF1 | AFF8 |
| `docs/suboff_accuracy/SP0_inventory.json` | `/records/15/field_provenance/C_T_ref/0/value` | 0.0036670000000000001 | AFF1 | AFF8 |
| `docs/suboff_accuracy/SP0_inventory.json` | `/records/16/C_T_ref` | 0.0036670000000000001 | AFF1 | AFF8 |
| `docs/suboff_accuracy/SP0_inventory.json` | `/records/16/run_candidates/0/C_T_ref` | 0.0036670000000000001 | AFF1 | AFF8 |
| `docs/suboff_accuracy/SP0_inventory.json` | `/records/16/run_candidates/0/field_provenance/C_T_ref/0/value` | 0.0036670000000000001 | AFF1 | AFF8 |
| `docs/suboff_accuracy/SP0_inventory.json` | `/records/16/field_provenance/C_T_ref/0/value` | 0.0036670000000000001 | AFF1 | AFF8 |
| `docs/suboff_accuracy/SP0_inventory.json` | `/records/17/C_T_ref` | 0.0036670000000000001 | AFF1 | AFF8 |
| `docs/suboff_accuracy/SP0_inventory.json` | `/records/17/run_candidates/0/C_T_ref` | 0.0036670000000000001 | AFF1 | AFF8 |
| `docs/suboff_accuracy/SP0_inventory.json` | `/records/17/run_candidates/0/field_provenance/C_T_ref/0/value` | 0.0036670000000000001 | AFF1 | AFF8 |
| `docs/suboff_accuracy/SP0_inventory.json` | `/records/17/field_provenance/C_T_ref/0/value` | 0.0036670000000000001 | AFF1 | AFF8 |
| `docs/suboff_accuracy/SP0_inventory.json` | `/records/18/C_T_ref` | 0.0036670000000000001 | AFF1 | AFF8 |
| `docs/suboff_accuracy/SP0_inventory.json` | `/records/18/run_candidates/0/C_T_ref` | 0.0036670000000000001 | AFF1 | AFF8 |
| `docs/suboff_accuracy/SP0_inventory.json` | `/records/18/run_candidates/0/field_provenance/C_T_ref/0/value` | 0.0036670000000000001 | AFF1 | AFF8 |
| `docs/suboff_accuracy/SP0_inventory.json` | `/records/18/field_provenance/C_T_ref/0/value` | 0.0036670000000000001 | AFF1 | AFF8 |
| `docs/suboff_accuracy/X02_literature_table.json` | `/source_selection_hazards/sp0_inventory/0/inventory_C_T_ref` | 0.0036670000000000001 | AFF1 | AFF8 |
| `docs/suboff_accuracy/X02_literature_table.json` | `/source_selection_hazards/sp0_inventory/1/inventory_C_T_ref` | 0.0036670000000000001 | AFF1 | AFF8 |
| `docs/suboff_accuracy/X02_literature_table.json` | `/source_selection_hazards/sp0_inventory/2/inventory_C_T_ref` | 0.0036670000000000001 | AFF1 | AFF8 |
| `docs/suboff_accuracy/X02_literature_table.json` | `/source_selection_hazards/sp0_inventory/3/inventory_C_T_ref` | 0.0036670000000000001 | AFF1 | AFF8 |

## Interpretation and limits

- The four current raw benchmark artifacts are bare-hull runs, but their runner-level `ct_reference` is the AFF-8 value. The published benchmark primary errors use AFF-1 references, so this finding does not by itself invalidate those published errors.
- The `dtrc-suboff-1989.json` S1-row conflict is already described by that file's cross-family-conflict section. The new contribution is a repeatable fail-closed detector, not a new experimental adjudication.
- Seven unrelated tracked JSON files are not parseable; none contains a target-number token, so candidate coverage remains complete for this audit.
- No pressure/friction decomposition is used. No new field cloud is produced because no field solution was run.

## Reproduction

```bash
python tools/suboff_accuracy/x52_reference_isolation.py --repo-root .
python tools/suboff_accuracy/x52_reference_isolation.py --repo-root . --check
PYTHONPATH=. pytest -q tools/suboff_accuracy/x52_test_reference_isolation.py
```

The build command writes the evidence. The check command exits 1 while the real repository has a reference-isolation finding, even when the saved evidence reproduces exactly.
