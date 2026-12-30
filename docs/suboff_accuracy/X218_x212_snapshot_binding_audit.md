# X218 residual snapshot-binding audit of the X212 H5-r2 strict gate

Generated: 2026-12-30T17:21:46.192463+00:00

**Status: pending independent review. No engineering-acceptance claim.**

## 1. Scope and method

Frozen X212 commit: `9e97936922d40bd267a589d8e7669a90e3399f21`.
X212 SHA256: `89adea0595f12ad2acb0437252b793ab7503ae5332a5f669123a984773c640a7`; all frozen hashes valid: `True`.
The audit applies 12 predeclared paired single-concept mutations to the X209 identity-normalized control. X212 is executed unchanged; X218 adds type-strict binding of each active run_id to the complete frozen parameters, geometry, force, stationarity, samples, conservation, and source identity.

## 2. Canonical controls

Canonical numeric control accepted by X218: `True`.
Identity-normalized full control accepted by X218: `True`.
Independent normalized binding mismatches: `0` across `78` field comparisons.

## 3. Mutation matrix

| ID | Single-concept mutation | X212 accepted | X218 accepted | X218 additional reasons | Probe |
|---|---|:---:|:---:|---|---|
| M01 | both L60 backend labels changed from c to python while remaining pair-identical | True | False | sah5r2_re1e3_L060_bfl:snapshot_field_mismatch:parameters, sah5r2_re1e3_L060_stair:snapshot_field_mismatch:parameters | `{"bfl_backend": "python", "stair_backend": "python"}` |
| M02 | both L90 thread counts changed from 32 to 64 | True | False | sah5r2_re1e3_L090_bfl:snapshot_field_mismatch:parameters, sah5r2_re1e3_L090_stair:snapshot_field_mismatch:parameters | `{"threads": 64}` |
| M03 | both L120 wall budgets changed from 3300 s to 1 s | True | False | sah5r2_re1e3_L120_bfl:snapshot_field_mismatch:parameters, sah5r2_re1e3_L120_stair:snapshot_field_mismatch:parameters | `{"wall_budget_s": 1.0}` |
| M04 | both L60 grid-parity declarations changed | True | False | sah5r2_re1e3_L060_bfl:snapshot_field_mismatch:parameters, sah5r2_re1e3_L060_stair:snapshot_field_mismatch:parameters | `{"grid_parity": "mutated parity"}` |
| M05 | both L90 analytic displacements and Cb values increased by 1 percent with aliases recomputed | True | False | sah5r2_re1e3_L090_bfl:snapshot_field_mismatch:geometry, sah5r2_re1e3_L090_stair:snapshot_field_mismatch:geometry | `{"displacement_lu3": 6235.4774, "prismatic_coefficient": 0.7998190000000001}` |
| M06 | both L120 wetted areas, force denominators, and raw forces scaled by 1 percent | True | False | sah5r2_re1e3_L120_bfl:snapshot_field_mismatch:force, sah5r2_re1e3_L120_bfl:snapshot_field_mismatch:geometry, sah5r2_re1e3_L120_bfl:snapshot_field_mismatch:samples, sah5r2_re1e3_L120_stair:snapshot_field_mismatch:force, sah5r2_re1e3_L120_stair:snapshot_field_mismatch:geometry, sah5r2_re1e3_L120_stair:snapshot_field_mismatch:samples | `{"first_raw_force": 0.578159660002989, "normalization_denominator": 7.654139985450617, "wetted_area_lu2": 4592.483991270369}` |
| M07 | both L60 reference notes replaced by an unsupported accuracy claim | True | False | sah5r2_re1e3_L060_bfl:snapshot_field_mismatch:force, sah5r2_re1e3_L060_stair:snapshot_field_mismatch:force | `{"reference_note": "Unsupported claim: matches AFF-1 within 1 percent."}` |
| M08 | both L60 analytic bow fractions increased by 0.01 | True | False | sah5r2_re1e3_L060_bfl:snapshot_field_mismatch:geometry, sah5r2_re1e3_L060_stair:snapshot_field_mismatch:geometry | `{"bow_fraction": 0.24300000000000002}` |
| M09 | both L90 analytic stern fractions increased by 0.01 | True | False | sah5r2_re1e3_L090_bfl:snapshot_field_mismatch:geometry, sah5r2_re1e3_L090_stair:snapshot_field_mismatch:geometry | `{"stern_fraction": 0.262}` |
| M10 | both L120 analytic r_over_l values increased by 0.001 | True | False | sah5r2_re1e3_L120_bfl:snapshot_field_mismatch:geometry, sah5r2_re1e3_L120_stair:snapshot_field_mismatch:geometry | `{"r_over_l": 0.059340000000000004}` |
| M11 | both L90 analytic wetted-area methods changed | True | False | sah5r2_re1e3_L090_bfl:snapshot_field_mismatch:geometry, sah5r2_re1e3_L090_stair:snapshot_field_mismatch:geometry | `{"wetted_area_method": "mutated method"}` |
| M12 | both L120 warmup/completed/requested steps and sample timestamps shifted by 20 | True | False | sah5r2_re1e3_L120_bfl:snapshot_field_mismatch:parameters, sah5r2_re1e3_L120_bfl:snapshot_field_mismatch:samples, sah5r2_re1e3_L120_bfl:snapshot_field_mismatch:stationarity, sah5r2_re1e3_L120_stair:snapshot_field_mismatch:parameters, sah5r2_re1e3_L120_stair:snapshot_field_mismatch:samples, sah5r2_re1e3_L120_stair:snapshot_field_mismatch:stationarity | `{"completed_steps": 62415, "first_sample_step": 12492, "warmup_steps": 12491}` |

## 4. Legal controls

| ID | Control | Pair identity required | X218 accepted |
|---|---|:---:|:---:|
| C01 | canonical numeric control | False | True |
| C02 | identity-normalized canonical full control | True | True |
| C03 | reversed run order | True | True |
| C04 | harmless top-level metadata | True | True |
| C05 | timestamp metadata changed | True | True |
| C06 | wall-time metadata changed | True | True |
| C07 | extra smoke run ignored | True | True |

## 5. Cumulative regressions

Prior X206/X209/X211/X212 mutations rejected by X218: `56/56`.
Malformed-container probes rejected by X218: `3/3`.

## 6. Findings

- **X218-F1 HIGH (confirmed)** — M01-M04 change backend, threads, wall budget, and grid-parity declarations in both paired runs; X212 accepts all four although the run_id snapshots changed. Remediation: Bind the complete parameters object for each active run_id to the frozen identity-normalized snapshot with type-strict equality.
- **X218-F2 HIGH (confirmed)** — M05 and M08-M11 coherently change displacement/Cb or analytic shape metadata; X212 accepts because it checks internal aliases but not frozen values. Remediation: Bind the complete geometry object, including analytic metadata, to the frozen snapshot.
- **X218-F3 HIGH (confirmed)** — M06 scales wetted area, normalization denominator, and every raw force by 1 percent while preserving C_T; X212 accepts the self-consistent but different physical evidence. Remediation: Bind force summaries and the full ordered raw sample table to the frozen snapshot.
- **X218-F4 MEDIUM (confirmed)** — M07 inserts an unsupported accuracy claim and M12 shifts warmup/completed/requested steps plus all sample timestamps; X212 accepts both. Remediation: Bind stationarity, conservation, reference notes, and sample timestamps to the frozen snapshot; reject unsupported reference claims when C_T_ref is null.
- **X218-F5 MEDIUM (confirmed)** — The X218 companion gate rejects all new mutations, all legal controls remain accepted, and all prior X206/X209/X211/X212 mutations remain rejected. Remediation: Use X218 in strict mode before H5-r2 evidence enters SP1; retain the numeric-only mode solely for isolated diagnostics.

## 7. Verification and limits

X212 false accepts: `12/12`; X218 mutation rejections: `12/12`; X218 legal controls accepted: `7/7`.
Disposition: **REQUEST_CHANGES to X212 before its strict gate is reused in SP1; X218 companion gate is pending independent review**.
No solver steps, remote jobs, field data, high-Re pair, or experimental reference were used. `<3%` versus experiment is not evaluated. Different-model independent review is not run.
