# X222 residual metadata and provenance audit of the X218 snapshot gate

Generated: 2026-12-30T17:50:38.212357+00:00

**Status: pending independent review. No engineering-acceptance claim.**

## 1. Reviewed artifacts and scope

Reviewed X218 commit: `09ab501ae7c3d7fad92f8aa8a5fc86c407135910`.
X218 source SHA256: `33a6f629afd834bb3e2997e95dfb559baacbd7ff32236e92b36ef388747c25e6`; artifact SHA256: `4079151e6fb75ee68116ea8b9506eb609d13eebe01c19da4a37e85fd2e220527`.
The audit executes frozen X218 unchanged on the identity-normalized H5-r2 control, applies 12 predeclared single-concept metadata/provenance mutations and 4 malformed metadata probes, replays 68 prior mutations, and checks 7 legal controls. No solver steps or remote jobs are used.

## 2. Independent reconstruction

Independent raw-snapshot rebuild mismatches: `0` across `90` field comparisons.
X218 expected-object aliasing: `True`; X218 reported mismatches: `0`.
The independent check does not call X218's equality helper or X209's normalization helper; it rebuilds the two documented identity normalizations from raw snapshot records and compares separate type-tagged SHA-256 tokens.

## 3. Residual mutation matrix

| ID | Single-concept mutation | X218 accepted | X222 accepted | X222 additional reasons | Probe |
|---|---|:---:|:---:|---|---|
| R01 | both L60 runs gain a top-level engineering_acceptance PASS claim | True | False | sah5r2_re1e3_L060_bfl:metadata_unexpected_top_level:engineering_acceptance, sah5r2_re1e3_L060_stair:metadata_unexpected_top_level:engineering_acceptance | `{"engineering_acceptance": "PASS"}` |
| R02 | both L60 runs gain a top-level C_T_ref experimental value | True | False | sah5r2_re1e3_L060_bfl:metadata_unexpected_top_level:C_T_ref, sah5r2_re1e3_L060_stair:metadata_unexpected_top_level:C_T_ref | `{"C_T_ref": 0.003142}` |
| R03 | both L60 performance objects gain a nested engineering_acceptance PASS claim | True | False | sah5r2_re1e3_L060_bfl:metadata_performance_schema, sah5r2_re1e3_L060_stair:metadata_performance_schema | `{"performance.engineering_acceptance": "PASS"}` |
| R04 | both L60 environment backend SHA256 values are forged | True | False | sah5r2_re1e3_L060_bfl:metadata_environment_snapshot_mismatch, sah5r2_re1e3_L060_stair:metadata_environment_snapshot_mismatch | `{"environment.backend_sha256": "forged"}` |
| R05 | both L60 environment NumPy versions are replaced by 0.0.0 | True | False | sah5r2_re1e3_L060_bfl:metadata_environment_snapshot_mismatch, sah5r2_re1e3_L060_stair:metadata_environment_snapshot_mismatch | `{"environment.numpy_version": "0.0.0"}` |
| R06 | both L60 environment Torch versions are replaced by a forged string | True | False | sah5r2_re1e3_L060_bfl:metadata_environment_snapshot_mismatch, sah5r2_re1e3_L060_stair:metadata_environment_snapshot_mismatch | `{"environment.torch_version": "forged"}` |
| R07 | both L60 environment objects are removed | True | False | sah5r2_re1e3_L060_bfl:metadata_environment_schema, sah5r2_re1e3_L060_bfl:metadata_environment_snapshot_mismatch, sah5r2_re1e3_L060_bfl:metadata_missing_top_level:environment, sah5r2_re1e3_L060_stair:metadata_environment_schema, sah5r2_re1e3_L060_stair:metadata_environment_snapshot_mismatch, sah5r2_re1e3_L060_stair:metadata_missing_top_level:environment | `{"environment_present": false}` |
| R08 | both L60 performance cell_steps values are replaced by 1 | True | False | sah5r2_re1e3_L060_bfl:metadata_performance_cell_steps_snapshot_mismatch, sah5r2_re1e3_L060_stair:metadata_performance_cell_steps_snapshot_mismatch | `{"performance.cell_steps": 1}` |
| R09 | both L60 performance wall_seconds values are replaced by NaN | True | False | sah5r2_re1e3_L060_bfl:metadata_performance_wall_seconds_schema, sah5r2_re1e3_L060_stair:metadata_performance_wall_seconds_schema | `{"performance.wall_seconds": "NaN"}` |
| R10 | both L60 created_utc values are replaced by NaN | True | False | sah5r2_re1e3_L060_bfl:metadata_created_utc_schema, sah5r2_re1e3_L060_stair:metadata_created_utc_schema | `{"created_utc": "NaN"}` |
| R11 | both L60 created_utc values are replaced by null | True | False | sah5r2_re1e3_L060_bfl:metadata_created_utc_schema, sah5r2_re1e3_L060_stair:metadata_created_utc_schema | `{"created_utc": null}` |
| R12 | both L60 audit_note values are replaced by a verdict object | True | False | sah5r2_re1e3_L060_bfl:metadata_audit_note_schema, sah5r2_re1e3_L060_stair:metadata_audit_note_schema | `{"audit_note": {"verdict": "PASS"}}` |

## 4. Malformed metadata probes

| ID | Probe | X218 accepted | X222 accepted | X222 reasons |
|---|---|:---:|:---:|---|
| R13 | L60 BFL environment container set to null | True | False | sah5r2_re1e3_L060_bfl:metadata_environment_schema, sah5r2_re1e3_L060_bfl:metadata_environment_snapshot_mismatch |
| R14 | L60 BFL performance container set to null | True | False | sah5r2_re1e3_L060_bfl:metadata_performance_schema |
| R15 | L60 BFL created_utc set to a list | True | False | sah5r2_re1e3_L060_bfl:metadata_created_utc_schema |
| R16 | L60 BFL audit_note set to a list | True | False | sah5r2_re1e3_L060_bfl:metadata_audit_note_schema |

## 5. Legal controls and cumulative regression

X222 legal controls accepted: `7/7`.
X222 cumulative mutation rejections: `80/80`.
X222 malformed metadata rejections: `4/4`.

## 6. Severity-ranked findings

- **X222-F1 HIGH (confirmed)** — R01-R03 add structured PASS or experimental-reference claims outside X218's bound fields; X218 accepts 3/3. Remediation: Allowlist top-level and performance keys; reject unknown claim-bearing keys while retaining the documented harmless audit_note control.
- **X222-F2 HIGH (confirmed)** — R04-R07 forge backend SHA256, library versions, or remove environment metadata; X218 accepts 4/4. Remediation: Require the environment schema and bind the complete active-run environment object to the frozen snapshot.
- **X222-F3 MEDIUM (confirmed)** — R08 changes cell_steps to 1 and R09 writes NaN wall time; X218 accepts 2/2. Remediation: Bind cell_steps, require finite positive performance values, and reject non-finite JSON numbers in metadata.
- **X222-F4 MEDIUM (confirmed)** — R10-R12 replace created_utc with NaN/null or audit_note with an object; X218 accepts 3/3. Remediation: Validate timezone-aware ISO timestamps and string audit notes; fail closed on malformed metadata containers.
- **X222-F5 MEDIUM (confirmed)** — X218 builds expected_by_id from the same normalized objects and then compares those objects to themselves; all 6/6 expected entries are aliased. Its reported zero mismatches is therefore tautological. Remediation: Rebuild expected records independently from the raw snapshot and compare with a separate type-tagged canonical hash implementation.
- **X222-F6 MEDIUM (confirmed)** — X222 rejects all 12 new mutations, all 4 malformed metadata probes, and all 68 prior X218/X212/X211/X209/X206 mutations while accepting 7/7 legal controls. Remediation: Use X222 in strict mode before H5-r2 evidence enters the error budget; retain numeric-only mode solely for isolated diagnostics.

## 7. Overstated claims and checks not run

- Overstated: X218's independent canonical check is a same-object self-comparison, not an independent reconstruction.
- Overstated: X218's strict binding covers selected scientific fields but not the complete run metadata/provenance envelope.
- Not run: different-model independent review
- Not run: physical solver replay
- Not run: field/grid-convergence replay
- Not run: high-Re stair/BFL pair
- Not run: experimental C_T accuracy and engineering acceptance
- Not run: filesystem, concurrency, retry, permission, and rollback tests
- Not run: full-repository test suite

## 8. Reproduction and disposition

Reproduction: `PYTHONPATH=$PWD/src:$PWD python3 tools/suboff_accuracy/x222_x218_metadata_audit.py --check`.
Disposition: **REQUEST_CHANGES to X218 before its strict gate is reused; X222 companion gate is pending independent review**.
No physical C_T accuracy, grid convergence, high-Re pair, or engineering acceptance is evaluated. `<3%` versus experiment is not evaluated.
