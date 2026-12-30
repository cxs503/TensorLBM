DONE — implementation complete, pending independent verification — X183 residual gate rejects 14/14

# theme-adapp-1230-1653-91: X183 L=120 confirmation evidence gate residual audit

## 1. Case

The audited object is the strict evidence gate for the L=120 sharded-AD confirmation-path ledger. The ledger serves the SUBOFF geometry-optimization confirmation chain; this audit does not solve drag and does not claim physical C_T accuracy.

| parameter | value |
|---|---:|
| raw L=120 records | 20 |
| groups | 15 |
| cross-validation detail rows | 45 |
| memory caps per rank (GiB) | 6.0, 8.0, 12.0 |
| minimum confirmation window | 20 |

Geometry Cb/L/B verification is not applicable: no new geometry or flow field is created.

## 2. Method

1. Load the merged X183 checker and independently mutate its corrected artifact.
2. Run the same 14 single-concept mutations through the X183 checker and the cumulative gate.
3. Require unique group/cap rows, exact semantic-container schemas, bound all cross-validation detail rows, strict integer/boolean types in evidence and config, bound audit metadata, and removal of stale derived fields.
4. Use a strict JSON loader that rejects duplicate object keys and non-finite numbers.
5. Check six legal controls for ordering and non-semantic top-level metadata.

## 3. Results

| suite | predeclared | observed |
|---|---:|---:|
| X183 false accepts / cumulative rejections | 14 | 14 / 14 |
| legal controls accepted | 6 | 6 |
| ambiguous/non-finite JSON rejected | 4 | 4 |

### Severity-ranked findings

- **high F1 — Duplicate and non-object group rows are silently ignored**. Evidence: duplicate_group_row, nonobject_group_row. The artifact can claim 15 groups while carrying extra unbound rows.
- **high F2 — Duplicate cap rows are silently overwritten**. Evidence: duplicate_cap_row. A later duplicate can hide a contradictory recommendation row.
- **high F3 — Cross-validation detail rows and tolerance are not bound**. Evidence: cross_validation_value, cross_validation_flag, cross_validation_identity, cross_validation_details_removed, cross_validation_tolerance. All 45 detail rows can be false or absent while the summary still passes.
- **high F4 — Stale derived claims and audit hashes are accepted**. Evidence: stale_verdict, stale_comparison, audited_tool_hash. A corrected artifact can retain contradictory old claims or unbound provenance.
- **medium F5 — Boolean and floating-point aliases pass integer fields**. Evidence: boolean_wmax_alias, float_window_alias. Type-confused evidence can satisfy numeric comparisons through Python equality.
- **medium F6 — Unbound approval claims can be added to semantic containers**. Evidence: unbound_approval_claim. The checker accepts an engineering_approved flag that no contract defines.

### Recorded verification

- new pytest: 48 passed, rc=0.
- related pytest: 44 passed, rc=0.
- canonical CLI check: rc=0.
- original X183 artifact CLI check: rc=1.

## 4. Figure

No field cloud or comparison curve is applicable: this is a scalar evidence-integrity audit, not a new flow-field or drag computation. The decision tables above are the result summary.

## 5. Notes and limitations

- The sanitized canonical artifact removes `verdict` and `comparison_with_original`, which were inherited from the old tool and contradicted the corrected null recommendations.
- The cumulative gate allows ordering changes and extra top-level reviewer metadata, but rejects duplicate semantic rows and unbound fields inside evidence containers.
- No new L=120 solver run, physical C_T assessment, or cross-model review was performed.
- This audit does not qualify the small-L-to-L=120 RSS extrapolation model.

## 6. Error judgement

| quantity | reference / contract | result | judgement |
|---|---|---:|---|
| 14 semantic mutations | X183 must not false-accept | 14/14 false accepts | defect reproduced |
| cumulative mutation gate | reject all 14 | 14/14 | contract met |
| legal controls | accept all 6 | 6/6 | contract met |
| strict JSON cases | reject all 4 | 4/4 | contract met |

**Is the error <3%?** Not applicable: there is no physical drag reference in this audit. The result is a discrete evidence-contract defect count, not a percentage-accuracy claim.

## 7. Reproduction

```bash
PYTHONPATH=src python3 tools/theme-adapp-1230-1653-91_x183_residual_audit.py --audit
PYTHONPATH=src python3 -m pytest tests/test_theme-adapp-1230-1653-91_x183_residual_audit.py -q
PYTHONPATH=src python3 -m pytest tests/test_theme-adapp-1230-1152-52_l120_confirmation_audit.py -q
```

Recorded command exit codes and test counts are in `verification.json`; raw pytest output is in `pytest.txt`.

Status: implementation complete, pending independent verification.
