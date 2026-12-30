# X153 — adversarial audit of the X150 wetted-area migration

## Scope and independence

Reviewed commit: `61affcee3cb97842a10d1cc96b3e7d444696ab11`. The audit is read-only, runs no solver, and makes no stationarity or physical-accuracy claim.

The executor shares the same working-tree context as X150; no second-model or human review was performed. Synthetic mutations test the evidence contract only.

## Method and predeclared gates

- Independent area reference: X01 Gauss area **5.99155469152639 m²**; X150 Richardson area **5.99155469119224 m²**; relative difference **5.577e-11**.
- Embedded checks must match the migrated analytic-area ratio within **1.0e-12**.
- `normalization_increase_pct` must be removed or explicitly defined as `100*(S_piDL/S_analytic - 1)`; `ct_area_correction_increase_pct` must equal the WSA-to-analytic correction.
- Per-case `ct_ref` must be finite, positive, and equal to the reference within `1e-12`.

## Results

| case | stale check rel. diff. | field (%) | true correction (%) | field/correction | force rel. err. |
|---|---:|---:|---:|---:|---:|
| L12_uniform | 1.075e-03 | 16.092793244 | 0.107573228 | 149.598497× | 3.290e-16 |
| L12_rest | 1.075e-03 | 16.092793244 | 0.107573228 | 149.598497× | 3.181e-16 |
| L20_uniform | 1.075e-03 | 16.092793244 | 0.107573228 | 149.598497× | 2.880e-16 |
| L20_rest | 1.075e-03 | 16.092793244 | 0.107573228 | 149.598497× | 2.294e-16 |

- X150 `check_evidence`: **True**; `repair_proposal_valid`: **True**.
- Stale embedded checks: **4/4**; maximum relative difference **0.0010745763267357943**.
- Ambiguous normalization field: **4/4**; ratio **149.598497×–149.598497×**.
- Invalid `ct_ref` accepted by `migrate_case`: **3/3**.
- Proposed patch retains a WSA table label for an analytic ratio: **True**.
- Strict gate rejects target cases **4/4**, mutations **12/12**, and accepts repaired controls **4/4**.
- Independent force invariance maximum relative error: **3.290e-16**.

## Severity-ranked findings

- **X153-F1 / major / certain** — Embedded ct_over_cd checks and summary remain on the old WSA ratio after coefficients move to the analytic area. Evidence: max relative difference 0.0010745763267357943 Remediation: Refresh embedded check actual/expected and summary error from the migrated coefficients before emitting evidence.
- **X153-F2 / major / certain** — normalization_increase_pct is 16.092793% while the WSA-to-analytic correction is 0.107573%; the patch also retains a πDL→WSA table label for an analytic ratio. Evidence: field/correction ratio 149.59849672255535 Remediation: Add ct_area_correction_increase_pct and rename or explicitly define the πDL/analytic ratio field; update the table label.
- **X153-F3 / major / certain** — migrate_case accepts mismatched, null, and string per-case ct_ref values and propagates them unchanged. Evidence: 3/3 mutations accepted Remediation: Require a finite positive per-case ct_ref equal to the frozen reference within 1e-12 before migration.
- **X153-F4 / info / certain** — X150 check_evidence returns true and repair_proposal_valid remains true despite F1-F3. Evidence: target_check_evidence_pass=true; strict gate rejects 4/4 target cases Remediation: Extend the gate to validate semantic consistency, not only deterministic equality with regenerated output.

## Reproduction

```bash
PYTHONPATH=$PWD/src:$PWD python3 tools/suboff_accuracy/x153_x150_adversarial_audit.py
PYTHONPATH=$PWD/src:$PWD python3 tools/suboff_accuracy/x153_x150_adversarial_audit.py --check
PYTHONPATH=$PWD/src:$PWD python3 tools/suboff_accuracy/x153_x150_adversarial_audit.py --check-evidence
PYTHONPATH=$PWD/src:$PWD pytest -q tools/suboff_accuracy/x153_test_x150_adversarial_audit.py
```

`--check` intentionally returns rc=1 for the defective X150 evidence; `--check-evidence` returns rc=0 when this audit artifact reproduces.

## Checks not run and overstated claims

- No flow-solver step, new force history, stationarity assessment, or physical C_T comparison.
- No remote compute or GPU job.
- No second-model or human independent review.
- No application of the X150 patch to the production source tree.
- X150's force-invariance claim is supported, but its repair_proposal_valid flag does not cover embedded-check freshness, field semantics, or ct_ref provenance.
- This audit does not establish physical SUBOFF accuracy or engineering usability.

## Disposition

**Request changes** to X150. The force-preserving algebra is reproduced, but the emitted evidence is not semantically self-consistent. Status: pending independent review.
