# X137 — adversarial audit of X126 evidence gates

## Result

- X126 baseline replayed: **28/28** run units, **633** fields, **14/14** evidence mutations, **10/10** numeric probes.
- New predeclared mutations: X126 false accepts **28/32**; X137 strict rejections **32/32**.
- Legal controls: X137 strict accepts **8/8**.

## Severity-ranked findings

### X137-F1 — high_blocking — X126 strict bundle gate ignores the bundled solver tool and test

Evidence mutations: `A01, A02, A14`.

Remediation: Bind tool and test bytes to the reviewed source hashes.

### X137-F2 — high_blocking — X126 gates ignore material verification metadata

Evidence mutations: `A03, A04, A05, A06, A07, A08, A09, A10, A11, A12, A13, B01, B02, B03, B04, B05, B06, B07, B08, B09, B10, B11, B12, B13`.

Remediation: Compare the complete canonical verification artifact, not selected fields.

### X137-F3 — high_blocking — X126 check_evidence does not bind preregistration content

Evidence mutations: `B14`.

Remediation: Include the preregistration artifact in the evidence bundle and compare it exactly.

### X137-F4 — medium — Core JSON, Markdown, summary and duplicate-key controls remain effective

Evidence mutations: `A15, A16, A17, A18`.

Remediation: Preserve these checks in the replacement gate.

## Mutation table

| id | gate | target accepted | X137 accepted | description |
|---|---|---:|---:|---|
| A01 | X126.strict_check_bundle | True | False | X124 bundle tool appended with a comment |
| A02 | X126.strict_check_bundle | True | False | X124 bundle test appended with a comment |
| A03 | X126.strict_check_bundle | True | False | X124 verification pytest command forged |
| A04 | X126.strict_check_bundle | True | False | X124 verification pytest passed count 39 -> 40 |
| A05 | X126.strict_check_bundle | True | False | X124 verification gains a failing regression record |
| A06 | X126.strict_check_bundle | True | False | X124 verification timestamp replaced |
| A07 | X126.strict_check_bundle | True | False | X124 verification gains nonzero remote resource use |
| A08 | X126.strict_check_bundle | True | False | X124 independence limitations erased |
| A09 | X126.strict_check_bundle | True | False | X124 checks-not-run list erased |
| A10 | X126.strict_check_bundle | True | False | X124 disposition changed to approved |
| A11 | X126.strict_check_bundle | True | False | X124 tool-check command forged |
| A12 | X126.strict_check_bundle | True | False | X124 site-gate invocation forged |
| A13 | X126.strict_check_bundle | True | False | X124 verification gains an unvalidated key |
| A14 | X126.strict_check_bundle | True | False | X124 bundle tool and test contents swapped |
| A15 | X126.strict_check_bundle | False | False | X124 main JSON gains an extra key |
| A16 | X126.strict_check_bundle | False | False | X124 Markdown appended with a marker |
| A17 | X126.strict_check_bundle | False | False | X124 verification summary run count 28 -> 27 |
| A18 | X126.strict_check_bundle | False | False | X124 main JSON duplicates its schema key |
| B01 | X126.check_evidence | True | False | X126 verification regression passed 100 -> 0 |
| B02 | X126.check_evidence | True | False | X126 verification regression command forged |
| B03 | X126.check_evidence | True | False | X126 verification timestamp replaced |
| B04 | X126.check_evidence | True | False | X126 verification remote resource use 0 -> 1 |
| B05 | X126.check_evidence | True | False | X126 independence limitations erased |
| B06 | X126.check_evidence | True | False | X126 checks-not-run list erased |
| B07 | X126.check_evidence | True | False | X126 progress-report readback flag true -> false |
| B08 | X126.check_evidence | True | False | X126 verification pytest command forged |
| B09 | X126.check_evidence | True | False | X126 verification pytest passed 61 -> 40 |
| B10 | X126.check_evidence | True | False | X126 disposition changed to approved |
| B11 | X126.check_evidence | True | False | X126 verification gains an unvalidated key |
| B12 | X126.check_evidence | True | False | X126 site-gate invocation forged |
| B13 | X126.check_evidence | True | False | X126 tool-check command forged |
| B14 | X126.check_evidence | True | False | X126 preregistration hypothesis replaced |

## Interpretation and limits

The current X126 numerical conclusions remain reproduced: 28/28 archived run units, 14/14 original evidence mutations, and 10/10 numeric probes. The defects are latent evidence-integrity failures: a coherently altered tool, test, verification metadata, resource account, independence statement, report receipt, or preregistration can pass the X126 gates even though the main numerical payload is unchanged.

No solver step, remote job, grid-convergence study, or experimental accuracy comparison was performed. The audit does not establish that any existing archived datum was fabricated.

## Disposition

**REQUEST_CHANGES** to X126 before its gates are used as production evidence validators. Status: **待独立复核**.
