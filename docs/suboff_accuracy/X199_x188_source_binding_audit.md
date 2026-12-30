# X199 — adversarial source-binding audit of the X188 OpenFOAM-12 band gate

## Scope and method

This is a static evidence-contract audit. No solver was run and no physical accuracy verdict is inferred. Twelve predeclared single-concept source mutations were applied to temporary copies; X188 rebuilt its corrected artifact from each mutated source and was asked to validate it. X199 then applied frozen source hashes, record-level provenance checks, and an independent X188 rebuild comparison.

## Results

- X188 false accepts: **12/12**.
- X199 strict rejections: **12/12**.
- Expected semantic codes present: **12/12**.
- Canonical corrected artifact accepted: **True**.
- Legal controls accepted: **4/4**.
- Independent recomputation maximum absolute difference: **0.000e+00**.

| Mutation | X188 accepted | X199 accepted | X199 codes |
|---|---:|---:|---|
| S1 source repository rebound on top-level and all records | True | False | FROZEN_FILE_HASH_MISMATCH, RECORD_SOURCE_REPO_REBOUND, SOURCE_REPO_REBOUND |
| S2 source commit rebound on top-level and all records | True | False | FROZEN_FILE_HASH_MISMATCH, RECORD_SOURCE_COMMIT_REBOUND, SOURCE_COMMIT_REBOUND |
| S3 one record source path rebound | True | False | FROZEN_FILE_HASH_MISMATCH, SOURCE_PATH_REBOUND |
| S4 one record source table rebound | True | False | FROZEN_FILE_HASH_MISMATCH, SOURCE_TABLE_REBOUND |
| S5 one record source line rebound | True | False | FROZEN_FILE_HASH_MISMATCH, SOURCE_LINE_REBOUND |
| S6 one record source size rebound | True | False | FROZEN_FILE_HASH_MISMATCH, SOURCE_SIZE_REBOUND |
| S7 one record id rebound | True | False | FROZEN_FILE_HASH_MISMATCH, RECORD_ID_REBOUND |
| S8 one raw grid label rebound | True | False | FROZEN_FILE_HASH_MISMATCH, RAW_LABEL_REBOUND |
| S9 one source excerpt rebound with refreshed digest | True | False | FROZEN_FILE_HASH_MISMATCH, SOURCE_EXCERPT_REBOUND |
| S10 one conditions excerpt rebound with refreshed digest | True | False | CONDITIONS_EXCERPT_REBOUND, FROZEN_FILE_HASH_MISMATCH |
| S11 standalone force-conversion declaration rebound | True | False | FORCE_CONVERSION_REBOUND, FROZEN_FILE_HASH_MISMATCH |
| S12 H2 normalization declaration rebound | True | False | FROZEN_FILE_HASH_MISMATCH, H2_NORMALIZATION_REBOUND |

## Findings

- **HIGH X199-F1 — Current-source rebinding is accepted after corrected-artifact regeneration.** 12/12 predeclared source-semantic mutations were accepted by X188 validate_corrected. A replaced reference-band source can enter SP1 without changing the corrected artifact schema.
- **HIGH X199-F2 — Record provenance and excerpt identities are not frozen.** Repository, commit, path, table, line, size, record id, raw labels, excerpts, and force-conversion declarations were independently rebound. The corrected artifact can carry self-consistent but unauthenticated provenance.
- **MEDIUM X199-F3 — H2 normalization declaration is not frozen.** The H2 ct_normalization string was rebound and accepted after regeneration. A non-canonical normalization label can be propagated into the comparison table.
- **INFO X199-F4 — Frozen-source strict wrapper rejects all mutations and accepts legal controls.** X199 strict gate rejected 12/12 mutations and accepted the canonical artifact plus 4/4 controls. Provides a fail-closed companion gate without modifying X188.

## Limitations and disposition

- Same repository and same executor; no second model has reviewed this audit.
- The external source tree is unavailable; source authenticity is enforced by frozen repository hashes, not by refetching the external source.
- Source rebinding was exercised through X188 path constants and temporary source copies; no existing repository file was modified.
- No solver was run; no physical C_T accuracy or engineering acceptance is claimed.
- The strict wrapper is a companion gate; X188 and its artifacts are left unchanged.

Disposition: **request changes to X188 before its corrected artifact is treated as source-bound SP1 evidence**.
