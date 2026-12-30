# X165 — adversarial audit of the X137 self-evidence gate

## Result

- X137 baseline replayed: **28/28** run units, **633** fields, **32/32** strict rejections, **8/8** legal controls.
- New predeclared mutations: X137 false accepts **12/18**; X165 strict rejections **18/18**.
- Legal controls: X137 accepts **6/6**; X165 strict accepts **6/6**.

## Severity-ranked findings

### X165-F1 — high_blocking — X137 accepts preregistration semantic drift when the source hash is refreshed

Evidence mutations: `M01, M02, M03, M04, M05, M06, M07, M08`.

Remediation: Compare the complete canonical preregistration artifact, not only lane/kind/target.

### X165-F2 — high_blocking — X137 accepts tool and test source-hash rebinding

Evidence mutations: `M09, M10`.

Remediation: Bind candidate tool and test bytes to independently trusted source hashes.

### X165-F3 — high_blocking — X137 does not bind reviewed commit metadata to Git objects or target source bytes

Evidence mutations: `M11, M12`.

Remediation: Verify commit existence, ancestry, and target tool/test bytes with Git.

### X165-F4 — medium — Core verification, JSON, Markdown, duplicate-key, and lane controls remain effective

Evidence mutations: `M13, M14, M15, M16, M17, M18`.

Remediation: Preserve these checks in the replacement self-bundle gate.

### X165-F5 — medium — The reviewed head predates the X137 tool and cannot bind the audit itself

Evidence: `reviewed_head_contains_x137_tool=false`.

Remediation: Use independent source hashes for self-binding; retain reviewed_head only as target ancestry metadata.

## Mutation table

| id | class | X137 accepted | X165 accepted | description |
|---|---|---:|---:|---|
| M01 | prereg_semantics | True | False | prereg hypothesis replaced |
| M02 | prereg_semantics | True | False | prereg predicted_sign replaced |
| M03 | prereg_semantics | True | False | prereg predicted_magnitude replaced |
| M04 | prereg_semantics | True | False | prereg distinguishing_experiment replaced |
| M05 | prereg_semantics | True | False | prereg falsification_condition replaced |
| M06 | prereg_semantics | True | False | prereg planned_runs replaced |
| M07 | prereg_semantics | True | False | prereg created_at replaced |
| M08 | prereg_semantics | True | False | prereg gains an unvalidated key |
| M09 | source_hash_rebinding | True | False | tool appended with a comment and source hash refreshed |
| M10 | source_hash_rebinding | True | False | test appended with a comment and source hash refreshed |
| M11 | commit_binding | True | False | reviewed_target_commit constant replaced |
| M12 | commit_binding | True | False | reviewed_head constant replaced |
| M13 | core_control | False | False | verification pytest passed count changed |
| M14 | core_control | False | False | verification gains an extra key |
| M15 | core_control | False | False | main JSON gains an extra key |
| M16 | core_control | False | False | Markdown appended with a marker |
| M17 | core_control | False | False | main JSON duplicates its schema key |
| M18 | core_control | False | False | prereg lane changed with source hash refreshed |

## Interpretation and limits

The X137 numerical conclusions remain reproduced. The defects are latent self-evidence failures: preregistration semantics, tool/test bytes, or reviewed-commit metadata can be changed together with the recorded source hash and still pass X137 check_evidence. The strict gate binds complete canonical artifacts, exact source bytes, and Git objects.

No solver step, remote job, grid-convergence study, or experimental accuracy comparison was performed. The audit does not establish that any existing archived datum was fabricated.

## Disposition

**REQUEST_CHANGES** to the X137 self-evidence gate before it is used as a production evidence validator. Status: **待独立复核**.
