# X88 - X82 uncertainty-evidence contract audit

## Scope and method

- Reviewed commit `d3f68523c5e3bf26ff8f7221a66bc962ebb64ecb` and the real X82 generator, X56 source artifact, X82 JSON evidence, and Markdown report.
- Replayed the X82 build/check path and applied 14 predeclared single-defect mutations to isolated copies.
- Independently validated source identity, exact group design, CI/rank identities, hypothesis semantics, scope, duplicate keys, and report regeneration.
- No solver step or remote job was run. This is a contract audit, not a physical C_T validation.

## Baseline reproduction

- X82 check pass: **True**; X88 strict validation: **True**.
- Elasticity rows: **126/126**; bootstrap groups: **36/36**.
- Maximum elasticity relative difference: **0.000e+00**.
- Maximum raw-history relative difference: **4.621e-16**.

## Mutation results

| ID | Mutation | X82 pass | X88 reject |
|---|---|---:|---:|
| M01_published_elasticity_drift | published elasticity drift makes reproduction fail | True | True |
| M02_design_run_count | design run_count contradicts the 100 real runs | True | True |
| M03_run_tag_identity | run.tag disagrees with its dictionary identity | True | True |
| M04_u_in_metadata | u_in variant metadata drifts while its tag is unchanged | True | True |
| M05_normalization_metadata | C_T normalization provenance is replaced | True | True |
| M06_stationarity_scope | all source runs claim stationary while scope says otherwise | True | True |
| M07_duplicate_missing_group | one expected group is replaced by a duplicate | True | True |
| M08_positive_u_in | u_in point elasticity is positive but H3 still passes | True | True |
| M09_ci_flag_inconsistent | CI zero-crossing flag contradicts its bounds | True | True |
| M10_top1_inconsistent | top-1 probability contradicts rank_probabilities[0] | True | True |
| M11_rank_sum_inconsistent | rank probabilities sum to 0.99 but H2 still passes | True | True |
| M12_scope_overclaim | scope claims a valid C_T without solver evidence | False | True |
| M13_duplicate_json_key | duplicate schema key is ambiguous to strict consumers | True | True |
| M14_markdown_tamper | Markdown report is altered without changing JSON | True | True |

## Reproduction

- `PYTHONPATH=$PWD python3 tools/suboff_accuracy/x88_x82_contract_audit.py --check`
- `PYTHONPATH=$PWD/src:$PWD pytest -q tools/suboff_accuracy/x82_test_uncertainty_sensitivity.py tools/suboff_accuracy/x88_test_x82_contract_audit.py`

## Severity-ranked findings

- **HIGH X88-F1** — X82 --check can pass with reproduction.pass=false. M01 regenerates a stable evidence payload whose reproduction fails; X82 check_evidence returns pass=true. Remediation: Require reproduction.pass and raw_history_pass in the evidence gate.
- **HIGH X88-F2** — X82 does not enforce source identity or physical-scope metadata. M02-M06 preserve X82 pass=true after design, tag, inflow, normalization, or stationarity metadata drift. Remediation: Pin the reviewed source hash and validate design/run/normalization/stationarity semantics.
- **HIGH X88-F3** — X82 hypothesis summaries trust inconsistent derived fields and group multiplicity. M07-M11 preserve relevant X82 hypothesis passes despite duplicate groups, positive u_in, or inconsistent CI/rank fields. Remediation: Validate the exact 36-group key set, CI/rank identities, and the predicted negative u_in sign.
- **MEDIUM X88-F4** — X82 --check does not bind the Markdown report or reject duplicate JSON keys. M13-M14 preserve X82 pass=true; the strict loader/report comparator rejects both. Remediation: Use duplicate-key-rejecting JSON parsing and compare the regenerated Markdown byte-for-byte.

## Overstated claims

- X82 `--check` is an integrity comparator, not a fail-closed acceptance gate: reproduction failure can still return `pass=true`.
- The recorded source hash is not pinned to the reviewed X56 artifact, and run/normalization/stationarity metadata are not enforced.
- H3's negative-u_in prediction is not enforced; stable positive point estimates satisfy the implemented sign-stability check.
- The Markdown report is not bound by `--check`, and duplicate JSON keys are silently resolved by the standard parser.

## Decision and limits

- X82 false-pass classes: **13/14**.
- X88 rejections: **14/14**; unexpected crashes: **0**.
- Disposition: Request changes before X82 is used as a standalone fail-closed evidence gate; approve with notes as a diagnostic bootstrap generator. X88 pending independent review.
- Checks not run: no solver, force, stationarity, convergence, experimental-accuracy, remote, GPU, primary-source, or full-repository validation.
- Independence limitation: same executor and working-tree context; no second model or external reviewer repeated the audit.

Status: pending independent review.
