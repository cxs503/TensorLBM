# X86 adversarial review

## Reviewed artifacts

- `tools/suboff_accuracy/x86_stationarity_contract.py` — SHA-256 `a5f40b8aef6cb0a65503d48e45d95763fba864bbf87b38b1a93030b73ab6cb15`.
- `tools/suboff_accuracy/x86_test_stationarity_contract.py` — SHA-256 `b33dab82e8cb676e897b02cefb4338fd54184124c6ff79be9ebd7e91debf6aa8`.
- `docs/suboff_accuracy/X86_prereg.json` — SHA-256 `a9ea7387e8817f815ce6c676534a8b54a2178ec366246a78a727e6add16c7fd9`.
- `docs/suboff_accuracy/X86_stationarity_contract.json` — SHA-256 `41edc05db1f11cef72ebd4c841a47998d88765b9f3f0f7ac7b286a7f2cf8198c`.
- `docs/suboff_accuracy/X86_stationarity_contract.md` — SHA-256 `eb9e9b5d7e4d460bbc49a5186ffbbafc23c89a075cfa5545093f825780ad03fc`.
- `docs/suboff_accuracy/X86_verification.json` — SHA-256 `57398eac51e2fa0e9aefb8b493266a1cdd2e68493e7bd13345eaceac50a6f792`.

## Independence limitations

- The implementation, audit execution, and this review are same-agent work; this is not an external or second-model review.
- X59 and X86 share the frozen protocol interpretation and the Student-t quantile implementation. Agreement validates contract behavior, not an external statistical standard.
- The archived comparison is bound to the source hashes in the evidence JSON and must be rerun for other revisions.

## Scope and checks performed

| check | command | exit | passed | failed | skipped |
|---|---|---:|---:|---:|---:|
| x86_pytest | `PYTHONPATH=$PWD/src:$PWD pytest -q tools/suboff_accuracy/x86_test_stationarity_contract.py` | 0 | 58 | 0 | 0 |
| combined_x59_x86_pytest | `PYTHONPATH=$PWD/src:$PWD pytest -q tools/suboff_accuracy/x59_test_stationarity_gate.py tools/suboff_accuracy/x86_test_stationarity_contract.py` | 0 | 111 | 0 | 0 |
| x86_selftest | `PYTHONPATH=$PWD/src:$PWD python3 tools/suboff_accuracy/x86_stationarity_contract.py --selftest` | 0 | n/a | 0 | 0 |
| x86_evidence_check | `PYTHONPATH=$PWD/src:$PWD python3 tools/suboff_accuracy/x86_stationarity_contract.py --check` | 0 | n/a | 0 | 0 |
| git_diff_check | `git diff --check` | 0 | n/a | 0 | 0 |

Strict site-information scans: **7/7** clean.

## Severity-ranked findings

### X86-F1 — high: Protocol overrides can pass while protocol-named boolean fields still report true

- Likelihood: high when callers expose or forward the optional parameters.
- Affected scope: any downstream consumer of the protocol-named boolean fields.
- Evidence: 2 complete blocks and 200% trend yield X59 stationary=true when min_blocks and thresholds are weakened; item2 still reports the frozen 2%/1% contract as true.
- Remediation: Reject non-default protocol parameters in any frozen-protocol gate, or rename and bind every output field to the actual thresholds.

### X86-F2 — high: Boolean and numeric-string C_T series are coerced and reported stationary

- Likelihood: medium for untyped JSON, CSV, or configuration ingestion.
- Affected scope: any C_T series loaded from an external text or object source.
- Evidence: X59 accepts 12 boolean samples and 12 numeric-string samples as stationary; both are non-real C_T evidence.
- Remediation: Require a one-dimensional real numeric dtype and reject booleans, strings, complex values, masked values, and non-finite samples before conversion.

### X86-F3 — medium: Absolute block-count tolerance can invent an eighth complete FTT block

- Likelihood: low; requires an FTT within the absolute tolerance of a block boundary.
- Affected scope: near-boundary FTT values only, but the effect changes the frozen 8-block gate.
- Evidence: For FTT=10.0000000000001 and 80 post-warm-up samples, exact decimal floor is 7; X59 reports 8 and stationary=true.
- Remediation: Use an exact decimal or rational boundary rule and disclose the discrete mapping; do not use an absolute tolerance that can change the block count.

### Reproduction summary

| finding | case | X59 stationary | X59 complete blocks | X86 result |
|---|---|---:|---:|---|
| X86-F1 | weakened_protocol_2blocks_trend200 | True | 2 | rejected:StationarityContractError |
| X86-F2 | boolean_ct_series | True | 10 | rejected:StationarityContractError |
| X86-F2 | numeric_string_ct_series | True | 10 | rejected:StationarityContractError |
| X86-F3 | near_integer_ftt_80_samples | True | 8 | not_stationary |

Baseline: X59 **13/13**, X86 **13/13**, classification agreements **13/13**.
Invalid calls: X86 rejected **18/18** with **0** false accepts.
Archived series: X59/X86 **4/4**, X86/X46 **4/4**.

## Full-suite limitation

The explicit all-SUBOFF test glob was attempted and hit the 120 s command limit after printing one failure; no final pytest summary was produced. A separate `-x` rerun stopped at `tools/suboff_accuracy/chh8_test_recompute.py::test_production_fast_path_has_two_direct_mm_and_no_dispatch` with 8 passed and 1 failed. The inspected production source has no worktree diff, so this is outside the X86 change set. Targeted X59+X86 regression remains 111 passed.

## Checks not run

- No flow-solver step, field solution, physical C_T accuracy, grid-convergence study, or experimental comparison.
- No remote compute or GPU job.
- No independent external statistical review.

## Overstated claims and limits

- The 13-case baseline does not prove correctness for every input; the counterexamples demonstrate concrete gaps outside that corpus.
- The near-boundary finding is low-likelihood and does not show that ordinary archived runs are affected.
- X86 stationarity is not a positivity or physical-validity gate; constant zero and negative series remain mathematically stationary by design.
- The decimal boundary rule is a fail-closed interpretation of the supplied value, not a new experimental convention.

## Disposition

**Request changes to X59 before production use as a frozen-protocol gate.** X86 is a scoped fail-closed auditor and does not modify X59. Independent review remains pending; the executor does not self-approve.
