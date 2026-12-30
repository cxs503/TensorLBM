# X242 — X239 companion-Markdown binding audit

## Case and contract

X82 summarizes 100 archived X56 runs into 126 elasticity rows and 36 groups. X88 can validate both the JSON evidence and its companion Markdown. X239 adds exact JSON type checks but calls X88 with `md_path=None` and exposes no report-path argument. The audited contract is bundle binding: the report must be the exact regeneration of the canonical JSON evidence.

## Method

- Rebuild canonical X82 evidence and Markdown with the real generator.
- Keep JSON canonical and apply twelve predeclared single-concept Markdown mutations.
- Replay X239 without a report path, X88 with an explicit report path, and X242 with explicit exact-report binding.
- Accept canonical JSON plus six legal JSON serialization controls with the canonical report.
- Replay all twelve X239 JSON type mutations through X242 to confirm the composed gate is cumulative.
- No solver step or remote job is used; no physical C_T is claimed.

## Results

| metric | result |
|---|---:|
| X239 report-mutation false accepts | 12/12 |
| X88 with explicit Markdown rejections | 12/12 |
| X242 strict rejections | 12/12 |
| unexpected crashes | 0 |
| legal controls accepted | 7/7 |
| X239 type mutations rejected by X242 | 12/12 |
| saved target Markdown matches regeneration | True |

## Mutation matrix

| ID | mutation | X239 accepted | X88+MD rejected | X242 rejected |
|---|---|---:|---:|---:|
| M01_rows_reproduced | reproduction row count 126/126 -> 125/126 | True | True | True |
| M02_elasticity_error | maximum elasticity relative difference 0.000e+00 -> 1.000e-03 | True | True | True |
| M03_raw_history_error | raw-history relative difference 4.621e-16 -> 9.999e-13 | True | True | True |
| M04_h1_result | H1 exact reproduction yes -> no | True | True | True |
| M05_h4_result | H4 zero-crossing result no -> yes | True | True | True |
| M06_eps_median | eps median absolute elasticity 2.16107 -> 9.99999 | True | True | True |
| M07_u_in_rank | u_in mean rank 2 -> 1 | True | True | True |
| M08_replayed_runs | replayed archived runs 100 -> 99 | True | True | True |
| M09_nonstationary_runs | non-stationary runs 100 -> 0 | True | True | True |
| M10_replicates | bootstrap replicates 2000 -> 20 | True | True | True |
| M11_uncertainty_scope | temporal-only uncertainty -> physical uncertainty claim | True | True | True |
| M12_acceptance_status | pending independent review -> engineering accepted | True | True | True |

## Legal controls

| control | X242 accepted |
|---|---:|
| canonical | True |
| indent_2 | True |
| sorted_compact | True |
| ascii_escaped | True |
| extra_newlines | True |
| crlf | True |
| reversed_top_level_keys | True |

## Findings

- **HIGH X242-F1** — X239 disables X88 companion-Markdown validation by fixed md_path=None and exposes no report-path parameter. Evidence: All 12 predeclared report-only mutations leave X239 ok=true while X88 with explicit md_path and X242 reject 12/12. Remediation: Require an explicit md_path and compare the saved report byte-for-byte with x82.render_markdown(recomputed).
- **HIGH X242-F2** — A tampered X82 report can contradict canonical JSON on reproduction counts, hypothesis outcomes, decision-table values, uncertainty scope, and acceptance status. Evidence: M01-M12 cover those five report roles and are all accepted by X239 without a crash. Remediation: Treat JSON and companion Markdown as one evidence bundle; reject the bundle when either side drifts.
- **MEDIUM X242-F3** — X239 check_audit validates only the X239 audit Markdown, not the X82 target report, so its regression suite cannot detect target-report drift. Evidence: The X239 checker has no target-Markdown comparison; the real X82 report hash is recorded only by this audit. Remediation: Add target-report regeneration and hash checks to the composed strict gate and its regression tests.

## Error judgment and limits

The saved X82 Markdown SHA-256 is `17806c6bcf5b93e91ca7b23fabd301e59316976d896811a3cbeb53f8ed995f47`; the regenerated SHA-256 is `17806c6bcf5b93e91ca7b23fabd301e59316976d896811a3cbeb53f8ed995f47`. Exact equality is True. The question "physical C_T error <3%?" is **not evaluated**: this audit produces no stationary solver result and no qualified experimental comparison.

## Checks not run

- No flow-solver step or force-history regeneration.
- No stationarity, grid-convergence, or experimental-anchor comparison.
- No remote or GPU job.
- No full-repository test suite.
- No different-model or human independent review.

## Independence limitations

- Same executor and working-tree context; no second model or human review.
- The real X239 and X88 validators are replayed; X242 is a separately implemented wrapper over the same archived inputs.

Disposition: REQUEST_CHANGES_TO_X239_MARKDOWN_BINDING. Preserve the X239 JSON type conclusions; require explicit companion-report binding before production use. Pending independent review.
