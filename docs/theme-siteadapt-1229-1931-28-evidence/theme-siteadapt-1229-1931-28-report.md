# theme-siteadapt-1229-1931-28 — node-class semantic contract audit

## Headline

DONE — 6 divergent and 10 invalid fixed cases; 31/31 record mutations rejected with 0 crashes.

## 1. Case and contract

Three in-repo T05 implementations classify the same kernel memory report with different thresholds and labels. The audit asks whether their records are internally valid and semantically comparable.

| item | value |
|---|---:|
| canonical slow threshold (kB) | 580000000 |
| canonical fast threshold (kB) | 500000000 |
| legacy single threshold (kB) | 560000000 |
| legacy 550 GiB threshold (kB) | 576716800 |

Canonical classes are `slow`, `fast`, `other`, and invalid input is `FAIL`. The two-state legacy tools are lossy below 500,000,000 kB because their `fast` label also covers `other`.

## 2. Method

For each fixed input, the auditor parses one positive integer `MemTotal` line with unit `kB`, runs all three unmodified implementations, validates exact schemas and numeric identities, maps labels to canonical classes, and applies the predeclared status precedence `FAIL > DIVERGENT > LOSSY > PASS`. Synthetic input is injected only at the file-read boundary.

Source commit: `38cfb194fe46b44c0a70b2190c14b58faea1391a`.

| implementation | source SHA-256 |
|---|---|
| siteadapt | `5d5222ec5e8b4648f604970bcb17a677a3ac1caddce9c2cc008f106fa4118df1` |
| t05 | `d1c5e885f12c06c022a2a1486ca96c3035244ed2f0d2d0a36aa2838703080acd` |
| theme | `805a38986a861e20389418b49c4d8641111d2bf08367cf5ed7df6ce18098b11f` |

## 3. Fixed-case results

| case | MemTotal (kB) | canonical | mapped classes | status | expected | met |
|---|---:|---|---|---|---|---|
| slow_592m | 592000000 | slow | slow | PASS | PASS | yes |
| fast_525m | 525000000 | fast | fast | PASS | PASS | yes |
| fast_boundary_500m | 500000000 | fast | fast | PASS | PASS | yes |
| below_fast_499999999 | 499999999 | other | fast, other | DIVERGENT | DIVERGENT | yes |
| low_480m | 480000000 | other | fast, other | DIVERGENT | DIVERGENT | yes |
| low_256m | 256000000 | other | fast, other | DIVERGENT | DIVERGENT | yes |
| siteadapt_boundary_560m | 560000000 | fast | fast, slow | DIVERGENT | DIVERGENT | yes |
| below_theme_boundary | 576716799 | fast | fast, slow | DIVERGENT | DIVERGENT | yes |
| theme_boundary | 576716800 | fast | fast, slow | DIVERGENT | DIVERGENT | yes |
| t05_slow_boundary_580m | 580000000 | slow | slow | PASS | PASS | yes |
| zero | invalid | invalid | fast, other | FAIL | FAIL | yes |
| missing | invalid | invalid | unknown | FAIL | FAIL | yes |
| duplicate | invalid | invalid | fast, slow | FAIL | FAIL | yes |
| negative | invalid | invalid | other, unknown | FAIL | FAIL | yes |
| non_integer | invalid | invalid | unknown | FAIL | FAIL | yes |
| unit_missing | invalid | invalid | fast, unknown | FAIL | FAIL | yes |
| wrong_unit | invalid | invalid | fast, unknown | FAIL | FAIL | yes |
| extra_token | invalid | invalid | fast | FAIL | FAIL | yes |
| leading_whitespace | 525000000 | fast | fast, unknown | FAIL | FAIL | yes |
| tab_separated | 525000000 | fast | fast | PASS | PASS | yes |
| trailing_whitespace | 525000000 | fast | fast | PASS | PASS | yes |
| crlf | 525000000 | fast | fast | PASS | PASS | yes |
| plus_sign | invalid | invalid | fast, unknown | FAIL | FAIL | yes |
| real_proc_meminfo | 1062022400 | slow | slow | PASS | PASS | yes |

## 4. Mutation results

31/31 predeclared single-field/type/schema mutations were rejected; crashes: 0.

| mutation | tool | status | rejected |
|---|---|---|---|
| siteadapt_missing_node_class | siteadapt | FAIL | yes |
| siteadapt_extra_field | siteadapt | FAIL | yes |
| siteadapt_wrong_label | siteadapt | FAIL | yes |
| siteadapt_bool_total | siteadapt | FAIL | yes |
| siteadapt_float_total | siteadapt | FAIL | yes |
| siteadapt_mismatched_total | siteadapt | FAIL | yes |
| siteadapt_wrong_threshold | siteadapt | FAIL | yes |
| siteadapt_bool_threshold | siteadapt | FAIL | yes |
| siteadapt_wrong_rule | siteadapt | FAIL | yes |
| siteadapt_nan_gb | siteadapt | FAIL | yes |
| siteadapt_mismatched_gb | siteadapt | FAIL | yes |
| siteadapt_bool_affinity | siteadapt | FAIL | yes |
| siteadapt_negative_affinity | siteadapt | FAIL | yes |
| siteadapt_non_object | siteadapt | FAIL | yes |
| t05_missing_affinity | t05 | FAIL | yes |
| t05_extra_field | t05 | FAIL | yes |
| t05_wrong_label | t05 | FAIL | yes |
| t05_bool_total | t05 | FAIL | yes |
| t05_null_total | t05 | FAIL | yes |
| t05_bool_affinity | t05 | FAIL | yes |
| t05_negative_affinity | t05 | FAIL | yes |
| t05_unknown_label | t05 | FAIL | yes |
| theme_missing_threshold | theme | FAIL | yes |
| theme_extra_field | theme | FAIL | yes |
| theme_wrong_label | theme | FAIL | yes |
| theme_string_gb | theme | FAIL | yes |
| theme_nan_gb | theme | FAIL | yes |
| theme_mismatched_gb | theme | FAIL | yes |
| theme_wrong_threshold | theme | FAIL | yes |
| theme_bool_threshold | theme | FAIL | yes |
| theme_unknown_label | theme | FAIL | yes |

## 5. Findings and disposition

- **Blocking for cross-run comparability:** the 560,000,000 kB single threshold, the 580,000,000/500,000,000 kB three-state rule, and the 550 GiB threshold disagree on valid inputs between 500,000,000 and 580,000,000 kB. The fixed cases reproduce both two-way and three-way label divergence.
- **Blocking for low-memory nodes:** the two-state tools report `fast` for values below 500,000,000 kB where the canonical rule is `other`.
- **Input-hardening gap:** the legacy parsers accept duplicate, unitless, extra-token, or zero `MemTotal` lines; the strict auditor rejects them.
- **Disposition:** request changes before using these records as a single cross-run node-class contract. Keep historical records, but carry the implementation name and raw `MemTotal` until a canonical schema is adopted.

## 6. Checks not run and limitations

- No remote scheduler, timing benchmark, or physical LBM case was run; node performance is not inferred from memory class.
- The audit covers the three current Python implementations and their public record schemas, not external job scripts.
- Synthetic file-read injection is transparent and does not replace classifier logic; real `/proc/meminfo` is also checked end-to-end.
- Independent review is pending; the executor does not self-approve.

## 7. Reproduction

```bash
PYTHONPATH=. python3 tools/theme-siteadapt-1229-1931-28-node-class-contract.py --out-dir docs/theme-siteadapt-1229-1931-28-evidence
PYTHONPATH=. python3 -m pytest tests/test_theme-siteadapt-1229-1931-28-node-class-contract.py -q
```
