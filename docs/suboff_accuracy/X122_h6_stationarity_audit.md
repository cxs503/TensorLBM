# X122 — H6 statistical-convergence contract audit

## Scope

Read-only audit of the merged H6 analysis against the frozen stationarity protocol. No solver step, remote job, GPU job, field cloud, or physical C_T accuracy result was produced.

## H6 replay

- JSON window rows reproduced: **15/15**.
- Maximum scalar relative difference: **0.000e+00**.
- H6 Markdown table rows: **13**; two duplicate JSON keys are silently omitted.
- The real-run `not stationary` conclusion is preserved, but H6's FTT, CI95, and precondition evidence is not protocol-valid.

## Flow-through and protocol CI

| Run | H6 FTT steps | Protocol FTT steps | H6/protocol | H6 total FTT | Protocol total FTT | Protocol CI95 |
|---|---:|---:|---:|---:|---:|---|
| S0-A1-G0 | 500.000000 | 1000.000000 | 0.500 | 2.400 | 1.200 | unavailable |
| S0-A1 | 666.666667 | 1333.333333 | 0.500 | 1.800 | 0.900 | unavailable |
| S0-A3 | 666.666667 | 1333.333333 | 0.500 | 1.800 | 0.900 | unavailable |
| S0-A5 | 666.666667 | 1333.333333 | 0.500 | 1.800 | 0.900 | unavailable |

All four real runs have zero complete domain-FTT blocks. H6 nevertheless reports finite arbitrary-block CI95 values for all 15 windows.

## Synthetic counterexamples

| Case | H6 stationary keys | Protocol stationary | Protocol reasons |
|---|---|---:|---|
| constant_zero_warmup | ftt1_w10, ftt1_w20, ftt1_w40 | False | warmup_lt_2_ftt, fewer_than_8_complete_ftt_blocks |
| low_noise_zero_warmup | ftt1_w10, ftt1_w20, ftt1_w40 | False | warmup_lt_2_ftt, fewer_than_8_complete_ftt_blocks |
| periodic_zero_warmup | ftt1_w10, ftt1_w20, ftt1_w40 | False | warmup_lt_2_ftt, fewer_than_8_complete_ftt_blocks |

Positive control stationary: **True**; complete FTT blocks: **28**.

## Severity-ranked findings

- **X122-F1 (high, blocking=True) — flow_through_uses_hull_length_not_domain_length.** All four H6 flow-through times are exactly half the frozen domain-length value; warm-up and sampling budgets are understated by 2x. Remediation: Define FTT as streamwise domain cells divided by lattice speed and replay the ladder before using H6 in the error budget.
- **X122-F2 (high, blocking=True) — ci95_uses_equal_blocks_not_complete_ftt_blocks.** H6 reports finite CI95 values for all 15 windows, while the frozen protocol has fewer than eight complete FTT blocks in every real run and therefore no valid CI95. Remediation: Use complete untruncated FTT blocks and report CI95 as unavailable when fewer than eight blocks exist.
- **X122-F3 (high, blocking=True) — stationarity_omits_warmup_and_window_preconditions.** A constant or low-noise 1200-step series with zero warm-up is called stationary by H6 even though it has no complete domain-FTT block; three synthetic classes reproduce this false pass. Remediation: Require warm-up >=2 FTT, sampling window >=20% of total steps, and >=8 complete FTT blocks before evaluating the three statistical items.
- **X122-F4 (medium, blocking=False) — report_threshold_disagrees_with_code_and_protocol.** The report's 10% split-half threshold is five times the frozen 2% threshold and contradicts its own implementation. Remediation: Bind report numbers to code constants or generate the report from the validated contract.
- **X122-F5 (medium, blocking=False) — report_warmup_recommendation_disagrees_with_protocol.** The report recommends >=5 FTT while the frozen protocol requires >=2 FTT; H6 itself performs no warm-up check. Remediation: State the frozen >=2 FTT precondition separately from any optional longer-warm-up recommendation.
- **X122-F6 (medium, blocking=False) — statistical_error_attribution_not_supported_by_protocol_ci.** Because protocol CI95 is unavailable for all four real runs, H6's arbitrary-block intervals cannot quantify the fraction of error attributable to statistics. Remediation: Replace the causal percentage with 'not identifiable from the archived runs' until protocol-valid long runs exist.
- **X122-F7 (low, blocking=False) — markdown_table_silently_omits_duplicate_json_keys.** The JSON contains ftt2_w10 and ftt2_w20, which duplicate earlier tail windows; the Markdown table omits them without declaring deduplication. Remediation: Label the table as deduplicated or list all 15 keys with their duplicate relationship.
- **X122-F8 (medium, blocking=False) — absolute_workspace_path_in_public_report.** The report contains an absolute workspace path, violating the public-content red line. Remediation: Replace it with a repository-relative reproduction command.

## Disposition

**Request changes to H6 before production use as a frozen-protocol gate.** The archived runs remain non-stationary under both implementations, so this audit does not reverse that qualitative conclusion. It rejects the reported flow-through budget, CI95 error attribution, and stationarity contract.

## Reproduction

```bash
PYTHONPATH=src:. python3 tools/suboff_accuracy/x122_h6_stationarity_audit.py --repo-root .
PYTHONPATH=src:. python3 tools/suboff_accuracy/x122_h6_stationarity_audit.py --repo-root . --check
PYTHONPATH=src:. python3 -m pytest tools/suboff_accuracy/x122_test_h6_stationarity_audit.py -q
```

The build command writes deterministic evidence. The check command exits 1 while the real H6 defect is present, even when the saved evidence reproduces exactly.

Status: **待独立复核**.
