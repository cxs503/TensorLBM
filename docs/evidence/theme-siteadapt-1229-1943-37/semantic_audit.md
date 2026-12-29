# T14 reproducibility semantic adversarial audit

- Schema: `siteadapt-t14-repro-semantic-audit/1`
- Baseline ref: `d3f68523c`
- Current commit: `331adee42b75b69a4450fb6686af31b67b3115ee`
- Current validator SHA-256: `4c5719d37a1c0baf5ca436bae4943f4a56bf717a353db50091f501c27157a500`
- Historical evidence: 4/4 pass
- Baseline false passes: 6/6
- Current rejected: 6/6
- Current crashes: 0
- Fixed contract: True

## Severity-ranked findings

| severity | mutation | source | baseline | current | expected code present |
|---|---|---|---|---|---|
| HIGH | multi_round_zero_comparisons | `docs/evidence/hyb_scale_fastbatch/full_metrics.json` | accepted | rejected | True |
| HIGH | multi_round_zero_nonzero_diff | `docs/evidence/hyb_scale_fastbatch/full_metrics.json` | accepted | rejected | True |
| HIGH | single_round_nonzero_comparisons | `docs/evidence/hyb_scale_fastbatch/over_metrics.json` | accepted | rejected | True |
| HIGH | single_round_nonzero_at_threshold | `docs/evidence/hyb_scale_fastbatch/over_metrics.json` | accepted | rejected | True |
| MEDIUM | full_count_above_items | `docs/evidence/hyb_scale_fastbatch/full_metrics.json` | accepted | rejected | True |
| MEDIUM | small_count_above_items | `docs/evidence/hyb_scale_fastbatch/small_metrics.json` | accepted | rejected | True |

## Scope and limitations

- The baseline is loaded from the exact Git ref; the current validator is loaded from the working tree and bound by SHA-256.
- The four historical metrics files are real repository evidence; no synthetic result values are used as passing baselines.
- The six mutations are predeclared and applied to deep copies. A crash is counted as not rejected, never as a pass.
- This audit checks the reproducibility evidence contract only. It does not re-run the remote workload or independently recompute drag histories.
- Disposition: pending independent review.
