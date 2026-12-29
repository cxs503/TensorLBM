# X54 adversarial review — X53 stationarity gate

## Reviewed artifacts

- Target: `x53_stationarity_audit.py`, SHA-256 `14e47e063e0a31e26fda9f8fcd8f5e5cff53f9cc68d96f84fc1027e162af8e6f`.
- X54 tool: `tools/suboff_accuracy/x54_stationarity_adversarial.py`.
- X54 tests: `tools/suboff_accuracy/x54_test_stationarity_adversarial.py`.
- X54 evidence: `docs/suboff_accuracy/X54_stationarity_adversarial.json` and `.md`.

## Independence limitations

- The reviewer and implementer are the same execution agent; this is an adversarial self-review, not an independent human or model review.
- The strict reference independently implements the frozen protocol but necessarily shares its textual interpretation with X53.
- The target result is bound to the source hash above; other X53 revisions are not covered.

## Scope and checks performed

- Reconstructed the X53 execution path for `assess_stationarity`, `_ci95_ftt_pct`, block counting, and critical-value selection.
- Replayed 13 deterministic synthetic cases with predeclared expected outcomes.
- Independently computed exact complete-FTT counts and Student-t 97.5% quantiles.
- Ran 52 X54 pytest cases; all passed with one third-party deprecation warning.
- Ran every `tools/suboff_accuracy/*test*.py` file explicitly: 259 passed, 21 subtests passed, one third-party deprecation warning.
- Regenerated JSON/Markdown evidence and verified `--check` reproduces it exactly.
- Ran strict site-information scans on all X54 repository artifacts; each returned `[]`.

## Severity-ranked findings

### X54-F1 — high: Fractional flow-through time is truncated and inflates block count

Evidence:

```json
{
  "case": "fractional_ftt_false_positive",
  "flow_through_steps": 10.5,
  "post_warmup_samples": 80,
  "strict_n_complete_ftt_blocks": 7,
  "strict_stationary": false,
  "x53_block_size_steps": 10,
  "x53_n_ftt_blocks": 8,
  "x53_stationary": true
}
```

Affected scope: Any caller passing a non-integer lattice-step flow-through time.

Remediation: Use exact flow-through boundaries for the complete-block count, or reject fractional values until a discrete averaging convention is frozen.

### X54-F2 — high: Normal critical value underestimates the large-block Student-t interval

Evidence:

```json
{
  "case": "large_dof_normal_approx_false_positive",
  "n_ftt_blocks": 32,
  "strict_ci95_pct": 1.0197567231982057,
  "strict_normal_approx_ci95_pct": 0.9800000000000024,
  "strict_stationary": false,
  "strict_t_critical_975": 2.0395134463964064,
  "x53_ci95_pct": 0.9800000000000024,
  "x53_stationary": true
}
```

Affected scope: Any series with more than 31 FTT blocks and a true CI near the 1% threshold.

Remediation: Use the Student-t 97.5% quantile for every block count; do not switch to 1.96 above 30 dof.

## Reproduction

```bash
PYTHONPATH=$PWD X54_X53_SOURCE="$X53_SRC" pytest -q tools/suboff_accuracy/x54_test_stationarity_adversarial.py
PYTHONPATH=$PWD python3 tools/suboff_accuracy/x54_stationarity_adversarial.py --x53-path "$X53_SRC"
PYTHONPATH=$PWD python3 tools/suboff_accuracy/x54_stationarity_adversarial.py --check --x53-path "$X53_SRC"
```

## Checks not run

- No flow-solver step, field solution, physical C_T, grid-convergence study, or experimental comparison.
- No remote compute was requested or consumed.
- No independent external statistical review was available.

## Overstated claims

- X53's `0/6` synthetic misclassification result is correct for its six selected cases, but it does not establish general fail-closed behavior.
- The X54 strict reference is fail-closed for the tested contract; it is not a proof for all possible inputs or future protocol revisions.

## Disposition

**request_changes**. X54 reproduced 2 high-severity false positives while the strict reference matched 13/13 predeclared expectations. X53 should not be reused as a general protocol gate until both findings are fixed and the X54 corpus is added to its regression suite. Independent review remains pending.
