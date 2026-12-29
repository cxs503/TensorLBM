# X50 adversarial self-review

## Reviewed artifacts

- Repository commits: `c186832be` and `000fe1d51`.
- Evidence: `docs/suboff_accuracy/X50_initial_field.json` and `X50_initial_field.md`.
- Tool and tests: `tools/suboff_accuracy/x50_initial_field.py` and `x50_test_initial_field.py`.
- Published progress report: id 39557, mission 36042, status `published`.

## Independence and scope

This is an executor self-review, not an independent review. No second model or human inspected the raw histories. The review reconstructed the execution path from the embedded `fx` text, challenged the metric definitions and claim scope, and ran the explicit test/check commands. It did not run a remote or long-time solver case.

## Checks performed

- `PYTHONPATH=$PWD/src pytest -q tools/suboff_accuracy/x50_test_initial_field.py`: 18 passed, one third-party deprecation warning.
- `PYTHONPATH=$PWD/src python3 tools/suboff_accuracy/x50_initial_field.py check`: PASS for both cases and all four embedded histories.
- `PYTHONPATH=$PWD/src python3 tools/suboff_accuracy/x50_initial_field.py selftest`: PASS.
- Strict site-information scan: `[]` for all four repository artifacts.
- `git diff --check`: clean.
- Report read-back: id 39557, `published`, 5166 markdown characters, one figure.

## Severity-ranked findings

### Major — production wording is stronger than the measured evidence

The source documentation says `rest` “removes the transient.” In the tested micro-configuration, rest/uniform startup-L1 ratios are 0.9011 and 0.8548, and period-2 projection ratios are 0.7645 and 0.5221, versus frozen thresholds 0.50 and 0.20. The direction is beneficial but the magnitude is not removal. The repository evidence and report body correctly scope this as a micro-run result; the published title is shorter and should be read with that scope. Remediation: amend the production documentation to say “reduces the initial force/alternating component in the tested micro-case; long-time effect not established.”

### Minor — the projection metric can contain trend/startup content

`period2_alt_projection` is a simple alternating projection over the first 40 steps and is not a pure spectral estimate. This could overstate or understate a period-2 component. Mitigation already present: the evidence also reports a second-difference detrended amplitude; its ratios are 0.6035 and 0.3254 and lead to the same falsification. Remediation: retain both metrics and avoid using the projection alone in future work.

### Minor — stationarity and experimental accuracy are not assessed

The runs cover 0.40 and 0.24 flow-throughs with zero warm-up. They cannot establish a stationary force, a valid `C_T`, or an error versus 0.003142. The artifacts explicitly mark every case `未定常` and set `C_T` to null. Remediation: none for this micro-audit; a long-time, preregistered run is required for any accuracy claim.

### Process note — local-run accounting is incomplete per run

Twenty-five local solver executions occurred during setup and evidence regeneration. The final evidence batch is logged individually, but 17 earlier setup/repeat executions were not individually logged. A ledger accounting note discloses this. Remediation: future lanes should log every solver invocation or keep exploratory work outside the confirmatory run count from the start.

## Checks not run

- Remote or long-time execution.
- Grid-convergence study.
- Experimental `C_T` comparison.
- Other Reynolds numbers, lattice speeds, soft-band widths, collision models, or wall treatments.
- Independent reproduction by another executor.

## Overstated claims

- The repository Markdown does not claim stationarity or experimental accuracy.
- The report title says “falsifying removal claim”; the body narrows this to the preregistered micro-run magnitude. The title should not be quoted as a general SUBOFF result.
- No claim is made that the tool validates the solver; it validates force-history bookkeeping and the tested initial-field hypothesis.

## Disposition

**Approve with notes for the tool and evidence; request a documentation-wording follow-up.** The numerical result is internally reproducible and the negative hypothesis outcome is honestly reported. Independent review remains pending.
