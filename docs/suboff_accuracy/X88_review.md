# X88 adversarial review

## Reviewed identity and scope

- Reviewed commit: `0bcc4cae056d4bbaf7585f8dd4b75dc60ced2a87`.
- Reviewed tool: `tools/suboff_accuracy/x88_inverse_form_factor.py`, SHA-256 `4c9d83e73d1506c27fc0d36b53b81aa362f0757c35293f2eb9647b09e68f9ea3`.
- Reviewed baseline dependency: `tools/suboff_accuracy/x56_ittc_adversarial.py`, SHA-256 `cb0dd398f2b48cab35d8baf272ebff5a28cb6211303decb06323f44d8180d710`.
- Evidence: `docs/suboff_accuracy/X88_inverse_form_factor.json`, `X88_inverse_form_factor.md`, and `X88_prereg.json`.
- Tests: `tools/suboff_accuracy/x88_test_inverse_form_factor.py`.

The review reconstructed the inverse map `f=C_T/C_F(Re)`, its two partial derivatives, the first-order covariance expression, the Gaussian-copula lognormal sampler, the coverage calculation, and the CLI rebuild/check path. It also inspected the X11/X56 contracts and the frozen anchor-loading code rather than relying on the executor summary.

## Independence limitations

- This is an executor self-review by the same agent that implemented the tool; no second model or external reviewer repeated it.
- The Monte Carlo reference intentionally shares the exact inverse formula. It can challenge the propagation approximation, not the ITTC correlation itself.
- No primary-source re-transcription, solver run, force history, stationarity analysis, grid study, or physical-accuracy assessment was performed.
- Source hashes bind the reviewed files but do not replace independent reproduction.

## Checks performed

- Re computed the anchor from the benchmark case and loaded the frozen coefficient reference without transcribing numbers by hand.
- Re computed the inverse gradient with 60-digit Decimal arithmetic and an independent Richardson finite difference.
- Exercised invalid Reynolds numbers, coefficients, CVs, correlations, sample counts, booleans, strings, NaN, and infinity.
- Re ran the fixed nine-case, 200,000-sample campaign and confirmed 9/9 passes.
- Checked the predeclared sign prediction: uncertainty rises monotonically with correlation at every CV because both partial derivatives are positive.
- Ran the X88 suite: **55 passed, 1 warning**.
- Ran the combined X11+X56+X88 suite: **161 passed, 1 warning, 21 subtests passed**.
- Ran the evidence `--check`: JSON and Markdown both reproduced exactly.
- Tampered with the JSON coefficient and Markdown separately; `--check` returned nonzero in both cases.
- Ran the strict content scan on every added file; each returned `[]`.

## Severity-ranked findings

### Blocking correctness or security findings

None found in the scoped mathematical path.

### Non-blocking notes

1. **Medium — shared-formula reference.** The Monte Carlo sampler evaluates the same inverse expression used by the delta method. This is sufficient to test nonlinearity and interval coverage, but it cannot detect an incorrect ITTC formula or an incorrectly transcribed experimental reference. Evidence: `interpretation_limits` in the JSON and the anchor source hashes. Remediation: keep the physical-validation disclaimer; use an independent primary-source or solver campaign for those claims.
2. **Low — synthetic uncertainty scenarios.** The 1%/5%/10% CV grid and correlations are declared assumptions, not measured uncertainties. Evidence: `design.input_distribution` and `X88_prereg.json`. Remediation: do not use the reported intervals as experimental confidence intervals without measured input uncertainties.
3. **Low — order-statistic quantiles.** Monte Carlo 2.5%/97.5% quantiles use nearest order statistics rather than interpolation. At 200,000 samples the effect is negligible for the reported coverage gate, but the convention should remain documented. Evidence: `X88_inverse_form_factor.md` §5. Remediation: none required for this scope; document any future convention change before rerunning.

## Key evidence

- Inferred `(1+k)`: **1.075256289784217**.
- Maximum gradient relative error: **1.8610300732268196e-11**.
- Maximum Monte Carlo/delta standard-deviation relative difference: **0.001415982070537682** (0.141598%).
- Delta-95 empirical coverage range: **94.9415%–95.144%**.
- Maximum sample round-trip relative error: **1.5676977774193836e-16**.
- Cases passed: **9/9**.

## Checks not run

- Physical C_T error against the experiment and the <3% accuracy question: **not_run / not evaluated**.
- CFD stationarity, flow-through time, grid convergence, wall-model physics, and force normalization: **not_run / not applicable**.
- Remote compute and GPU: **not_run / not used**.
- Independent second-executor reproduction: **not_run**.

## Overstated-claim guard

The evidence supports only the statement that first-order covariance propagation is adequate for this inverse coefficient map under the predeclared synthetic uncertainty grid. It does not support a claim that the SUBOFF resistance prediction is accurate, stationary, grid-converged, or physically validated.

## Disposition and remediation

**Approve with notes for the scoped mathematical uncertainty audit.** No blocking remediation is required. The notes above must remain attached to any downstream use. Independent review remains pending; the executor does not self-approve the physical campaign.

## Reproduction

```bash
python3 tools/suboff_accuracy/x88_inverse_form_factor.py \
  --output docs/suboff_accuracy/X88_inverse_form_factor.json \
  --markdown docs/suboff_accuracy/X88_inverse_form_factor.md --check
PYTHONPATH=src:. python3 -m pytest -q \
  tools/suboff_accuracy/x11_test_ittc_form_factor.py \
  tools/suboff_accuracy/x56_test_ittc_adversarial.py \
  tools/suboff_accuracy/x88_test_inverse_form_factor.py
```
