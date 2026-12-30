# X158 — adversarial audit of the X156 merged-summary repair

## Scope and independence

Read-only static audit of the S0-A5 artifact, X156 repair/gate, and the benchmark's registered bare-hull A5 reference. No solver step or remote job was run. The executor is not the independent verifier.

## Results

- X156 repaired `Ct_cv`: `0.096480054183631078`; independent `math.fsum` mean: `0.096480054183630842` (relative difference `2.445e-15`).
- X156 repaired reference: `0.0036670000000000001` (AFF-8 default).
- Qualified S0-A5/A5 reference: `0.0028392778547846219`.
- X156 repaired reference error: `2531.0350200063012%`.
- Reference-qualified error: `3298.049050431865%`.
- Error delta: `767.01403042556376` percentage points.
- X156 stationarity checks: `2/18` fields (`mean, sample_count`).
- Predeclared mutations: X156 false accepts `18/18`; X158 strict rejections `18/18`; honest controls accepted `True`.

## Mutation evidence

| mutation | X156 accepted | X158 rejected | first strict error |
|---|---:|---:|---|
| `wrong_reference_aff8` | true | true | result.ct_reference is inconsistent with the qualified reference/series |
| `wrong_reference_coherent` | true | true | result.ct_reference is inconsistent with the qualified reference/series |
| `missing_stationarity_drift` | true | true | result.drag_stationarity missing fields: ['half_mean_drift_pct'] |
| `forged_stationarity_drift` | true | true | result.drag_stationarity.half_mean_drift_pct is inconsistent |
| `forged_stationarity_trend` | true | true | result.drag_stationarity.linear_trend_pct is inconsistent |
| `forged_stationarity_ci95` | true | true | result.drag_stationarity.confidence95_half_width_pct is inconsistent |
| `forged_stationarity_block_means` | true | true | result.drag_stationarity.block_means is inconsistent |
| `forged_stationarity_finite` | true | true | result.drag_stationarity.finite is inconsistent |
| `forged_stationarity_sufficiently_sampled` | true | true | result.drag_stationarity.sufficiently_sampled is inconsistent |
| `forged_stationarity_block_count` | true | true | result.drag_stationarity.block_count is inconsistent |
| `float_stationarity_sample_count` | true | true | result.drag_stationarity.sample_count is inconsistent |
| `float_steps_completed` | true | true | result.steps_completed is inconsistent with the merged series |
| `float_config_steps` | true | true | configuration.steps is inconsistent with the merged series |
| `float_meta_steps` | true | true | benchmark_meta.steps is inconsistent with the merged series |
| `float_meta_n_series` | true | true | benchmark_meta.n_series_samples is inconsistent with the merged series |
| `extra_stationarity_key` | true | true | result.drag_stationarity has unexpected fields: ['audit_note'] |
| `wrong_run_id` | true | true | benchmark_meta.run_id does not match case.json |
| `wrong_anchor` | true | true | benchmark_meta.anchor does not match case.json |

## Severity-ranked findings

1. **High / blocking — reference qualification is not bound.** X156 accepts its repaired artifact with `ct_reference=0.003667`, while the benchmark registers `0.002839277854784622` for bare-hull S0-A5/A5. The resulting reference error is understated by 767.014 percentage points.
2. **High / blocking — stationarity evidence is mostly unvalidated.** X156 checks only `sample_count` and `mean`; drift, trend, CI95, block means, finiteness, sampling sufficiency, and other fields can be removed or forged without rejection.
3. **Medium — strict types and run identity are not enforced.** Float counts, an extra stationarity key, a wrong run id, and a wrong anchor are accepted by X156.

## Remediation

Apply the X144 per-anchor reference repair before X156 recomputes `reference_error_pct`; bind `run_id`/anchor/hull identity to `case.json` and `CT_ref_S0` to `results.json`; compare all 18 stationarity fields with strict integer/boolean types; retain the predeclared mutations as regression tests.

## Limits

This audit proves internal evidence-gate defects, not physical inaccuracy of the simulated force. The full-series and post-warmup means remain nonstationary diagnostic values. No engineering acceptance is claimed. Status: pending independent review.
