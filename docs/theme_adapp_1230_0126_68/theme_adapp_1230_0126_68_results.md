# tensorlbm.adapp.t13.micro_evidence_audit.v1

## Scope and independence

- reviewed commit: `24b395fa37eb078a362605ab1b52ab53610d4334`
- current commit: `8a1b45d7c2b04c8e92cf902db5e0a2de0f702b4a`
- archived report SHA-256: `040b97298fcc99b024b9feec76bddd798ba80ec931d1f6f30cadb4067d6d7940`
- independence: separate execution and evidence review; same model family and benchmark code, not a third-party implementation.

## Recompute results

| quantity | archived | fresh |
|---|---:|---:|
| directional rows | 20 | 20 |
| timing identities | 40 | 40 |
| raw total sample sum (s) | 0.561453980 | 0.547084860 |
| reported duration (s) | 1.132052977 | 1.087619338 |
| strict gate passed | True | True |

- configuration equal: `True`
- correctness mismatches: `0`
- maximum AD absolute difference: `0.000e+00`
- maximum FD absolute difference: `0.000e+00`

## Mutation results

Current validator false accepts: **16/16**.
Strict gate rejections: **16/16**.

| mutation | current accepted | current all gates | strict rejected | strict reason |
|---|---:|---:|---:|---|
| M01_ad_sign | True | True | True | eager_mrt_periodic/tau relative_error is not bound to ad/fd |
| M02_fd_sign | True | True | True | eager_mrt_periodic/tau relative_error is not bound to ad/fd |
| M03_ad_scale | True | True | True | eager_mrt_periodic/tau relative_error is not bound to ad/fd |
| M04_fd_scale | True | True | True | eager_mrt_periodic/tau relative_error is not bound to ad/fd |
| M05_relative_zero | True | True | True | eager_mrt_periodic/tau relative_error is not bound to ad/fd |
| M06_relative_at_tolerance | True | True | True | eager_mrt_periodic/tau relative_error is not bound to ad/fd |
| M07_tau_zero | True | True | True | eager_mrt_periodic/tau is below the sensitivity floor |
| M08_rate_zero | True | True | True | eager_mrt_periodic/rate is below the sensitivity floor |
| M09_weight_zero | True | True | True | eager_mrt_soft/weight is below the sensitivity floor |
| M10_all_directions_zero | True | True | True | eager_mrt_periodic/tau is below the sensitivity floor |
| M11_forward_drift | True | True | True | eager_mrt_periodic total sample is not forward + backward |
| M12_backward_drift | True | True | True | eager_mrt_periodic total sample is not forward + backward |
| M13_total_drift | True | True | True | eager_mrt_periodic total sample is not forward + backward |
| M14_duration_below_raw_sum | True | True | True | duration_s is below the sum of raw total samples |
| M15_timestamp_invalid | True | True | True | created_utc is not an ISO timestamp |
| M16_timestamp_naive | True | True | True | created_utc must include a timezone |

## Findings and disposition

- **High:** the current validator does not recompute `relative_error` from `ad` and `fd`; contradictory derivatives can retain a passing error flag.
- **High:** zero-sensitivity tau, rate, or weight directions pass when AD, FD, and relative error are all zero.
- **Medium:** raw `total` samples are not bound to `forward + backward`, and duration has no lower bound from the recorded samples.
- **Low:** `created_utc` is only checked for non-emptiness, not ISO format or timezone presence.
- **Disposition:** request changes to the original evidence gate. The strict reference gate in this audit rejects all predeclared counterexamples while accepting the real archived and fresh reports.

## Error judgment and limits

The deterministic correctness recomputation has zero mismatches, so the internal AD/FD evidence is below the `1e-6` gate and therefore below 3%. No physical or experimental reference is used, so no physical `<3%` claim is made.

Checks not run: full repository suite, accelerator execution, production-size grids, and third-party reproduction.

## Reproduction

```bash
PYTHONPATH=src python3 tools/theme_adapp_1230_0126_68_micro_audit.py --check
```
