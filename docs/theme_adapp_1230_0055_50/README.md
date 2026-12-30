# Cancellation-aware BF16 long-horizon audit

## Scope and predeclared contract

- Grid: `6x6x6` D3Q19, `tau=0.9`.
- Archived reproduction: 18 rows, tolerance `1.0e-12`.
- Held-out sweep: 24 seeds x 4 checkpoints.
- Cancellation counterexamples: 3 real 320-step rollouts on seeds [95001, 95002, 95003].
- The legacy gate is `relative_l2 <= 2e-5 + 5e-6 * steps`.
- The joint gate additionally requires `absolute_l2 <= 1e-2` and skips the relative test when `reference_l2 <= 1e-8`.

## Method

The forward pass is exact FP64. The approximate backward uses two BF16 terms per operand with FP64 accumulation. The archived rows are recomputed from the production differentiable step rather than copied. Held-out initial states use seeds 94001 through 94024. Cancellation probes are real Fourier modes selected by the smallest nonzero eigenvalue of the one-step rest-state Jacobian. The rollout keeps the archived moving noisy initial-state family and quadratic loss; the probe subtracts the quadratic upstream term so the remaining upstream is the Fourier mode.

## Results

- Archived maximum relative difference: `0.000000000e+00`.
- Held-out finite cases: `96/96`.
- Held-out maximum relative L2: `1.110960653e-03`.
- Held-out maximum absolute L2: `4.227660230e-03`.
- Legacy envelope violations in the held-out sweep: `0`.
- Joint-gate failures in the held-out sweep: `0`.

| wavevector | reference L2 | approximate L2 | absolute L2 | relative L2 | legacy | joint |
|---|---:|---:|---:|---:|:---:|:---:|
| [3, 0, 3] | 3.177744161e-15 | 9.782284718e-08 | 9.782284737e-08 | 3.078373916e+07 | FAIL | PASS |
| [3, 3, 0] | 2.356442650e-14 | 1.317669533e-08 | 1.317667556e-08 | 5.591765862e+05 | FAIL | PASS |
| [0, 3, 3] | 2.828291776e-14 | 1.056421056e-07 | 1.056421100e-07 | 3.735191357e+06 | FAIL | PASS |

## Interpretation and limitations

The legacy relative gate rejects 3/3 cancellation cases even though their absolute errors are below `1.0e-02`. The joint gate accepts 3/3. This does not prove a universal error bound: the held-out sweep is finite, the modes are selected from a rest-state linearization, and the approximate backward is a reference emulation rather than an accelerator kernel.

## Reproduction

```bash
PYTHONPATH=src:. python3 tools/theme_adapp_1230_0055_50_cancellation_audit.py --output docs/theme_adapp_1230_0055_50/results.json --markdown docs/theme_adapp_1230_0055_50/README.md
PYTHONPATH=src:. python3 tools/theme_adapp_1230_0055_50_cancellation_audit.py --check docs/theme_adapp_1230_0055_50/results.json
PYTHONPATH=src:. pytest -q tests/test_theme_adapp_1230_0055_50_cancellation_audit.py
```
