# DONE — Fluid-weight gate rejects 10/10 invalid cases; 172 tests pass

> Status: implementation and local evidence complete; **pending independent review**.

## 1. Case introduction

The differentiable D3Q19 GEMM step accepts a fluid-weight field for soft solids. `band_plan` selects the active band with `1 - weight > 0`; before this change, non-finite or materially out-of-range weights could therefore be silently ignored. The probe uses a deterministic FP64 state of shape `19×4×5×6`, `tau=0.8`, seed `201566`, and both full-field and single-cell invalid weights.

## 2. Method

1. Captured the pre-fix behavior with the real solver before modifying source.
2. Added a detached finite/range guard before band planning. The range tolerance is `0.001` so existing centered finite-difference probes can perturb hard 0/1 boundaries.
3. Re-ran the same probe and compared against a legacy emulation that bypasses only the new guard.
4. Checked valid forward outputs and gradients bitwise against the legacy path, and checked three gradient directions against centered differences.

## 3. Results

| metric | pre-fix capture | fixed | gate |
|---|---:|---:|---:|
| invalid weights rejected | 0/10 | 10/10 | 10/10 |
| invalid weights accepted by legacy emulation | 10/10 | 10/10 | 10/10 |
| valid forward bitwise equal | 4/4 | 4/4 | 4/4 |
| gradient bitwise equal | 3/3 | 3/3 | 3/3 |
| gradient AD/FD pass | 3/3 | 3/3 | 3/3 |

Maximum AD/FD relative error: `6.234418589e-08`; predeclared limit: `1.0e-06`.

Invalid cases covered `NaN`, `+Inf`, `-Inf`, `-0.2`, and `1.2`, each as a full field and a single cell. Pre-fix, all 10 were accepted; `NaN` and `+Inf` produced finite outputs, while `-Inf` propagated a non-finite output.

## 4. Figures

No field map or physical comparison curve is included: this is a scalar API-contract and autograd regression task, not a flow-validation case. A cloud plot would not add evidence for the rejection and bitwise-equality claims.

## 5. Notes and limitations

- The guard applies to direct `weight` and `SoftGeometry.fluid_weight` outputs. The boolean hard-mask path is unchanged.
- A small range tolerance is intentional; materially invalid values still fail closed.
- The first full regression run exposed an existing finite-difference test that perturbs hard boundary weights by `1e-4`. The tolerance preserves that test without changing its assertions.
- Full-repository tests, GPU execution, and production-scale performance were not run.

## 6. Error judgment

| quantity | baseline | error | explicitly <3%? |
|---|---|---:|---:|
| invalid rejection | required 10/10 | 0 missing | yes |
| valid forward | legacy emulation | 0 bitwise differences | yes |
| valid gradient | legacy emulation | 0 bitwise differences | yes |
| AD directional derivative | centered difference | 6.234418589e-08 relative | yes |

There is no experimental or literature physical baseline in this task, so no physical `<3%` accuracy claim is made. The numerical AD/FD error is far below both the predeclared `1e-6` gate and 3%.

## 7. Adversarial review disposition

- **High severity, fixed:** invalid fluid weights were silently ignored before band planning; 10/10 deterministic counterexamples now fail closed.
- **Compatibility note:** tiny boundary perturbations remain accepted to preserve existing AD/FD probes.
- **Checks not run:** full suite, non-CPU devices, production-scale performance, independent review.
- **Overstated claims:** none; no physical accuracy or production speedup is claimed.
- **Disposition:** request independent review before merge.

## 8. Reproduction and test evidence

```bash
PYTHONPATH=src python3 tools/theme_adapp_1229_2015_66_fluid_weight_contract.py --output docs/evidence/theme_adapp_1229_2015_66/results.json --markdown docs/evidence/theme_adapp_1229_2015_66/results.md
PYTHONPATH=src python3 tools/theme_adapp_1229_2015_66_fluid_weight_contract.py --verify docs/evidence/theme_adapp_1229_2015_66/results.json
```

Selected pytest suites: `172 passed`, `0 failed`, `0 errors`, `0 skipped`.

| group | tests | failures | errors | skipped |
|---|---:|---:|---:|---:|
| group_a | 100 | 0 | 0 | 0 |
| group_b | 72 | 0 | 0 | 0 |

## 9. Evidence identity

- Base commit: `1774104393f72e2ce9ea26a20d95ce98cdcb7a24`.
- Modified source blob: `004ab11b916f1ef401c0ca6029543cfcbc807d43`.
- Fixed evidence SHA-256: `6e7e94f55dc68dbc944e135a0611da23d9e6f353497a9308a9f48d5212245f0e`.
- Pre-fix evidence SHA-256: `90f8bacd0bdf82f959799e1edc770bffb5b85ac5770d75a6a0149b9ff57bbdf2`.
- Pytest summary SHA-256: `e2f8104085c37397482cd95134665541ce11716451f20be4da4f64b7f4178c20`.
