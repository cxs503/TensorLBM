DONE — implementation complete, pending independent verification — wall-force AD/FD max error 8.353e-07 over 6 cases

# Differentiable D3Q19 wall-force coefficient probe

## 1. Case, physical background and parameters

This is a closure-level application probe for wall-model coefficient sensitivity in a SUBOFF-oriented drag chain. The implicit wall law solves

`R(x; theta) = x f(y x / max(nu, nu_floor); kappa, b) - u = 0`, with `x = u_tau`.

The root is converted to wall stress `tau_w = u_tau^2` and applied as a tangential traction through the production D3Q19 Guo body-force kernel. The synthetic near-wall field has shape `2 x 3 x 4`, with 8 active near-wall cells, tangential speed ranging from 0.02 to 0.08 in lattice units, `y=0.5`, `kappa=0.41`, and `b=5.2`. The active-floor case uses `nu=1e-4`, `nu_floor=2e-4`; the inactive-floor case swaps those values. The three laws are log, Reichardt and Spalding.

No ship geometry or experimental drag value is used. The engineering link is limited to the credibility of wall-coefficient gradients that may later enter a SUBOFF drag sensitivity calculation.

## 2. Method

1. Build a deterministic equilibrium D3Q19 distribution on the synthetic field.
2. Evaluate the existing broadcastable implicit wall-law solver in FP64.
3. Apply `tau_w` through `guo_body_force_d3q19` without detaching the coefficient path.
4. Define the wall-force objective `J = 0.5 ||f_forced - f_equilibrium||_2^2`.
5. Obtain AD gradients for `nu`, `nu_floor`, `kappa`, and `b`.
6. Independently re-evaluate the forward objective at central perturbations with relative step `1e-6`.
7. Compare nonzero gradients by relative error and semantically zero gradients by absolute error.

Thresholds were fixed before the run: nonzero AD/FD relative error `<=1e-6`; zero-gradient absolute error `<=1e-12`; every objective must be finite and positive. The evidence records SHA-256 hashes for the new wall-force module, the implicit solver, and the Guo kernel.

## 3. Numerical results

| metric | value |
|---|---:|
| cases | 6 |
| nonzero gradients | 16 |
| semantically zero gradients | 8 |
| minimum objective | 1.428052121701e-10 |
| maximum nonzero AD/FD relative error | 8.353275062251e-07 |
| maximum zero-gradient absolute error | 0.000000000000e+00 |

| law | floor case | objective | dJ/dnu | dJ/dnu_floor | dJ/dkappa | dJ/db |
|---|---|---:|---:|---:|---:|---:|
| log | active_floor | 1.428052e-10 | 0.000000e+00 | 5.105684e-07 | 6.131726e-10 | -4.186661e-11 |
| log | inactive_floor | 1.428052e-10 | 5.105684e-07 | 0.000000e+00 | 6.131726e-10 | -4.186661e-11 |
| reichardt | active_floor | 2.384786e-10 | 0.000000e+00 | 1.667400e-06 | 3.793985e-10 | 0.000000e+00 |
| reichardt | inactive_floor | 2.384786e-10 | 1.667400e-06 | 0.000000e+00 | 3.793985e-10 | 0.000000e+00 |
| spalding | active_floor | 2.517025e-10 | 0.000000e+00 | 1.592515e-06 | 6.694709e-10 | -3.452440e-11 |
| spalding | inactive_floor | 2.517025e-10 | 1.592515e-06 | 0.000000e+00 | 6.694709e-10 | -3.452440e-11 |

The active floor routes the entire viscosity derivative to `nu_floor` and gives exactly zero `dJ/dnu`; the inactive floor does the reverse. Reichardt has exactly zero `dJ/db`, while log and Spalding have nonzero intercept gradients. The viscosity parameter dominates the objective gradient in every case; `kappa` is second among the nonzero law coefficients.

## 4. Figure

Figure 1 is embedded in the published progress report: the left panel shows absolute AD gradient magnitudes on a log scale, and the right panel compares AD with central finite differences. The repository retains only JSON/MD/TXT evidence as required, so the PNG is not committed.

## 5. Notes, pitfalls and limits

- Adversarial probing found that zero tangential speed produced a NaN velocity gradient through `sqrt(0)`. The inactive square-root branch is now evaluated at one, yielding a finite exact-zero velocity gradient; a dedicated regression test covers it.
- The first evidence-gate test exposed a real audit gap: changing a raw AD value while leaving derived error fields untouched was initially accepted. The checker now recomputes absolute and relative errors from raw AD/FD pairs and rejects inconsistent derived fields.
- The probe uses a synthetic near-wall field. It demonstrates gradient existence, routing, magnitude and AD/FD consistency; it does not demonstrate SUBOFF `C_T` accuracy, mesh convergence, turbulence-model validity, or engineering usability.
- The underlying solver intentionally rejects the exact `nu_floor == nu` kink. This probe stays away from that non-differentiable point.
- FP32 is exercised only as a finite-output smoke test; the quantitative AD/FD claim is FP64.
- No experimental reference is available for this closure-level objective. The reference qualification is therefore numerical, not physical.

## 6. Error judgment and independent review

The maximum nonzero AD/FD relative error is `8.353275062251e-07`, and the maximum semantically zero absolute error is `0.000000000000e+00`. For the numerical gradient-consistency question, the error is below 3%. For the engineering question `C_T` relative error `<3%`, no reference was run, so the result is **not assessed** rather than passed.

The implementation and numerical gate are complete; independent engineering review remains pending. This work does not replace professional review or sign-off for ship applications.

## 7. Reproduction

```text
PYTHONPATH=src python3 tools/theme-adapp-1230-1924-95_wall_force_probe.py --output docs/theme-adapp-1230-1924-95/results.json
PYTHONPATH=src python3 tools/theme-adapp-1230-1924-95_wall_force_probe.py --check docs/theme-adapp-1230-1924-95/results.json
PYTHONPATH=src python3 -m pytest -q tests/test_theme-adapp-1230-1924-95_wall_force_ad.py
PYTHONPATH=src python3 -m pytest -q tests/test_theme-adapp-1230-1924-95_wall_force_ad.py tests/test_theme_adapp_1229_2117_11_wall_field_ad.py tests/test_theme-adapp-1230-1745-27_wall_low_speed.py tests/test_theme_adapp_1230_0441_45_spalding_second_order.py
```

The probe and checker exited 0. The focused pytest run reported 16 passed, 0 failed, 0 skipped. A queued regression run covering the new probe plus the existing wall-law field, low-speed and second-order suites reported 102 passed, 0 failed, 0 skipped.
