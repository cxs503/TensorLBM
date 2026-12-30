# Spalding wall-law second-order AD regression

## 1. Case introduction

The differentiable wall-law field solves the implicit equilibrium relation

`R(x; theta) = x f(y x / max(nu, nu_floor); kappa, b) - u = 0`

for friction velocity `x = u_tau`. First-order parameter gradients are used by wall-model sensitivity studies, but second-order information is required by curvature-aware optimization and uncertainty propagation. The pre-fix Spalding backward called a bisection-based inverse inside another implicit backward; differentiating its Boolean branch selections produced an incorrect Hessian.

| item | value |
|---|---|
| velocity field | [0.03, 0.08] |
| wall distance `y` | 1.5 |
| `kappa` | 0.41 |
| `b` | 5.2 |
| viscosity regimes | active and inactive `nu_floor` |
| arithmetic | FP64 |
| central-difference step | 1e-06 |
| HVP relative-L2 limit | 1e-06 |

This is a numerical AD study supporting SUBOFF wall-model parameter optimization. It is not a physical drag prediction.

## 2. Method

The forward root is unchanged. The repair adds an analytic first derivative for Spalding's inverse `u+ = Y^-1(y+)`, using `Y_u`, `Y_kappa`, and `Y_a` from the closed-form Spalding law. That derivative is then used inside the existing implicit wall-law backward, making the Hessian differentiable without differentiating bisection branch choices.

For each law, floor regime, and parameter direction, the tool computes an autograd Hessian-vector product and compares it with a central difference of the first-order AD gradient. Exact-zero branches are checked as exact-zero controls rather than being assigned a relative error. A frozen copy of the pre-fix backward is retained in the tool as a negative control.

## 3. Calculation results

- Current HVP checks within `1e-6`: 36/36.
- Maximum current HVP relative-L2 deviation: 1.787064e-07.
- First-order checks within `1e-6`: 6/6.
- Maximum first-order relative-L2 deviation: 5.640757e-09.
- Pre-fix negative-control failures: 5/6; maximum relative-L2 deviation 6.586640e+00.
- Current `gradgradcheck`: True; pre-fix Spalding `gradgradcheck` rejected: True.
- Forward bitwise equivalence: True; first-order bitwise equivalence: True.

Spalding HVP magnitudes and deviations:

| floor regime | parameter | HVP L2 | gradient-FD L2 | relative L2 |
|---|---|---:|---:|---:|
| active_floor | u | 6.449902e-03 | 6.449902e-03 | 6.105e-11 |
| active_floor | y | 1.079519e-04 | 1.079519e-04 | 1.194e-10 |
| active_floor | nu | 0.000000e+00 | 0.000000e+00 | 0.000e+00 |
| active_floor | nu_floor | 2.409793e+00 | 2.409794e+00 | 9.723e-08 |
| active_floor | kappa | 8.841080e-05 | 8.841080e-05 | 6.269e-10 |
| active_floor | b | 1.194536e-06 | 1.194536e-06 | 7.531e-10 |
| inactive_floor | u | 6.449902e-03 | 6.449902e-03 | 6.105e-11 |
| inactive_floor | y | 1.079519e-04 | 1.079519e-04 | 1.194e-10 |
| inactive_floor | nu | 2.409793e+00 | 2.409794e+00 | 9.723e-08 |
| inactive_floor | nu_floor | 0.000000e+00 | 0.000000e+00 | 0.000e+00 |
| inactive_floor | kappa | 8.841080e-05 | 8.841080e-05 | 6.269e-10 |
| inactive_floor | b | 1.194536e-06 | 1.194536e-06 | 7.531e-10 |

Pre-fix negative control:

| parameter | relative L2 | within 1e-6 |
|---|---:|---|
| u | 3.973e-01 | False |
| y | 2.614e-01 | False |
| nu | 0.000e+00 | True |
| nu_floor | 6.587e+00 | False |
| kappa | 8.168e-01 | False |
| b | 1.965e-01 | False |

The zero `nu` entry in the active-floor regime and zero `nu_floor` entry in the inactive-floor regime are expected exact-zero controls.

## 4. Figure

The published progress report embeds a logarithmic comparison of current and pre-fix HVP relative-L2 deviations. A flow-field cloud is not applicable because this task audits derivatives of a scalar wall-law objective rather than predicting a physical field. The repository evidence is JSON/Markdown only.

## 5. Notes and limitations

- The finite-difference reference qualifies the discrete FP64 objective only; it is not an experimental reference.
- The study covers first- and second-order derivatives on a tiny deterministic field. It does not establish production-scale performance, distributed AD, or physical SUBOFF accuracy.
- The exact-zero velocity convention and the hard viscosity-floor kink are unchanged.
- The executor is not an independent verifier. Engineering acceptance remains pending.

## 6. Error judgment

- Numerical HVP deviation: 1.787064e-07 relative = 1.787064e-05%; **<3%, yes** against the predeclared numerical limit `1e-6` relative-L2.
- Numerical first-order deviation: 5.640757e-09 relative = 5.640757e-07%; **<3%, yes** against the same numerical reference.
- Pre-fix HVP deviation: 6.586640e+00 relative = 6.587e+02%; **<3%, no**, reproducing the defect.
- Physical SUBOFF `C_T` deviation: **not measured / not applicable**. No experimental or production drag reference is used in this AD study, so no physical `<3%` claim is made.

## 7. Reproduction

```bash
PYTHONPATH=$PWD/src python3 tools/theme_adapp_1230_0441_45_spalding_second_order.py --output docs/theme-adapp-1230-0441-45/results.json --markdown docs/theme-adapp-1230-0441-45/RESULTS.md
PYTHONPATH=$PWD/src python3 tools/theme_adapp_1230_0441_45_spalding_second_order.py --check --output docs/theme-adapp-1230-0441-45/results.json
PYTHONPATH=$PWD/src python3 -m pytest -q tests/test_theme_adapp_1230_0441_45_spalding_second_order.py
```

Recorded pytest total: 242 passed, 0 failed, 0 skipped. Independent review is pending.
