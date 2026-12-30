# DONE — implementation complete, pending independent verification — 7/7 gradients reproduced; 12/12 mutations rejected

## 1. Case introduction

The case is the differentiable SUBOFF bare-hull drag chain. Seven geometric axes are exposed by the solver, but only four affect the bare-hull objective: `r_over_l`, `l_over_d_mult`, `nose_len_mult`, and `stern_len_mult`. The other three (`sail_scale`, `fin_scale`, `sail_x_mult`) parameterize appendages and are structural zeros for this objective. The archived table used L=12, 50 steps, FP64, and the GEMM route; this audit reproduces that numerical case and tests whether its optimization ranking is supported by stronger evidence.

| Item | Value |
|---|---|
| Baseline drag coefficient | 7.3630957250792619 |
| Grid length L | 12 |
| Steps | 50 |
| Reynolds number | 1000 |
| Inlet speed | 0.06 |
| Density | 1 |
| Soft-geometry epsilon | 0.5 |
| Initialization | rest |
| Solver route | GEMM, FP64 |

## 2. Method

The audit treats `docs/evidence/ad_opt1/m36124_sensitivity.json` as a claim, not as a reference. It creates a fresh `SuboffAdGeometry` for every evaluation, computes reverse-mode AD gradients, repeats the AD run for bitwise reproducibility, and evaluates central differences at the predeclared steps `3e-4`, `1e-4`, and `3e-5`. Raw plus/minus losses are retained. The strict gate recomputes every finite-difference gradient, metric, ranking, archive delta, and summary flag; it also verifies UTC time, full commit id, source-file hashes, exact key sets, finite real values, and repository-relative archive paths.

The mutation audit applies twelve predeclared corruptions. The archived schema-only consumer is modeled as requiring the old keys and performing no semantic checks; this is a limitation of the old evidence format, not a claim that a production validator existed.

## 3. Results

| Parameter | AD | Archived AD | FD h=3e-4 | FD h=1e-4 | FD h=3e-5 |
|---|---:|---:|---:|---:|---:|
| `r_over_l` | -9.218822396688e+01 | -9.218822396688e+01 | -9.219083086281e+01 | -9.218851359841e+01 | -9.218824997936e+01 |
| `l_over_d_mult` | -3.191990111072e+00 | -3.191990111072e+00 | -3.191991066786e+00 | -3.191990881870e+00 | -3.191992427295e+00 |
| `nose_len_mult` | -9.176279836590e-02 | -9.176279836590e-02 | -9.176279056907e-02 | -9.176279755163e-02 | -9.176279853011e-02 |
| `stern_len_mult` | -2.318951072257e-01 | -2.318951072257e-01 | -2.318952317607e-01 | -2.318951210789e-01 | -2.318951085822e-01 |

| Metric | Measured | Predeclared limit |
|---|---:|---:|
| Archive AD max relative difference | 4.537063403127e-16 | <= 1e-10 |
| FD active relative L2, worst step | 2.826013589563e-05 | <= 1e-4 |
| Structural-zero max absolute value | 0.000000000000e+00 | <= 1e-10 |
| Stable ranking across 3/3 steps | true | true |
| Bitwise repeated AD | true | true |

The active-parameter ranking is `r_over_l` > `l_over_d_mult` > `stern_len_mult` > `nose_len_mult` at AD and at all three finite-difference steps. The three appendage parameters remain exactly zero and are excluded from the optimization ranking.

Mutation audit: legacy schema-only false accepts = 12/12; strict rejections = 12/12.

![Sensitivity magnitude and step-sweep consistency](theme_adapp_1230_0722_12_sensitivity.png)

## 4. Figure

The left panel compares AD sensitivity magnitudes with the three finite-difference steps on a log scale. The right panel shows the active relative L2 error versus step size against the predeclared limit. A flow-field cloud is not included because this task audits gradient evidence and ranking integrity, not flow-field accuracy; no field-quality claim is made.

## 5. Notes, limitations, and review disposition

- The old artifact lacks source commit, full solver configuration, raw finite-difference losses, finite-value checks, a step sweep, and an explicit active/structural-zero partition. It is insufficient on its own for optimization-ranking evidence.
- The old script mutates leaf tensors through `.data`; an exception between perturbations could leave geometry state inconsistent. The new audit avoids in-place mutation by constructing fresh geometry objects.
- The archived table reports a 5% AD/FD check. That is a numerical consistency screen, not an engineering accuracy acceptance criterion.
- The archived file is internal numerical evidence, not an experimental reference; it has no experimental uncertainty qualification.
- This review shares the repository and executor context with the implementation. It is not an independent-model verification. Engineering usability remains pending independent review.
- Not run: experimental SUBOFF comparison, mesh/time convergence, turbulence-model adequacy, distributed AD, accelerator execution, and industrial sign-off.
- This computational evidence does not replace professional review or statutory approval for safety-related marine engineering.

Disposition: **request changes to reliance on the archived evidence alone**. The new source-bound artifact is internally consistent under the strict gate and is submitted for independent verification; no engineering PASS is claimed.

## 6. Error judgment

The independent AD gradients reproduce the archived values with maximum relative difference 4.537063403127e-16. The worst active AD/FD relative L2 error over the three steps is 2.826013589563e-05 (0.002826014%), and the structural-zero maximum is 0.000000000000e+00.

For the narrow question of numerical gradient consistency, the measured error is therefore **<3%**. For the engineering question “is SUBOFF drag within 3% of experiment?”, this task provides no answer: no experimental reference, mesh-converged production case, or qualified uncertainty budget is part of this audit. That engineering criterion is explicitly not assessed.

## Evidence identity

- Solver source commit: `478447d477351ae389a1429b1bfe5a2dcb4f31bc`
- Audit tool SHA-256: `cababe65a5badf4be7a239a7f20584f26d9d385fceb847396a0ee835049e828e`
- Pytest: 29 passed
- Strict check: `ok=true`, `failures=[]`
- Completion level: numerical reproducibility and evidence-gate behavior measured; independent engineering verification not run.

## Reproduction commands

```text
PYTHONPATH=src python3 tools/theme_adapp_1230_0722_12_sensitivity_audit.py --check docs/theme-adapp-1230-0722-12/theme_adapp_1230_0722_12_results.json
PYTHONPATH=src python3 tools/theme_adapp_1230_0722_12_sensitivity_audit.py --mutation-audit docs/theme-adapp-1230-0722-12/theme_adapp_1230_0722_12_results.json --out docs/theme-adapp-1230-0722-12/theme_adapp_1230_0722_12_mutations.json
PYTHONPATH=src python3 -m pytest -q tests/test_theme_adapp_1230_0722_12_sensitivity_audit.py
```

All three commands exited with code 0.
