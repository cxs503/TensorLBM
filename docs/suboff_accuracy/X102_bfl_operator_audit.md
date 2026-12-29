# X102 — nonuniform D3Q19 BFL operator and force-ledger audit

## Scope

The production BFL scatter is reconstructed independently for arbitrary nonuniform populations, both q branches, four boundary fractions, and both force frames. The production SUBOFF boundary masks are then evaluated at L=20 and L=40 with eight longitudinal phases to separate interpolation and moving-wall density sources.

## Synthetic operator matrix

- Cases: **720** (expected 720).
- Maximum residuals: population **0.000e+00**, mass **0.000e+00**, momentum **0.000e+00**, force **0.000e+00**.
- Tolerance: **1.0e-12**; pass: **True**.

## Key result

The uniform-field phase audit gives a maximum total density source of **6.000000e-02** and a maximum interpolation contribution of **6.000000e-02**. The moving-wall correction contributes at most **2.928697e-09**, a maximum ratio of **4.881e-08** to the total source. Thus, in this uniform-field mask audit, the large source is interpolation-dominated; the moving correction has only a small local mass leakage associated with the finite-precision link normal.

## SUBOFF phase decomposition

| L | phase | active links | total max abs | interpolation max abs | correction max abs | correction sum | max residual | pass |
|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| 20 | 0.000 | 794 | 2.000000e-02 | 2.000000e-02 | 1.192093e-09 | -5.620504e-16 | 0.000e+00 | True |
| 20 | 0.125 | 778 | 2.000000e-02 | 2.000000e-02 | 1.192093e-09 | -5.065393e-16 | 0.000e+00 | True |
| 20 | 0.250 | 778 | 2.000000e-02 | 2.000000e-02 | 1.192093e-09 | -4.371503e-16 | 0.000e+00 | True |
| 20 | 0.375 | 778 | 2.000000e-02 | 2.000000e-02 | 1.192093e-09 | -3.955170e-16 | 0.000e+00 | True |
| 20 | 0.500 | 778 | 2.000000e-02 | 2.000000e-02 | 1.192093e-09 | -4.926615e-16 | 0.000e+00 | True |
| 20 | 0.625 | 810 | 2.000000e-02 | 2.000000e-02 | 1.192093e-09 | -4.510281e-16 | 0.000e+00 | True |
| 20 | 0.750 | 810 | 2.000000e-02 | 2.000000e-02 | 1.192093e-09 | -4.510281e-16 | 0.000e+00 | True |
| 20 | 0.875 | 810 | 2.000000e-02 | 2.000000e-02 | 1.192093e-09 | -5.065393e-16 | 0.000e+00 | True |
| 40 | 0.000 | 2986 | 4.000000e-02 | 4.000000e-02 | 2.518800e-09 | -3.827381e-08 | 0.000e+00 | True |
| 40 | 0.125 | 3010 | 6.000000e-02 | 6.000000e-02 | 2.518800e-09 | -1.000650e-08 | 0.000e+00 | True |
| 40 | 0.250 | 3010 | 6.000000e-02 | 6.000000e-02 | 2.518800e-09 | -1.000650e-08 | 0.000e+00 | True |
| 40 | 0.375 | 3018 | 6.000000e-02 | 6.000000e-02 | 2.518800e-09 | -3.706532e-08 | 0.000e+00 | True |
| 40 | 0.500 | 3018 | 4.728847e-02 | 4.728847e-02 | 2.518800e-09 | -3.706532e-08 | 0.000e+00 | True |
| 40 | 0.625 | 2994 | 5.000000e-02 | 5.000000e-02 | 2.928697e-09 | -3.351994e-08 | 0.000e+00 | True |
| 40 | 0.750 | 2986 | 5.000000e-02 | 5.000000e-02 | 2.928697e-09 | -3.351994e-08 | 0.000e+00 | True |
| 40 | 0.875 | 2962 | 4.000000e-02 | 4.000000e-02 | 2.518800e-09 | -3.078049e-08 | 0.000e+00 | True |

## Analytic controls

- Full-direction symmetric mask: mass delta **-2.082e-17**, momentum delta **[0.11999999999999997, 0.0, 0.0]**; expected momentum **[0.12, 0, 0]**.
- Single-link counterexample: mass delta **-2.000000e-02**; expected **-0.02**.
- Controls pass: **True**.

## Interpretation and limits

The moving-wall correction has zero mass only when the masked weighted link sum `sum(w_d c_d · u_w)` vanishes. A full symmetric D3Q19 set satisfies this identity and gives momentum `2 rho u_w`; a single link does not. The phase table quantifies where production SUBOFF masks violate the mass identity rather than assuming that tangential wall velocity guarantees local mass conservation.

This is an operator audit. It does not establish a resistance error, grid convergence, stationarity, or experimental agreement. No C_T is reported, so the <3% experimental-error question is not applicable.

## Adversarial review

- **Medium — same-executor limitation:** the independent reconstruction and production calls were executed by the same agent; no second model or external reviewer has repeated the result.
- **Medium — scope limit:** the 720-case matrix is float64 with scalar boundary fractions. Float32, tensor-valued fractions, D3Q27, moving geometry, and long solver runs were not checked.
- **Medium — physics limit:** exact reproduction of the production force ledger does not prove that its sign or normalization closes a physical control-volume momentum balance. That requires a separate solver-level experiment.
- **Low — shared constants:** the reconstruction uses the production lattice constants and opposite map. It independently reconstructs the scatter and ledger arithmetic, not the lattice definition itself.
- **Checks not run:** solver steps, C_T, stationarity, grid convergence, experimental comparison, and an independent control-volume force observation.
- **Overstated claims avoided:** no accuracy improvement, wall-model fix, or main-anchor compliance is claimed.
- **Disposition:** approve with notes as a deterministic operator regression and root-cause decomposition; request independent review before using it to modify the production wall treatment.

## Reproduction

```bash
PYTHONPATH=$PWD/src python3 tools/suboff_accuracy/x102_bfl_operator_audit.py --check
PYTHONPATH=$PWD/src pytest -q tools/suboff_accuracy/x102_test_bfl_operator_audit.py
```
