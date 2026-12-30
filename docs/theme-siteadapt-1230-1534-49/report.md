# Hard-mask GEMM/eager numerical equivalence

## Case

FP64 D3Q19 hard sphere on an 8 x 10 x 20 grid, 20 steps, Zou-He inlet,
convective outlet, and free-slip lateral walls. The initial field is a
uniform equilibrium plus deterministic off-equilibrium noise.

## Method

The eager production step is the reference. Both split and packed GEMM
collision forms use the same initial state, mask, boundary specifications,
and 20-step rollout. Raw final states and per-step histories are stored in
`results.json`; `--check` recomputes every comparison from those raw values.

## Results

| Arm | Final state max rel | C_D history max rel | Final energy rel |
|---|---:|---:|---:|
| split vs eager | 3.990e-15 | 8.659e-16 | 0.000e+00 |
| packed vs eager | 4.127e-15 | 1.152e-15 | 0.000e+00 |

Maximum equivalence metric: 4.127e-15
(predeclared tolerance 1.0e-10).

Negative controls:

- tau +1% final-state relative difference: 3.617e-02
- mask shifted by one x cell final-state relative difference: 1.249e-01

## Reference qualification and limitations

The reference is the eager discrete operator, not an experiment or a
grid-converged engineering solution. The startup C_D history is transient
and is used only for paired numerical equivalence. This work does not
establish engineering acceptance or replace independent verification.

Evidence gate status: `PASS`; engineering acceptance:
`pending-independent-verification`.
