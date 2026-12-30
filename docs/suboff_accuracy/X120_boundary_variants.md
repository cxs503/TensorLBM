# X120 — production boundary-variant micro audit

**Adjudication: FALSIFIED.** Production variants are active within 80 steps; the predeclared causal-inactivity prediction is falsified. Differences remain transient and cannot establish a physical sensitivity bound.

## Scope and method

The unmodified production bare-hull runner is executed at L=20 and L=30 for 80 steps with Re=1000, u_in=0.06, D3Q19 BGK-Smagorinsky, and the production wall-model path. Five boundary wrappers are compared: production non-equilibrium far field, equilibrium inlet, full-distribution zero-gradient outlet, lateral Dirichlet, and lateral free slip. A baseline repeat tests determinism. A seeded synthetic non-equilibrium boundary state tests operator activity independently of causal arrival time.

C_T normalization: `C_T = F_x / (0.5 * rho * u_in^2 * S_analytic), rho=1; S_analytic is the production analytic bare-hull wetted area`. Every C_T below is diagnostic and explicitly not stationary; the main-anchor reference is not applicable at Re=1000.

## Geometry gates

| L | Cb | Cb error % | L/D | L/D error % | D/L | D/L error % | pass |
|---:|---:|---:|---:|---:|---:|---:|:---:|
| 20 | 0.7919 | 1.0125 | 8.57 | 0 | 0.11668 | 0.0508031 | True |
| 30 | 0.7919 | 1.0125 | 8.57 | 0 | 0.11668 | 0.0508031 | True |

## Production force histories

| L | arm | C_T mean | F_x mean | half diff % | trend % | CI95 % | status | wall s |
|---:|:---|---:|---:|---:|---:|---:|:---:|---:|
| 20 | x120_L20_baseline | 0.2707864514 | 0.06156348729 | 9.71638 | 14.8504 | n/a | 未定常 (warmup_lt_2_ftt) | 12.5915 |
| 20 | x120_L20_equilibrium_inlet | 0.2789867062 | 0.06342782089 | 7.44437 | 8.57604 | n/a | 未定常 (warmup_lt_2_ftt) | 15.2987 |
| 20 | x120_L20_full_zero_gradient_outlet | 0.2703772448 | 0.06147045388 | 9.75047 | 15.3799 | n/a | 未定常 (warmup_lt_2_ftt) | 13.4307 |
| 20 | x120_L20_dirichlet_sides | 0.2709288136 | 0.06159585342 | 9.32749 | 15.2506 | n/a | 未定常 (warmup_lt_2_ftt) | 17.886 |
| 20 | x120_L20_free_slip_sides | 0.2691511317 | 0.06119169621 | 9.54037 | 15.3132 | n/a | 未定常 (warmup_lt_2_ftt) | 13.8476 |
| 20 | x120_L20_baseline_repeat | 0.2707864514 | 0.06156348729 | 9.71638 | 14.8504 | n/a | 未定常 (warmup_lt_2_ftt) | 12.4543 |
| 30 | x120_L30_baseline | 0.06734228992 | 0.03444821158 | 17.8107 | 42.2548 | n/a | 未定常 (warmup_lt_2_ftt) | 36.5015 |
| 30 | x120_L30_equilibrium_inlet | 0.06736232375 | 0.03445845967 | 17.7584 | 41.8129 | n/a | 未定常 (warmup_lt_2_ftt) | 35.008 |
| 30 | x120_L30_full_zero_gradient_outlet | 0.06736048103 | 0.03445751704 | 18.1116 | 42.5746 | n/a | 未定常 (warmup_lt_2_ftt) | 35.8213 |
| 30 | x120_L30_dirichlet_sides | 0.06722829024 | 0.03438989629 | 17.717 | 41.6089 | n/a | 未定常 (warmup_lt_2_ftt) | 50.6225 |
| 30 | x120_L30_free_slip_sides | 0.06742044914 | 0.03448819307 | 18.9895 | 43.7952 | n/a | 未定常 (warmup_lt_2_ftt) | 37.7112 |
| 30 | x120_L30_baseline_repeat | 0.06734228992 | 0.03444821158 | 17.8107 | 42.2548 | n/a | 未定常 (warmup_lt_2_ftt) | 37.6801 |

## Pairwise production deltas

| L | max |C_T difference| | max force difference | baseline repeat max |C_T difference| |
|---:|---:|---:|---:|
| 20 | 0.02151988043 | 0.004892559722 | 0 |
| 30 | 0.002074078162 | 0.00106097199 | 0 |

### Baseline-relative mean differences

| L | variant | mean C_T difference % | max |C_T difference| |
|---:|:---|---:|---:|
| 20 | equilibrium_inlet | 2.9831412 | 0.01494610262 |
| 20 | full_zero_gradient_outlet | 0.15123211 | 0.00406311841 |
| 20 | dirichlet_sides | 0.052559764 | 0.002460584843 |
| 20 | free_slip_sides | 0.605744 | 0.01342122067 |
| 30 | equilibrium_inlet | 0.029744834 | 0.001121645507 |
| 30 | full_zero_gradient_outlet | 0.027009263 | 0.0004839194068 |
| 30 | dirichlet_sides | 0.16942735 | 0.0005019545524 |
| 30 | free_slip_sides | 0.11599529 | 0.001882234899 |

## Synthetic operator-activity probe

| variant | max population delta | changed populations | active | contract | pass |
|:---|---:|:---:|:---:|:---|:---:|
| baseline | 0 | 0 | False | reference operator | True |
| equilibrium_inlet | 0.0004775894253 | 320 | True | incoming x- populations equal far-field equilibrium | True |
| full_zero_gradient_outlet | 0.001058812895 | 1704 | True | all x+ populations equal the adjacent interior plane | True |
| dirichlet_sides | 0.0004780312553 | 2496 | True | incoming lateral populations equal far-field equilibrium | True |
| free_slip_sides | 0.001058902159 | 2496 | True | lateral specular reflection conserves total mass | True |

## Interpretation and limits

- Production maximum absolute C_T difference: `0.02151988043`.
- Production maximum absolute force difference: `0.004892559722` lattice force units.
- Baseline-repeat maximum absolute C_T difference: `0`.
- The 80-step window is shorter than one hull flow-through at both scales. It cannot establish a physical boundary-sensitivity bound, grid convergence, or main-anchor accuracy.
- Production variants are active within 80 steps, so the predeclared zero-difference prediction is falsified. The nearest-boundary acoustic round trip is shorter than 80 steps at both scales; advective travel time alone was not a valid causal bound.
- No remote or GPU job was used. No experimental C_T error is claimed; the <3% main-anchor question is not applicable to this Re=1000 diagnostic.

## Reproduce

```bash
PYTHONPATH=src python3 tools/suboff_accuracy/x120_boundary_variants.py --run
PYTHONPATH=src python3 tools/suboff_accuracy/x120_boundary_variants.py --check
PYTHONPATH=src python3 -m pytest tools/suboff_accuracy/x120_test_boundary_variants.py -q
```

Status: pending independent review.
