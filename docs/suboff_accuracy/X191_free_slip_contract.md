# X191 — strict specular free-slip evidence contract

## Scope and reference qualification

- Additive repair of the X133-F6 evidence-contract defect; no existing file is modified.
- Reference: independent D3Q19 mirror map defined by flipping only the wall-normal velocity component.
- Production references: `free_slip_cells_3d` and the X120 `free_slip_sides` wrapper.
- No SUBOFF solver step, C_T, stationarity assessment, remote job, or GPU is used.
- The experimental resistance anchor is not applicable to this algebraic contract audit.

## Results

- Mirror directions exact: **3/3 axes, 19/19 directions each**.
- Production operator cases exactly equal to the independent reference: **24/24**.
- Maximum production/reference population difference: **0.000e+00**.
- Maximum unmasked-cell difference: **0.000e+00**.
- Maximum invariant relative error: **1.186e-13**.
- Direction-dependent X120 wrapper: **4/4** lateral faces nontrivial; max difference **0.000e+00**.
- Legacy X120 direction-independent probe: exact specular operator changes **0** populations relative to the x-only reference.
- Legacy mass-only contract accepts the reverse permutation: **True**.
- Legacy mass-only predicate accepts wrong operators: **3/3**; strict specular gate accepts **0/3**.

### Wrong-operator controls

| operator | mass delta vs specular | max abs difference | legacy mass-only | strict specular |
|---|---:|---:|:---:|:---:|
| reverse | 4.547e-13 | 1.378e+00 | True | False |
| noop | 4.547e-13 | 9.783e-01 | True | False |
| bounce_back | 4.547e-13 | 1.356e+00 | True | False |

## Evidence-gate replay

- Predeclared single-concept mutations rejected: **16/16**.
- Semantics-preserving controls accepted: **4/4**.

## Interpretation limits

This repair establishes the correctness of the free-slip operator contract and the admissibility of its synthetic evidence. It does not establish a physical far-field boundary sensitivity bound, a stationary C_T, or main-anchor experimental accuracy. Independent review remains required.

## Reproduce

```bash
PYTHONPATH=src python3 tools/suboff_accuracy/x191_free_slip_contract.py --run
PYTHONPATH=src python3 tools/suboff_accuracy/x191_free_slip_contract.py --check
PYTHONPATH=src python3 -m pytest -q tools/suboff_accuracy/x191_test_free_slip_contract.py
```

Status: pending independent review.
