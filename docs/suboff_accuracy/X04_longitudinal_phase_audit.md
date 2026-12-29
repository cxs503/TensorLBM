# X04 — longitudinal lattice-phase audit of the production SUBOFF mask

## Scope and independence

- Replayed six X01 baseline ladder rows with an independent exposed-face walk.
- Enumerated all 512 phases on the 8 x 8 x 8 grid at L=40.
- Enumerated an 8-point x-only sweep at L=60 with y=z=0.
- Shared with X01: production mask builder, analytic profile, and analytic area/volume reference.
- Independent here: three-axis phase enumeration, face walk, best-phase search, and claim disposition.
- No solver step, force history, C_T, stationarity result, or remote job is part of this audit.

## Reproduction gates

| gate | result | key number |
|---|---|---:|
| archive reproduction <= 1e-12 | True | 0.000e+00 |
| full grid rows = 512 | True | 512 |
| x-sweep rows = 8 | True | 8 |
| magnitude counterexamples >= 3 | True | 9 |
| all metrics finite | True | True |

## Full 8 x 8 x 8 grid at L=40

| metric | baseline (0,0,0) | baseline abs error | best phase | best value | best abs error | improvement | counterexample |
|---|---:|---:|---|---:|---:|---:|---|
| volume_ratio | 1.16051147101 | 0.160511 | (0.250,0.250,0.250) | 0.99999557597 | 4.42403e-06 | 0.160507 | True |
| area_proj_ratio | 1.09989923349 | 0.0998992 | (0.375,0.000,0.375) | 0.97686768862 | 0.0231323 | 0.0767669 | True |
| area_face_ratio | 1.42115247517 | 0.421152 | (0.000,0.375,0.375) | 1.1559234617 | 0.155923 | 0.265229 | True |

## Longitudinal-only slice at L=40 (y=z=0)

| metric | baseline abs error | best x phase | best abs error | improvement | counterexample |
|---|---:|---:|---:|---:|---|
| volume_ratio | 0.160511 | 0.875 | 0.158666 | 0.00184501 | True |
| area_proj_ratio | 0.0998992 | 0.625 | 0.0897484 | 0.0101508 | True |
| area_face_ratio | 0.421152 | 0.625 | 0.413235 | 0.00791728 | True |

## x-only sweep at L=60 (y=z=0)

| metric | min | max | spread | baseline abs error | best x phase | improvement | counterexample |
|---|---:|---:|---:|---:|---:|---:|---|
| volume_ratio | 0.973072092511 | 0.981818807949 | 0.00874672 | 0.0241946 | 0.375 | 0.00601337 | True |
| area_proj_ratio | 1.0104776427 | 1.02145191396 | 0.0109743 | 0.0150446 | 0.125 | 0.00456694 | True |
| area_face_ratio | 1.32482552003 | 1.33890069156 | 0.0140752 | 0.328344 | 0.125 | 0.00351879 | True |

## Interpretation and limits

- A counterexample means the X01 baseline is not the best sampled phase for that metric; it does not prove a hydrodynamic C_T improvement.
- The 8-level grid is finite. A best sampled phase is not proven to be the continuous global optimum.
- Projected area and staircase face area are geometry diagnostics only; no pressure/friction decomposition is used.
- The analytic profile is treated as the reference; transcription of the underlying offset table is outside this audit.
- Verdict: **PASS**; pending independent review.

## Reproduction

```bash
PYTHONPATH=src:. python3 tools/suboff_accuracy/x04_longitudinal_phase_audit.py --out docs/suboff_accuracy/X04_longitudinal_phase_audit.json --md docs/suboff_accuracy/X04_longitudinal_phase_audit.md
PYTHONPATH=src:. python3 tools/suboff_accuracy/x04_longitudinal_phase_audit.py --check
PYTHONPATH=src:. pytest -q tools/suboff_accuracy/x04_test_longitudinal_phase_audit.py
```
