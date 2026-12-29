# X58 — adversarial audit of the X17 viscosity stall floor

## 1. Case and frozen criterion

Object: the production packed D3Q19 BGK GEMM collision on the X17 one-cell pure-stress probe. Anchor Re=1.1647e+07, L=60, u_in=0.06, tau=0.5000009272774105, delta=9.27277410523e-07.
X17 published floor: 0.0111252699416. X58 PASS gate: |e| <= 5%, where e=nu_eff/nu_intended-1. No C_T is produced; protocol stationarity is not applicable.

## 2. Method

The production collision is unchanged. X58 independently reconstructs the stress mode, runs a 61-point logarithmic amplitude scan at 600 steps, repeats the predeclared max-range below-floor counterexample at 120/600/1200/2400/4800 steps, and compares a log-linear decay fit with a two-point endpoint estimator. The fp64 arm is checked against the analytical trace eps*(1-1/tau)^n.

## 3. Results

### Published-point reproduction

| eps | X17 e | X58 log-fit e | relative difference | result |
|---:|---:|---:|---:|:---:|
| 0.03 | -0.0106555173585 | -0.0106555173585 | 0.000e+00 | PASS |
| 0.01 | -0.047493169915 | -0.047493169915 | 0.000e+00 | PASS |

### Dense amplitude scan

Below-floor amplitudes: 54/61. Log-fit PASS: 9. Both-estimator PASS: 9. Adjacent below-floor decision changes: 9.

The complete machine-readable scan is in the companion JSON. The table lists every below-floor amplitude passed by both estimators.

| eps | log-fit e | endpoint e | log-fit | endpoint |
|---:|---:|---:|:---:|:---:|
| 0.00201333942322 | 0.00174104931051 | 0.00381635070131 | PASS | PASS |
| 0.00341995189335 | 0.0292839533545 | 0.0403321208934 | PASS | PASS |
| 0.00408057154674 | -0.0156650512847 | -0.0135673180054 | PASS | PASS |
| 0.00531829589694 | 0.00206627427829 | 0.0127485960404 | PASS | PASS |
| 0.00580928919286 | -0.00947301698305 | -0.00334332634186 | PASS | PASS |
| 0.008270371084 | -0.0291903359144 | -0.0319834650405 | PASS | PASS |
| 0.00903390452322 | -0.0136253857723 | -0.0135190114115 | PASS | PASS |
| 0.0098679285495 | -0.0395624062981 | -0.0395238684202 | PASS | PASS |
| 0.0107789509627 | -0.0338973354963 | -0.0321575577113 | PASS | PASS |

### Selected counterexample and window sensitivity

Selected eps=0.00531829589694; five-window log-fit e range=0.198772559317 (19.877256 percentage points).

| steps | log-fit e | endpoint e | log-fit | endpoint |
|---:|---:|---:|:---:|:---:|
| 120 | 0.0769616794456 | 0.0585979728988 | FAIL | FAIL |
| 600 | 0.00206627427829 | 0.0127485960404 | PASS | PASS |
| 1200 | -0.0130097968269 | -0.00642080915303 | PASS | PASS |
| 2400 | -0.0911464741687 | -0.0723085395038 | FAIL | FAIL |
| 4800 | -0.121810879871 | -0.102717164447 | FAIL | FAIL |

### fp64 control

Maximum relative error against eps*c^n: 1.944e-14.

## 4. Acceptance

| check | result |
|:---|:---:|
| published_points_reproduced | PASS |
| at_least_three_below_floor_fit_passes | PASS |
| at_least_three_below_floor_both_estimator_passes | PASS |
| nonmonotone_adjacent_below_floor_pair | PASS |
| selected_window_range_at_least_5pp | PASS |
| selected_estimators_agree_at_all_windows | PASS |
| fp64_control_max_rel_le_1e-12 | PASS |

Overall: PASS.

## 5. Interpretation and limits

A monotone stall floor requires every amplitude below the floor to fail. Any below-floor PASS therefore falsifies that predicate; adjacent decision changes demonstrate non-monotonicity directly. Large window spread further shows that a single bisection window cannot define a physical stall boundary.

This is an operator-level rounding audit, not a hull-flow accuracy result. It does not measure the actual SUBOFF stress distribution, wall-model closure, C_T, or statistical stationarity. The X17 shear-wave comparison remains a diagnostic extrapolation, not a validated hull-flow diagnosis.

## 6. Reproduction

```bash
PYTHONPATH=$PWD/src python3 tools/suboff_accuracy/x58_viscosity_floor_audit.py --out docs/suboff_accuracy/X58_viscosity_floor_audit.json --md docs/suboff_accuracy/X58_viscosity_floor_audit.md
PYTHONPATH=$PWD/src python3 tools/suboff_accuracy/x58_viscosity_floor_audit.py --check
```
