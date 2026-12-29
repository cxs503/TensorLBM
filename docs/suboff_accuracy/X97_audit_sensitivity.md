# X97 — mixed-basis audit of the X12 C_T sensitivity ranking

Lane X97 of the SUBOFF accuracy campaign (shared protocol, 2026-12-29).
Machine-readable results: `X97_audit_sensitivity.json` (same directory).

## A. Reproducibility

Re-ran the X12 flow micro-smoke (L=12, Re=1000, u_in=0.06, eps=0.5, 400 steps, base + 7 perturbations).

| metric | value |
|---|---|
| rows | 7 |
| max relative diff (fx0/fx1/dC_T) | 0.000e+00 |
| bitwise | True |

## B. Elasticity decomposition

Each row's dC_T/C_T is split into the normalization part (-dS/S - 2 dU/U, C_T with the perturbed u/S but the base force) and the force-response part (dF/F).  The two parts sum to the row's total dC_T/C_T (max sum-check 0.000e+00).

| row | dparam | norm part | force part | total | norm el. | force el. | total el. |
|---|---|---|---|---|---|---|---|
| u_in_p1pct | 0.0100 | -1.9704e-02 | +1.5704e-02 | -3.9999e-03 | -1.9704 | +1.5704 | -0.4000 |
| re_p10pct | 0.1000 | +0.0000e+00 | -7.1379e-03 | -7.1379e-03 | +0.0000 | -0.0714 | -0.0714 |
| eps_m20pct | -0.2000 | +0.0000e+00 | -3.4051e-01 | -3.4051e-01 | -0.0000 | +1.7025 | +1.7025 |
| r_over_l_p1pct | 0.0100 | -1.0106e-02 | +1.8149e-03 | -8.2908e-03 | -1.0106 | +0.1815 | -0.8291 |
| l_over_d_p1pct | 0.0100 | +0.0000e+00 | -3.0344e-03 | -3.0344e-03 | +0.0000 | -0.3034 | -0.3034 |
| nose_len_p1pct | 0.0100 | +0.0000e+00 | -9.1566e-05 | -9.1566e-05 | +0.0000 | -0.0092 | -0.0092 |
| stern_len_p1pct | 0.0100 | +0.0000e+00 | -1.5332e-04 | -1.5332e-04 | +0.0000 | -0.0153 | -0.0153 |

## C. Mixed-basis detection

The X12 ranking lists 5 parameters more than once (partial vs total elasticity basis).

- **u_in**: u_in (inflow) (el -2.0000, impact 2.0000%, partial); u_in_p1pct (el -0.4000, impact 0.4000%, total)
- **r_over_l**: r_over_l (el 1.0206, impact 1.0206%, partial); r_over_l_p1pct (el -0.8291, impact 0.8291%, total)
- **l_over_d**: l_over_d_p1pct (el -0.3034, impact 0.3034%, total); l_over_d_mult (el 0.0000, impact 0.0000%, partial)
- **stern_len**: stern_len_p1pct (el -0.0153, impact 0.0153%, total); stern_len_mult (el 0.0000, impact 0.0000%, partial)
- **nose_len**: nose_len_p1pct (el -0.0092, impact 0.0092%, total); nose_len_mult (el 0.0000, impact 0.0000%, partial)

## D. Consistent-basis ranking

Ranking rebuilt on total (flow) elasticities only; S keeps its analytic -1 (no flow row).

| rank | param | elasticity | dparam | impact % | basis |
|---|---|---|---|---|---|
| 1 | eps_m20pct | 1.7025 | 0.2000 | 34.0509 | total |
| 2 | r_over_l_p1pct | -0.8291 | 0.0100 | 0.8291 | total |
| 3 | re_p10pct | -0.0714 | 0.1000 | 0.7138 | total |
| 4 | u_in_p1pct | -0.4000 | 0.0100 | 0.4000 | total |
| 5 | l_over_d_p1pct | -0.3034 | 0.0100 | 0.3034 | total |
| 6 | S (wetted area) | -1.0000 | 0.0008 | 0.0800 | partial |
| 7 | stern_len_p1pct | -0.0153 | 0.0100 | 0.0153 | total |
| 8 | nose_len_p1pct | -0.0092 | 0.0100 | 0.0092 | total |

## E. Step-count dependence

| metric | value |
|---|---|
| X12 u_in total elasticity (400 steps) | -0.4000 |
| X56 u_in central-log elasticity (60 steps) | -0.9332 |
| |abs| ratio | 2.33 |

different elasticity definitions (one-sided vs central-log) and different step counts (400 vs 60); indicative of transient-regime non-robustness, not an exact comparison

## F. eps window check

| metric | 400 steps (X12) | 800 steps (this lane) |
|---|---|---|
| dF_rel | -0.3405 | -0.3314 |
| dC_T_rel | -0.3405 | -0.3314 |
| elasticity | 1.7025 | 1.6572 |
| dC_T ratio | -- | 0.973 |

800 steps = 4 flow-throughs at L=12; still not stationary (protocol requires >=5)

## Findings and disposition

- **Major — mixed elasticity basis in the X12 ranking.**  The ranking lists u_in (and every other parameter with both an analytic and a flow row) twice: once with the partial (force-held-fixed) elasticity and once with the total (force-included) elasticity.  For u_in the two entries are -2.0 (analytic) and -0.40 (flow); the -2.0 is a normalization-only lever that does not describe the flow response to a u_in change, so the ranking's #2 position for u_in is not supported by the flow evidence.
- **Major — u_in sensitivity is not robust to the sampling window.**  X12 (400 steps) reports -0.40 while X56 (60 steps) reports -0.93 (central log); the 2.3x discrepancy shows the u_in elasticity is transient-regime dependent and should not be used as a stable optimization lever.
- **Minor — the eps #1 claim persists at 2x the window.**  The 800-step re-test keeps the same sign and a comparable magnitude (see F), so the 'boundary treatment is the dominant sensitivity' direction is not a short-window artifact, though the exact magnitude remains diagnostic (not stationary).

## Reproduction

```bash
PYTHONPATH=$PWD/src python3 tools/suboff_accuracy/x97_audit_sensitivity.py --out docs/suboff_accuracy/X97_audit_sensitivity.json --md docs/suboff_accuracy/X97_audit_sensitivity.md
PYTHONPATH=$PWD/src python3 tools/suboff_accuracy/x97_audit_sensitivity.py --check
PYTHONPATH=$PWD/src pytest -q tools/suboff_accuracy/x97_test_audit_sensitivity.py
```

Status: pending independent review.
