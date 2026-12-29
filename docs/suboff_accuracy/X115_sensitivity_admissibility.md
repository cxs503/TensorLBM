# X115 - stationarity-aware SUBOFF sensitivity admissibility audit

## Scope and method

- Replayed **100** archived X56 runs and independently reconstructed every C_T history from raw force, inflow, and wetted area.
- Applied the X92 strict stationarity contract, including the full-window trend correction, to every run.
- Required base/plus/minus stationarity for each of the 126 elasticities and all seven component elasticities for each of the 18 rankings.
- Valid non-stationary evidence is WITHHELD; malformed or inconsistent evidence raises a gate error.
- No solver step, remote job, or GPU job was used.

## Results

| Check | Result | Key number |
|---|---|---:|
| H1 all runs non-stationary | yes | 100/100 |
| H2 all elasticities withheld | yes | 126/126 |
| H3 all rankings withheld | yes | 18/18 |
| H4 all mutations rejected | yes | 12/12 |

## Independent lineage checks

- Maximum elasticity relative difference: **0.000e+00**.
- Maximum raw-force window relative difference: **5.060e-16**.
- Maximum reconstructed C_T window relative difference: **4.621e-16**.
- Maximum normalization-scale relative difference: **1.787e-16**.

## Mutation results

| Mutation | Rejected | Evidence |
|---|---:|---|
| flip_base_stationary_flag | yes | L12_base_start: archived stationary differs from recomputation |
| flip_perturbation_stationary_flag | yes | L12_base_end: archived stationary differs from recomputation |
| zero_ci95_metadata | yes | L12_base_start: archived ci95_pct_ftt_blocks must be null |
| forge_warmup_metadata | yes | L12_base_start: stationarity assessment failed: warmup_steps must satisfy 0 <= warmup_steps < total_steps |
| truncate_force_history | yes | L12_base_start: fx_history must contain 60 dense rows |
| nonfinite_force | yes | L12_base_start.fx must be finite |
| negative_force | yes | L12_base_start.fx must be positive |
| inconsistent_ct_scale | yes | L12_base_start: normalization/lineage mismatch fx=0.000e+00 ct=9.901e-03 scale=9.901e-03 |
| wrong_area | yes | L12_base_start: normalization/lineage mismatch fx=0.000e+00 ct=9.901e-03 scale=9.901e-03 |
| duplicate_elasticity | yes | unexpected or duplicate elasticity key: (12, 'u_in', 0.01, 'last1') |
| missing_elasticity | yes | missing elasticity rows: [(20, 'stern_len_mult', 0.1, 'tail50')] |
| swap_ranking | yes | published ranking order differs from recomputation for (12, 'last1', 0.01) |

## Interpretation and limits

- The archived X56 ranking is numerically reproducible but physically inadmissible under the frozen stationarity protocol because every component run is a start-up transient.
- WITHHELD is the correct disposition for valid non-stationary evidence; it is not a solver failure and does not falsify the numerical elasticity calculation.
- This audit does not compute a valid SUBOFF C_T, does not compare with the experimental anchor, and does not identify a physically optimal parameter.
- Independent review remains pending.

## Reproduction

```bash
PYTHONPATH=$PWD/src python3 tools/suboff_accuracy/x115_sensitivity_admissibility.py --out docs/suboff_accuracy/X115_sensitivity_admissibility.json --md docs/suboff_accuracy/X115_sensitivity_admissibility.md
PYTHONPATH=$PWD/src python3 tools/suboff_accuracy/x115_sensitivity_admissibility.py --check
PYTHONPATH=$PWD/src pytest -q tools/suboff_accuracy/x115_test_sensitivity_admissibility.py
```
