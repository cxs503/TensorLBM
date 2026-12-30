# X157 findings — adversarial audit of the X153 strict gate

## 2026-12-30T07:14:21Z — predeclared semantic mutations reproduced

- Scope: read-only reconstruction of the merged X153 validator plus deterministic mutation replay against archived X48/X150 evidence; 0 solver steps, 0 remote jobs, 0 GPU jobs, 0 node-hours.
- Preregistration: `X157_prereg.json`; the 14 mutations, 9 legal controls, thresholds, and falsification conditions were frozen before the campaign.
- Confirmed: X153 false-accepted **14/14** invalid mutations with **0** uncaught crashes. The accepted defects comprise six ambiguous/incomplete normalization labels, one wrong reference conversion factor, four corrupted/missing summary fields, and three fabricated/stale embedded checks.
- Confirmed: the X157 reference gate rejected **14/14** invalid mutations and accepted **9/9** legal controls.
- Independent raw-force recomputation covered **4/4** cases; maximum physical-coefficient relative difference was **1.9126476219620242e-16**.
- Regression: X157 pytest **65 passed**; combined X153+X157 pytest **148 passed** after the final identity-verification addition (final command recorded in `X157_verification.json`).
- Interpretation: the underlying force migration is numerically reproducible, but X153's semantic evidence gate remains fail-open. No physical C_T accuracy, stationarity, or engineering-usability claim is made.
- Disposition: **request changes** to X153; pending independent review.

## Ledger record (local copy)

The worker contract permits writes only inside the worktree, so this row is retained here rather than appended to the shared external ledger.

```json
{"lane":"X157","run_id":"x157_static_mutation_audit_v1","source_path":"docs/suboff_accuracy/X157_x153_strict_gate_audit.json","hull_cells_L":null,"cells_total":null,"levels":null,"Re":null,"Ma":null,"collision":null,"wall_treatment":null,"domain_Lf":null,"viscosity_floor":null,"steps":0,"flow_through":null,"C_T":null,"C_T_ref":0.0031420662705313055,"rel_err":null,"stationary":"not_applicable_static_audit","ci95_pct":null,"batch":"local static","hardware":"generic CPU runner","procs":1,"s_per_step":null,"wall_s":null,"job_id":null,"prereg_before_run":true,"date":"2026-12-30T07:14:21Z","note":"X153 false-accepted 14/14 predeclared semantic mutations; X157 rejected 14/14 and accepted 9/9 controls; four-case raw-force recompute max relative difference 1.9126476219620242e-16; 0 solver steps and 0 remote jobs."}
```

## 2026-12-30T07:15:48Z — progress report receipt

Paper-level report **40120** was published and read back with `status=published`, `mission_id=36583`, all six required sections, and one embedded comparison figure. The report explicitly states that no solver field or physical C_T was produced and that the physical `<3%` question is not applicable to this static gate audit.
