# X163 — Independent adversarial audit of X147 stream-mode normalization

- LANE: X163 · scenario: suboff · serves: pending-card（SUBOFF 主锚 C_T 相对实验偏差：数值方法误差预算项的参考资格）
- Target: X147 stream-mode sensitivity; reviewed target-tool commit `9625a0fdd3ffd558d21b74e1f12f72c6d63eeb59`
- Preregistration: `docs/suboff_accuracy/X163_prereg.json` (blind prediction before audit execution)
- Evidence: `docs/suboff_accuracy/X163_x147_normalization_audit.json`
- Disposition: **REQUEST_CHANGES** to X147 before its absolute C_T or broad error-budget exclusion is reused. Status **待独立复核**.

## 1. Case and acceptance contract

X147 compares the production SUBOFF fast-path `slice` and `roll` streaming implementations on one transient bare-hull micro-case: L=40.0, Re=1000.0, u_in=0.06, rho0=1.0, steps=60, warmup=0. The frozen coefficient definition is `C_T = fx / (0.5 * rho0 * u_in^2 * (S/L^2) * L^2)` with analytic wetted-area ratio S/L²=0.315764851302.

The audit asks whether X147's archived absolute C_T is reference-qualified and whether its relative slice/roll conclusion survives an independent normalization. Acceptance requires the canonical recomputation, source/prereg binding, explicit non-stationary status, and rejection of every predeclared single-defect mutation.

## 2. Method and independence

- Read the problem contract, X147 source, archived JSON, report, and the earlier X114 normalization audit.
- Reconstructed the coefficient path independently from raw `fx_mean_tail`; did not call the solver.
- Loaded the target tool only to execute its pure `compute_ct` function and bind the defect to the reviewed implementation.
- Recomputed both arms with dynamic pressure and lattice-length-squared factors.
- Tested scale invariance of the relative difference and ran 19 predeclared evidence mutations.
- Bound target evidence, target tool, target report, and preregistration by SHA256.

Independence limitation: this is a same-executor static audit. No solver rerun, remote job, field solution, grid-convergence study, or different-model review was performed.

## 3. Results

| arm | raw fx_mean_tail | X147 C_T | canonical C_T | X147/canonical | stationary |
|---|---:|---:|---:|---:|---|
| slice | 0.5660743713378906 | 1.792708621633421 | 0.6224682714004935 | 2.879999999999999 | 未定常 |
| roll | 0.5660743713378906 | 1.792708621633421 | 0.6224682714004935 | 2.879999999999999 | 未定常 |

- Expected and observed bias factor: `0.5*rho0*u_in^2*L^2 = 2.88`.
- Canonical C_T for both arms: `0.6224682714004935`.
- X147 relative difference: `0`; canonical relative difference: `0`; scale-invariance error: `0`.
- Mutation campaign: 19/19 rejected.
- Secondary provenance defect: JSON force token `0.5660743713378906` versus Markdown row token `0.565313…`; `all_rows_match_json=False`.

No result figure is included because this is a static evidence audit with no new field dataset; the numeric comparison table is the complete result surface.

## 4. Severity-ranked findings

1. **High — incorrect absolute C_T normalization.** X147 computes `fx/(S/L^2)` and omits `0.5*rho0*u_in^2*L^2`. At the archived configuration its C_T is 2.88 times the canonical value. The absolute value must not enter an error budget or be compared with the experimental anchor.
2. **Medium — relative conclusion survives, scope does not.** The common positive scale cancels, so `rel_diff=0` is unchanged. However, one transient L=40/Re=1000 case supports only “no slice/roll difference observed in this case,” not a general exclusion of streaming implementation from all SUBOFF error budgets.
3. **Medium — report/JSON force provenance mismatch.** The Markdown table prints `0.565313…` while the archived JSON records `0.5660743713378906`. This violates zero-hand-copy reporting and should be regenerated from JSON.
4. **Low — `--check` is not an evidence gate.** X147's check mode reruns the solver and judges the new run; it does not validate the committed JSON. X163's strict gate instead binds source hashes and rejects stale or mutated evidence.

## 5. Checks performed and not run

Performed: strict JSON parsing, source/prereg SHA256 binding, independent coefficient recomputation, scale-invariance test, stationarity-label check, physical-claim prohibition, 19/19 mutation rejections, pytest, `py_compile`, `git diff --check`, and strict site scan.

Not run: solver rerun, remote computation, experimental-anchor comparison, grid refinement, wall-model sensitivity, long-run stationarity, and different-model verification. These are **unknown/not_run**, not passed.

## 6. Error judgment and remediation

Normalization identity error is below 1e-12. Physical error against the frozen anchor is **not evaluated** because the case is transient and has no experimental-reference qualification. The answer to “is C_T within 3% of the benchmark?” is therefore **not evaluated**, not passed.

Remediation: change X147 to the canonical formula, regenerate JSON and Markdown from one source, retain the relative-equivalence result with narrowed wording, and require an independent reviewer before engineering use.

## 7. Reproduction

```bash
PYTHONPATH=$PWD/src python3 tools/suboff_accuracy/x163_x147_normalization_audit.py --run
PYTHONPATH=$PWD/src python3 tools/suboff_accuracy/x163_x147_normalization_audit.py --check
PYTHONPATH=$PWD/src python3 -m pytest -q tools/suboff_accuracy/x163_test_x147_normalization_audit.py
```
