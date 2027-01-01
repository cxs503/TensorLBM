# X284 findings — Independent audit of X59 archive stationarity determinations

## 2026-12-31T21:22:00Z — preregistered audit complete

- Preregistration: `prereg/X284.json`, written before execution (created_at 2026-12-31T09:14:46Z).
- Scope: Re-run X59 archive audit function + independent boolean derivation from raw preconditions + /tmp sandbox CLI re-run.
- **X59 total**: 12 archives audited, 0 stationary, 12 not_stationary.
- **Independent total**: 12 archives audited, 0 stationary, 12 not_stationary.
- **Matches**: 12/12 (all X59 determinations independently reproduced).
- **Mismatches**: 0/12.
- **Max rel diff (warmup_ftt)**: 0.0 (≤1e-12 threshold: PASS).
- **Max rel diff (window_fraction)**: 0.0 (≤1e-12 threshold: PASS).
- **Max rel diff (n_ftt_blocks)**: 0.0 (≤1e-12 threshold: PASS).

## Verdict

**PASS** — X59's 0/12 not_stationary determinations are independently reproducible on current main. All 12 archive booleans match between X59's output and the independent derivation. No precondition value differs.

## Details

| Source | Run ID | X59 stationary | Independent stationary | Match | X59 reasons | Independent reasons |
|---|---|---|---|---|---|---|
| bench | S0-A1 | False | False | True | warmup_lt_2ftt | warmup_lt_2ftt |
| bench | S0-A3 | False | False | True | warmup_lt_2ftt | warmup_lt_2ftt |
| bench | S0-A5 | False | False | True | warmup_lt_2ftt | warmup_lt_2ftt |
| bench | S0-A1-G0 | False | False | True | warmup_lt_2ftt | warmup_lt_2ftt |
| X48 | L12_uniform | False | False | True | micro_smoke_not_stationary | micro_smoke_not_stationary |
| X48 | L12_rest | False | False | True | micro_smoke_not_stationary | micro_smoke_not_stationary |
| X48 | L20_uniform | False | False | True | micro_smoke_not_stationary | micro_smoke_not_stationary |
| X48 | L20_rest | False | False | True | micro_smoke_not_stationary | micro_smoke_not_stationary |
| X49 | S0-A1 | False | False | True | warmup_lt_2ftt | warmup_lt_2ftt |
| X49 | S0-A3 | False | False | True | warmup_lt_2ftt | warmup_lt_2ftt |
| X49 | S0-A5 | False | False | True | warmup_lt_2ftt | warmup_lt_2ftt |
| X49 | S0-A1-G0 | False | False | True | warmup_lt_2ftt | warmup_lt_2ftt |

## Falsification conditions

Per prereg/X284.json:
- "任一行判定翻转" → **Not triggered** (0/12 flips)
- "任一归档布尔与其门量不一致" → **Not triggered** (0 mismatches)
- "任一派生量相对差>1e-12" → **Not triggered** (max rel diff = 0.0)
- "沙箱 CLI 重跑失败" → **Not triggered** (CLI rc=0)

## Independence limitations

- Same repository and executor; no different-model review.
- Independent boolean derivation re-computes from the same precondition values stored in the source JSON files (not from raw force time series). This verifies the boolean logic is consistent with the preconditions, but does not independently verify the preconditions themselves.
- The X59 archive audit tool reads pre-computed stationarity results from source files; X284 independently re-derives the boolean from the same preconditions. This is a logic consistency check, not a full re-computation from raw data.

## Checks not run

- Full re-computation of stationarity from raw force time series (requires solver output data not present in archive audit sources).
- Remote/GPU runs.
- Physical C_T accuracy, grid-convergence, or field-solution claims.

## Overstated claims

None detected. X59's 0/12 determinations are correctly reproduced.

## Disposition

**APPROVE** — X59's archive stationarity determinations are independently verified. The 0/12 not_stationary conclusion is robust on current main.

## Evidence

- Tool: `tools/suboff_accuracy/x284_x59_archive_audit.py` (site_gate=[])
- JSON: `docs/suboff_accuracy/X284_x59_archive_audit.json`
- MD: `docs/suboff_accuracy/X284_x59_archive_audit.md`
- CLI: `python3 tools/suboff_accuracy/x284_x59_archive_audit.py --check` → rc=0, verdict=PASS, mismatches=0
