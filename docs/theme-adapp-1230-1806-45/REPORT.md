DONE — implementation complete, pending independent verification — 18/18 invalid sharded AD requests rejected before startup

# Sharded SUBOFF AD runtime request contract hardening

## 0. Task and conclusion

Registered task: harden the runtime request contract of `tensorlbm.suboff_ad_shard` so invalid `steps`, `fwd_steps`, `fd_rel`, and `fd_params` values cannot bypass `SuboffAdConfig` validation and reach distributed startup or the solver.

**Conclusion (pending independent review):** the pre-fix audit entered process-group startup for **18/18** invalid requests and returned normally for **5/18** unguarded probes. The hardened implementation rejects **18/18** invalid requests with `ValueError` before startup, while **5/5** legal micro controls remain bitwise identical.

## 1. Case introduction

The physical backdrop is the bare-hull SUBOFF drag objective used for geometry and wall-model sensitivity studies. This change does not compute a new resistance field or claim `C_T` accuracy; it protects the AD-versus-finite-difference evidence entry point that feeds those studies.

| Parameter | Value |
|---|---:|
| Micro scale L | 4.0 |
| State / SDF dtype | FP64 |
| Solver / form | GEMM / split |
| Base AD window | 1 step |
| Checkpoint | off |
| Invalid request cases | 18 |
| Legal bitwise controls | 5 |

Geometry validation `Cb/L/B` is not applicable: no new geometry or flow-field case is created. The audit exercises the existing micro geometry only as a deterministic contract probe.

## 2. Method

1. Predeclare 18 invalid runtime requests covering zero/negative/non-integral/bool/non-finite step counts, invalid forward counts, and zero/negative/non-finite/empty/unknown finite-difference requests.
2. Run each request unguarded to record the public failure mode.
3. Repeat with process-group startup replaced by a sentinel; a correct contract rejection must occur before the sentinel.
4. Record legal controls as IEEE-754 bit patterns for loss, force history, every geometry gradient, and finite-difference values.
5. Bind the post-fix evidence to the audited source SHA-256 `33d4c40a8d845c378b6293f2b1b75b320bba6c1322778c4f8d905f52efb4b41f`.
6. Add regression tests for `run_rank`, direct `sharded_rollout`, `spawn_sharded`, and `launch_sharded` startup ordering.

## 3. Calculation results

| Quantity | Before | After |
|---|---:|---:|
| Invalid cases | 18 | 18 |
| Unguarded requests returned | 5 | 0 |
| Unguarded requests raised | 13 | 18 |
| Guarded startup sentinels reached | 18 | 0 |
| Guarded pre-startup `ValueError` | 0 | 18 |
| Legal controls | 5 | 5 |
| Legal loss/force/gradient/FD bits changed | — | 0 |

Test evidence:

- New contract suite: **59 passed**, 0 failed, 0 skipped; rc=0.
- Existing launcher fail-closed suite: **10 passed**, 0 failed, 0 skipped; rc=0.
- Targeted existing FP64/checkpoint/halo shard tests: **4 passed**, 0 failed, 0 skipped; rc=0.
- Existing distributed-environment mismatch test: **1 passed**, 0 failed, 0 skipped; rc=0.
- Full shard-file single invocation hit the 115 s wall-clock limit after 9 passing dots; the remaining tests passed in the targeted run. No test failure was observed.

## 4. Figures

No field cloud map is included. This is a scalar startup-order and input-contract audit; a flow-field image would not test the claim and would imply physical evidence that was not generated. The decision table, raw before/after JSON, and bitwise control records are the complete result representation.

## 5. Notes and limitations

- The same executor built the audit and implementation; this is not independent model-family verification.
- No new SUBOFF resistance calculation, experimental comparison, or engineering acceptance is claimed.
- The legal controls are micro FP64 runs; they prove unchanged behavior for the tested paths, not all production configurations.
- The full shard test file exceeded the per-command wall-clock limit in one invocation; targeted relevant tests passed separately.
- No remote CPU or GPU jobs were used.
- This software evidence does not replace professional review or approval for safety-relevant naval architecture work.

## 6. Error judgment

| Key quantity | Reference / contract | Result | Judgment |
|---|---|---:|---|
| Invalid pre-startup rejection | 18/18 | 18/18 | contract satisfied |
| Legal control bits | exact equality to pre-fix | 5/5 identical | 0% difference, `<3%` |
| Physical `C_T` error | no physical run/reference | not computed | not applicable |

The explicit `<3%` answer is **yes for the bitwise legal controls (0% difference)** and **not applicable to physical resistance accuracy**, which was not measured.

## 7. Reproduction

```bash
PYTHONPATH=src python3 benchmarks/theme-adapp-1230-1806-45_runtime_request_audit.py --output docs/theme-adapp-1230-1806-45/after.json
PYTHONPATH=src pytest -q tests/test_theme-adapp-1230-1806-45_runtime_request_contract.py
PYTHONPATH=src pytest -q tests/test_theme_adapp_1229_1820_71_launcher_fail_closed.py
```

Machine-readable summary: `checks.json`. Independent verification remains pending.
