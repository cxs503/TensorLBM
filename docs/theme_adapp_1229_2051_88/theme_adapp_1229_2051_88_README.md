# theme-adapp-1229-2051-88 — SUBOFF AD physical-configuration contract

## 1. Case and motivation

`SuboffAdConfig` is the entry point for the differentiable SUBOFF bare-hull drag chain.  Its
physical parameters determine the grid, relaxation time, inlet equilibrium, soft-solid map and
drag normalization.  Before this change, the constructor accepted most invalid domains and
deferred failure to a later NaN, division by zero, negative grid or opaque runtime exception.
This task hardens that application boundary without changing the numerical method.

The predeclared invalid matrix contains 50 cases: zero, negative, non-finite, Boolean,
string, complex and malformed tensor values for `L`, `Re`, `u_in`, `rho0` and `epsilon`;
invalid step/window integers; unknown or non-floating dtypes; unknown wall/device names; and
non-Boolean checkpoint or non-mapping geometry overrides.

## 2. Method

1. Run the explicit invalid matrix against the unmodified constructor and retain the raw baseline.
2. Validate finite positive physical scalars before grid allocation.  Valid 0-dim tensors remain
   graph-connected; validation reads only a detached value.
3. Require positive integral `n_steps`, a nonnegative integral `probe_start < n_steps`, a floating
   torch dtype, a parseable device, Boolean checkpointing and a dictionary of geometry overrides.
4. Re-run the same matrix and require 50/50 construction-time `ValueError`s.
5. Fingerprint a valid FP64 micro-case (final state plus probes) before and after the fix.
6. Differentiate the micro-case drag with respect to a tensor inlet speed and compare with a central
   finite difference at relative step 1.0e-05.

No existing test assertion was changed.  The production change is localized to
`src/tensorlbm/suboff_ad.py`; the probe, tests and evidence are task-prefixed additions.

## 3. Results

### Constructor contract

| stage | cases | accepted | ValueError | other exception |
|---|---:|---:|---:|---:|
| baseline | 50 | 47 | 1 | 2 |
| repaired | 50 | 0 | 50 | 0 |

The repaired probe exits zero only when every invalid case is rejected with `ValueError`, the
valid case is finite and the tensor-gradient gate passes.  Overall contract passed:
`true`.

### Valid-case numerical fingerprint

| quantity | baseline | repaired |
|---|---:|---:|
| grid | 24 x 8 x 8 | 24 x 8 x 8 |
| steps | 2 | 2 |
| drag loss | 102.40858218379543 | 102.40858218379543 |
| state/probe SHA-256 | `ca20aa98c934341ecf924f12dd1cca94d3a643ebed1552d99dd291f81755116a` | `ca20aa98c934341ecf924f12dd1cca94d3a643ebed1552d99dd291f81755116a` |

The two fingerprints are identical: `true`.

### Tensor inlet-speed gradient

| quantity | value |
|---|---:|
| AD gradient | -1705.1485413085468 |
| central difference | -1705.1485886767634 |
| relative error | 2.777952e-08 |
| predeclared tolerance | 1.0e-06 |
| passed | true |

### Tests

| suite | tests | failures | errors | skipped | deselected | duration (s) |
|---|---:|---:|---:|---:|---:|---:|
| new_contract | 62 | 0 | 0 | 0 | 0 | 5.963 |
| core_regression | 15 | 0 | 0 | 0 | 0 | 70.870 |
| sharded_non_slow | 3 | 0 | 0 | 0 | 10 | 8.746 |
| launcher_fail_closed | 10 | 0 | 0 | 0 | 0 | 30.928 |
| **total** | **90** | **0** | **0** | **0** | **10** | **116.507** |

## 4. Evidence and figures

The evidence is tabular because this is a software contract and gradient-verification task, not a
new physical flow computation.  The appropriate comparison curves are the baseline/repaired
constructor table and the AD/finite-difference pair above; no field map is claimed.

- `theme_adapp_1229_2051_88_baseline.json`: raw pre-fix observations.
- `theme_adapp_1229_2051_88_results.json`: raw post-fix observations and verdict.
- `theme_adapp_1229_2051_88_results.table.md`: generated post-fix table.
- `theme_adapp_1229_2051_88_checks.json`: parsed pytest receipts.

## 5. Reproduction

```bash
PYTHONPATH=$PWD/src python3 tools/theme_adapp_1229_2051_88_config_contract_probe.py \
  --out docs/theme_adapp_1229_2051_88/theme_adapp_1229_2051_88_results.json \
  --markdown-out docs/theme_adapp_1229_2051_88/theme_adapp_1229_2051_88_results.table.md \
  --check
PYTHONPATH=$PWD/src python3 -m pytest tests/test_theme_adapp_1229_2051_88_suboff_ad_config_contract.py -q
```

## 6. Error judgment and limits

- Invalid-domain rejection: 50/50 = 100%, meeting the 100% gate.
- Valid FP64 forward: bit-identical SHA-256 and loss before/after; relative difference 0.
- Tensor inlet gradient vs finite difference: relative error 2.777952e-08; the
  predeclared gate is 1.0e-06.  **Yes, this is <3%** (and far below the stricter gate).
- No experimental drag reference is used, so no physical accuracy percentage is claimed.
- The 10 slow distributed tests were deselected because the multi-process cases
  exceed the per-command time budget; the non-slow sharded and launcher contracts passed.  The
  full repository suite was not run.
- Scope is constructor validation and one FP64 micro-case; other collision forms, devices and
  production-scale performance are not claimed.
