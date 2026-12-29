# GEMM AD population-input contract

## 1. Case and acceptance contract

`tensorlbm.gemm_step.differentiable_step_gemm` is the public differentiable D3Q19 step used by AD
rollouts. Its documented state is a direction-first real population tensor with shape
`(19, nz, ny, nx)` and positive spatial dimensions. Before this change, malformed states could
reach collision and streaming: a five-dimensional tensor was treated as if its leading spatial
axis were a batch axis, empty grids returned empty outputs, and complex populations propagated
through a real-valued physical collision.

The task was to make this boundary fail closed without changing valid numerical behavior. The
predeclared acceptance criteria were:

| Criterion | Threshold |
|---|---:|
| Malformed inputs silently accepted after fix | 0 |
| Malformed inputs rejected with the documented error contract | 16/16 |
| Valid FP32/FP64 split/packed forward and tau-gradient change | bitwise identical |
| FP64 tau gradient AD versus centered finite difference | relative error ≤ 1e-6 |
| New regression tests | at least 12 passing |

## 2. Method

1. Recorded a pre-change baseline with a standalone audit harness. The harness exercises 16
   malformed inputs: non-tensors, ranks 0/1/2/3/5, wrong direction counts, three zero-sized
   spatial axes, integer/boolean dtype, and complex dtype.
2. Hashed the output and scalar tau gradient for four valid cases: FP32/FP64 crossed with
   split/packed collision form. The state is deterministic and normalized to unit mass.
3. Added `_validate_population` at the public entry point, before kernel construction, collision,
   geometry, or boundary work. The validator requires a `torch.Tensor`, rank four, 19 directions,
   positive spatial dimensions, and real floating-point dtype. Real low-precision floating dtypes
   remain accepted; non-contiguous valid tensors remain accepted.
4. Re-ran the same harness in check mode. It requires all 16 malformed cases to fail with the
   expected `TypeError`/`ValueError` and message fragment, all valid hashes to match the baseline,
   and the FP64 AD/finite-difference gate to pass.
5. Ran the new suite together with related GEMM, differentiable-equivalence, tau, MRT/cumulant,
   band-plan, and mixed-AD regressions.

Reproduction commands:

```bash
PYTHONPATH=$PWD/src python3 tools/theme_adapp_1229_2127_15_population_contract.py --record-baseline --output docs/theme_adapp_1229_2127_15/baseline.json
PYTHONPATH=$PWD/src python3 tools/theme_adapp_1229_2127_15_population_contract.py --output docs/theme_adapp_1229_2127_15/fixed.json
PYTHONPATH=$PWD/src python3 -m pytest tests/test_theme_adapp_1229_2127_15_population_contract.py -q
```

The recorded baseline must be generated from the parent of source commit `d78188668`; check mode
then compares the current implementation against that recorded evidence.

## 3. Results

All numbers below are read from `baseline.json`, `fixed.json`, and `verification.json`.

| Metric | Baseline | Fixed |
|---|---:|---:|
| Malformed cases | 16 | 16 |
| Silently accepted malformed cases | 6 | 0 |
| Expected error contract satisfied | 0/16 | 16/16 |
| Valid hashed cases | 4 | 4 |
| Valid output/gradient hashes changed | — | 0/4 |
| Maximum FP64 tau AD/FD relative error | 3.040825620427801e-10 | 3.040825620427801e-10 |
| Combined pytest passed | — | 196 |
| Combined pytest failed / skipped | — | 0 / 0 |

The six baseline silent accepts were the five-dimensional state, three empty grids, and the two
complex dtypes. After the fix, every malformed input fails before collision. The valid numerical
path is bitwise unchanged for all four hashed cases.

## 4. Figures

No field plot is included because this is an input-contract and numerical-regression change, not a
flow-field simulation. The relevant evidence is the machine-readable baseline/fixed tables and
hash comparison in `docs/theme_adapp_1229_2127_15/`.

## 5. Notes and limitations

- The validator does not scan population values for finiteness or sign. That would add a full-field
  pass to every step, and negative populations are not universally invalid in lattice
  formulations. Value-level physics checks remain the caller's responsibility.
- The dtype policy is deliberately “real floating point,” not “FP32/FP64 only.” FP16 and BF16 remain
  accepted, preserving existing mixed-precision experiments.
- A non-contiguous valid tensor is accepted; only rank, direction count, positive grid size, and
  real-floating dtype are constrained.
- The evidence is self-generated and pending independent review. No physical experiment or external
  reference value is claimed.

## 6. Error judgment

| Quantity | Reference | Error | Explicitly < 3%? |
|---|---|---:|---|
| Valid forward and tau gradient | pre-change bitwise baseline | 0 | yes |
| FP64 tau AD gradient | centered finite difference | 3.040825620427801e-10 relative | yes |
| Malformed-input rejection | predeclared 16-case contract | 0 accepted after fix | yes |

There is no experimental physics baseline for this contract-only task, so no physical accuracy
percentage is asserted. The applicable numerical regression and AD/FD criteria both pass with
large margin.
