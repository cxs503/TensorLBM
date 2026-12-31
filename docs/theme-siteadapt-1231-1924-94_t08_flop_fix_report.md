# T08 verification debt: original micro FLOP constant 3668 -> 1261 (2.91x overestimate removed)

task_key: theme-siteadapt-1231-1924-94

## 1. What was wrong

`benchmarks/t08_perf_regression_micro.py` (merged as the CI-friendly T08
micro-benchmark) computed its theoretical throughput from the historical
per-cell FLOP constant `1834 * 2 = 3668`:

* the comment derived `152 + 1682 = 1834` from a **29 x 29** moment matrix,
  but the packed-form D3Q19 BGK collision in `tensorlbm.gemm_step` uses
  `P (4, 19)` and `M (19, 29)`;
* the code then multiplied the already-FMA-doubled 1834 by 2 again.

The actual per-cell arithmetic (independently re-derived in this container
from the real kernel matrices via
`benchmarks/theme-siteadapt-1231-0441-13_t08_flop_verify.py`):

| term | shape | FLOP/cell |
|---|---|---:|
| `P @ f` | (4,19) x (19,N) | 4*19*2 = 152 |
| `M @ [f;rho;J;K]` | (19,29) x (29,N) | 19*29*2 = 1102 |
| `K_ij = J_i J_j / rho` | 6 mult + 1 div | 7 |
| **total** | | **1261** |

So the merged benchmark overstated `throughput_gflops` by
`3668 / 1261 = 2.908802537668517` (~2.91x).  A corrected parallel benchmark
(`theme-siteadapt-1231-0441-13_t08_corrected_micro.py`, merged with its
independent verification) already existed, but the original file was never
fixed (the fix sat on an unmerged agent branch).

## 2. What was done

1. Independent re-derivation of 1261 from the actual `gemm_step` matrix
   shapes (container run of the merged verification script:
   `P=[4, 19] M=[19, 29] actual=1261 t08_claimed=1834 overestimate=1.4544`).
2. Minimal fix in `benchmarks/t08_perf_regression_micro.py`:
   module constant `FLOP_PER_CELL = 1261`, `flops_per_step = n_cells *
   FLOP_PER_CELL`, and a `flop_per_cell` field added to the JSON output.
3. New parity test
   `tests/test_theme-siteadapt-1231-1924-94_t08_flop_parity.py` (4 tests):
   import-level constant parity (original == corrected == 1261), a real
   container run reporting the corrected accounting (recomputed from the
   same elapsed time, rel <= 1e-12), the old-style throughput being exactly
   3668/1261 times the reported one (with a 2.5 < ratio < 3.5 magnitude
   guard), and cross-file parity through execution of the corrected
   benchmark.
4. Container evidence
   `docs/theme-siteadapt-1231-1924-94_t08_flop_fix_evidence.json`
   (16^3 x 50 steps, fp64 + bf16, all numbers read from the emitted JSON).

## 3. Results (from the evidence JSON)

| arm | flop_per_cell | throughput_gflops (corrected) | old-style same-elapsed | measured ratio | expected ratio | rel diff |
|---|---:|---:|---:|---:|---:|---:|
| fp64 | 1261 | 0.33053468755872295 | 0.9614601379582838 | 2.9088025376685174 | 2.908802537668517 | 1.5267079978760332e-16 |
| bf16 | 1261 | 0.5822773181161733 | 1.6937297405631435 | 2.9088025376685174 | 2.908802537668517 | 1.5267079978760332e-16 |

(Both rows are quoted verbatim from the evidence file.)

## 4. Tests

* `pytest tests/test_theme-siteadapt-1231-1924-94_t08_flop_parity.py`
  -> 4 passed
* `pytest tests/test_t08_perf_regression.py` (existing, unmodified)
  -> 3 passed
* `pytest tests/test_theme_siteadapt_1231_0441_13_t08_flop_fix.py`
  (existing, unmodified) -> 5 passed
* combined: 12 passed, 0 failed, 0 skipped (32.61 s)

## 5. Notes and limitations

* The corrected `throughput_gflops` is a **theoretical** value (calibration
  denominator); the measured regression metric remains `steps_per_sec`.
* The absolute `theoretical_throughput_gflops` field of the merged
  verification script
  `benchmarks/theme-siteadapt-1231-0441-13_t08_flop_verify.py` multiplies
  the already-FMA-doubled 1261 by 2 again (2522/cell).  No test depends on
  that field (tests use only its `matrix_shapes` block, which is correct),
  and the ratio claims are unaffected; it is flagged here as a separate
  defect for a follow-up ticket, not fixed in this change.
* No performance claim is made; this is an accounting correction.

## 6. Error judgment

* Key quantity: overestimate factor of the historical constant.
  Measured `3668/1261 = 2.9088025376685174` vs expected
  `2.908802537668517`: relative deviation 1.5e-16 (machine precision).
  Is the deviation below 3%? **YES** (by ~15 orders of magnitude).
* No experimental reference applies to a FLOP-accounting constant; the
  reference is the independent re-derivation from the actual kernel matrix
  shapes (P=(4,19), M=(19,29)), which is stated here with its source.
