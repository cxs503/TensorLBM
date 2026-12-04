# DEFECT: paper-grid heap corruption in the adjoint-verdict benchmark (m30022)

**Status: OPEN — blocks the paper-resolution campaign of GAP-DIFFLBM-ADJOINT-VERDICT**
**Severity: high (reproducible crash, both cluster nodes, two independent rounds)**

## Symptom

`benchmarks/adjoint_verdict_diff_lbm.py --mode paper` (128x96 or 192x144 grids)
crashes the Python process with a glibc heap-corruption abort:

```
free(): corrupted unsorted chunks          (this round, cj7307/cj7310, node n315)
malloc(): unsorted double linked list corrupted   (m21600 round, cj3568, node n315)
free(): corrupted unsorted chunks          (m21600 round, cj3567, node n330)
```

rc=255 (abort). The queue reports the job "succeeded" (wrapper rc=0) while the
inner process died — the job log's `rc` field is the only reliable signal.

## Reproduction (deterministic so far, 5/5 paper-grid attempts crashed)

| job | round | node | config | grid | crash |
|---|---|---|---|---|---|
| cj3567 | m21600 | n330 | R1_yc050,R1_yc055 | 128x96 | free(): corrupted unsorted chunks (after base + FD-plus solves) |
| cj3568 | m21600 | n315 | R2_yc050,R2_yc055 | 192x144 | malloc(): unsorted double linked list corrupted |
| cj7307 | m30022 | n315 | R1_yc050 | 128x96 | free(): corrupted unsorted chunks (~8 min) |
| cj7310 | m30022 | n315 | R2_yc055 | 192x144 | free(): corrupted unsorted chunks (~8 min) |
| cj7308/cj7309 | m30022 | n315 | R1_yc055 / R2_yc050 | 128x96 / 192x144 | killed before crash (same pattern expected) |
| cj7311 | m30022 | n330 | R1_yc050 (MALLOC_ARENA_MAX=1, 4 thr) | 128x96 | free(): corrupted unsorted chunks (workaround failed) |
| cj7312 | m30022 | n330 | R1_yc050 phases (2 thr, bisection) | 128x96 | **no crash, ALL_DONE** (thread-count dependence) |

Repro command (cluster, loongarch64, torch 2.x CPU):

```
PYTHONPATH=src python benchmarks/adjoint_verdict_diff_lbm.py --mode paper \
    --only R1_yc050 --out artifacts/adjoint_verdict_diff_lbm_R1_yc050.json
```

## What is NOT the cause (eliminated by this round's runs)

- **Not node-specific**: crashes on both n315 and n330.
- **Not the quick grid**: the same code path (12 steady solves + 3 unrolled-AD
  sweeps + frozen + ship + 3 trajectory solves) completes at 48x32 (cj7297,
  rc=0 for the physics; only the trailing figure import failed).
- **Not the driver path**: `benchmarks/adjoint_shape_opt_driver.py`
  (fixed_point_adjoint, 24x16) completes cleanly (cj7299, pass=True).
- **Not the forward solve alone**: cj3567 printed the base solve (30000 steps)
  and the FD-plus solve before dying, so at least two full 128x96 steady
  solves survive; the crash lands in a later phase (FD-minus / x_c-FD /
  unrolled-AD region). Phase-marker bisection job: cj7312.

## Findings from this round's bisection (2026-12-04)

- **`MALLOC_ARENA_MAX=1` does NOT fix it** (cj7311, n330, 4 threads): identical
  crash after base + FD-plus solves.
- **2 threads survives** (cj7312, n330, phase-marker bisection, rc=0, ALL_DONE):
  base (30000 steps, 222 s) + FD plus/minus (30000 steps each) + unrolled AD
  n=25 (dC_L/dy_c=+1.144513e-02) + n=100 (+7.543635e-03) + frozen
  (+1.696694e-02) all completed. Same phases, same grid, same code.
- => the crash is **thread-count dependent**: 4 threads (benchmark default)
  crashes deterministically at 128x96; 2 threads does not. This points at an
  OpenMP/glibc interaction (arena or kernel-level race) rather than a plain
  out-of-bounds write in the solver code.
- **Workaround CONFIRMED**: `--threads 2` completes the full R1_yc050 benchmark
  (cj7314, rc=0, wall 1887.9 s, all figures) and R1_yc055 (cj7317, rc=0). The
  paper campaign (reference resolution 128x96, Re=40) is delivered with this
  workaround; R2 (192x144) shards cj7318/cj7319 were still running at commit
  time.

## Hypotheses (remaining)

1. OpenMP thread-pool + glibc malloc arena race at large tensor sizes
   (arena pinning failed; thread reduction is the candidate workaround).
2. A loongarch64 ATen kernel bug triggered by specific tensor shapes
   (128x96 = 12288 elements; 48x32 = 1536 does not trigger it) that only
   manifests with >=4 concurrent threads.

## Impact

The paper-resolution campaign (PAPER_CONFIGS: 2 resolutions x 2 parameter
points) cannot be completed until this is fixed or worked around. The
predeclared headline numbers in `src/tensorlbm/adjoint.py`
(cos=-1.000, amplitude ratio 2.289, trajectory 21.0->22.5 vs 19.5) therefore
rest on the earlier partial measurement; the converged quick-scale re-run
(m30022, cj7297) reproduces the *directional* verdict (cos(ship,AD)=-1.000,
trajectory reversed) but not the paper-scale amplitude ratio.

## Suggested next steps (for a follow-up defect mission)

1. Collect the cj7312 phase markers (crash phase) and the cj7311
   MALLOC_ARENA_MAX=1 outcome.
2. If arena-related: pin the workaround in the benchmark docstring + CI env.
3. If kernel-related: bisect torch version / build on loongarch64; file upstream.
4. Add a `--max-steps`-capped smoke config at 96x72 to CI so the crash is
   caught before it eats a 2-hour campaign slot.
