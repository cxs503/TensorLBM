# X255 — protocol-compliant archive stationarity review

**Status: implementation complete, pending independent review.**

## 1. Case and reference qualification

This review covers the four archived bare-hull AFF-1 solver histories in `benchmarks/LBM-SUBOFF-BENCH/solver_runs/`. The archives are computational evidence, not experimental reference data. No physical C_T accuracy or engineering-acceptance claim is made.

## 2. Method

Each source is bound to SHA-256 and checked for a dense, one-based step sequence. The frozen X59 gate evaluates warm-up, sample-window fraction, half-window drift, trend, and the Student-t CI95 over complete flow-through blocks. X124 supplies the exact structural extension lower bound. The legacy X200 block-only estimate is reproduced only to quantify the correction.

## 3. Results

| Run | Total steps | Warm-up FTT | Window | Complete blocks | Drift % | Trend % | CI95 % | Stationary | X200 estimate | Protocol minimum | Correction | can_save |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---|
| S0-A1-G0 | 1200 | 0.600000 | 0.500000 | 0 | 18.535988 | 80.693950 | null | false | 8000 | 8800 | 800 | false |
| S0-A1 | 1200 | 0.450000 | 0.500000 | 0 | 22.365572 | 15.392834 | null | false | 10667 | 12134 | 1467 | false |
| S0-A3 | 1200 | 0.450000 | 0.500000 | 0 | 25.006904 | 183.183006 | null | false | 10667 | 12134 | 1467 | false |
| S0-A5 | 1200 | 0.450000 | 0.500000 | 0 | 90.822581 | 261.432631 | null | false | 10667 | 12134 | 1467 | false |

Summary: 0/4 stationary; 0/4 can_save; legacy total 40001 steps; protocol minimum total 45202 steps; correction 5201 steps.

## 4. Evidence-gate checks

The predeclared campaign rejected 22/22 mutations and accepted 4/4 legal ordering controls.

## 5. Limitations

- No solver step, remote job, grid-convergence study, or experimental C_T comparison was run.
- The extension plan is a structural lower bound; future stationarity is not guaranteed.
- The four archives have zero complete flow-through blocks, so CI95 is unavailable.
- Independent different-model review remains not run.
- Results do not replace professional review or approval for ship safety.

## 6. Reproduction

```bash
PYTHONPATH=$PWD/src python3 tools/suboff_accuracy/x255_archive_stationarity_review.py
PYTHONPATH=$PWD/src python3 tools/suboff_accuracy/x255_archive_stationarity_review.py --check
PYTHONPATH=$PWD/src pytest -q tools/suboff_accuracy/x255_test_archive_stationarity_review.py
```
