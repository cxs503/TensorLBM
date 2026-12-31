# X312 — proposed fail-closed continuity gate for the SP1-D1 stability gate (Q6 fix proposal)

Replay of the archived SP1-D1 three-arm series (`docs/suboff_accuracy/SP1_data/`) under the
implemented two-long-window rule and under the proposed per-sub-window continuity rule.
All numbers below are written programmatically from `X312_failclosed_gate.json`.

Thresholds (predeclared, `sp1_period2.GATE_*`): odd/even < 0.001, Nyquist amp rel < 0.001, Nyquist/next bin < 3.0. Sub-window widths: [1000, 250, 100, 20] steps.

| arm | jobs | steps | implemented pass | published pass | proposed pass | flip |
|---|---|---|---|---|---|---|
| B0 | 14 | 4000 | True | True | False | True |
| A1 | 15 | 4000 | False | False | False | False |
| B2 | 6 | 4000 | False | False | False | False |

## Continuity trips (proposed rule)

| arm | width | windows | trips | c1 trips | c2 trips | first trip step | max odd/even worst |
|---|---|---|---|---|---|---|---|
| B0 | 1000 | 3001 | 1705 | 1705 | 1194 | 1164 | 0.0048522809954999 |
| B0 | 250 | 3751 | 1768 | 1768 | 1441 | 1722 | 0.009672086506503273 |
| B0 | 100 | 3901 | 2446 | 2006 | 2230 | 1384 | 0.011543430118464293 |
| B0 | 20 | 3981 | 2646 | 1910 | 2480 | 967 | 0.015516385568133255 |
| A1 | 1000 | 3001 | 497 | 497 | 409 | 2505 | 0.003481201700857247 |
| A1 | 250 | 3751 | 1702 | 1702 | 1287 | 1871 | 0.005577579714145084 |
| A1 | 100 | 3901 | 1745 | 1745 | 1421 | 1980 | 0.007179359024498972 |
| A1 | 20 | 3981 | 1864 | 1655 | 1750 | 1482 | 0.009407076082964275 |
| B2 | 1000 | 3001 | 2260 | 2260 | 1184 | 562 | 0.004790397359191578 |
| B2 | 250 | 3751 | 2457 | 2423 | 2070 | 1012 | 0.009685545866320772 |
| B2 | 100 | 3901 | 2822 | 2487 | 2538 | 869 | 0.0132394060506055 |
| B2 | 20 | 3981 | 3019 | 2584 | 2865 | 764 | 0.02082810760395836 |

## Drift-robustness of criterion 1 (late half)

| arm | raw odd/even | detrended odd/even | detrended / raw |
|---|---|---|---|
| B0 | 0.00015636599068774348 | 0.0004059364141681775 | 2.5960658860839887 |
| A1 | 0.0018083494394396972 | 0.0017959484280711266 | 0.993142358938982 |
| B2 | 0.0010705464071122692 | 0.0011314136718145475 | 1.05685625984815 |

## Per-job criterion trips (constituent trajectories)

- B0: 7 of 14 jobs trip on their own series (14 gated, >= 40 samples): sasp1_b0_fp64_j08, sasp1_b0_fp64_j09, sasp1_b0_fp64_j10, sasp1_b0_fp64_j11, sasp1_b0_fp64_j12, sasp1_b0_fp64_j13, sasp1_b0_fp64_j14
- A1: 6 of 15 jobs trip on their own series (15 gated, >= 40 samples): sasp1_a1_fix_fp64_j10, sasp1_a1_fix_fp64_j11, sasp1_a1_fix_fp64_j12, sasp1_a1_fix_fp64_j13, sasp1_a1_fix_fp64_j14, sasp1_a1_fix_fp64_j15
- B2: 4 of 6 jobs trip on their own series (6 gated, >= 40 samples): sasp1_b2_fp32_j03, sasp1_b2_fp32_j04, sasp1_b2_fp32_j05, sasp1_b2_fp32_j06

## Lane decision

- implemented verdict: FAIL
- proposed verdict: FAIL
- unchanged: True

## Limitation of the shortest predeclared width (measured, not tuned)

On quiet white-noise series (mean 1.0, amplitude 1e-6, no alternation) the 20-step window trips
criterion 2 in 5 of 6 seeds (max 0.004270283848279327 of windows, seed 6); criterion-1 trips over all seeds: 0.
The 20-step spectrum has 10 bins, so `nyquist_to_next >= 3` is reached by chance. The rule is
fail-closed, so this is a false-positive cost only; the widths 1000/250/100 trip on the archived
control arm by themselves. Recommendation for the coordinator: keep the shortest width out of the
arm-level AND, or raise its minimum sample count before the confirmation run.


## Companion patch (applied to a throwaway copy, working tree untouched)

- patch: `docs/suboff_accuracy/X312_sp1_d1_analysis_failclosed.patch` sha256 `2b41e23fa8af584c222f10962cf08d658b793f3cc52a292ce58989245997a7b5`
- applies: True (touched: patching file tools/suboff_accuracy/sp1_d1_analysis.py)
- existing test file `tools/suboff_accuracy/sp1_d1_test_analysis.py` on the patched copy: rc=0, 8 passed, 1 warning in 19.03s
- patched `analyse_run` on the archived B0 arm: gate pass False (published True), flip True, published readings unchanged: True
- patched continuity trips: {'1000': 1705, '250': 1768, '100': 2446, '20': 2646}; constituent job trips 7 of 14

**Deviation statement (no verification claim):** the proposed gate is a defect repair for the
continuity clause of the pre-registered criterion 3; it flips the published control-arm flag
and leaves the lane decision unchanged. Engineering acceptance of any configuration still
requires an independent verification run (待独立复核).
