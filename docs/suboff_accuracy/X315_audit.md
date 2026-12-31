# X315 — independent adversarial audit of the merged X312 fail-closed continuity gate

Target: X312 (m37608 / PR #4710) — `tools/suboff_accuracy/x312_failclosed_gate.py`,
`x312_test_failclosed_gate.py`, `X312_sp1_d1_analysis_failclosed.patch`.
Method: zero-shared recompute (own stitch + own odd/even + own detrended-FFT Nyquist,
no import of X312 / sp1 modules) + 6 pre-registered fail-open probes (prereg/X315.json).
0 solver steps, 0 remote jobs, 0 GPU.

## Verdict: APPROVE WITH NOTES — the core repair is valid; two residual fail-open gaps are non-blocking for the B0 flip

### 1. B0 flip reproduced independently (zero-shared) — CONFIRMED
| arm | steps | implemented | proposed | flip | cont trips 1000/250/100/20 | job trips |
|---|---|---|---|---|---|---|
| B0 | 4000 | True | False | True | 1705/1768/2446/2646 | 7 |
| A1 | 4000 | False | False | False | 497/1702/1745/1864 | 6 |
| B2 | 4000 | False | False | False | 2260/2457/2822/3019 | 4 |

Lane decision: implemented FAIL -> proposed FAIL (unchanged).
B0 readings match X312 published to full precision: full odd/even 0.0001517256351710194,
late 0.00015636599068774348, detrend/raw 2.596066
(X312: 2.596066). Per-width trip counts and job-trip count identical. **The repair genuinely flips the
published control-arm flag; it is not a cosmetic threshold change.**

### 2. Patch — applies cleanly, minimal — CONFIRMED
`git apply --check` rc=0; touched files == 1 (`tools/suboff_accuracy/sp1_d1_analysis.py`).

### 3. X312 test suite — 12/12 pass (independent rerun)
`python3 -m pytest tools/suboff_accuracy/x312_test_failclosed_gate.py -q` -> 12 passed.
The tests assert real invariants (old-rule pass on a burst that the long means cancel, drift
cancellation, per-job trip, Nyquist amplitude, clean-accept guard, fail-closed guards, archived
replay bound to in-tree data, patch applies) — not mere code execution.

### 4. Pre-registered fail-open probes P1-P6
| probe | result | severity |
|---|---|---|
| P1 empty series | fail-closed (non_finite_sample) | none |
| P2 single sample | fail-closed (span_below_two_flow_throughs) | none |
| P3 threshold boundary | strict `<`: below-gate passes, above-gate trips (correct) | none |
| P4 JOB_MIN_SAMPLES=40 exemption | **HOLE**: 39-sample job with odd/even ~5e-3 (5x gate) not gated; arm PASSES | minor-to-moderate |
| P5 patch guard asymmetry | **ASYMMETRY**: patched in-tree `continuity_gate([])` pass=True, standalone `arm_verdict([])` pass=False | minor |
| P6 criterion-2 drift | robust: detrended Nyquist still trips (amp_rel 0.0040) | none |

**P4 (the material finding).** The per-job clause exempts any constituent job with < 40 samples.
A short job carrying a strong period-2 mode therefore escapes per-job gating; if the stitched
series is quiet, the arm passes. In the archived D1 data every job is ~200-400 steps (well above
40), so the hole is not triggered by the current corpus — but it is a genuine gap in the
"fail-closed" claim and should be closed before the confirmation run (gate short jobs on a
scaled criterion, or fail the arm on any sub-40 job with a tripping mode).

**P5 (secondary).** The standalone tool guards finite/scale/span; the patched in-tree
`continuity_gate` does not. On an empty series the patched gate returns pass=True while the tool
returns pass=False. The patched `analyse_run` is only ever called on real 4000-step series, so this
is a latent, not active, hole — but the patch should inherit the tool's guards to honor the
fail-closed contract.

### 5. X312 claims checked
- "nyquist_stats already detrends" — CONFIRMED (P6: drift does not mask the mode).
- "B0 detrended late-half >= 1.5x raw" — CONFIRMED (2.596x).
- "width-20 spectral fragility is a false-positive cost only" — consistent with P3/P6 (no fail-open).

## Disposition
APPROVE WITH NOTES. The B0 flip and the lane decision (FAIL, D3 not dispatched) are correct and
independently reproduced. Two residual gaps (P4 job-exemption, P5 patch guard asymmetry) are
non-blocking for the current archived corpus but should be closed before the confirmation run is
dispatched. No C_T, no accuracy claim, no self-approval (待独立复核).
