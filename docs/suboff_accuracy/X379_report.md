# X379: Q5 Archive Force History Stationarity Audit

## 1. Case Introduction
- **Subject:** DARPA SUBOFF Bare Hull (AFF-1).
- **Archives Audited:** 4 files from `benchmarks/LBM-SUBOFF-BENCH/solver_runs/`:
  - `S0-A1.json` (Anchor A1, Grid G1, Re=1.16e7)
  - `S0-A3.json` (Anchor A3, Grid G1, Re=2.33e7)
  - `S0-A5.json` (Anchor A5, Grid G1, Re=3.15e7)
  - `S0-A1-G0.json` (Anchor A1, Grid G0, Re=1.16e7)
- **Goal:** Verify stationarity of existing force histories using X59's fail-closed gate.

## 2. Method
- **Script:** `tools/suboff_accuracy/x379_archive_stationarity.py`.
- **Gate Criteria (Protocol §4):**
  - **Warmup:** >= 2 flow-throughs (T_ft).
  - **Sampling:** >= 20% of total steps.
  - **Stationarity:** Mean difference between halves <= 2%, 95% CI <= 1%.
- **Calculations:**
  - `u_lattice` derived from `resolved_reynolds` and `tau`.
  - `T_ft = L_lattice / u_lattice`.

## 3. Results
- **All 4 archives FAIL stationarity.**
- **Primary Cause:** **Warmup Deficit**.
  - `T_ft` ≈ 667 steps.
  - Required Warmup: 2 * T_ft ≈ 1333 steps.
  - Actual Warmup: 0 steps (or negligible).
  - Total Steps: 1200.
- **Secondary Cause:** **Large Drift**.
  - Relative difference between first and second half: 30-48%.
  - This is expected given the lack of warmup (flow not developed).

## 4. Figures
- `docs/suboff_accuracy/X379_S0-A1_ct_series.png`: Shows the C_T drift over 1200 steps.

## 5. Notes
- The existing benchmarks are **not suitable** for high-accuracy validation (C_T < 5% error) without re-running with proper warmup.
- This audit identifies a significant "verification debt" in the SUBOFF archive.

## 6. Error Determination
- **C_T Validity:** None. All archives are non-stationary.
- **Recommendation:** Re-run with >= 1500 steps (2.25 T_ft) to ensure stationarity.
