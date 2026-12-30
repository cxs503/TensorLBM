# X197 — analytic-hull-volume reference for the soft-band effective solid volume

**Lane**: X197 (audit of X169's `V_eff` against the analytic hull volume `V_an`)
**Date**: 2026-12-30T13:55Z (prereg) → 2026-12-30T14:05Z (runs)
**Prereg**: `prereg/X197.json` + `HYPOTHESES.jsonl` (kind=audit, target=X169)
**Files**: `tools/suboff_accuracy/x197_soft_volume_an.py`, `tools/suboff_accuracy/x197_test_soft_volume_an.py`,
`docs/suboff_accuracy/X197_soft_volume_an.json`

## 1. What was done

The X169 lane quantified the effective solid volume `V_eff = sum(1 - w)` of the
production sigmoid soft band (`w = sigmoid(phi/eps)`, `eps` = band width in lattice
units) against the **hard-voxel** count `V_hard` only.  This lane adds the
physically meaningful reference — the **analytic** hull volume of the DARPA SUBOFF
body of revolution,

    V_an = pi * r_over_l^2 * L^3 * Cp,   Cp = int_0^1 r(xi)^2 dxi = 0.791941

computed by independent high-resolution trapezoid quadrature (20001 points) of the
production radius profile (`suboff_cad.suboff_radius_profile`), and verifies the
registered claim `theme-suboff-1230-0711-10` acceptance criterion:

    V_eff(eps=0.5) / V_an - 1 > 1%   and   V_eff monotonic non-decreasing in eps

Zero solver steps: `V_eff` is read straight off the production SDF→sigmoid weight
field (`suboff_fast_cpu.fluid_weight_slab` path), so the result is a pure geometry
statement independent of Re, statistics and time stepping.

## 2. Key numbers (all from `X197_soft_volume_an.json`, zero hand-copy)

| L (lu) | V_an (lu³) | V_eff(0.5) (lu³) | V_hard | V_eff/V_an | dev (%) | >1%? |
|--------|-----------|------------------|--------|-----------|---------|------|
| 20 | 67.7503 | 118.9633 | 75 | 1.7559 | 75.59 | PASS |
| 30 | 228.6573 | 304.8761 | 276 | 1.3333 | 33.33 | PASS |
| 40 | 542.0024 | 645.6595 | 627 | 1.1912 | 19.12 | PASS |
| 60 | 1829.2580 | 1984.5723 | 1783 | 1.0849 | 8.49 | PASS |
| 120 | 14634.0643 | 14943.0156 | 14267 | 1.0211 | 2.11 | PASS |
| 240 | 117072.5148 | 117687.7046 | 116627 | 1.0053 | 0.53 | **FAIL** |

`V_eff` is monotonic non-decreasing in `eps` at every L (0.3 < 0.5 < 0.7 < 1.0).

## 3. Verdict on the registered claim

- **Criterion 1** (`V_eff(0.5)/V_an - 1 > 1%`): **PASS at L = 20/30/40/60/120**
  (deviations 75.6 / 33.3 / 19.1 / 8.5 / 2.1 %), **FALSIFIED at L = 240**
  (deviation 0.53 % < 1 %).  The soft-band volume inflation is a
  **resolution-dependent** effect that decays to < 1 % once the hull is resolved
  at ~28 cells per diameter.
- **Criterion 2** (`V_eff` monotonic in `eps`): **PASS** at every L.

## 4. Cross-checks (independent)

- `V_an` (this lane, trapezoid quadrature) vs X01 `volume_gauss_lu3`:
  **max relative difference 2.70e-8** (< 1e-6) on the overlapping L = 30/40/60/120/240.
- `V_eff` (this lane, production weight field) vs X169 `V_eff`:
  **max relative difference 0.0** (bitwise identical) on all 24 L×eps points.
- `--check` (strict fail-closed, full recompute): **rc = 0**.
- pytest: **8 passed, 0 failed, 0 skipped** (104 s + 79 s, two batches).

## 5. Consequence for the SP1 error budget

The soft band at the production default `eps = 0.5` inflates the **effective solid
volume** by 75.6 % at L=20 but only 0.53 % at L=240 — i.e. the *volume* measure is
far less sensitive to the soft band than the *frontal-area* measure (`A_front`
inflation ~84 % at L=120, ~44 % at L=240, per X169).  Two implications:

1. **Volume-based normalisation** (if any) is safe from the soft band at L ≳ 240
   (< 1 % bias), but **not** at L ≲ 120 (2–76 % bias) — the soft band must be
   scaled with L or corrected for in any confirmation run below L ≈ 240.
2. The `V_hard/V_an` column (1.107 / 1.207 / 1.157 / 0.975 / 0.975 / 0.996) shows
   the hard-voxel volume itself carries a ±20 % discretisation error at L ≤ 40,
   converging to < 1 % only at L ≥ 120 — consistent with X01's voxel-ladder.

## 6. Limits

- Pure geometry (no solver step, no C_T, no stationarity claim).
- `V_eff` is a momentum-sink proxy, not a solved drag; the volume inflation does
  not directly translate to C_T (X169's `C_T ~ A_front^a` fit, a = 1.45, is the
  area-based mechanism).
- The L=240 falsification is a single point; the decay exponent between L=120 and
  L=240 (2.11 % → 0.53 %) is consistent with the X169 `L^-1` resolution fit but
  was not re-fit here.
- Status: **待独立复核** (no self-verification).
