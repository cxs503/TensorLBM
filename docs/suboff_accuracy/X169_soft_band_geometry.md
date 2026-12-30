# X169 — soft-band eps effective-geometry inflation audit (X155 C_T ladder)

**Headline**: the X155 C_T(eps) ladder is reproduced by pure soft-band geometry (C_T ~ A_front^1.448, R^2 = 0.999444, residual spread 4.95%); at the default eps=0.5 the effective blockage area is inflated by +83.6% at L=120 and +44.0% at L=240.

## 1. What was tested
X137/X155 attributed the +994% C_T rise over eps=0.3..1.0 (L=20 micro case, Re=1000) to the sigmoid band fattening the effective hull, but never measured the effective geometry. This audit computes the effective geometry directly from the production SDF -> sigmoid weight mapping (no solver step) and binds it to the X155 C_T ladder.

## 2. Method
- Geometry only: `w = sigmoid(phi/eps)` evaluated with the production `suboff_component_sdfs` on the production grid (`SuboffGrid.big(L)`), in z chunks with a one-slice halo; window truncation verified exact (`boundary_s_max` <= 1e-4 at every ladder point).
- `V_eff = sum(1-w)`, `A_front = sum_{y,z}[1 - prod_x w]`, `S_eff = sum|grad w|` (coarea).
- Nominal references: `A_nom = pi (r_over_l L)^2` (body-of-revolution projection), `S_nom = 0.315764851302 L^2` (X01 wetted-area ratio). C_T normalization unchanged: `fx / 0.315764851302`.
- Solver arms re-run in container (L=20, Re=1000.0, u=0.06, 100 steps, warm 20); all four arms are labelled `not_stationary` (warmup 0.06 FTT, sampling 0.24 FTT).

## 3. Results

### 3.1 X155 arm replication (independent re-run)
| eps | fx_mean_tail | C_T (x169) | C_T (X155 artifact) | rel diff |
|---|---|---|---|---|
| 0.3 | 0.104964733124 | 0.332414240188 | 0.332414240188 | 0.000e+00 |
| 0.5 | 0.239271640778 | 0.757752611765 | 0.757752611765 | 0.000e+00 |
| 0.7 | 0.481965065002 | 1.52634171604 | 1.52634171604 | 0.000e+00 |
| 1 | 1.14842128754 | 3.63695098679 | 3.63695098679 | 0.000e+00 |

### 3.2 Effective geometry vs eps at L=20 (cells/D = 2.33)
| eps | V_eff (lu^3) | A_front (lu^2) | A_front/A_nom | S_eff/S_nom | C_T |
|---|---|---|---|---|---|
| 0.3 | 87.1323 | 14.7057 | 3.4379 | 1.0729 | 0.332414 |
| 0.5 | 118.9633 | 26.8884 | 6.2860 | 1.2579 | 0.757753 |
| 0.7 | 165.4635 | 43.1564 | 10.0892 | 1.4911 | 1.52634 |
| 1 | 263.6448 | 76.9805 | 17.9967 | 1.9036 | 3.63695 |

Power-law fits over the 4 eps points: C_T ~ A_front^1.4476 (prefactor 0.00663833, R^2 = 0.999444, n = 4); C_T ~ V_eff^2.1412 (R^2 = 0.993317); C_T ~ S_eff^4.1313 (R^2 = 0.992301). Residual C_T/A_front^a = 0.00678544, 0.00645699, 0.0065568, 0.0067598 (spread 4.95%).

### 3.3 Resolution ladder at the default eps=0.5 (and eps=1.0)
| L | cells/D | deltaA/A_nom (eps 0.5) | deltaA/A_nom (eps 1.0) | A_eff/A_hard (eps 0.5) | dD_lu (eps 0.5) |
|---|---|---|---|---|---|
| 20 | 2.33 | 5.2860 | 16.9967 | 5.378 | 3.517 |
| 30 | 3.50 | 3.3643 | 9.8577 | 3.500 | 3.812 |
| 40 | 4.67 | 2.4775 | 6.8570 | 2.833 | 4.036 |
| 60 | 7.00 | 1.6414 | 4.2318 | 2.748 | 4.377 |
| 120 | 14.00 | 0.8357 | 1.9726 | 1.897 | 4.969 |
| 240 | 28.00 | 0.4395 | 0.9731 | 1.446 | 5.596 |

Resolution scaling at eps=0.5: deltaA/A_nom ~ L^-0.9967 (R^2 = 0.99888, n = 6); inverting this ladder gives L_required(deltaA/A_nom <= 5%) = 2056.6 and <= 2% = 5157.2.

### 3.4 Exploratory eps scan (effective blockage vs eps at fixed L)
| L | eps list | deltaA/A_nom | fit exponent p | R^2 | eps for <=5% | eps for <=2% |
|---|---|---|---|---|---|---|
| 60 | 0.05:0.166, 0.1:0.209, 0.2:0.562, 0.3:0.876, 0.5:1.641, 1:4.232 | | 1.1242 | 0.97616 | 0.0220 | 0.0097 |
| 120 | 0.05:0.090, 0.1:0.157, 0.2:0.290, 0.3:0.469, 0.5:0.836, 1:1.973 | | 1.0301 | 0.99097 | 0.0319 | 0.0131 |

### 3.5 Preregistered prediction verdicts (frozen in the blackboard prereg)
| prediction | observed | predeclared | verdict |
|---|---|---|---|
| afront_ratio_L20_eps1p0_vs_0p3 | 5.23473 | [2.0, 9.0] | PASS |
| veff_ratio_L20_eps1p0_vs_0p3 | 3.0258 | [0.95, 1.2] | FAIL |
| seff_ratio_L20_eps1p0_vs_0p3 | 1.77434 | [0.9, 1.15] | FAIL |
| ct_vs_afront_exponent_a | 1.44764 | [0.8, 3.0] | PASS |
| L60_over_L20_afront_ratio | 0.532754 | <= 0.6 x L20 | PASS |
| deltaA_over_A_L120_eps0p5 | 0.835697 | [0.1, 0.6] | FAIL |
| replication_C_T_rel_diff | 0 | <= 1e-12 | PASS |

## 4. Interpretation and engineering consequence
1. The eps sensitivity measured by X155 is, to within the residual 4.9%, the geometric inflation of the effective blockage area: a single exponent a explains all four eps arms (transient micro data, residual 4.95%; not a physical drag validation).
2. The soft-band inflation does not vanish quickly with resolution: deltaA/A_nom falls only as L^-1.00 at eps=0.5, so at the production grids the default eps=0.5 still describes a body whose momentum-sink cross-section is ~+84% (L=120) and +44% (L=240) larger than the nominal hull projection.
3. eps budget: at L=120 the measured eps exponent is p = 1.030 (R^2 = 0.9910); keeping deltaA/A_nom <= 5% needs eps <= 0.032 lu and <= 2% needs eps <= 0.013 lu, i.e. one to two orders below the default 0.5.
4. This is a geometry-definition error, independent of Re, statistics and time stepping, so it must appear as its own line in the SP1 error budget: either shrink eps with L (eps ~ L^-1 keeps deltaA/A_nom bounded) or correct for the effective blockage, otherwise any C_T anchor carries it.

## 5. Limits
- The C_T ladder used for the exponent fit is a transient micro case (100 steps, warmup 0.06 FTT); no C_T in this audit is a steady or physical drag value, and the C_T ~ A_front exponent is not claimed for production Re.
- A_front is a geometric proxy for the momentum-sink cross-section (sum of per-ray partial blockage, linear in small solid fraction), not a solved drag.
- The L^-1 resolution fit is empirical over L=20..240; the asymptotic tangential-blur scaling of a curved diffuse interface is shallower (sqrt(R eps) ~ L^0.5), so L_required from this fit is an optimistic lower bound.
- The eps scan was added after the L=120 result was seen (prereg update, labelled exploratory).

## 6. Verification
- `python3 tools/suboff_accuracy/x169_soft_band_geometry.py --check` -> PASS (rc=0); the strict gate rejects the predeclared mutation battery (see tests).
- `pytest tools/suboff_accuracy/x169_test_soft_band_geometry.py` -> 23 passed.
- Replication rel diff vs the frozen X155 artifact: 0.000e+00 (tol 1e-12).
