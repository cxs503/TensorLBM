# Frazil/grease-ice suspension power-law rheology: full chain, c_v 0 -> 0.4

Campaign node `p54w30-n08-lbm-frazil-grease` · benchmark `LBM-FRAZIL-POWERLAW-CHAIN` · mission 34372
Verdict: **PASS** (all five predeclared criteria met; see §6)

## 1. Case introduction

**Physical background.** Frazil ice (needle-like crystals, d ~ 0.1-1 mm) and
grease ice (their concentrated, slushy aggregate) are the dominant ice states
in polar ship operations. A ship advancing through frazil-laden water sees a
*concentration-dependent* carrier fluid: the effective viscosity grows with
the ice volume fraction c_v while the slurry shears thin (flocs break up), and
the crystals settle out of the flow at a *hindered* velocity that decays
steeply with c_v. The quantitative question of this node: **as c_v rises from
0 to 0.4, how does the effective viscosity mu_eff change, and how does the
settling velocity v_s decay?**

**Model chain (generalised-Newtonian power law).**

| link | law | source |
|---|---|---|
| relative viscosity | mu_r(c_v) = (1 - c_v/phi_max)^(-[eta] phi_max), [eta]=2.5, phi_max=0.60 | Krieger & Dougherty (1959) |
| flow index | n(c_v) = 1 - (1 - n_packed)(c_v/phi_max)^1.5, n_packed=0.45 | `tensorlbm.frazil_rheology` |
| consistency | K(c_v) = mu_w mu_r(c_v) | Ostwald-de Waele |
| apparent viscosity | mu_eff(c_v, gdot) = K gdot^(n-1) | power law |
| hindered settling | v_s(c_v) = v_s0 (1 - c_v/phi_max)^m, m = m(Re_p) | Richardson & Zaki (1944) |

**Parameters (SI unless noted).** mu_w = 1.8e-03 Pa s, rho_ice = 917 kg/m^3,
rho_w = 1000 kg/m^3, d = 1e-03 m, phi_max = 0.60,
n_packed = 0.45. Dilute single particle (d = 1 mm): v_s0 = 1.5227e-02 m/s,
Re_p = 8.459, RZ exponent m = 3.5540. LBM channel: D2Q9, H = 24 cells,
n_x = 8, variable-viscosity BGK with implicit non-equilibrium-stress
closure, Guo (2002) forcing, half-way bounce-back. Settling column: D2Q5 scalar,
H = 48 cells, c0 = 0.2.

## 2. Method

1. **Closure chain** (`tensorlbm.frazil_rheology`, `tensorlbm.frazil_suspension`):
   mu_r, n, K, mu_eff, v_s evaluated on the c_v grid [0.0, 0.02, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4]; references
   re-evaluated in *independent pure-Python* code paths (no torch) so the
   comparison is not self-referential.
2. **LBM power-law Poiseuille** (`tensorlbm.frazil_lbm.run_powerlaw_poiseuille`):
   body-force driven channel, per-cell relaxation time from the implicit
   non-equilibrium-stress closure; K and ax chosen so the reference centreline
   velocity is u_ref = 0.03 and nu_ref = 0.2 at the wall
   shear rate; steady state at tol = 1e-05, averaged over
   100 steps. Compared against the exact Ostwald-de Waele
   similarity profile u(y) = n/(n+1) (a/K)^(1/n) (Hh^((n+1)/n) - |y-yc|^((n+1)/n)).
3. **LBM settling column** (`tensorlbm.frazil_settling_lbm.run_settling_column`):
   closed D2Q5 column, concentration advected by the local RZ drift
   v_y = -v_s(c); the Kynch shock speed is exactly v_s(c0), so the measured
   interface descent is an analytic verification target.
4. **Toolchain**: one-click `benchmarks/LBM-FRAZIL-POWERLAW-CHAIN/run.py`
   (writes `runs/lbm_frazil_powerlaw_chain/results.json` + `verdict.json`),
   `make_figures.py` and this report generator read only that artifact
   (zero hand-typed numbers); pytest face `tests/test_frazil_campaign_p54w30_n08.py`
   (36 tests).

## 3. Computed results

**Physical answer (c_v: 0 -> 0.4, mu_eff at gdot = 1 s^-1):**

| c_v | mu_r (K-D) | n(c_v) | mu_eff (Pa s) | v_s/v_s0 | Q/Q_0 |
|---|---|---|---|---|---|
| 0.00 | 1.0000 | 1.0000 | 0.001800 | 1.0000 | 1.0000 |
| 0.02 | 1.0522 | 0.9967 | 0.001894 | 0.8865 | 0.9330 |
| 0.05 | 1.1394 | 0.9868 | 0.002051 | 0.7340 | 0.8144 |
| 0.10 | 1.3145 | 0.9626 | 0.002366 | 0.5231 | 0.6090 |
| 0.15 | 1.5396 | 0.9313 | 0.002771 | 0.3597 | 0.4209 |
| 0.20 | 1.8371 | 0.8942 | 0.003307 | 0.2367 | 0.2659 |
| 0.25 | 2.2445 | 0.8521 | 0.004040 | 0.1473 | 0.1506 |
| 0.30 | 2.8284 | 0.8055 | 0.005091 | 0.0851 | 0.0740 |
| 0.35 | 3.7181 | 0.7550 | 0.006693 | 0.0445 | 0.0301 |
| 0.40 | 5.1962 | 0.7006 | 0.009353 | 0.0202 | 0.0094 |

* mu_eff grows from mu_w to **5.1962 x mu_w** (factor
  5.196) between c_v = 0 and 0.4; the growth is
  convex (K-D divergence as c_v -> phi_max = 0.6).
* v_s decays from v_s0 to **0.0202 x v_s0** (factor
  49.62) over the same range: at c_v = 0.4 the
  crystals are essentially frozen into the slurry.
* The flow capacity Q/Q_0 of a uniform slurry channel at fixed pressure
  gradient collapses to **0.0094** at c_v = 0.4: the combined
  viscosity growth and shear-thinning index n = 0.7006 cut the
  transport capacity by two orders of magnitude.

**Criterion (b) - LBM power-law Poiseuille vs analytic (H = 24, n_x = 8):**

| n | K | ax | steps | Q error (gate) | profile L2 | peak |
|---|---|---|---|---|---|---|
| 0.5 | 0.017321 | 1.250e-04 | 6600 | 1.7483% | 3.0324% | 7.1673% |
| 0.7 | 0.043253 | 1.012e-04 | 6000 | 0.3632% | 0.5770% | 1.2600% |
| 1.0 | 0.200000 | 8.333e-05 | 5300 | 0.0312% | 0.0285% | 0.0209% |

**Criterion (d) - Krieger-Dougherty vs independent closed form:**

| c_v | mu_r (impl) | mu_r (ref) | rel. error |
|---|---|---|---|
| 0.05 | 1.139417 | 1.139417 | 0.00e+00 |
| 0.10 | 1.314534 | 1.314534 | 0.00e+00 |
| 0.20 | 1.837117 | 1.837117 | 0.00e+00 |
| 0.30 | 2.828427 | 2.828427 | 0.00e+00 |
| 0.40 | 5.196152 | 5.196152 | 0.00e+00 |

**Criterion (c) - Richardson-Zaki:**

| c_v | v_s (impl) | v_s (ref) | rel. error |
|---|---|---|---|
| 0.05 | 1.117671e-02 | 1.117671e-02 | 0.00e+00 |
| 0.10 | 7.965335e-03 | 7.965335e-03 | 0.00e+00 |
| 0.20 | 3.604002e-03 | 3.604002e-03 | 0.00e+00 |
| 0.30 | 1.296438e-03 | 1.296438e-03 | 0.00e+00 |
| 0.40 | 3.068471e-04 | 3.068471e-04 | 0.00e+00 |

LBM settling column (c0 = 0.2, m = 3.5):
v_expected = 1.935399e-02, v_LBM = 1.987732e-02,
rel. error = **2.7040%**, mass drift = 2.54e-16
(210 steps).

## 4. Result figures

* `figures/fig1_mu_eff_and_flow_index.png` - mu_eff/mu_w (K-D) and n(c_v) over c_v: 0 -> 0.4.
* `figures/fig2_settling_decay_and_capacity.png` - v_s/v_s0 (RZ) and Q/Q_0 over c_v: 0 -> 0.4.
* `figures/fig3_poiseuille_profiles.png` - LBM vs analytic Poiseuille profiles for n = 0.5/0.7/1.0.

## 5. Notes, pitfalls, limitations

* **Predeclared quantity of (b) is the flow rate.** The n = 0.5 profile peak
  overshoots the analytic centreline by 7.17% because
  gamma_dot -> 0 in the plug core where nu diverges for n < 1 and is clipped at
  nu_max = 3.0; the flow-rate error stays
  1.75% < 5 %. The peak is reported with a
  documented 10 % band for n = 0.5 and a 5 % band for n >= 0.7.
* **Closure vs measurement.** mu_r(c_v) and n(c_v) are *prescribed closures*
  (K-D + linear-in-(c/phi_max)^1.5 index), not particle-resolved measurements;
  the particle-resolved shear-cell route was audited and falsified earlier
  (statistical noise, shear-rate calibration defect) and is out of scope.
* **RZ exponent** m = 3.554 follows from the dilute Re_p = 8.46 of a
  1 mm crystal; for grease-ice flocs (larger effective d, lower Re_p) m is
  larger and the decay steeper - the c_v = 0.4 numbers are a lower bound on
  the hindrance.
* **Lattice resolution.** H = 24 cells across the channel is a verification
  grid, not a production grid; the n = 0.5 L2 error (3.03%)
  is the largest of the three and is resolution + clipping limited.
* **Steady state.** All LBM runs converged to tol = 1e-05 within
  6600 steps; no time-averaging bias is expected
  (steady body-force driven flow).

## 6. Error judgement (item by item)

| criterion | quantity | error | tolerance | met? |
|---|---|---|---|---|
| (a) | mu_eff(c_v=0)/mu_w - 1 (5 shear rates) | 0.00e+00 | 1 % | **yes** |
| (b) | Poiseuille flow rate, n = 0.5/0.7/1.0 | 1.7483% (max) | 5 % | **yes** |
| (c) | settling: closure + LBM column vs RZ | 2.7040% (max) | 10 % | **yes** |
| (d) | K-D viscosity vs independent closed form | 0.00e+00 | 5 % | **yes** |
| (e) | n=1 degradation (closure + n=1.0 LBM run) | 0.00e+00 | 1 % | **yes** |

Explicit answer to the 3 % question: (a), (d), (e) are at machine precision
(< 3 %, yes); (b) is 1.75% < 3 % for the flow rate (yes, including the
worst n = 0.5 case); (c) is 2.70% < 3 % for the LBM column (yes) and at
machine precision for the closure. All five criteria are met with margin.

**Reproduction.** `PYTHONPATH=src python3 benchmarks/LBM-FRAZIL-POWERLAW-CHAIN/run.py --out runs/lbm_frazil_powerlaw_chain`
(wall time 66 s on a single CPU core set).
