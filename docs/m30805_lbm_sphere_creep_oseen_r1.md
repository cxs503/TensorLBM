# LBM-SPHERE-CREEP-OSEEN — R1 solver/case fix (mission 30805)

**Verdict: FAIL** — FAIL: Re = 0.1 arm matches the closed-form Stokes/Oseen values, but the Re = 0.5 arm stays ~29 % above the Oseen reference - traced to the spurious confinement of the far-field BC at the spec's 25 % blockage

Anchor `BENCH-LBM-SPHERE-CREEP-OSEEN`. Previous round (m30775) delivered the case scaffold but never ran it; this round reproduced the failure, diagnosed it, fixed the solver/case implementation and re-ran the scored arms.

## 1. Case

Creeping-flow drag on a fixed sphere (D3Q19 + BGK, half-way bounce-back, Ladd-family momentum exchange). The scored quantity is the drag coefficient against two closed forms: the exact Stokes limit `Cd = 24/Re` and Oseen's (1913) first-order inertial correction `Cd = (24/Re)(1 + 3Re/8)`.

Scored arms: Re = 0.1 and Re = 0.5; geometry D = 20 cells, pad = 1.5 (domain 4D = 80^3 = 512 000 cells); 6000 steps; window = mean over the last 4000 steps (sampled every 100 steps).

| arm | Re | u_lb | nu_lb | tau | Ma | domain | mem | Cd (LBM) | Cd Stokes | Cd Oseen |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.1 | 0.1 | 0.01 | 2 | 6.5 | 0.0173 | 80³ | wet_node | 235.5693 | 240.0000 | 249.0000 |
| 0.5 | 0.5 | 0.01 | 0.4 | 1.7 | 0.0173 | 80³ | wet_node | 73.6047 | 48.0000 | 57.0000 |

## 2. Method (what was changed and why)

### R1 defect 1 — the creeping-flow lattice velocity

The engine hard-coded the lattice velocity `u_lb = 0.05` (Ma = 0.0866); the `LBMUnitConverter` supported `u_lb` but `GeneralSimEngine` never exposed it. In creeping flow the momentum balance is `-grad p = nu laplacian u` with `p = rho cs^2` and `nu = u_lb D/Re`, so the solution *requires* a density anomaly

```
d(rho)/rho = 12 u_lb^2 / Re      (Stokes flow past a sphere)
```

At the spec's `u_lb = 0.05` this is **0.30 at Re = 0.1** — 40x the weakly-compressible scale `Ma^2 = 0.75 %`. The momentum balance is corrupted and the measured drag collapses to 13 % (Ladd sum MEM) / 31 % (wet-node MEM) of `24/Re`.

**Fix**: new engine knob `SolverConfig.u_lb` (a one-line pass-through to `LBMUnitConverter`); the case sets `u_lb = 0.01` and keeps the spec's own rule `nu_lb = u_lb D/Re` (`tau = 0.5 + 3 nu_lb`), so the lattice Reynolds number — i.e. the physics of the case — is unchanged; only the lattice units of time/velocity are rescaled, which is what the weakly-compressible LBM requires.

### R1 defect 2 — the momentum-exchange estimator

`mem_variant='standard'` (Ladd sum form) pairs `f_q(x_fluid)` with `f_opp(x_solid)` sampled from **two different steps** and only the 6 face-adjacent links. The production stepper reverses **all 18** directions at solid cells, so the momentum the wall actually receives is the wet-node form `F = 2 * sum over ALL fluid->solid links of c_q f_q(x_solid)`. The repo's own `momentum_exchange` docstring documents the standard pairing as the historical `+264.6 %` Re = 100 failure. **Fix**: `mem_variant='wet_node'`, cross-checked by the independent `pair` estimator (the discrete momentum-budget identity), which agrees to 0.01 %.

### Diagnostic instruments added

`benchmarks/LBM-SPHERE-CREEP-OSEEN/diagnose.py` — every MEM estimator plus an independent control-volume (ledger) momentum-flux force, and a controlled `u_lb` / domain-size matrix. `tests/test_lbm_sphere_creep_oseen_case.py` — the regression test (fails on the pre-fix configuration, passes post-fix).

## 3. Results

### 3.1 Scored arms (post-fix configuration)

| arm | Cd (LBM) | ref | rel. err | gate | gate value | limit | verdict |
|---|---|---|---|---|---|---|---|
| 0.1 | 235.5693 | Oseen 249.0000 | +5.39 % | oseen_correction | 0.0539 | 0.10 | PASS | stokes_limit | 0.0185 | 0.05 | PASS |
| 0.5 | 73.6047 | Oseen 57.0000 | +29.13 % | oseen_correction | 0.2913 | 0.10 | FAIL |

### 3.2 Pre-fix baseline (reproduction of the failure)

Pre-fix configuration = the spec's own `u_lb = 0.05` with the Ladd sum momentum exchange; 1200 steps (the pre-fix flow is stationary from step ~100, verified at D = 8 over 4000 steps, so the window mean is converged; the scored post-fix run uses the spec's 6000 steps).

| arm | Cd pre-fix | rel. err vs Stokes | rel. err vs Oseen |
|---|---|---|---|
| 0.1 | 33.9932 | -85.84 % | -86.35 % |
| 0.5 | 21.6669 | -54.86 % | -61.99 % |

### 3.3 Estimator comparison on the same state (D = 20, u_lb = 0.01)

| estimator | Cd Re=0.1 | Cd Re=0.5 |
|---|---|---|
| standard | 109.128 | 49.121 |
| bgsub | 109.128 | 49.121 |
| galilean | 117.522 | 63.568 |
| wet_node | 240.266 | 79.760 |
| pair | 240.306 | 79.785 |

### 3.4 Controlled `u_lb` sweep (Re = 0.1, D = 8) — the compressibility law

| u_lb | tau | d(rho)/rho measured | d(rho)/rho required | Cd standard | Cd wet-node | Cd pair |
|---|---|---|---|---|---|---|
| 0.05 | 12.50 | 0.1179 | 0.3000 | 31.21 | 74.40 | 74.40 |
| 0.02 | 5.30 | 0.0371 | 0.0480 | 66.04 | 150.51 | 150.51 |
| 0.01 | 2.90 | 0.0135 | 0.0120 | 106.58 | 225.10 | 225.10 |
| 0.005 | 1.70 | 0.0043 | 0.0030 | 161.27 | 294.89 | 294.89 |
| 0.0025 | 1.10 | 0.0014 | 0.0008 | 243.66 | 351.21 | 351.21 |

### 3.5 Controlled domain-size sweep — the residual confinement error

| Re | u_lb | domain | Cd wet-node | Cd Stokes | Cd Oseen |
|---|---|---|---|---|---|
| 0.1 | 0.01 | 32³ | 225.10 | 240.00 | 249.00 |
| 0.5 | 0.01 | 32³ | 73.49 | 48.00 | 57.00 |
| 0.1 | 0.01 | 40³ | 217.12 | 240.00 | 249.00 |
| 0.5 | 0.01 | 40³ | 67.27 | 48.00 | 57.00 |
| 0.1 | 0.01 | 56³ | 207.92 | 240.00 | 249.00 |
| 0.5 | 0.01 | 56³ | 60.84 | 48.00 | 57.00 |

## 4. Figures

![Cd vs Re](../benchmarks/LBM-SPHERE-CREEP-OSEEN/figures/fig1_cd_vs_re.png)

![u_lb sweep](../benchmarks/LBM-SPHERE-CREEP-OSEEN/figures/fig2_u_lb_sweep.png)

![domain sweep](../benchmarks/LBM-SPHERE-CREEP-OSEEN/figures/fig3_pad_sweep.png)

![estimators](../benchmarks/LBM-SPHERE-CREEP-OSEEN/figures/fig4_estimators.png)

The field panel requires the original `final_field.npz`. It is absent from this checkout.

## 5. Caveats / limits of validity

* The far-field (free-stream Dirichlet) closure on the lateral faces imposes a spurious confinement-like error in the creeping regime: +30 % at a 7D domain and +50 % at the spec's 4D domain (measured in the compressibility-free limit). At the spec geometry this keeps the Re = 0.5 arm outside the Oseen band.
* The control-volume (ledger) force is *not* usable as an independent estimator in this configuration: the far-field closure plus the engine's global mass correction break the global momentum budget, so the ledger flux does not balance the wall force. It is reported as inconclusive, not as evidence.
* The Re = 0.1 Stokes gate leaves only 1.25 % of numerical headroom (the Oseen value 249 is 3.75 % above the Stokes value 240 while the gate allows 5 %), so the gate band should be re-derived before the next round.
* All numbers are float32 CPU runs at D = 20; the residual staircase error of the voxelised sphere is not separated from the confinement error in this round.

## 6. Error accounting (is it < 3 %?)

| quantity | reference | LBM | rel. err | < 3 % ? |
|---|---|---|---|---|
| Cd (Re = 0.1) vs Oseen | 249.0000 | 235.5693 | 5.39 % | no |
| Cd (Re = 0.1) vs Stokes | 240.0000 | 235.5693 | 1.85 % | yes |
| Cd (Re = 0.5) vs Oseen | 57.0000 | 73.6047 | 29.13 % | no |
| Cd (Re = 0.5) vs Stokes | 48.0000 | 73.6047 | 53.34 % | no |

Machine sources: `benchmarks/LBM-SPHERE-CREEP-OSEEN/verdict.json`, `benchmarks/LBM-SPHERE-CREEP-OSEEN/evidence/*/results.json`.

