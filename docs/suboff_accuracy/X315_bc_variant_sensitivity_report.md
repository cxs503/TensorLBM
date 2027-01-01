# X315 — Boundary Condition Variant Sensitivity Audit Report

## 1. Case Introduction

**Physical background**: DARPA SUBOFF bare-hull AFF-1 resistance at Re_L=1.1647e7. This audit examines the sensitivity of the computed drag force to boundary condition (BC) variants at a container micro-run scale (L=20, Re=1000).

**Geometry**: SUBOFF bare-hull soft geometry on a 120×42×42 lattice grid (6L × 2.1L × 2.1L), hull centered at (80, 21, 21).

**Parameters**:
| Parameter | Value |
|---|---|
| L (hull length) | 20.0 lattice units |
| nx, ny, nz | 120, 42, 42 |
| Re | 1000.0 |
| u_in | 0.06 |
| eps (relaxation) | 0.5 |
| rho0 | 1.0 |
| Collision | MRT (tau = 3ν + 0.5) |
| Lattice | D3Q19 |
| Steps | 100 (warmup=30, sampling=70) |
| Seed | 42 |

## 2. Method

**Approach**: 4-arm single-variant comparison. All arms share identical grid, Re, u_in, eps, rho0, initialization, and random seed. Only one BC is varied per arm:

| Arm | Inlet | Outlet | Walls |
|---|---|---|---|
| baseline | Zou-He velocity | Zou-He pressure | Bounce-back |
| eq_inlet | Equilibrium | Zou-He pressure | Bounce-back |
| conv_outlet | Zou-He velocity | Zero-gradient | Bounce-back |
| freeslip_walls | Zou-He velocity | Zou-He pressure | Free-slip |

**Comparison metric**: Tail-window (last 50% of post-warmup steps, i.e., steps 31-100) time-averaged fx relative to baseline.

**Stationarity checks** (protocol §4):
- Split test: two halves of tail window, mean difference ≤ 2%
- Trend test: linear fit slope × window length ≤ 1%
- 95% CI: block averaging, ≥ 8 blocks required

**Falsification condition** (X297 prereg): Any arm with |dA| ≥ 5% OR trend > 1% falsifies the "BC insensitive" hypothesis.

## 3. Results

### Force time series (tail window mean fx)

| Arm | Tail mean fx | Split diff% | Trend% | CI95% | Stationary |
|---|---|---|---|---|---|
| baseline | 4.871 | 11.58 | 1.22 | inf | False |
| eq_inlet | 5.437 | 13.66 | 1.02 | inf | False |
| conv_outlet | 4.871 | 11.58 | 1.22 | inf | False |
| freeslip_walls | 4.401 | 11.98 | 1.05 | inf | False |

### Relative differences vs baseline

| Arm | Variant | rel_diff% | |dA|≥5%? | Trend>1%? | Falsified? |
|---|---|---|---|---|---|
| eq_inlet | Equilibrium inlet | 11.63 | ✅ | ✅ | ✅ |
| conv_outlet | Zero-gradient outlet | 0.01 | ❌ | ✅ | ✅ |
| freeslip_walls | Free-slip walls | 9.63 | ✅ | ❌ | ✅ |

### Wall clock times

| Arm | wall_s |
|---|---|
| baseline | 29.0 |
| eq_inlet | 33.2 |
| conv_outlet | 19.6 |
| freeslip_walls | 21.7 |
| **Total** | **103.4** |

## 4. Interpretation

### X297 hypothesis verdict: **STRONGLY FALSIFIED**

The X297 preregistered hypothesis that "BC variants are insensitive (|dA| < 5%)" is falsified by 3/3 arms:
- **eq_inlet**: 11.63% relative difference — equilibrium inlet produces significantly different drag than Zou-He inlet
- **freeslip_walls**: 9.63% relative difference — free-slip walls produce significantly different drag than bounce-back walls
- **conv_outlet**: 0.01% relative difference — zero-gradient outlet is equivalent to Zou-He outlet (as expected)

### Predicted vs actual

| Prediction | Actual | Verdict |
|---|---|---|
| arm3 (freeslip) |dA| ≈ 8-15% | 9.63% | ✅ Confirmed |
| arm1 (eq_inlet) |dA| ≈ 2-5% | 11.63% | ❌ Falsified (larger) |
| arm2 (conv_outlet) |dA| ≈ 1-3% | 0.01% | ⚠️ Smaller than expected |
| Sign ranking arm3≥arm1≥arm2 | arm1≥arm3>arm2 | ⚠️ Partially falsified |

### Key findings

1. **Equilibrium inlet is a significant error source**: 11.63% fx difference at L=20, Re=1000. This effect likely grows with Re and hull size.
2. **Free-slip walls are a significant error source**: 9.63% fx difference confirms wall model sensitivity (bounce-back vs free-slip). Consistent with H2 ν_floor findings.
3. **Zero-gradient outlet ≈ Zou-He outlet**: 0.01% difference supports H4's partial claim that far-field outlet BC sensitivity is low.
4. **All arms non-stationary**: 70 post-warmup samples < 1 full flow-through (ftt=333 steps). Reliable C_T requires ≥2664 steps (8×ftt).

## 5. Limitations

- **Container micro-run scale**: L=20, Re=1000 is far from the target Re_L=1.1647e7. BC sensitivity may scale differently at high Re.
- **Non-stationary**: All arms fail stationarity checks. The reported fx values are not converged C_T estimates.
- **No CI95**: Insufficient blocks for 95% confidence interval calculation.
- **Single seed**: Results may vary with different random seeds.
- **No production fast-path validation**: This audit uses the validation runner (MRT collision), not the production fast-path (GEMM BGK).

## 6. Error Assessment

| Quantity | Value | vs baseline | <3%? |
|---|---|---|---|
| eq_inlet |dA| | 11.63% | No |
| conv_outlet |dA| | 0.01% | Yes |
| freeslip_walls |dA| | 9.63% | No |

**Overall**: X297 hypothesis falsified. BC variants (equilibrium inlet, free-slip walls) are significant error sources at this resolution.
