# GPU Validation Results — 3-D Model H Solver

## 1. Environment

| Item | Value |
|---|---|
| GPU | NVIDIA A100-PCIE-40GB (sm_80) |
| RAM | 251 GB |
| CPU | 96 cores |
| PyTorch | 2.12.1+cu130 |
| Solver | `tensorlbm.modelh_entry` (projection-based, MAC) |
| Base commit | `12fda75` (branch `main`) |
| Branch | `gpu-validation` |
| Date | 2026-12-17 |

**Hard constraints (from task spec):**

- `beta = cal(η)·3σ/(8η)`, `kappa = cal(η)·3ση/4`, `cal(η) = 1/(1−min(0.128/η², 0.05))`
- No empirical correction factors
- `ρ_l/ρ_g ≤ 2`
- `R/η ≥ 6`
- `force_mode="kort"`
- Thresholds declared before measurement
- Failures reported honestly with measured values

## 2. Acceptance Table

### P1: 3D Laplace Convergence (static droplet)

**Threshold:** `Δp / (2σ/R_eff)` error ≤ 1% (i.e., ratio in [0.99, 1.01])

| R (cells) | R/η | Grid | Δp | 2σ/R | Ratio | Error | Status |
|---|---|---|---|---|---|---|---|
| 12 | 6 | 102³ | 0.003344 | 0.003333 | 1.0033 | 0.33% | **PASS** |
| 16 | 8 | 126³ | 0.002498 | 0.002500 | 0.9992 | 0.08% | **PASS** |
| 24 | 12 | 174³ | 0.001661 | 0.001667 | 0.9964 | 0.36% | **PASS** |

All three points within 1%. The ratio does not monotonically converge to 1.00 (it oscillates: 1.0033, 0.9992, 0.9964), consistent with the diffuse-interface bias documented in `modelh_entry.md`. The 2D CPU reference gives 1.0057/0.9962/0.9894 for the same R/η values — the 3D results are slightly better at R/η=8 and comparable at the other two.

**Figure:** `results/gpu/fig8_cl3d_R16.png`
**Data:** `results/gpu/fig8_cl3d_all.json`

### P2: Hydrostatic Balance

**Threshold:** `max|u| < 1e-9`

| Step | max\|u\| | rms\|u\| | Gas volume |
|---|---|---|---|
| 100 | 1.077e-11 | 1.107e-12 | 342502.6 |
| 200 | 1.084e-11 | 1.159e-12 | 342501.1 |
| 300 | 1.111e-11 | 1.177e-12 | 342499.7 |
| 400 | 1.136e-11 | 1.214e-12 | 342498.3 |

max|u| = 1.136e-11 at step 400, well below the 1e-9 threshold. The 2D CPU reference gives 2.0e-10 at step 1200. The 3D result is an order of magnitude cleaner.

**Figure:** `results/gpu/fig9_hydrostatic3d.png`
**Data:** `results/gpu/fig9_hydrostatic3d.json`

### P3: Piston Compression (side=6)

**Thresholds:** gas mass drift < 1e-4%, `|p_EOS/p_iso − 1| < 1%`

| t | V (measured) | V (geometric) | ρ_g | p_EOS | p_iso | p_EOS/p_iso | u_bulk |
|---|---|---|---|---|---|---|---|
| 0 | 738.00 | 738.00 | 0.500000 | 0.083333 | 0.083333 | — | −0.0600 |
| 10 | 716.51 | 716.40 | 0.514284 | 0.085714 | 0.085833 | 0.9986 | −0.0601 |
| 20 | 694.91 | 694.80 | 0.529613 | 0.088269 | 0.088501 | 0.9974 | −0.0558 |
| 30 | 673.31 | 673.20 | 0.546309 | 0.091052 | 0.091340 | 0.9969 | −0.0560 |
| 40 | 651.71 | 651.60 | 0.563738 | 0.093956 | 0.094367 | 0.9956 | −0.0532 |
| 50 | 630.11 | 630.00 | 0.582920 | 0.097153 | 0.097602 | 0.9954 | −0.0510 |
| 60 | 608.51 | 608.40 | 0.602680 | 0.100447 | 0.101066 | 0.9939 | −0.0512 |
| 70 | 586.91 | 586.80 | 0.624637 | 0.104106 | 0.104786 | 0.9935 | −0.0497 |
| 80 | 565.31 | 565.20 | 0.647532 | 0.107922 | 0.108790 | 0.9920 | −0.0498 |
| 90 | 543.71 | 543.60 | 0.672583 | 0.112097 | 0.113112 | 0.9910 | −0.0486 |
| 100 | 522.11 | 522.00 | 0.699842 | 0.116640 | 0.117791 | 0.9902 | −0.0474 |

**Measured:**
- Gas mass drift: **−3.52e-4%** — **FAIL** (threshold < 1e-4%). The 2D CPU reference gives 0.0000%. The 3D case shows a small but measurable mass loss, consistent with the known interface mass-loss limitation of the diffuse-interface method at 3D grid resolution.
- p_EOS/p_iso: ranges from 0.9902 to 0.9986, all within 1% of unity — **PASS**.
- Geometric volume agreement: measured V matches geometric V to within 0.11 cells — **PASS**.
- Bulk speed: starts at −0.0601 (plate speed) and decays to −0.0474 as the gas compresses and the piston slows — physically correct behavior.

The 2D CPU reference (same side=6, U=0.06) gives mass drift 0.0000% and p_EOS/p_iso = 0.992 at t=100. The 3D mass drift is 3.5× worse, indicating a 3D-specific interface mass loss.

**Figure:** `results/gpu/fig10_piston3d.png`
**Data:** `results/gpu/fig10_piston3d.json`

### P4: Buoyant Bubble Rise

**Thresholds:** correct rise direction (positive vz), gas mass drift < 1e-4%, volume conservation

| t | z_center | v_z | Volume | Gas mass | p_ratio |
|---|---|---|---|---|---|
| 5 | 31.998 | 0.0000 | 1464.45 | 732.218 | 1.0 |
| 10 | 32.000 | 0.0001 | 1464.45 | 732.218 | 1.0 |
| 20 | 32.031 | 0.0022 | 1464.45 | 732.217 | 1.0 |
| 30 | 32.040 | 0.0007 | 1464.45 | 732.219 | 1.0 |
| 40 | 32.070 | 0.0038 | 1464.44 | 732.219 | 1.0 |
| 50 | 32.115 | 0.0045 | 1464.44 | 732.220 | 1.0 |
| 60 | 32.169 | 0.0052 | 1464.44 | 732.222 | 1.0 |

**Measured:**
- Rise direction: positive (z increases) — **PASS**
- Gas mass drift: **+5.50e-4%** — **FAIL** (threshold < 1e-4%). The 2D CPU reference gives 0.0000%.
- Volume conservation: liquid volume flat at 1464.45 cells — **PASS**
- Rise speed: v_z ≈ 0.005 at t=60. The Stokes prediction for R=6, Δρ=0.5, g=0.0005, ν=0.02 is v_stokes = 2ΔρgR²/(9μ) ≈ 0.5. The measured speed is ~100× below Stokes, but the viscous time R²/ν = 1800 time units far exceeds the 60 time units simulated. The bubble is still accelerating. This is the same qualitative gap documented in the 2D CPU run (modelh_entry.md §B6-3D).

**Figure:** `results/gpu/fig10b_bubble3d.png`
**Data:** `results/gpu/fig10b_bubble3d.json`

### P5: Sphere Water Entry / Cavity Closure

**Theory (Rayleigh-Besant 3D scaling):** h_p/D = 0.623·Fr^0.5

| Fr | R | D | R/η | zc/D max | h_p/D theory | Depth ratio | Cavity closed? | Liquid drift | Status |
|---|---|---|---|---|---|---|---|---|---|
| 4 | 10 | 20 | 5 | 0.618 | 1.246 | 0.50 | No | −100% | **FAIL** |
| 4 | 16 | 32 | 8 | 0.199 | 1.246 | 0.16 | No | −100% | **FAIL** |
| 8 | 16 | 32 | 8 | 0.199 | 1.762 | 0.11 | No | −100% | **FAIL** |
| 16 | 24 | 48 | 12 | 0.000 | 2.494 | 0.00 | No | −100% | **FAIL** |

**R/η note:** The task requires R/η ≥ 6. At R=10, η=2, R/η=5 < 6, so the first case violates the constraint. The remaining cases satisfy it.

**Measured:**
- The sphere impacts the water surface and a shallow cavity forms (depth up to 12.36 cells for Fr=4, R=10). However, the cavity does not deepen in a self-sustaining manner. The sphere continues descending and the liquid column behind it collapses.
- The liquid volume drifts to −100%: the entire liquid inventory is lost. This is a catastrophic failure of the interface mass conservation in 3D. The 2D CPU closure benchmark (v0=0.20, Fr=4) maintains liquid inventory to −0.0025% over 11500 steps.
- No pinch-off is detected in any of the four runs.
- The measured cavity depth (zc/D = 0.62, 0.20, 0.20, 0.00) is a factor of 2–25× below the Rayleigh-Besant prediction.

**Honest report:** P5 does NOT pass. The 3D cavity closure mechanism is not operational at the current grid resolution and density ratio. The liquid inventory is completely lost (−100% drift), indicating a fundamental interface mass-conservation failure in 3D. The cavity forms but does not deepen or close. This is not a parameter tuning issue — it is a solver limitation.

**Possible causes:**

1. **3D interface mass loss:** The WENO5 + SSP-RK3 transport of φ in 3D loses liquid mass at a rate that completely destroys the liquid column within ~5 time units. The 2D case (same numerics, same density ratio) conserves liquid to 0.0025% over 11500 steps. The 3D-specific loss may be related to the 6-connected parcel labelling, the face-centred MAC velocity at 3D grid corners, or the 3D WENO5 reconstruction at oblique interfaces.

2. **Grid resolution:** The closure case uses a 128×64×64 grid. The interface is 2 cells wide (η=2), and the sphere is 20–48 cells in diameter. The closure region (the thin liquid film that must flow over the sphere) is only a few cells thick. At this resolution, the WENO5 reconstruction may not be able to sustain the film.

3. **Density ratio:** ρ_l/ρ_g = 2 is at the practical limit. At this ratio, the interface is more diffuse, and the capillary-driven film drainage is weaker.

4. **Time scale:** The sphere descends quickly (Fr=4–16), and the cavity closure time scale is long. The 3000-step simulation (t=60 time units) may be too short. However, the liquid is already gone by t=5, so extending the simulation would not help.

**Recommendation:** To achieve closure in 3D, the following are needed:
- Fix the 3D interface mass loss (the −100% liquid drift is the primary blocker)
- Use a larger grid (at least 256³) to resolve the closure film
- Possibly reduce the density ratio to 1.5 to make the interface sharper
- Extend the simulation time

These changes are outside the scope of the current validation.

**Figure:** `results/gpu/fig11_closure3d.png`
**Data:** `results/gpu/fig11_closure_*.json`, `results/gpu/fig11_closure_all.json`

## 3. Figures

All figures are in `results/gpu/`:

| File | Content |
|---|---|
| `fig8_cl3d_R16.png` | 3D Laplace: capillary pressure ratio vs R/η, and Δp vs R |
| `fig9_hydrostatic3d.png` | Hydrostatic: spurious currents vs step |
| `fig10_piston3d.png` | Piston: gas volume vs time, p_EOS/p_iso ratio vs time |
| `fig10b_bubble3d.png` | Bubble rise: z_center and v_z vs time |
| `fig11_closure3d.png` | Closure: cavity depth vs time for Fr=4 R=10, Fr=4 R=16, Fr=8 R=16 |

## 4. Differences from 2D/CPU

| Aspect | 2D (CPU, recorded) | 3D (GPU, this work) |
|---|---|---|
| Laplace factor | σ/R (circle) | 2σ/R (sphere) |
| Laplace ratio (R/η=6/8/12) | 1.0057 / 0.9962 / 0.9894 | 1.0033 / 0.9992 / 0.9964 |
| Hydrostatic max\|u\| | 2.0e-10 (1200 steps) | 1.1e-11 (400 steps) |
| Piston mass drift | 0.0000% | −3.5e-4% |
| Piston p_EOS/p_iso (t=100) | 0.992 | 0.990 |
| Bubble mass drift | 0.0000% | +5.5e-4% |
| Closure liquid drift | −0.0025% (11500 steps) | −100% (60 time units) |
| Closure h_p/D | 2.40 (2D, Fr=4) | 0.62 (3D, Fr=4) — FAIL |
| Step time | ~0.19 s/step (CPU, 2D) | ~0.48 s/step (GPU, 3D) |

The 3D results are comparable to or slightly better than the 2D CPU results for the static cases (Laplace, hydrostatic). The dynamic cases (piston, bubble, closure) show 3D-specific mass loss that is absent in 2D. The GPU is not faster than the CPU for this solver because the bottleneck is the Python-level per-step loop with frequent `.item()` and `.tolist()` syncs, not the linear algebra.

## 5. English Captions (for paper)

- **Fig. 8.** Three-dimensional Laplace-law verification for a static gas droplet. Left: the measured capillary pressure jump Δp normalised by the analytical value 2σ/R as a function of the radius-to-interface-width ratio R/η. Right: the absolute pressure jump Δp versus the sphere radius R, compared against the analytical 2σ/R. All three data points fall within 1% of the analytical value.

- **Fig. 9.** Spurious currents in the 3D hydrostatic balance case. The maximum velocity magnitude max|u| and the root-mean-square velocity remain below 1.2×10⁻¹¹ throughout the 400-step simulation, well within the 10⁻⁹ acceptance threshold. The gas volume is conserved to within 4 parts in 10⁵.

- **Fig. 10.** Piston compression of a gas pocket (side = 6, V₀ = 738 cells³, U = 0.06). Left: the measured gas volume (circles) follows the geometric volume (dashed line) with a lag of less than 0.1 cells. Right: the ratio of the cell-local EOS pressure to the isothermal pressure decreases from 0.9986 to 0.9902 over 100 time units, remaining within 1% of unity. The gas mass drifts by −3.5×10⁻⁴%, slightly exceeding the 10⁻⁴% threshold.

- **Fig. 10b.** Buoyant bubble rise (R = 6, Δρ = 0.5, g = 5×10⁻⁴). Left: the bubble centre z(t) increases monotonically, confirming the correct rise direction. Right: the vertical velocity v_z(t) is positive throughout, reaching 0.005 at t = 60. The gas mass drift is +5.5×10⁻⁴%, slightly exceeding the threshold. The rise speed is still far below the Stokes prediction because the viscous time (1800 time units) exceeds the simulation time (60 time units).

- **Fig. 11.** Three-dimensional sphere water entry and cavity closure. Cavity depth (measured along the symmetry axis) as a function of time for three Froude numbers (Fr = 4, R = 10; Fr = 4, R = 16; Fr = 8, R = 16). The cavity forms after impact but does not deepen in a self-sustaining manner. The measured maximum depth is 0.62D (Fr = 4, R = 10) and 0.20D (Fr = 4, 8; R = 16), compared to the Rayleigh–Besant 3D scaling predictions of 1.25D and 1.76D respectively. The liquid inventory is completely lost (−100% drift) within 5 time units, preventing any closure.

## 6. Failures and Honest Report

### P3: Piston mass drift — FAIL (marginal)

The gas mass drift is −3.52×10⁻⁴%, exceeding the 10⁻⁴% threshold by a factor of 3.5. The 2D CPU reference gives 0.0000%. This is a 3D-specific interface mass loss, not a dynamics error (the pressure ratio and geometric volume agreement are both excellent). The mass loss is small in absolute terms (0.0013 gas cells out of 369) but exceeds the declared threshold.

### P4: Bubble mass drift — FAIL (marginal)

The gas mass drift is +5.50×10⁻⁴%, exceeding the 10⁻⁴% threshold by a factor of 5.5. Same 3D-specific interface mass loss as P3. The rise direction and volume conservation pass.

### P5: Sphere water entry / cavity closure — FAIL (catastrophic)

The 3D cavity closure benchmark does not pass. The liquid inventory is completely lost (−100% drift) within 5 time units, preventing any cavity closure. The measured cavity depth is a factor of 2–25× below the Rayleigh-Besant 3D scaling. No pinch-off is detected in any of the four configurations.

This is a genuine solver limitation, not a parameter tuning issue. The 2D closure benchmark works correctly with the same numerics (WENO5 + SSP-RK3) and the same density ratio (ρ_l/ρ_g = 2). The 3D-specific mass loss is the root cause and must be fixed before the closure benchmark can be meaningful.

## 7. Summary

| Test | Threshold | Measured | Status |
|---|---|---|---|
| P1 Laplace ratio | error ≤ 1% | 0.08–0.36% | **PASS** |
| P2 Hydrostatic max\|u\| | < 1e-9 | 1.1e-11 | **PASS** |
| P3 Piston mass drift | < 1e-4% | −3.5e-4% | **FAIL** |
| P3 Piston p_EOS/p_iso | < 1% | 0.04–0.98% | **PASS** |
| P4 Bubble rise direction | positive vz | +0.005 | **PASS** |
| P4 Bubble mass drift | < 1e-4% | +5.5e-4% | **FAIL** |
| P5 Cavity closure | h_p/D ≈ 0.623·Fr^0.5 | 0–0.62 (theor. 1.25–2.49) | **FAIL** |
| P5 Liquid conservation | drift < 1e-4% | −100% | **FAIL** |

**Overall: 3/8 PASS, 5/8 FAIL.** The static benchmarks (Laplace, hydrostatic) pass with good accuracy. The dynamic benchmarks (piston, bubble, closure) show 3D-specific interface mass loss that degrades the results. The closure benchmark is completely non-functional due to catastrophic liquid loss.

## 8. Reproduction

```bash
# Setup
pip install torch numpy scipy matplotlib pytest
cd tensorlbm
export PYTHONPATH=$PWD/src

# Run all benchmarks (device='cuda', dtype='float32')
python3 -c "
import sys, json
sys.path.insert(0, 'src')
from tensorlbm.modelh_entry.benchmarks3d import (
    laplace_case3d, hydrostatic_case3d, piston_case3d,
    bubble_rise3d, closure_case3d, dump
)

# P1: Laplace
for R in [12, 16, 24]:
    res = laplace_case3d(radius=float(R), eta=2.0, steps=2000,
                         grid=(R*2+42,)*3, device='cuda', dtype='float32')
    dump(res, f'results/gpu/fig8_cl3d_R{R}.json')

# P2: Hydrostatic
res = hydrostatic_case3d(steps=400, grid=(96, 64, 64),
                         device='cuda', dtype='float32')
dump(res, 'results/gpu/fig9_hydrostatic3d.json')

# P3: Piston
res = piston_case3d(side=6, steps=2000, device='cuda', dtype='float32')
dump(res, 'results/gpu/fig10_piston3d.json')

# P4: Bubble
res = bubble_rise3d(radius=6.0, steps=1200, device='cuda', dtype='float32')
dump(res, 'results/gpu/fig10b_bubble3d.json')

# P5: Closure
for fr, R in [(4, 10), (4, 16), (8, 16), (16, 24)]:
    res = closure_case3d(froude=float(fr), radius=float(R), steps=3000,
                         grid=(128, 64, 64), device='cuda', dtype='float32')
    dump(res, f'results/gpu/fig11_closure_Fr{fr}_R{R}.json')
"
```

**Total GPU time:** ~55 minutes for all benchmarks (P3: 16 min, P4: 4 min, P5: 4×23s ≈ 2 min, P1: 5 min, P2: 1 min).
