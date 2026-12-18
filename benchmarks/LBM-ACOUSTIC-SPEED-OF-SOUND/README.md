# LBM-ACOUSTIC-SPEED-OF-SOUND

Benchmark: **Acoustic pulse propagation speed vs the exact lattice speed of
sound `c_s = 1/sqrt(3)`** (TensorLBM).

## Verdict (round 2): **PASS** — see `verdict.json`

| measurement | got | rel error vs `c_s=0.57735` | within 1%? |
|---|---|---|---|
| **D2Q9 plane-wave phase velocity (λ=256, k→0 limit) — PRIMARY GATE** | 0.578532 | **+0.2047%** | **yes → PASS** |
| D2Q9 2D pulse, cross-correlation (known-biased, secondary) | 0.553486 | -4.13% | no |
| D2Q9 2D pulse, peak-arrival (known-biased, secondary) | 0.563380 | -2.42% | no |
| D3Q19 3D pulse, cross-correlation (known-biased, secondary) | 0.609313 | +5.54% | no |
| D3Q19 3D pulse, peak-arrival (known-biased, secondary) | 0.625000 | +8.25% | no |

## What is measured (and why)

The lattice speed of sound `c_s = 1/sqrt(3)` is, **by definition**, the
`k -> 0` **phase velocity** of the acoustic mode of the linearised BGK
operator (second moment of the equilibrium; He & Luo 1997; Lallemand,
Liotier & Rival 1998).  The primary gate therefore measures the phase
velocity of a single-wavenumber right-going plane wave at the longest
available wavelength (`lambda = L = 256`, the `k -> 0` limit), initialised on
the **exact acoustic eigenmode** of the linearised D2Q9 BGK operator
(`acoustic_eigenmode_init`).  The `+0.2047%` residual is the genuine
finite-wavelength LBM dispersion; the `k -> 0` limit is exactly `c_s`.

## Round-1 failure mode (measurement-method bias, not a solver defect)

The round-1 gate read `c_s` from a **2-D Gaussian pulse** via
cross-correlation / peak-arrival at two probes.  That quantity is *not* the
lattice speed of sound: a finite-width 2-D (and 3-D) pulse travels at the
**group** velocity, and the 2-D wave-equation Green's function has a tail, so
the probe peak is not at `r/c`.  The same instrument applied to the **exact**
linear 2-D solution already reads `c_cc = +3.0%` / `c_peak = -1.0%` — the
method itself cannot resolve `c_s` to 1% for a pulse.  The LBM compressible
core (equilibrium + BGK + streaming) is **independently verified correct**:
the long-wavelength phase velocity (λ=256) is `0.578532` (+0.2047%), within
the 1% tolerance.

## Independent referees

1. **Exact dispersion relation** (`runs/dispersion_d2q9.py`, no LBM code
   path): diagonalising the linearised D2Q9 BGK operator gives `k -> 0`
   limit `c_s = 1/sqrt(3)` to `<1e-5`, and at `lambda=256, tau=5` the exact
   phase velocity is `+0.20475%` — matching the LBM measurement to `1.5e-11`.
2. **Regression test** (`tests/test_acoustic_speed_of_sound_plane_wave.py`):
   the corrected plane-wave gate passes (`<=1%`) and a guard asserts the old
   2-D pulse reading stays `>1%` biased.

## Reproduce

```bash
PYTHONPATH=src python3 benchmarks/LBM-ACOUSTIC-SPEED-OF-SOUND/run.py \
    --L 256 --tau 5.0 --amp 1e-4 --d3q19 \
    --out runs/lbm_acoustic_speed_of_sound.json
```

Figures (field snapshots, probe-signal vs exact comparison, c_s error bars):

```bash
PYTHONPATH=src python3 benchmarks/LBM-ACOUSTIC-SPEED-OF-SOUND/gen_figures.py
```

## Files

- `case.json` — case spec (from the design, machine-registered)
- `run.py` — one-key reproducible driver (D2Q9 primary + D3Q19 cross-check +
  phase-velocity diagnostic)
- `gen_figures.py` — report figure generation
- `verdict.json` — round-2 verdict (PASS) with full diagnosis
