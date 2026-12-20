# LBM-ADDED-MASS-PBOX-R8-STOKES — added mass vs unsteady-Stokes + confinement

Fixed circular cylinder (R=8, D=16) in a doubly-periodic 128x128 D2Q9 box
(L/R=16, box=8D) driven by a uniform harmonic body force (Guo 2nd-order
source), halfway bounce-back on the cylinder.  The in-phase added-mass
coefficient `C_a` is compared against the **combined** reference

    C_a_ref = C_I(beta=100) * (R_o^2 + R^2)/(R_o^2 - R^2)
            = 1.1596 * 1.0317 = 1.1964  (~= 1.19)

where `C_I` is the exact unsteady-Stokes (1851) in-phase coefficient
(`stokes_cylinder_coefficients`, Re Gamma = 1.1596 at beta=100) and the second
factor is the concentric-annulus confinement correction for a cylinder of
radius R=8 in a box of half-width R_o=64.

The inviscid unbounded value `C_a=1` (Lamb art.92) is a **mismatch** for a
viscous finite-box LBM at beta=100: the Stokes layer (delta/R=0.113) raises the
in-phase coefficient by +16%, and the finite-box confinement adds +3.2%, so
even a perfect solver would read ~1.19 (19% above the inviscid value).  This
was the root cause of the honest-FAIL in `LBM-ADDED-MASS-PBOX-R8` (m32339 R2,
27.8% vs the inviscid reference).

## Protocol

- [case.json](case.json) — predeclared spec (R=8, L=128, beta=100, KC=1, 5000 steps)
- [run.py](run.py) — one-command reproduction (reuses
  `tensorlbm.oscillatory_cylinder_inertia.run_arm`)
- [verdict.json](verdict.json) — PASS/FAIL record (R1, m33582)

## Pass rule

    |C_a(E2, D_halfway) - C_a_ref| / C_a_ref <= 10%

with `C_a_ref = 1.1964`.  The E1 Ladd momentum-exchange estimator is an
independent cross-check; the D_area diameter convention is a sensitivity
diagnostic (area-equivalent diameter under-resolves the staircase geometry).

## Reproduce

```sh
PYTHONPATH=src OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
  python3 benchmarks/LBM-ADDED-MASS-PBOX-R8-STOKES/run.py \
    --R 8 --L 128 --beta 100 --kc 1.0 --steps 5000 --threads 4 \
    --out runs/added_mass_r8_stokes.json
```

Figures: `python3 benchmarks/LBM-ADDED-MASS-PBOX-R8-STOKES/gen_figs.py`
