# LBM-CH-DISPERSION-SINGLE-MODE

Cahn-Hilliard linear dispersion: single-mode rate and critical wavenumber vs
analytic omega(k).  **Verdict: FAIL (round 1, mission 29895)** — see
[verdict.json](verdict.json).

## What is tested

A single Fourier mode cos(k·x) of the Cahn-Hilliard free-energy equation is
evolved in a periodic D2Q9 box (N=64, thin 2-row strip, fp64, `lee_lin` moment
closure, physical velocity prescribed to zero so the order parameter evolves by
chemical-potential diffusion alone).  The simulated linear rate omega_sim is
fitted from the log-decay of the mode amplitude and compared with the continuum
dispersion

    omega = Gamma*(tau_g-1/2)*k^2*(A - kappa*k^2)

and the critical wavenumber k_c_sim (where omega=0) with
k_c = sqrt(A/kappa) = sqrt(2) = 1.4142.

## Result

- **k_c_sim = 1.5596** vs **k_c_analytic = 1.4142** → relative error **10.3%**
  (> 5% tolerance) → **FAIL**.
- The measured omega_sim matches the *discrete* 5-point-Laplacian dispersion
  `omega = C*4*sin^2(k/2)*(A - kappa*4*sin^2(k/2))` to < 0.5% at every
  wavenumber, so the LBM CH stepper correctly implements the discrete CH
  equation; the deviation from the continuum is a genuine lattice-discretisation
  error that shifts the discrete k_c to pi/2 = 1.5708.
- The omega ratio at k ≈ k_c/2 (m=7) is 0.9695 (3.05% — within the 5% tolerance
  but above the 3% report line); at k < 1.08 (m=4, 7, 11) all ratios are within
  5%.

## Representability note (design-value correction)

The design wavenumbers {k_c/4, k_c/2, 3*k_c/4, k_c} = {0.3536, 0.7071, 1.0607,
1.4142} are **not** single Fourier modes in a periodic N=64 box (a mode requires
k = 2*pi*m/N with integer m; k_c*N/(2*pi) = 14.4 is not an integer).  This run
sweeps the nearest representable modes m = {4, 7, 11, 14} plus m = {15, 16}
above k_c to bracket the zero crossing, and evaluates the prefactor-free ratio
at the *actual* simulated k.  The continuum reference k_c = 1.4142 is unchanged.

## Reproduce

    PYTHONPATH=src python benchmarks/LBM-CH-DISPERSION-SINGLE-MODE/run.py \
        --N 64 --A 0.075 --kappa 0.0375 --out runs/ch_dispersion_single_mode
    python benchmarks/LBM-CH-DISPERSION-SINGLE-MODE/gen_figures.py

(~30 s local; run artifacts land in `runs/` which is git-ignored.)

## Next steps (suggested)

1. Use an isotropic / higher-order Laplacian (e.g. the D2Q9 lattice's own
   isotropic discretisation) to bring the k_c error below 5%.
2. Or re-frame this case as a *discrete-consistency* benchmark (reference =
   the 4*sin^2(k/2) dispersion, which the solver matches to < 0.5%) and keep
   the continuum-accuracy comparison as a separate resolution study.
3. Or evaluate the omega ratio only at k < 3*k_c/4 (where it is < 5%) and
   report the k_c measurement separately.
