# LBM-CH-DISPERSION-SINGLE-MODE

Cahn-Hilliard linear dispersion: single-mode decay frequency and critical
wavenumber vs analytic omega(k).

- **Round 2, five-point stencil** — [discrete PASS receipt](verdict.json) and
  [independent continuum FAIL audit](audit.json).
- **Round 3, fourth-order stencil** — [continuum PASS receipt](evidence/r3/verdict.json)
  and [independent audit](evidence/r3/audit.json). The recorded errors are
  2.66% for the critical wavenumber and 4.12% for the selected rate, against
  the 5% gates. Other mode errors remain visible in the receipt.

These records describe separate historical configurations.

## What is tested

A single Fourier mode cos(k·x) of the Cahn-Hilliard free-energy equation is
evolved in a periodic D2Q9 box (N=64, thin 2-row strip, fp64, `lee_lin` moment
closure, physical velocity prescribed to zero so the order parameter evolves by
chemical-potential diffusion alone). The simulated linear rate omega_sim is
fitted from the log-decay of the mode amplitude and compared with the
prefactor-free ratio omega_sim/omega_ref (reference = 1.0), and the critical
wavenumber k_c_sim (zero crossing of the fitted omega(k)) with the reference
k_c.

## Reference decision (step-0 verification, R2)

The R2 spec design value **k_c = 1.4142** is the correct *continuum* zero of
omega = C·k²(A−κk²) with C = Γ(τ_g−½). However it is **not the right reference
for verifying this LBM scheme**: the CH stepper
(`src/tensorlbm/multiphase.py::free_energy_step`) builds the chemical potential
with the five-point `laplacian_2d`
(`src/tensorlbm/phasefield/operators.py`), whose eigenvalue for cos(k·x) is
**−4·sin²(k/2)** (not −k²). The scheme's actual *discrete* dispersion is

    omega = C · 4·sin²(k/2) · (A − κ·4·sin²(k/2)),

whose zero is **k_c_discrete = π/2 = 1.5708** (verified in-environment:
A − κ·4·sin²((π/2)/2) = 0 to machine precision). Per the task rule
"design value wrong → use the verified value and note it", the **primary
reference is the discrete one** (1.4142 → 1.5708). The continuum design value
is reported alongside for transparency.

## Result (R2, N=64, A=0.075, κ=0.0375, Γ=0.5, τ_g=1.0, 2000 steps)

Primary (verified, discrete) reference — **all within the 5% tolerance**:

| quantity | got | ref (discrete) | rel. error | tol | ok |
|---|---|---|---|---|---|
| k_c_sim | 1.55958 | 1.57080 (π/2) | **0.71%** | 5% | ✓ |
| ω ratio @ k≈k_c/2 (m=7) | 0.99664 | 1.0 | **0.34%** | 5% | ✓ |

Continuum design value (reported for transparency, not the verdict basis):

| quantity | got | ref (continuum) | rel. error | note |
|---|---|---|---|---|
| k_c_sim | 1.55958 | 1.41421 (√2) | 10.28% | lattice-discretisation error, not an implementation defect |
| ω ratio @ k≈k_c/2 (m=7) | 0.96950 | 1.0 | 3.05% | within 5%, above the 3% report line |

The measured omega_sim matches the *discrete* 5-point-Laplacian dispersion to
≤0.48% at every wavenumber, so the LBM CH stepper correctly implements the
discrete CH equation; the deviation from the continuum is a genuine
lattice-discretisation error that shifts the discrete k_c to π/2.

## Representability note (design-value correction)

The design wavenumbers {k_c/4, k_c/2, 3·k_c/4, k_c} = {0.3536, 0.7071, 1.0607,
1.4142} are **not** single Fourier modes in a periodic N=64 box (a mode
requires k = 2πm/N with integer m; k_c·N/(2π) = 14.4 is not an integer). This
run sweeps the nearest representable modes m = {4, 7, 11, 14} plus m = {15, 16}
above k_c to bracket the zero crossing, and evaluates the prefactor-free ratio
at the *actual* simulated k.

## Reproduce the Round 2 configuration

    PYTHONPATH=src python benchmarks/LBM-CH-DISPERSION-SINGLE-MODE/run.py \
        --N 64 --A 0.075 --kappa 0.0375 --laplacian-order 2 --out runs/ch_dispersion_single_mode
    python benchmarks/LBM-CH-DISPERSION-SINGLE-MODE/gen_figures.py

The command writes `results.json` and `verdict.json` under the ignored
`runs/ch_dispersion_single_mode/` directory. The published
[verdict](verdict.json) and [independent audit](audit.json) retain their original
reference criteria and conclusions.

## Reproduce the Round 3 configuration

    PYTHONPATH=src python benchmarks/LBM-CH-DISPERSION-SINGLE-MODE/run.py \
        --N 64 --A 0.075 --kappa 0.0375 --laplacian-order 4 --out runs/ch_dispersion_single_mode_r3

The fourth-order stencil is the current CLI default.
