# P259W1-N10 rotating-acoustics figure generator

The retained renderer calls the packaged `tensorlbm.acoustics_rotating`
module for the retarded-time, monopole, dipole, Doppler and blade-passing
frequency diagnostics. It also plots the existing power-scaling comparison.
The [case entry](../../../benchmarks/cross_validation/p259w1_n10_rotating_acoustics/benchmark_case.json)
links the maintained solver and the numerical test assertions.

The script writes seven PNGs to `figures/` beside the script. Run a scratch
copy to keep new output out of the checkout. From the repository root:

```sh
scratch=$(mktemp -d)
cp development/verification/p259w1_n10_rotating_acoustics/gen_rotating_acoustics_figures.py "$scratch/"
PYTHONPATH="$PWD/src" python "$scratch/gen_rotating_acoustics_figures.py"
```

The original campaign figures and result bundle are missing from the
inspected Git tree. The migration receipt describes a fresh reproduction
of the renderer output for path compatibility. That run does not establish
campaign or scientific acceptance.

[Migration receipt](../../../docs/architecture/migrations/p259w1-n10-rotating-acoustics-renderer-2026-12-13.json)
