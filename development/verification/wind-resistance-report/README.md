# Historical wind-resistance figures

The [published report](../../../docs/wind_resistance_report.md) used this
renderer to compare empirical coefficients, a low-resolution LBM run, and an
empirical voyage assessment. The [archived renderer](gen_wind_figures.py)
uses the checkout's TensorLBM package, NumPy and Matplotlib.

Run from the checkout root with the package installed, or use:

```bash
PYTHONPATH=src python development/verification/wind-resistance-report/gen_wind_figures.py
```

The renderer writes the three PNGs under `artifacts/` in the working
directory. The original tracked source has been preserved byte for byte.
The original report's PNGs were not present in the inspected Git tree.

[Migration ledger](../../../docs/architecture/migrations/wind-resistance-figure-placement-2026-12-14.json)
