# Mission 33584 — LBM-OSC-CYL-CM-STOKES-BETA100 R1

Headline: **FAIL (honest)**. D=24 `C_I=1.5121480190` versus exact unsteady-Stokes `1.1596` (+30.40%, tolerance 10%). No reference/tolerance/model substitution was made.

## Reproduction

```bash
PYTHONPATH=src python3 benchmarks/LBM-OSC-CYL-CM-STOKES-BETA100/run.py \
  --D 16,24 --box 12 --beta 100 --KC 1 --steps 2700 \
  --out runs/osc_cyl_cm_stokes_beta100.json
PYTHONPATH=src python3 docs/m33584/build_verdict.py
PYTHONPATH=src python3 docs/m33584/make_figures.py
PYTHONPATH=src python3 benchmarks/LBM-OSC-CYL-CM-STOKES-BETA100/build_report.py
```

The last command writes `/tmp/report.json`; publish it with the platform login/report curl flow. Generated `runs/` files are intentionally not committed.

## Controls

- `control_forcing.py`: shifted versus exact-momentum Guo and spin-up arms.
- `control_mrt.py`: MRT plus exactly momentum-conserving Guo source.
- `reference_check.json`: 50-digit independent Bessel-function recomputation.
- `EXPERIMENT_PLAN.md`, `HYPOTHESES.md`, `REPORT.md`: predeclared design, hypothesis updates, and six-section report.

## Tests

```bash
PYTHONPATH=src pytest -q \
  tests/test_bench_osc_cyl_cm_stokes_beta100.py \
  tests/test_oscillatory_cylinder_force_estimator.py \
  tests/test_oscillatory_cylinder_inertia.py \
  tests/test_boussinesq_guo_fp64_ledger.py \
  tests/test_stokes_layer_thickness.py
```

Result: 23 passed. Cluster `cj14184` also ran `tests/test_momentum_exchange_2d.py` with return code 0.
