# LBM-FRAZIL-KD-CLOSURE — Frazil-ice relative-viscosity closure vs Krieger-Dougherty

**Anchor**: `BENCH-LBM-FRAZIL-KD-CLOSURE` · **Mission**: 30825 · **Round**: 1 · **Verdict**: PASS

## What this benchmark verifies

The frazil-ice suspension *relative-viscosity closure* used by the sea-ice
rheology literature (Osterkamp & Gosink 1983; Daly 1984):

```
mu_r(phi) = (1 - phi/phi_max)^(-[eta]*phi_max),   phi_max = 0.60, [eta] = 2.5
```

implemented in `tensorlbm.frazil_rheology.relative_viscosity_krieger_dougherty`,
is checked against:

1. **Krieger-Dougherty (1959) analytic reference** at four concentrations
   `phi = 0.05, 0.1, 0.2, 0.3` — the closed form `(1-phi/0.6)^(-1.5)`,
   independently re-computed in m30788.
2. **Einstein (1906) linear limit** `mu_r = 1 + 2.5*phi` at low `phi` — the
   K-D value at `phi=0.05` must sit within 1.3% of the dilute hard-sphere
   line (it does: 1.28%).

This is a **pure closure evaluation** (no lattice-Boltzmann simulation): it
pins the analytic surface of the module, which is the hand-off used by the
C2 thrust-loss / A2 viscosity-window consumers.  It reuses the existing
TensorLBM capability — it does not re-implement the formula.

## Reference verification (step 0)

| phi | K-D ref (design) | K-D ref (independent re-compute) | match |
|---|---|---|---|
| 0.05 | 1.139417 | 1.1394173844 | 6 s.f. |
| 0.10 | 1.314534 | 1.3145341380 | 6 s.f. |
| 0.20 | 1.837117 | 1.8371173071 | 6 s.f. |
| 0.30 | 2.828427 | 2.8284271247 | 6 s.f. |

No design-value correction needed.

## Results (zero hand-copy, from `runs/frazil_kd_closure.json`)

| phi | got (mu_r) | ref (mu_r) | rel_error | vs 10% tol |
|---|---|---|---|---|
| 0.05 | 1.139417384 | 1.139417 | 3.37e-07 | PASS |
| 0.10 | 1.314534138 | 1.314534 | 1.05e-07 | PASS |
| 0.20 | 1.837117307 | 1.837117 | 1.67e-07 | PASS |
| 0.30 | 2.828427125 | 2.828427 | 4.41e-08 | PASS |

Einstein cross-check @ phi=0.05: K-D = 1.139417384 vs `1+2.5*phi` = 1.125,
rel_error = 1.28% < 1.3% band → PASS.

## Reproduce

```
PYTHONPATH=src python3 benchmarks/LBM-FRAZIL-KD-CLOSURE/run.py \
    --phi 0.05,0.1,0.2,0.3 --out runs/frazil_kd_closure.json
```

Deterministic (pure function, no RNG / no simulation); re-running overwrites
`verdict.json` with the same PASS.

## Artifacts

- `case.json` — machine-readable case spec (this file)
- `run.py` — one-click reproducible runner
- `runs/frazil_kd_closure.json` — raw results (zero hand-copy)
- `verdict.json` — benchmark-protocol verdict (PASS/FAIL)
