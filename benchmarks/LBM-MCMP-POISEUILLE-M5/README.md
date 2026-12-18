# LBM-MCMP-POISEUILLE-M5

SC-MCMP (Shan-Chen two-component) two-layer stratified Poiseuille flow with
viscosity ratio **M=5** (lower nu=1/6, upper nu=5/6), validated against the
closed-form two-layer solution.  Mission m33046, round 1.

## Verdict (round 1): **FAIL**

Steady `Q_mix = 0.27033` is **+6.84%** above the verified reference
(`Q = 0.25301`, half-way wall convention H=ny-2=31 + density-weighted mixture
viscosity) — exceeds the 5% tolerance.  `u_interface` (+3.79%) and the
interface position (+0.30%) are within tolerance; the run is finite,
stratified (phi_contrast=1.0) and fully converged (Q_mix identical to all
digits at 30k and 60k steps).

## Reference correction (step 0)

The ticket design reference (`Q_total=0.32768`, `u_interface=0.0128`) used the
cell-centre wall convention (H=ny-1=32) and the per-component viscosity rule.
The repo's verified record
(`benchmarks/verified/mcmp_stratified_poiseuille/spec.json` + `REPORT.md`
section 2) establishes, by a single-phase wall-calibration control through the
identical collision/streaming/bounce-back path, that the no-slip planes are
**half-way** (H=ny-2=31; cell-centre is 4-8% low) and that the co-moving
two-component BGK momentum equation carries the density-weighted **mixture**
viscosity (primary rule).  Re-evaluating the same closed-form solution at
H=31, h=15.5 with mixture viscosities gives the verified reference
`Q_total=0.25301`, `u_interface=0.012136`.

## Files

- `case.json` — case spec (design + verified references, tolerance).
- `run.py` — one-click reproducible runner (reuses the A-arm harness
  `benchmarks/verified/mcmp_stratified_poiseuille/run_sweep.py`; no new solver
  code).  Writes `runs/mcmp_poiseuille_m5.json`.
- `run_60k.py` — chunked 60k-step steady-state confirmation (checkpoint/resume).
- `make_figures.py` — report figures (profile comparison + convergence).
- `verdict.json` — machine-readable verdict.
- `fig1_profile.png`, `fig2_convergence.png`, `figures_b64.json` — evidence.

## Reproduce

```
PYTHONPATH=src python3 benchmarks/LBM-MCMP-POISEUILLE-M5/run.py \
    --M 5 --ny 33 --steps 30000 --out runs/mcmp_poiseuille_m5.json
```

## Failure mode and next step

The strong viscosity contrast (M=5) pushes the mixture flow rate above the
continuum two-layer value; the model sits between the two reference
conventions (closest to cell-centre+mixture 0.27829, -2.8%), i.e. the
effective wall/viscosity behaviour at M=5 has shifted away from the M=0.5-
calibrated half-way+mixture convention.  Next step (out of scope here): a
wall-calibration control at M=5 plus a per-layer flow split (Q_lower/Q_upper)
to locate the deviating layer before any solver change.
