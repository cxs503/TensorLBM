# SUBOFF Fr=0.2 resistance case — solver route (W1P-AG-11)

One-click solver route that backs the TensorBench `suboff` resistance case
(reference `Ct = 0.00315`, Huang et al. DTRC-92/001) with a real TensorLBM
solver entry point and a historical failed-run record. The L=60 run diverged, so it yielded no valid resistance coefficient or mesh trend.

## What it runs

The in-repo fast CPU SUBOFF entry point `tensorlbm.suboff_fast_cpu`
(z-slab fast path, BGK collision, soft SDF boundary, solid-link momentum
exchange force) at the **model-scale SUBOFF bare hull, Fr = 0.2**:

| quantity | value | note |
|---|---|---|
| L (hull length) | 4.356 m | model scale |
| V (speed) | 1.314 m/s | Fr = V/sqrt(g L) = 0.201 |
| nu (kinematic viscosity) | 1.139e-6 m^2/s | fresh water, 15 C |
| Re = V L / nu | 5.025e6 | physical Reynolds number |
| Fr | 0.201 | target Fr = 0.2 |
| Cf (ITTC-1957) | 0.00339 | turbulent friction line reference |
| Ct (reference) | 0.00315 | experimental, Huang et al. DTRC-92/001 |
| tolerance | 15 % | acceptance criterion |

**Closure: laminar BGK.** The fast CPU path carries no turbulence model. At
Re = 5.025e6 the real flow is turbulent; the laminar simulation is the
*error-attribution* subject of this task, not a defect to hide. The mesh
trend and the wall-clock ledger are the scientific output.

## Grid tiers (equivalent resolution)

Both tiers use the in-repo grid `nx = 6L, ny = nz = 2.1L` (hull centred at
`cx = 2L`), so the cells-per-hull-length are identical:

| tier | L (lattice) | grid (nz x ny x nx) | cells | steps | flow-throughs |
|---|---|---|---|---|---|
| 1 | 60 | 126 x 126 x 360 | 5.72e6 | 4000 | 4.0 |
| 2 | 80 | 168 x 168 x 480 | 13.5e6 | 7000 | 5.8 |

A flow-through is `L / u_in` steps (`u_in = 0.06`). Tier 2 is L=80 (not L=120)
because L=120 on a 16-thread CPU budget reaches only ~0.3 flow-throughs in
15 min and cannot converge. L=80 was selected as the second tier and remains unrun.

## Files

- `run.py` — runs one grid tier, parses the solver's `SRES` summary, converts
  the drag force `fx` to `Ct` with the in-repo `drag_coefficient`
  normalisation, writes a result JSON.
- `run.sh` — one-click two-tier route (L=60 + L=80), assembles `trend.json`.
- `README.md` — this file.

## Usage

```
bash run.sh                 # two-tier mesh-trend route
bash run.sh --L 60          # single tier
```

Environment knobs: `THREADS` (default 16), `STEPS_L60` (default 4000),
`STEPS_L80` (default 7000), `OUT_DIR` (default `runs/w1p11`).

## Result schema

Each tier writes `result_L<L>.json` with the solver's `SRES` record plus:

- `Ct_fx_last`, `Ct_fx_mean_tail`, `Ct_fx_min_tail`, `Ct_fx_max_tail` — the
  total-resistance coefficient from the drag force (last step / tail mean /
  tail min / tail max).
- `err_vs_ref_pct` — `(Ct_fx_mean_tail - 0.00315) / 0.00315 * 100`.
- `within_15pct` — whether `|err_vs_ref_pct| <= 15`.
- `ms_per_step`, `wall_s`, `route_wall_s` — per-step and total wall clocks.

The two-tier `trend.json` collects both tiers for the mesh refinement trend.

## Reproduction

The shell launcher uses L=60/L=80. The Python `--route` preset uses
L=60/L=120 with a different step budget. Use explicit single-tier arguments
when matching a recorded run. The full 4000-step tier was not repeated.
The [subsequent review](../../docs/research/REVIEW_W1-AG-11.md) reports two
1600-step runs at L=60 with non-finite final samples. See the
[original report](../../docs/research/REPORT_W1P-AG-11.md) and the
[documentation follow-up](../../docs/research/REPORT_W1-AG-11-FIX.md).
