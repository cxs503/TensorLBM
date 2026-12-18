# CASE-LBM-SQUARE-CYL-NORBERG

2D incompressible laminar flow past a **square cylinder** (side D), Re = 200,
blockage D/H = 1/20. Experimental benchmark: **Norberg (1993)**,
J. Wind Eng. Ind. Aerodyn. 49:187-196, DOI:10.1016/0167-6105(93)90014-f.

Acceptance (feature_ledger anchor `CASE-LBM-SQUARE-CYL-NORBERG`):
St within 8 % and mean Cd within 10 % of Norberg 1993 (Re = 200).

**Honest result (D=20, 20000 steps, cluster job cj7069 rc=0):**
Cd = 1.5204 vs ref 1.5 → **+1.36 % PASS**; St = 0.1551 vs ref 0.13 →
**+19.3 % FAIL**. The St gap is the known 2D-vs-3D limitation (at Re=200 the
real flow is already three-dimensional; a 2D solver cannot capture the
spanwise instability that lowers the shedding frequency). The got values sit
inside the literature 2D-numerics bracket (St 0.15-0.16 / Cd 1.4-1.5). The
reference values are WITHHELD (closed-source paper; secondary transcription,
see `refs.json` provenance).

## Method

Repository-verified D2Q9 MRT chain (same as `karman_re100`):
`collide_mrt(tau_field)` -> `stream` -> `compute_obstacle_forces` (Ladd
momentum exchange) -> `far_field_bc_2d` (inlet/lateral Dirichlet,
zero-gradient outlet, obstacle half-way bounce-back), downstream quadratic
viscous sponge, two-period transverse inlet seeding. Only the obstacle mask
differs: boolean square mask (side D) instead of `cylinder_mask`. Long runs
are checkpointed (`--checkpoint-every`) and resumable (`--resume`).

Reduction: Cd = mean(Fx)/(0.5 rho u_in^2 D) over the analysis window;
St = Hann-windowed FFT peak of the lift signal (parabolic interpolation),
cross-checked by hysteretic zero crossings.

## Repro

```bash
# full run (cluster recommended; ~15 min at 8 threads)
PYTHONPATH=src python3 benchmarks/case_pool/square_cyl_norberg/run_case.py \
    --D 20 --domain 24x20 --u-in 0.1 --re 200 --steps 20000 \
    --warmup-frac 0.4 --threads 8 --checkpoint-every 1000 \
    --out runs/square_cyl_norberg
# figures
PYTHONPATH=src python3 benchmarks/case_pool/square_cyl_norberg/make_report.py \
    --run-dir runs/square_cyl_norberg --D 20
# regenerate the benchmark block after a reference correction (no re-run)
PYTHONPATH=src python3 benchmarks/case_pool/square_cyl_norberg/reduce.py \
    --run-dir runs/square_cyl_norberg --D 20
# regression tests
PYTHONPATH=src python3 -m pytest tests/test_square_cyl_norberg.py -q
```

Pool driver (platform-side caller):

```bash
PYTHONPATH=src python3 benchmarks/case_pool/run_pool.py --case square_cyl_norberg
```

## Files

- `run_case.py` — entry point (simulation + reduction + ref/got verdict, checkpoint/resume)
- `refs.json` — Norberg 1993 reference values (WITHHELD provenance), tolerances, sensitivity bracket
- `reduce.py` — reproducible benchmark-block regeneration from the raw force series
- `make_report.py` — figure generator (vorticity, forces, spectrum, ref vs got)
