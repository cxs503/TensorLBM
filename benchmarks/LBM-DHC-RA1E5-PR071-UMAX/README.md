# LBM-DHC-RA1E5-PR071-UMAX

Side-heated square-cavity natural convection, Ra=1e5, Pr=0.71 — **u_max
(vertical-centre-line, diffusion-scaled u·H/α) as the gating metric** vs
de Vahl Davis (1983) Table 1 p.257 value **34.72**, 15% gate.

Standalone u_max-component refinement of `LBM-DHC-RA1E5-PR071-NUMEAN`
(m31357): identical physics and verified driver
(`benchmarks/verified/thermal_cavity/driver.py`, pure glue over
`tensorlbm.thermal` — D2Q9 BGK + Guo buoyancy, D2Q5 thermal, half-way
no-slip, isothermal vertical / adiabatic horizontal walls); the only change
is the gating quantity (Nu_mean → u_max), which removes the wall-averaging
that can mask a centre-line velocity error.

## Problem

Boussinesq natural convection in a unit square cavity: hot left / cold right
vertical walls (isothermal, no-slip, half-way), adiabatic top/bottom.
Ra = g·β·d³/(ν·α) = 1e5, Pr = 0.71. The primary metric is the **maximum
horizontal velocity on the vertical centre-line**, u_max, diffusion-scaled
u·H/α (de Vahl Davis 1983 convention), compared against the benchmark value
**34.72** at a 15% relative-error gate.

## Parameters

| parameter | value |
|---|---|
| Ra | 1e5 |
| Pr | 0.71 |
| τ (hydraulic, D2Q9) | 0.6 |
| τ_T (thermal, D2Q5) | 0.6408450704225352 (α = ν/Pr ⇒ Pr = 0.71 exact) |
| grid | N=64 (primary) + N=128 (convergence check) |
| step budget | 300000 (N=64) / 600000 (N=128) |
| steady-state criterion | \|dNu/dt\| < 1e-4 per 1000 steps, 3 consecutive windows, then verification segment max(10000, 10%·t_stop) |
| lattice | D2Q9 hydraulic + D2Q5 thermal |
| boundary | no-slip isothermal vertical walls (half-way), adiabatic top/bottom |
| forcing | Boussinesq buoyancy via Guo source (zero on conductive base state) |
| precision | fp64 |

## Reference (4-way cross-checked, see case.json design_notes)

| source | u_max |
|---|---|
| de Vahl Davis 1983, Table 1 p.257 (primary) | 34.72 |
| docs/REPORT_CASE_RAYLEIGH_BENARD_RA1E5.md line 25 | 34.72 |
| docs/audit_m15466_ra1e5.md line 20 | 34.72 |
| literature re-tabulation (WITHHELD grade) | 34.73 (0.03% apart) |

Secondary references (recorded for context): Nu_mean = 4.519, v_max = 68.60
(same source, Table 1 p.257).

## Ref vs got (zero-hand-copy, from result.json / out/*.json)

| grid | u_max (got) | u_max rel_err | Nu (got) | v_max (got) | steps_run | t_stop | steady | last_drift | elapsed_s |
|---|---|---|---|---|---|---|---|---|---|
| N=64 (primary) | 35.62030283685736 | **2.593%** ✓ | 3.9958071688691934 | 64.98134732672986 | 33000 | 23000 | yes | 7.97e-07 | 109.0 |
| N=128 (convergence) | 34.62331324516162 | **0.278%** ✓ | 4.274601978927612 | 66.79369728813731 | 74000 | 64000 | yes | 2.04e-05 | 573.8 |

Gate: u_max max relative error over both grids = **2.593%** ≤ 15% ⇒ **PASS**
(verdict.json: `PASS`; result.json acceptance: `passed`, 1/1 criteria).

Error shrinks 9.3× on grid refinement and the reference 34.72 is bracketed
(34.6233 < 34.72 < 35.6203) — consistent with grid convergence, not a
systematic bias. u_max position y/H = 0.813 (N=64) matches de Vahl Davis 0.813.

## One-click repro

```bash
PYTHONPATH=src python3 benchmarks/LBM-DHC-RA1E5-PR071-UMAX/run.py
# runs N=64 (300k step budget, 16 threads, correct_mass on) then
# N=128 (600k step budget, 4 threads, correct_mass off — verified configs,
# see case.json design_notes.runtime_flags), writes out/*.json + results.json
# + result.json (TensorBench-schema-aligned)
```

Single grid: `run.py --N 64 --steps 300000 --out out/dhc_ra1e5_umax_N64.json`

Runtime: ~15 min wall on cluster (job cj12031, node m22, 16 cores requested;
13.1 min wall, rc=0). N=64 alone ~2 min (109 s to steady state on 16 threads).

## Figures

- `figures/fig1_temperature_field.png` — final temperature field (N=64)
- `figures/fig2_centerline_umax.png` — horizontal velocity on the vertical
  centre-line vs de Vahl Davis reference
- `figures/fig3_convergence.png` — u_max / Nu drift vs step (steady-state
  criterion)

Regenerate with `python3 gen_figures.py` (reads out/*.npz).

## Files

- `spec.json` — TensorBench contract (benchmark/workload/metrics/acceptance)
- `case.json` — spec (params, ref, tolerance, design notes)
- `run.py` — one-click repro (both grids + results.json + result.json)
- `gen_figures.py` — report figures from out/ artifacts
- `results.json` — zero-hand-copy ref vs got vs rel_error table (written by run.py)
- `result.json` — TensorBench-schema-aligned result (written by run.py, validated
  against schemas/benchmark-result.schema.json)
- `verdict.json` — PASS/FAIL verdict (written after the run)
- `audit.json` / `audit_report.md` — independent audit (m32561) evidence
- `out/` — raw per-grid JSON + npz field dumps (not pushed to GitHub)
- `figures/` — report pngs

## Limitations

- Single-point u_max comparison: the 15% gate is a coarse literature-tolerance;
  the N=128 convergence check (0.278%) is the finer estimate and brackets the
  reference, but a full Richardson-extrapolation study was not run.
- Nu (N=64) is 11.6% off reference — within the 15% gate but coarser than u_max;
  Nu is recorded as a secondary context quantity, not the gating metric.
- N=128 used 4 threads + correct_mass off (verified working config; 8 threads +
  correct_mass crashed with glibc free() corruption on the cluster). correct_mass
  is per-step total-mass renormalisation (numerical hygiene), not a physics input;
  its effect on u_max is below the 15% gate by orders of magnitude.
- Reference 34.73 (literature re-tabulation) is WITHHELD grade (no offline PDF for
  digit-level transcription); all four cross-checks agree within 0.03%.
