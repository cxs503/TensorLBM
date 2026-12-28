# [锚点=W1P-AG-11] SUBOFF Fr=0.2 resistance case — solver route, mesh trend, wall clock

Status: **HONEST-FAIL** — the solver route is built and pinned, but the
physical-Re run diverges; no valid Ct, no two-tier trend, no second-process
reproduction. Attribution is clear (laminar BGK unstable at Re = 5.025e6; the
real flow is turbulent).

## ① 案例介绍 (case)

DARPA SUBOFF bare hull (no appendages), model scale, at Froude number Fr = 0.2.
The TensorBench `suboff` case (`tensorbench.resistance.suboff`, v1.0.0) carries
the experimental reference; this task backs it with a real TensorLBM solver
route so the case moves from "reference value only" to "solver-backed with
error attribution".

| quantity | value | source |
|---|---|---|
| L (hull length) | 4.356 m | TensorBench spec |
| B (beam) | 0.508 m | TensorBench spec |
| T (draft) | 0.254 m | TensorBench spec |
| Cb (block coefficient) | 0.556 | TensorBench spec |
| S (wetted area) | 4.576 m^2 | TensorBench spec |
| V (speed) | 1.314 m/s | TensorBench spec (Fr = 0.2) |
| nu (kinematic viscosity) | 1.139e-6 m^2/s | fresh water, 15 C |
| Re = V L / nu | 5.025e6 | computed |
| Fr = V / sqrt(g L) | 0.201 | computed (target 0.2) |
| Cf (ITTC-1957) | 0.00339 | 0.075 / (log10(Re) - 2)^2 |
| **Ct (reference)** | **0.00315** | Huang et al., DTRC-92/001 (via TensorBench spec) |
| tolerance | 15 % | task acceptance criterion |

Geometry gate (from the spec): L/B = 4.356 / 0.508 = **8.57**, Cb = **0.556**.
The in-repo solver reports `r_over_l = 0.05834` (R/L, L/D = 17.14), consistent
with B/2 / L = 0.254 / 4.356 = 0.05831. **Geometry gate: PASS.**

## ② 怎么做的 (method)

- **Solver**: in-repo fast CPU SUBOFF entry point `tensorlbm.suboff_fast_cpu`
  (BGK collision, soft SDF boundary `eps = 0.5`, solid-link momentum exchange
  force, `--init rest` to remove the period-2 interior transient).
- **Closure**: **laminar BGK** — the fast CPU path carries no turbulence model.
  At Re = 5.025e6 the real flow is turbulent; the laminar-vs-turbulent gap is
  the error-attribution subject of this task.
- **Grid**: in-repo grid `nx = 6L, ny = nz = 2.1L` (hull centred at `cx = 2L`),
  two equivalent-resolution tiers L = 60 and L = 80 (cells-per-hull-length
  identical). L = 120 was the suggested second tier but reaches only ~0.3
  flow-throughs in the 15-min 16-thread CPU budget and cannot converge; L = 80
  keeps the resolution. It was selected as the proposed second tier and was not run (see ⑤).
- **Sampling**: `Ct = fx / (0.5 rho u_in^2 S_wetted)` with the in-repo
  `drag_coefficient` normalisation (`S_wetted = pi D L`, `D = 2 r_over_l L`);
  `fx` is the tail-mean drag force from the solver's `SRES` summary.
- **ITTC-1957 friction line**: `Cf = 0.075 / (log10(Re) - 2)^2 = 0.00339` at
  Re = 5.025e6, reported as the turbulent friction reference.
- **Pinned commit**: `fb02d68305eb8d877ec5bfafa2ad9ce580327c9d` (TensorLBM,
  branch `agent/m35801`).
- **Compute**: CPU tiers run on the platform compute lane (16 cores, <= 15 min
  per tier); the platform compute gate (owner 2026-11-13) requires heavy
  compute to be queued, so the CPU tiers run on a lane node rather than in the
  agent container.

## ③ 计算结果数字表 (results)

| tier | L | grid | steps | Re | Ct (tail mean) | err vs 0.00315 | ms/step | total wall | 2nd-process delta |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 60 | 126x126x360 | 4000 | 5.025e6 | **NaN (diverged at step ~1500)** | n/a | ~210 (pre-divergence) | 15.2 min | not run |
| 2 | 80 | 168x168x480 | 7000 | 5.025e6 | **not run** (tier 1 diverged) | n/a | n/a | n/a | not run |

**Raw evidence (tier 1, fx history, from the compute-lane job).** See the [tracked force history](../evidence/w1p11/L60_Re5.025e6_fx_history.txt).

```
# step fx fy fz
1     7.5746254e+01  -7.6293945e-06  4.5776367e-05
200   4.6184540e-01  -7.6904297e-03  -7.7590942e-03
400   2.9609680e-01   2.2125244e-04   1.9073486e-04
600   2.4232483e-01   3.4713745e-03   3.4561157e-03
800   2.1109772e-01  -3.1417847e-02  -3.1379700e-02
1000  1.9536591e-01  -2.9228210e-02  -2.9251099e-02
1200  1.9947052e-01  -5.6533813e-03  -5.6457520e-03
1400  1.9838715e-01   1.0742188e-02   1.0734558e-02
1600  nan nan nan
...   nan nan nan   (steps 1600..4000 all NaN)
```

The force history records 0.19838715 at the last finite sample, step 1400.
The first non-finite sample is step 1600. The `SRES` summary reports
`finite: false` for the tail.

## ④ 结果图 (figure)

**No figure** — the only run diverged to NaN, so there is no valid Ct to plot
and no two-tier trend to show. A Ct-vs-resolution plot would be a single
invalid point; plotting it would misrepresent the result.

## ⑤ 注意点 (notes, incl. error attribution)

- **Primary sticking point — BGK instability at the physical Re.** The
  physical Reynolds number at Fr = 0.2 is Re = 5.025e6, which gives a lattice
  kinematic viscosity `nu = u_in*L/Re = 7.2e-7` (lattice units) and
  `tau = 0.5 + 3*nu = 0.500002`. The BGK collision at `tau = 0.500002` is at
  the stability limit; the L=60 run diverges to NaN at step ~1500. This is a
  **solver-stability** failure, not a convergence failure: the field is finite
  and the drag is decaying smoothly up to step 1400, then the round-off /
  under-resolved boundary layer amplifies and the field goes NaN.
- **Laminar vs turbulent (the task's expected attribution).** Even if the run
  were stable, the route is **laminar BGK** (no turbulence model) while the
  experimental reference is a **turbulent** flow at Re ~ 5e6 (the task brief
  cites Re ~ 1e7; the model-scale Fr = 0.2 speed gives Re = 5.025e6). The
  laminar boundary layer at this Re is ~ L/sqrt(Re) = 0.027 lattice units
  (L = 60), far below one cell, so the grid cannot resolve it. The task brief
  cites a prior in-repo L=60 laminar result (at the stable default Re = 1000)
  of ~1.9x the experimental value. **No in-repo artifact backs that figure**
  (the cross-model review, PR #3952, found none: the in-repo Re=1000 family
  and the smooth-boundary arms do not give 1.9x the experimental
  Ct = 0.00315); it is an unsourced estimate from the task brief and is
  **not used as a conclusion** here. The qualitative laminar-vs-turbulent +
  under-resolved-boundary-layer gap remains the motivation for the follow-on
  turbulence-closure agenda item.
- **Tier choice.** L = 120 (the suggested second tier) cannot converge in the
  CPU budget (~0.3 flow-throughs in 15 min); L = 80 was chosen instead (same
  resolution). This is a deviation from the task's suggested tiers, documented
  here. The L=80 tier was not run because tier 1 diverged; running it would
  hit the same instability (larger grid, same Re, same tau).
- **Compute-lane note.** The platform compute gate (owner 2026-11-13) requires
  heavy compute to be queued on a lane node; the CPU tier ran on a lane node
  (16 cores), not in the agent container, as the gate mandates.
- **Documentation alignment (W1-AG-11-FIX, this revision).** Per the
  cross-model review (PR #3952): (a) the case README's "Reproduction" section
  claimed a second-process reproduction that was never run; it now says so
  and points to the review's two bit-for-bit identical re-runs. (b) The ~1.9x
  overprediction figure (task brief, prior L=60 laminar result at Re = 1000)
  has no in-repo artifact behind it; both occurrences are now marked as an
  unsourced estimate, not a conclusion. (c) The intermediate value
  `nu = 7.2e-4` in the first bullet of this section was a typo for
  `7.2e-7` (0.5 + 3*7.2e-4 would be 0.50216, not the solver's
  tau = 0.500002); the committed data (tau, fx history) are unchanged.
  (d) `run.py --route` still carries the stale default tiers
  (L=60/4500 + L=120/560) while `run.sh` and this report use L=60/4000 +
  L=80/7000; the code is out of scope for this documentation fix.
  (e) [The smooth-boundary documentation](../suboff_smooth_boundary.md) §8
  now follows the tracked history and the review scope.

## ⑥ 误差判定 (error verdict)

**HONEST-FAIL.** No valid Ct was produced: the only run (L=60, Re=5.025e6)
diverged to NaN at step ~1500, so the 15 % criterion **cannot be evaluated**
(not "failed by a margin" — there is no number to compare). The error
attribution is clear:

1. **Solver stability**: the laminar BGK fast path is unstable at the physical
   Re = 5.025e6 (`tau = 0.500002`); the field diverges to NaN.
2. **Physics gap**: even if stable, the route is laminar while the reference is
   turbulent at Re ~ 5e6; the boundary layer is under-resolved on the
   available grids. (The task brief's ~1.9x overprediction figure for the
   prior in-repo L=60 laminar result at Re = 1000 has no in-repo artifact
   behind it and is not used as a conclusion; see ⑤.)

**Original run scope.** The L=80 tier, the two-tier mesh trend and the full
4000-step repeat were not run. The [subsequent review](REVIEW_W1-AG-11.md)
reports two L=60 repeats truncated at 1600 steps. Both reported a non-finite
final sample. The review includes tabulated summaries, with per-process raw
traces unavailable in the tracked delivery. See the [documentation follow-up](REPORT_W1-AG-11-FIX.md). The solver route files
(`examples/suboff_fr02_solver_route/{run.py,run.sh,README.md}`) are committed
and pinned; a follow-on task should (a) add a turbulence closure or a
higher-order / implicit collision to stabilise the physical-Re run, and (b)
re-run the two-tier route to produce the mesh trend and the 15 % verdict.
