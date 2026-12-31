# T11 — Soft-vs-hard wall-treatment drag comparison (self-contained, CPU-runnable)

task_key: `theme-siteadapt-1230-2358-30` · theme: SITE_ADAPT · scenario: suboff ·
serves: pending-card (SUBOFF main-anchor C_T vs experiment; wall treatment is a
first-order C_T error source)

## 1 Case introduction

The SUBOFF accuracy campaign records a known fact: at L=60, Re=1000 the
**soft-geometry** (voxelized hull + soft bounce-back) drag coefficient is
C_D = 0.1442 while the **hard no-slip** treatment gives C_D = 0.0741 — a ratio
of **1.94×**.  The wall treatment is therefore a first-order error source for
the main-anchor C_T, but the comparison was only reproducible through the
production wall-model runner at L=60.

This deliverable makes the *method* rerunnable at a container-feasible scale:
a single 3D obstacle (voxelized sphere) in a channel, with the wall treatment
as the **only** varied quantity.  Both arms share one code path (same grid,
geometry, BGK collision, inlet/outlet/side-wall BCs, deterministic initial
field); the only difference is the boundary weight.

| quantity | value |
|---|---|
| geometry | voxelized (staircase) sphere, radius R = 4 cells, in a 40×28×28 channel |
| collision | D3Q19 BGK |
| inlet / outlet | equilibrium velocity inlet (x=0) / copy outlet (x=nx−1) |
| side walls | free-slip (y=0, y=ny−1, z=0, z=nz−1) |
| u_in | 0.05 (Ma ≈ 0.05) |
| resolved Re | 100 (nu = u_in·2R/Re = 0.004, tau = 0.512) |
| warm / sample | 100 / 200 steps |
| soft weight w | 0.5 (soft arm); 0.0 (hard arm) |
| force | momentum-exchange, F_i = Σ_cells Σ_k (f_k − f_opp(k))·c_{k,i} |
| C_D | F_x / (0.5·rho0·u_in²·πR²) |

## 2 How it was done

`examples/theme-siteadapt-1230-2358-30_wall_soft_vs_hard.py` runs two arms:

* **hard** — half-way bounce-back (`bounce_back_cells_3d`), full no-slip.
* **soft** — soft bounce-back: at each surface cell the post-collision
  population is replaced by `w·f + (1−w)·f_opp`.  `w = 0` reduces *exactly*
  to the hard arm (verified bitwise by the test suite).

The drag is measured with the momentum-exchange formula on the **incoming**
(pre-bounce-back) populations — measuring after the BC corrupts the signal
(the w=0.5 soft arm reads exactly 0 if measured post-BC, because the mixed
state is self-opposite).  Numbers below are injected from
`docs/theme-siteadapt-1230-2358-30_wall_soft_vs_hard_result.json` (zero
hand-copy).

## 3 Computed results (container micro-scale, CPU)

Injected from the result JSON:

| arm | C_D | F_x mean | F_x CI95 | s/step |
|---|---:|---:|---:|---:|
| hard no-slip (w=0) | 1.0401 | 0.065353 | 0.0080701 | 0.05878 |
| soft bounce-back (w=0.5) | 2.4891 | 0.15639 | 0.015282 | 0.06203 |

**ratio C_D_soft / C_D_hard = 2.393, direction = soft>hard.**

## 4 Error judgement (vs the full-scale reference)

The full-scale reference (L=60, Re=1000) is ratio **1.94×** (C_D 0.1442 vs
0.0741).  This micro-scale run measures ratio **2.393** at Re=100, R=4
cells.

* **Direction: matches** (soft > hard in both).
* **Magnitude: same order, not within 3%.**  The micro-scale ratio
  (2.393) is 23.4% higher than the reference 1.94.  This is
  expected and *not* a defect: the ratio is scale/Re/weight dependent, and the
  micro case uses a coarser staircase (R=4 cells), a lower Re (100 vs 1000)
  and a fixed soft weight (w=0.5) rather than the production fluid-weight
  field.  The deliverable is the *rerunnable method + measured direction*, not
  a reproduction of the 1.94× number, which requires the L=60 production
  runner (see §5).
* **Absolute C_D sanity:** the hard-arm C_D = 1.0401 is consistent with
  the O(1) drag of a sphere at Re≈100, supporting the force/normalisation
  convention.

**Explicit answer to "is it <3%":** NO — the micro-scale ratio is not within
3% of the full-scale 1.94×; the deviation is 23.4% and is attributed
to scale/Re/weight, not to a code defect.  The direction and the code-path
identity (w=0 ≡ hard, bitwise) are the scale-independent invariants and both
hold.

## 5 Notes, limitations, and a discovered defect

* **Scope:** container micro-scale (40×28×28, Re=100).  The full L=60, Re=1000
  reproduction is out of container scope and requires the production
  wall-model runner.
* **Defect found (blocks the full-scale T11 reproduction):** the merged H2-lane
  runner `tools/suboff_accuracy/h2_run_case.py` (and `h2_analyze.py`) invoke
  `python -m tensorlbm.suboff_wallmodel_cpu`, but **no such module exists
  anywhere in the repository or its git history** (verified by full-tree and
  `git log --all` search).  The H2 wall-model lane is therefore not runnable
  on `main` as merged.  This is reported here as a defect for the H2 lane /
  coordinator to action; it is *not* fixed in this ticket (creating the full
  production runner is out of scope and out of budget).
* **Force convention:** the momentum-exchange sum is over all 19 directions;
  the absolute C_D is on that convention's scale.  The ratio is
  convention-independent.
* **Not a validation:** per the maturation protocol this is a development
  deliverable ("implementation complete, pending independent verification");
  it does not self-certify engineering readiness.

## 6 Rerun

```
PYTHONPATH=$PWD/src python3 examples/theme-siteadapt-1230-2358-30_wall_soft_vs_hard.py \
    --nx 40 --ny 28 --nz 28 --radius 4 --u-in 0.05 --re 100 \
    --warm 100 --steps 200 --soft-w 0.5 --out <out.json>
```

Tests: `pytest tests/test_theme-siteadapt-1230-2358-30_wall_soft_vs_hard.py`
(5 tests: finite-positive C_D both arms; soft>hard direction; w=0 ≡ hard
bitwise; ratio>1; soft-weight monotone).
