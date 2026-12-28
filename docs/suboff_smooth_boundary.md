# Smooth-boundary SUBOFF fast path — design (WM-SB1-R3)

## 1. Problem statement and motivation

Coordinator's measured fact (L=60, Re=1000, bare hull, u_in=0.06, τ=0.5432, ε=0.5):

| arm | geometry | boundary treatment | cd |
|---|---|---|---|
| A | SDF-threshold voxel (staircase) | standard bounce-back (solid-link momentum exchange) | 0.0741 |
| B | SDF-smoothed weight (ε=0.5 cell) | partial bounce-back (`soft=` hook) | 0.1442 |

Ratio B/A = 1.94×. The geometry error (staircase vs smooth hull) is so large that a wall
model built on the voxel surface is meaningless. This task builds the **smooth boundary**
first: an interpolated bounce-back on the *exact* SDF surface, plus a force computed on the
interpolated links, and a three-arm drag comparison (A/B/C) with a resolution convergence
sequence at L=60/120/240.

Reference values (no literature value exists for L=60/Re=1000; the acceptance criterion is
**convergence order and format order**, not agreement with a literature value):
- AFF-1 bare hull Re≈1.165e7: C_T≈0.00314 (literature 0.0030–0.0032); ITTC-1957 Cf≈0.00291.
- Sphere drag: Re=50 Cd≈1.57, Re=100 Cd≈1.09 (Schiller–Naumann 1.46/1.05 as rough guide).

## 2. Method selection

**Bouzidi–Firdaouss–Lallemand (2001) interpolated bounce-bback** on the exact SDF surface.

For a link q with solid node x_s and fluid node x_f = x_s − c_q, let the wall cut the link at
fraction q (distance from fluid node to wall along the link, in units of |c_q|). The
post-collision distribution f_q^*(x_f, t) is reconstructed as:

- q < 1/2 (wall closer to fluid node):
  f_q^*(x_f, t) = 2q f_{q'}^*(x_f, t) + (1−2q) f_{q'}^*(x_f − c_q, t)
- q ≥ 1/2 (wall closer to solid node):
  f_q^*(x_f, t) = (1/(2q)) f_{q'}^*(x_f, t) + ((2q−1)/(2q)) f_{q'}^*(x_f, t)

where q' is the opposite link (c_{q'} = −c_q). This is the standard BFL interpolation
bounce-back; it is second-order accurate in space for the no-slip wall.

**Force** (Mei et al. 2002, momentum exchange on the interpolated link):
F_α = Σ_q c_{q,α} [ f_{q'}^*(x_f, t) + f_q^*(x_f, t) ]  (per interpolated link, summed over
the hull band). This is the solid-link momentum-exchange form extended to the interpolated
link; it is the natural companion of BFL and gives the drag directly.

**Second independent force estimate** (control-volume momentum-flux difference): integrate
the momentum flux through a control volume enclosing the hull (or the whole domain) and
compare with the momentum-exchange force; criterion |F_mex − F_cv|/F_mex ≤ 5%.

**Wall fraction from SDF**: the SDF gives signed distance φ(x) to the hull surface. On a
link from fluid node x_f to solid node x_s, the wall fraction is
q = |φ(x_f)| / (|φ(x_f)| + |φ(x_s)|)  (linear interpolation of the zero level set along the
link). When the link does not cross the surface (both nodes on the same side), the link is
not an interpolated link and the standard treatment applies. When q → 0 or q → 1 the
interpolation degenerates to the standard bounce-back (C → A in the flat/coarse limit).

**Known pitfalls** (from the task brief):
- Interpolated bounce-back breaks the regularity of the pure-pull periodic streaming: apply
  it **only inside the hull band box** (a thin band of cells around the surface); outside the
  band the main GEMM-form step is unchanged.
- Do **not** stack the ε smoothing weight with the interpolated bounce-back (choose one).
  Arm C uses the exact SDF surface with q from the zero-level-set interpolation, no ε weight.
- L=240 whole-machine arm A is 0.245–0.62 s/step (node-to-node 2.5×, coordinator
  re-checking); budget arm C ≤ 2× arm A.

## 3. Three-arm definition (A/B/C)

| arm | geometry | boundary | force |
|---|---|---|---|
| A | SDF-threshold voxel (staircase) | standard bounce-back (existing `suboff_fast_cpu`) | solid-link momentum exchange |
| B | SDF-smoothed weight ε=0.5 | partial bounce-back (`soft=` hook) | solid-link momentum exchange |
| C | exact SDF surface (zero-level-set interpolation) | BFL interpolated bounce-back | interpolated-link momentum exchange + control-volume check |

All arms run back-to-back in the same job (same node, same state); one job per resolution
level runs all arms; machine time is accounted per arm.

## 4. Verification plan

### V0 (container, P0) — format + equivalence
- `src/tensorlbm/suboff_smooth_cpu.py`: exact-SDF interpolated bounce-back + interpolated-link
  force; new kernel file `src/tensorlbm/kernels/*smooth*` (new file, read-only reference to
  existing kernels).
- Equivalence: at L=12–20, when the wall fraction degenerates to 0/1 (flat wall aligned with
  the lattice), C → A with |fx| ≤ 1e-5.
- `tests/test_suboff_smooth_cpu.py` (each case ≤ 100 s).

### V1 (container, P1) — inclined plane Poiseuille
- Inclined plane channel Poiseuille (inclination makes the staircase severe); N=16/32/64
  across the channel.
- u_max error vs analytic solution; fit convergence order of arms A and C.
- Criterion: at N=32, C's error ≤ A's error / 3.

### V2 (remote, P2) — 3D sphere
- Re=50 and Re=100, D=24/32/48 (two levels if domain-constrained).
- Cd deviation from literature and convergence.
- Criterion: C at D=32 within 5% of literature.

### V3 (remote, P3) — three-arm + resolution
- L=60/120/240, Re=1000 (same as coordinator: u_in=0.06, τ=0.5432, ε=0.5; warm ≥ 2
  flow-through; convergence = fx tail-mean drift < 1%).
- A/B/C drag sequence.
- Criteria: |C(240)−C(120)| ≤ |C(240)−C(60)| and C(120) closer to A(240) than A(120) is;
  the two force estimates differ ≤ 5%.

### P4 (if budget remains) — wall-model interface doc
- Slip velocity given by a wall function at the interpolated node (interface only, no model
  implementation); one L=240 C-arm run at Re=1.2e7 if stable.

### P5 — documentation
- `docs/suboff_smooth_boundary.md` (this file) + `docs/evidence/smooth_sb1/*.json`:
  method, V1–V3 tables, convergence orders, negative results, machine-time ledger,
  reproduction commands.

## 5. File list (new files only)

- `src/tensorlbm/suboff_smooth_cpu.py` — main entry (CLI `python -m tensorlbm.suboff_smooth_cpu`)
- `src/tensorlbm/kernels/*smooth*` — new kernel file(s) for the interpolated bounce-back
- `examples/suboff_smooth_cpu.py` — example driver
- `tests/test_suboff_smooth_cpu.py` — V0/V1 tests (each ≤ 100 s)
- `docs/suboff_smooth_boundary.md` — this design + final report
- `docs/evidence/smooth_sb1/*.json` — evidence (results, machine-time ledger)

No modification of `suboff_fast_cpu.py`, `gemm_step.py`, `suboff_ad*.py`,
`suboff_fast_dist.py`, existing `kernels/` files, or existing tests.

## 6. Machine-time budget

- Remote budget ≤ 8 node·hours (whole-node exclusive × hours, per-arm accounting);
  wall-clock ≤ 12 h.
- V2: sphere D=24/32/48, Re=50/100 — ~1 node·h.
- V3: L=60/120/240 three-arm — L=60/120 ~1 node·h each, L=240 ~2–3 node·h (arm C ≤ 2×
  arm A at 0.62 s/step worst case).
- Exit conditions: (a) P0–P3+P5 done + PR material; (b) tunnel/queue unavailable ≥ 2 h →
  hand over results + record BLOCKED; (c) budget exhausted → close out with report;
  (d) P0/P1 fail twice → hand over code + diagnosis, HONEST-FAIL;
  (e) L=240 C-arm > 40 min/arm → do L=60/120 only, record BLOCKED.

## 7. Reproduction commands

```
python -m tensorlbm.suboff_smooth_cpu --L 60 --Re 1000 --arm C --out docs/evidence/smooth_sb1/v3_L60_C.json
pytest tests/test_suboff_smooth_cpu.py -q
```

## 8. Fr=0.2 solver route (W1P-AG-11, 2026-12-28)

One-click solver route for the TensorBench `suboff` resistance case
(reference `Ct = 0.00315`, Huang et al. DTRC-92/001) at Fr = 0.2
(Re = 5.025e6, model scale). The route runs the in-repo fast CPU entry point
(`tensorlbm.suboff_fast_cpu`, laminar BGK, soft SDF boundary `eps = 0.5`,
`--init rest`) on two equivalent-resolution tiers (L = 60 / L = 80, both
`nx = 6L, ny = nz = 2.1L`) and records Ct, the mesh trend and the wall clock.

**Result: HONEST-FAIL.** The L=60 tier at the physical Re = 5.025e6
(`tau = 0.500002`) diverged to NaN at step ~1500 (drag decaying smoothly to
0.19838715 at the last finite sample (step 1400). The first sampled NaN is at
step 1600 and the history stays non-finite through step 4000). The laminar
BGK fast path is unstable at this Re; the L=80 tier and the second-process
reproduction were not run (the same instability would affect them). Error
attribution: (a) BGK instability at the physical Re, (b) laminar route vs the
turbulent experimental reference (Re ~ 5e6), (c) under-resolved boundary layer
(~0.027 lattice units at L=60). The prior in-repo L=60 laminar result (stable
default Re = 1000) overpredicted the experimental Ct by ~1.9x, consistent with
the laminar-vs-turbulent gap. See `docs/research/REPORT_W1P-AG-11.md` for the
full six-section report, the pinned commit and the raw fx history.

Route files: `examples/suboff_fr02_solver_route/{run.py, run.sh, README.md}`.
