# Two-level block-structured refinement for the D3Q19 fast path (`amr_block`)

Prototype of a static 2:1 refined rectangular block coupled to a coarse
background grid, single process, eager PyTorch.  The module is
`src/tensorlbm/amr_block.py`; the tests are `tests/test_amr_block.py`; the
drivers are `examples/amr_block_sphere.py` (sphere drag) and the runs reported
below.

The purpose is to answer one question before any performance work: **can a
shell of refined cells around a body deliver the accuracy of a uniformly fine
grid at a fraction of the cells?**  This document records what the prototype
does, what it measures, and where it fails.

---

## 1. Method

### 1.1 Convective scaling

Refinement ratio `r = 2` with `dx_f = dx_c / 2`, `dt_f = dt_c / 2` and an
unchanged lattice velocity, hence

```
nu_f = 2 nu_c,      tau_f = 1/2 + 2 (tau_c - 1/2).                    (1)
```

The Chapman-Enskog first-order population scales as
`f^(1) ~ tau * dt * (d/dt + c . grad) f^eq`, so under (1)

```
f^neq_f / f^neq_c = tau_f / (r tau_c) = tau_f / (2 tau_c) =: s_p      (2)
f^neq_c / f^neq_f = 2 tau_c / tau_f =: s_r          (s_p * s_r = 1)    (3)
```

(2) is the Filippova-Haenel rescaling; (3) is its restriction counterpart.
References: Filippova & Haenel, *J. Comput. Phys.* **147** (1998) 219;
Dupuis & Chopard, *Theor. Comput. Fluid Dyn.* **17** (2003) 99;
Lagrava et al., *J. Comput. Phys.* **231** (2012) 4808; Rohde, *New aspects of
numerical methods for the lattice Boltzmann equation*, PhD thesis, Leipzig
(2006), for the conservative coupling.

### 1.2 Composite grid

* the coarse grid covers the whole domain; the cells inside the block (the
  *hole*) are **not collided** -- they only carry the restricted fine state in
  post-collision form so that the coarse pull streaming has a source;
* the fine block owns a one-cell ghost layer;
* per coarse step the fine block takes two substeps.

### 1.3 Interface operators

*Prolongation (ghost layer).*  For every ghost cell the coarse populations are
interpolated trilinearly to the ghost cell centre, and split:

```
f_g = f^eq(rho_g, j_g) + s_p (f_interp - f^eq(rho_g, j_g))              (4)
```

with `rho_g, j_g` the moments of the interpolated populations.  In time, the
substep-1 ghost uses the coarse state at `t`, the substep-2 ghost the average
of the coarse states at `t` and `t + dt_c`; the hole part of the stencil is
always the *restricted fine state at the matching time* (the streamed hole
cells are meaningless).  The ghost populations are then collided with `tau_f`.

*Restriction.*  The `2 x 2 x 2` children are averaged (mass and momentum are
then exact) and the non-equilibrium part is rescaled by `s_r`; the post-collision
form is returned so that the next coarse streaming step can use it.

*Walls.*  A block face that lies on a non-periodic coarse boundary is a wall:
its ghost cells are filled with the mirror (bounce-back) rule instead of (4),
and no flux correction is applied across it.

### 1.4 Conservation

(4) is consistent but not conservative to round-off: the mass the coarse region
loses into the hole and the mass the fine region gains from its ghost layer
differ by an `O(f^neq)` amount.  Two mechanisms are implemented.

**`conservation="link_flux"` (default off).**  Link-local flux corrections:

```
B1 (coarse -> fine):  sum_{s,k} g^post_{s,i}(k) = 8 f_i^post,c(h - c_i)   (5)
B2 (fine -> coarse):  f_i(h + c_i) <- (1/8) sum_{s,k} o^post_{s,i}(k)    (6)
```

summed over the two substeps `s` and over the fine links `k` that belong to one
coarse link.  Both act link by link, so mass *and* momentum fluxes match
exactly.  **They are conservative but unstable** -- see section 3.

**`conservation="target_bookkeeping"` (default).**  The mismatch is measured on
the link tables only (so boundary fluxes and body forces never enter),

```
A = sum_in  [f_i^post,c(src) - (1/8) sum_k g^post_i(k)]
B = sum_out [f_i^post,c(hole -> dst) - (1/8) sum_k o^post_i(k)]
```

and `A - B` (mass) and its momentum analogue are put back with a uniform
density offset and a mass-neutral velocity offset over the fine fluid cells.
The interface dynamics is untouched; the composite inventory is conserved to
round-off.

### 1.5 Lattice weights

The shared float32 weight tensor of `tensorlbm.d3q19` sums to `0.99999994`
(1/3, 1/18 and 1/36 are rounded to float32).  A BGK collision built on those
weights leaks mass at `O(1e-8)` per collision in a float64 run -- measured
`6.7e-5` absolute on a `4096`-cell test, i.e. the whole conservation budget.
`amr_block` rebuilds the weights from exact rationals and normalises them in
the working dtype.

---

## 2. Conservation checks (measured)

Configuration: `16^3` periodic coarse grid, block `8^3` in the middle,
Taylor-Green initial state, `tau_c = 0.8`, 60 coarse steps.

| run | max relative mass drift per step |
|---|---|
| float64, `target_bookkeeping` | `1.1e-16` |
| float32, `target_bookkeeping` | `1.2e-7` (float32 round-off floor, `~6e-8` per operation) |
| float64, `conservation="none"` | `1.5e-6` (the raw interface defect, negative control) |
| float64, `conservation="link_flux"` | `2.2e-16` (conservative, but the solution is destroyed -- section 3) |

The `1e-8` criterion is met in float64 and **not** in float32: a float32 state
cannot carry a `1e-8` per-step budget, because every collision rounds at
`6e-8` relative.  The fast path runs float32, so the conservation claim has to
be stated per precision.

Structural check (`test_interface_link_tables_cover_every_crossing_link`): the
flux tables cover exactly the coarse links that cross the interface and exactly
the fine links that connect the ghost layer with the interior (brute-force
enumeration, 234 groups / 1008 fine links for an `8^3` block in a `16^3`
domain).  An earlier version of the tables missed the links that cross a block
edge; the test exists because that bug produced a `1.6` absolute mass drift per
step.

---

## 3. Negative results

**(a) Link-local flux corrections are unstable.**  With (5)-(6) the composite
mass is conserved to `2e-16`, but the Taylor-Green vortex stops decaying: the
amplitude after 60 steps is `0.0345` against an exact `0.0030`, i.e. the
interface injects energy.  The reason is structural: a coarse link carries
`f^post,c` whose non-equilibrium part is scaled for `tau_c`, while the fine
ghost link carries the same physical flux scaled for `tau_f`; forcing the two
to be equal link by link replaces a correctly rescaled flux by an incorrectly
scaled one and changes the viscous stress at the interface.  Conservation and
consistency are not the same requirement.  The corrections are kept behind
`conservation="link_flux"` because they are the textbook answer and the failure
mode is worth keeping reproducible.

**(b) The block does not reach the uniform-fine error on a decaying vortex.**
With the default (stable) configuration the block interior tracks the uniform
fine solution, but with a residual that is second order in the **coarse**
spacing, because the ghost data is an interpolation of the coarse field:

| coarse resolution | block vs uniform fine, relative velocity difference after 20 steps |
|---|---|
| `16^3` (block `8^3`) | `0.33` (50-step value) |
| `24^3` (block `12^3`) | `0.12` (50-step value) |

The residual is dominated by the `O(dx_c^2)` interpolation error of the coarse
data at the interface, which the fine block inherits as boundary data; the
interface also launches an acoustic residual that decays more slowly than the
vortex, so the *relative* error grows as the flow decays.  The task criterion
"block error <= 1.2 x uniform fine error" is therefore **not met** for
Taylor-Green at these resolutions, and the honest statement is that a
2:1 block with trilinear ghost interpolation buys the fine *local* truncation
error but not the fine *global* error.

**(c) The float32 weights leak mass** (section 1.5) -- a library-level trap
that any conservation test on a float32 state will hit.

**(d) A body-force channel with a refined block loses momentum in the steady
state.**  `examples/amr_block_evidence.py poiseuille` drives a wall-bounded
channel (walls on the outer `y` faces, periodic in `x`/`z`) with a body force
and refines a slab in the middle of the channel.  The uniform coarse and the
uniform fine references reproduce the parabolic profile (relative L2 `1.6e-2`
and `5.1e-4`), but the composite relaxes to about `73 %` of the correct
velocity in *both* the block and the coarse region
(`docs/evidence/amr_p1/poiseuille.json`): the profile is not distorted, it is
globally too slow.  The composite inventory itself is conserved (a uniform
stream through a block keeps its momentum to `4e-14` relative), so the deficit
is a flux-consistency problem in the coupled steady state, not a bookkeeping
error -- the bookkeeping only measures what the link tables cover.  The most
likely cause is the second moment: the momentum flux through a face is
`sum_i c_i c_i f_i`, which contains the viscous stress, and the stress is the
one quantity that the `s_p` / `s_r` rescaling changes between the levels; the
diagnosis is open and is recorded here rather than papered over.

---

## 4. Reproduction

```bash
python -m pytest tests/test_amr_block.py -q            # 8 tests, ~25 s

PYTHONPATH=src python examples/amr_block_sphere.py --case coarse --diameter 16 \
    --steps 3000 --threads 32 --out runs/sphere_coarse.json
PYTHONPATH=src python examples/amr_block_sphere.py --case amr --diameter 16 \
    --steps 3000 --threads 32 --out runs/sphere_amr.json
PYTHONPATH=src python examples/amr_block_sphere.py --case fine --diameter 16 \
    --steps 6000 --threads 32 --out runs/sphere_fine.json
```

Small tensors are *slower* with PyTorch's default thread pool on a many-core
node (measured 4.6x on this prototype); the drivers therefore take `--threads`
explicitly and every timing comparison uses the same value.

## 5. Scope and limitations

* one block, ratio 2, single process; no multi-block / multi-domain partitioning
  (a feasibility note only, not implemented);
* eager PyTorch: about `0.5 us` per cell update for a uniform grid and `1.4 us`
  for the composite step at `8` threads, which limits the sphere study to
  `D = 16 / 32` instead of the planned `D = 32 / 64 / 96`;
* the ghost interpolation is trilinear; a cubic stencil or a fine-fine
  reconstruction across the interface is the natural next step for (b);
* the SUBOFF shell-refinement case (P3) was not run -- see the report.

---

## 6. V2 sphere study (Re = 100)

The sphere driver (`examples/amr_block_sphere.py`) measures the drag with the
momentum-exchange method on the level that owns the solid, over the second
half of the run.  Three configurations share the physical domain
(`2d x 2d x 4d`, periodic in `y`/`z`, equilibrium inlet / zero-gradient
outlet in `x`, `u_in = 0.1`, `Re = 100`):

* `coarse`  uniform grid, sphere diameter `D` cells;
* `amr`     coarse grid of diameter `D` with one refined block (ratio 2)
  around the sphere, shell thickness `pad` coarse cells;
* `fine`    uniform grid, diameter `2D` cells (the reference).

The decision the study must support: **does the shell-refined run reach the
uniform-fine drag at a fraction of the cells?**  The predeclared criterion is
`|Cd_amr - Cd_fine| / Cd_fine <= 10 %` and `Cd_amr` closer to `Cd_fine` than
`Cd_coarse` is.

Throughput bound.  The D = 16 smoke run measured `1.6 us` per cell update
(`0.63 MLUPS`) at 32 threads on the target node -- the eager prototype is
~2400x slower per cell than the compiled fast path.  At that rate the
uniform `D = 96` reference (`14.2 M` cells) needs ~25 h of wall time and is
**out of budget**; the study therefore uses `D = 32` (coarse), `D = 64`
(fine reference) and two shell thicknesses (`pad = 4`, `pad = 8`) on the
`D = 32` coarse grid.  The `D = 64` run is split into checkpointed chunks
(`--start-step/--end-step/--resume/--checkpoint`, verified bit-identical to a
single run) because it exceeds one job's leash.

## 7. P3 SUBOFF shell refinement: infeasible at prototype throughput

The SUBOFF bare-hull case (P3) was **not run**, and the reason is quantitative,
not an omission.  The domain cell counts are `L = 60 -> 5.7 M`,
`L = 120 -> 45.7 M`.  At the measured eager throughput (`1.6 us`/cell):

| configuration | cells | steps to one job leash (5400 s) | steps for a converged Re ~ 1e6 run |
|---|---|---|---|
| uniform `L = 60` | 5.7 M | ~ 590 | ~ 1e4-1e5 |
| `L = 60` + hull shell (equiv. `L = 120`) | > 5.7 M | < 590 | ~ 1e4-1e5 |
| uniform `L = 120` | 45.7 M | ~ 74 | ~ 1e4-1e5 |

A converged SUBOFF resistance needs orders of more steps than one job leash
can deliver at this throughput, and the `L = 120` reference alone is ~10 h per
500 steps.  The fast path is ~2400x faster per cell, but the `amr_block`
prototype is eager-only; porting the two-level coupling to the compiled fast
path is a separate, larger task.  **P3 is therefore recorded as blocked by
prototype throughput, not by the method** -- the sphere study (section 6) is
the accuracy evidence that stands or falls on its own.

## 8. P4 multi-block / multi-domain partitioning (feasibility note, not implemented)

* **Multiple blocks, one process.**  The interface operators
  (prolongation / restriction / bookkeeping) are already local to a block's
  ghost layer, so several disjoint blocks can coexist on one coarse grid by
  taking the union of their link tables.  The only global coupling is the
  shared coarse grid, which is sequential in the eager prototype.  Feasible,
  moderate effort; the conservation ledger would need per-block terms.
* **Blocks across processes / devices.**  The coarse grid would be
  domain-decomposed and each block owned by the process holding its coarse
  cells; the interface then becomes a *process* boundary as well as a
  resolution boundary, so the ghost exchange and the flux bookkeeping must be
  issued as collective operations.  This is the natural route to the
  "shell of refined cells around a body at a fraction of the cells" goal at
  production scale, but it is a fast-path / multi-node task, out of scope for
  this single-process prototype.
