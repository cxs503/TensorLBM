# `amr2d` — nested block refinement for the 2-D cylinder wake

Status: **prototype**. Two building blocks are verified to second order, the
level-to-level coupling and the wall vorticity are **not** yet right, so no
cylinder result may be quoted from this module. The numbers below are all
measured on the CPU build (`numpy 1.26`, no GPU) and are reproducible from
`tests/test_amr2d.py` (Poisson) and the two driver snippets in this file.

## Design

Vorticity–stream function form, **node-centred** grid. A block owns `nx*ny`
interior nodes with spacing `h = dx0/2^l`; node `(i,j)` sits at
`((i0+i)h, (j0+j)h)` and the one-node ring outside is boundary data supplied by
the level above. One definition of the unknowns, one transform per block.

| piece | choice | why |
|---|---|---|
| hierarchy | nested single block per level, 2:1 by construction | no neighbour–neighbour communication at all |
| Poisson | direct, DST-I / FFT per block | exact, no iteration count to hide |
| advection | Arakawa `J1+J2+J3` | energy and enstrophy conserving; upwind dissipation at the coarsest level would erase what refinement is for |
| time | Heun (SSP-RK2), per-level substeps | one Poisson per stage keeps `psi` consistent with `omega` |
| body | implicit penalty `omega <- omega/(1+dt*chi/tau)` | no cut-cell algebra, same mask as the MAC solver |
| level coupling | coarse → fine prolongation, fine → coarse full weighting after each level | one pass per step |

Origins must be even (`Hierarchy._check_alignment`) so every fine node either
coincides with a parent node or sits at a parent midpoint, which is what makes
the bilinear prolongation exact on linear data and the full-weighting restriction
well defined. `Hierarchy._check_nesting` rejects a child whose halo would leave
its parent, so the 2:1 rule cannot be violated by a hand-built hierarchy.

## Verified

**Direct Poisson, second order.** `psi_channel` (periodic in `x`, Dirichlet one
cell outside the two `y` ends), manufactured solution
`psi = sin(kx x) sin(pi y)`:

| n | 16 | 32 | 64 | 128 |
|---|---|---|---|---|
| Linf error | 2.66e-4 | 6.89e-5 | 1.76e-5 | 4.46e-6 |

`psi_rect` (Dirichlet on all four edges), `psi = sin(pi x) sin(pi y)`:
1.43e-4 / 3.82e-5 / 9.86e-6 for `n = 16/32/64`. Both ratios are 3.86–3.95, i.e.
second order, and both are pinned in `tests/test_amr2d.py` (7 tests, all pass).

An earlier build mixed conventions and came out first order; the trap is that
the `x` modes must be periodic on `n*h`, not on `1`, otherwise the wrap sees a
jump and the measured error stops converging no matter what the stencil does.

**Diffusion-aware subcycling is required.** With `dt_l = dt0/2^l` and space
refinement by 2 the *diffusion* number grows by `2^l`: at `nu=0.02`, `h0=0.098`,
`dt=0.04` the coarse number is 0.083 and reaches 10.6 at level 7, and the run
returns NaN from level 4 on. `AMRFlow.step` therefore takes
`sub = max(2^l, ceil(dt0*nu/(0.2*h_l^2)))`. After that change the same run stays
bounded at four levels.

## Not verified — two open defects

**(1) No-slip on a wall that carries a node.** Fixed-flux channel, `ny=32`,
`H=33`, `nu=2`, `dt=0.05`, `Q=33`, run to `t=1200` (no further change after
`t=300`, so this is a converged state, not an unconverged transient):

| quantity | measured | analytic Poiseuille |
|---|---|---|
| `u` at the first node off the wall | 0.419 | 0.176 |
| `u_max` | 1.245 | 1.500 |
| Linf profile error | 0.406 | — |
| `sum_j u_j` (flux check) | 32.88 | 33 |

The flux is right, so the stream-function Dirichlet data is fine; the *slip* is
wrong. Cause: on a node-on-wall arrangement the one-sided wall vorticity

    omega_w = -(8 psi_1 - psi_2 - 7 psi_w) / (2 h^2)

is exact only when the no-slip condition already holds. For a cubic `psi` it
returns `-2B - 3C/h` instead of `-2B`, where `C = u_wall`. The spurious `-3C/h`
weakens the wall vorticity in proportion to the slip, which weakens the shear,
which increases the slip: the fixed point of the scheme is a *slipping* wall.
Patching the coefficient (the first-order `-2(psi_1-psi_w)/h^2`, or the correct
`-2B` form) moves the numbers but not the mechanism.

**(2) Refinement currently costs accuracy.** Taylor–Green vortex, `64^2`,
`nu=0.02`, `T=6`, decaying by `exp(-2 nu T)`, relative Linf error of `omega` on
level 0:

| levels | 1 | 2 | 4 |
|---|---|---|---|
| rel. error | 5.0e-2 | 1.65e-1 | 1.72e-1 |

The patch sits at the box centre where the solution is smooth, so refinement
should not make the answer three times worse. It does, and the error plateaus
instead of decaying: the one-pass coupling (fine solution restricted onto the
coarse, coarse `psi` re-solved, no interface flux correction) is first order in
time and injects an interpolation mismatch at the patch edge every step. A
Berger–Colella scheme with flux correction, or a fully implicit interface
update, is needed.

## Why this matters for the eight-level cylinder

The requested deliverable — a cylinder at `Re=100` with eight levels of local
refinement and `St` read off the wake — cannot be produced from this module
until (1) and (2) are fixed, because both defects act exactly where the
refinement is supposed to help: the wall (cylinder drag, separation) and the
patch edges (the whole point of putting levels there).

## Plan (recommended, ordered)

1. **Move the physics kernel to the MAC projection solver.** That solver is
   already validated on this repository's benchmarks — Poiseuille
   `Linf/u_max = 3.92e-3 / 1.74e-3 / 9.8e-4 / 4.3e-4` at `16/24/32/48` — and
   no-slip there is a ghost velocity inside the pressure Poisson, i.e. the
   constraint is *in* the solve rather than extrapolated after it. This removes
   defect (1) by construction.
2. Per patch: staggered velocity with Dirichlet data from the parent on all four
   sides, pressure with Neumann data from the parent's pressure gradient, solved
   with the existing all-Neumann DCT routine; the patch pressure level is set by
   the parent mean, which does not affect the correction. The cylinder is the
   existing solid penalty `chi`, already exercised by the piston and porous
   benchmarks.
3. Replace the one-pass coupling with flux-corrected reflux before any level
   count above two is claimed.
4. Then the acceptance run: `Lx=40D`, `Ly=10D`, `D=8` cells on level 0,
   `Re=100`, levels L1..L7 nested around the cylinder, wake probe `v(t)` →
   `St ≈ 0.165` (Williamson, Re=100), with a level-0-only control to show that
   refinement is what produces it. `Cd` needs a pressure reconstruction and is a
   later item.

## Reproducing the two failures

```python
# (1) channel: slip at the wall
import numpy as np
from tensorlbm.amr2d.grid import Block, Hierarchy
from tensorlbm.amr2d.flow import AMRFlow
from tensorlbm.amr2d.poisson import velocity_from_psi

ny, nx, dt, nu = 32, 16, 0.05, 2.0
hier = Hierarchy([Block(0, 0, 0, nx, ny)], dx0=1.0, domain=(0, 0, nx, ny))
flow = AMRFlow(hier, nu=nu, flux=float(ny + 1))
for _ in range(6000):
    flow.step(dt)
st = flow.levels[0]
ps = np.pad(st.psi, 1, mode="wrap")
ps[:1, :] = 0.0
ps[-1:, :] = flow.flux
u, v = velocity_from_psi(ps, 1.0)
print(u[:, 8].max(), u[0, 8], u[:, 8].sum())   # 1.245  0.419  32.88

# (2) Taylor-Green, periodic mode, levels = 1, 2, 4
# see the run() helper in the commit message body / docs history
```
