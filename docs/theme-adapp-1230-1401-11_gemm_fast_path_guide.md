# The differentiable GEMM fast path (usage guide)

TensorLBM ships the SUBOFF bare-hull drag in **two differentiable solver paths** with
deliberately different jobs. This guide covers the *fast* one and points to the minimal
runnable example that verifies it.

| | eager reference path | **GEMM fast path** |
|---|---|---|
| step | `tensorlbm.autograd_path.differentiable_step` | `tensorlbm.gemm_step.differentiable_step_gemm` |
| kernels | ~45 elementwise / shift passes over the `(19, nz, ny, nx)` populations | two small GEMMs (collision as a moment matrix product) + the genuinely elementwise passes |
| memory traffic | ~3.4 kB moved per cell per step (traffic-bound on every device) | ~0.4 kB per cell for the collision (GEMM re-association) |
| autograd | differentiable end to end | differentiable end to end (backward is one pass per phase, never a clone of the whole gradient) |
| role | teaching / verification reference | **production differentiable path** (SUBOFF shape optimisation, inverse problems) |
| numerical difference | reference | floating-point re-association only: ~1e-7 relative per step vs the eager chain |

Use the **GEMM fast path** whenever you need a *differentiable* SUBOFF rollout at
production scale (it is what `tensorlbm.suboff_ad` uses by default, `solver="gemm"`).
Use the **eager path** when you need the reference implementation for cross-checking
(`solver="eager"`). The two agree to floating-point re-association (see
`tests/test_suboff_ad.py::test_gemm_rollout_matches_eager_rollout`).

## The chain (what is differentiable)

`tensorlbm.suboff_ad` bridges the CAD parameters to the autograd-clean GEMM step:

```
DiffParams (7 zero-dim leaf tensors, requires_grad=True)
  -> suboff_component_sdfs()["hull"]  (analytic SDF, negative inside)
  -> sigmoid(phi / epsilon), saturated beyond |phi/epsilon| = 30   ->  w  (nz, ny, nx)
  -> f0 = w feq(u_in) + (1 - w) feq(0)          ("rest" initial field)
  -> rollout(step_fn=differentiable_step_gemm, weight=w)   [checkpointed by default]
  -> obstacle_force(probe, 1 - w) per step -> window mean
  -> Cd = fx / (0.5 rho0 u_in^2 pi D L),  D = 2 r_over_l L
```

Every stage is graph-connected, so `d(Cd)/d(shape parameter)` is the **exact** derivative
of the *simulated* drag. The fluid weight is evaluated **once** per rollout and shared by
every step (the eager chain re-evaluates the SDF per step); the weight stays
graph-connected, so the shape gradient is exact while the SDF graph is built once.

### Weight dtype (a real trap, read before trusting length gradients)

The SDF -> sigmoid map and its backward run in `weight_dtype` (default `float64`) even
when the solver runs in `float32`: the forward value handed to the solver is
bit-identical to the single-precision map, but the parameter-side reduction runs in
double precision. In plain `float32` the stern-tip tail-profile argument rounds to
exactly 0, `clamp(min=0)` lets the gradient through at 0, and the softened square root
carries a spurious derivative of ~5e5 there, so the **length-parameter** gradients
(`l_over_d_mult`, `nose_len_mult`, `stern_len_mult`) can deviate from the `float64`
values by up to ~24%. `SuboffAdGeometry(weight_dtype="float64")` (the default) removes
this; `weight_dtype=None` restores the legacy single-precision map.

## API

```python
from tensorlbm.suboff_ad import (
    SuboffAdConfig, SuboffAdGeometry, suboff_bare_hull_rollout, suboff_drag_loss)

cfg = SuboffAdConfig(L=12, n_steps=20, re=1000.0, u_in=0.06,
                     device="cpu", dtype="float64")   # solver="gemm", form="split",
                                                       # checkpoint=True, init="rest"
geom = SuboffAdGeometry(cfg.grid, cfg.mults, device=cfg.device, dtype=torch.float64)
# override any hull parameter (becomes a 0-dim leaf, requires_grad=True):
#   SuboffAdGeometry(cfg.grid, {"r_over_l": 1.0, "l_over_d_mult": 1.05}, ...)

run = suboff_bare_hull_rollout(geom, cfg)
suboff_drag_loss(run, cfg).backward()      # gradients reach geom.params.*
g = float(geom.params.r_over_l.grad)
```

`SuboffAdConfig` fields (defaults in parentheses): `L` (60), `n_steps` (1000), `re` (1000),
`u_in` (0.06), `rho0` (1.0), `epsilon` (0.5, SDF temperature in lattice units),
`probe_start` (0), `init` (`"rest"`), `solver` (`"gemm"` | `"eager"`), `form`
(`"split"` | `"packed"`), `weight_mode` (`"sdf"` | `"field"`), `checkpoint` (True),
`wall_method` (`"free-slip"`), `device`, `dtype`, `mults` ({}), `backward_precision`
(`"float64"`).

Boundary closures come from `tensorlbm.autograd_path` (`InletSpec` / `OutletSpec` /
`WallSpec`); the SUBOFF bare-hull default is a free-slip box with an equilibrium inlet
and a copy outlet. `weight_mode="field"` detaches the weight into a leaf so the backward
returns the sensitivity field `d(loss)/d(w)` for an outer SDF push.

## Checkpointing (memory vs time)

`checkpoint=True` (the default) wraps each step in
`torch.utils.checkpoint(use_reentrant=False)`: gradients are bit-identical to the plain
rollout (`tests/test_suboff_ad.py::test_checkpointed_rollout_matches_plain`) at a near-flat
activation-memory cost. For long rollouts (hundreds of steps) this is the difference
between fitting in memory and not; the non-cubic-grid disk/peak accounting of the
checkpointed path is covered separately.

## Minimal runnable example (verified)

`examples/theme-adapp-1230-1401-11_min_gemm_ad_example.py` is the smallest end-to-end
demonstration: it rolls the `L=12` hull for 20 steps in FP64 on the CPU runner,
differentiates `Cd` w.r.t. `r_over_l` and `l_over_d_mult`, and cross-checks each AD
gradient against a central finite difference with a predeclared tolerance. Run it from
the repository root:

```
PYTHONPATH=src python3 examples/theme-adapp-1230-1401-11_min_gemm_ad_example.py --check
```

Exit code 0 = all gates pass; 1 = a gate failed (fail-closed). It writes
`docs/theme-adapp-1230-1401-11/results.json` (the single source of truth for the numbers
below).

## Measured gradient correctness (injected from `results.json`, zero hand-copied)

Case: SUBOFF bare hull, `L=12`, `20` steps, `float64`, `cpu` runner,
grid `25 x 25 x 72`, `tau=0.50216`, `Re=1000`,
`u_in=0.06`, solver=`gemm` (form=`split`), `checkpoint=true`,
`init=rest`, walls=`free-slip`. Base drag `Cd(1.0) = 20.4585037`.

Central finite difference, gated step `h=0.0001` (predeclared tolerance
`|AD-FD|/|FD| <= 0.0001`); the `h=0.001` column is reported to show the
`O(h^2)` convergence of the FD method (the residual is the FD's own error, not a fit):

| parameter | AD grad | FD grad (h=0.0001) | rel err (gated) | FD grad (h=0.001) | rel err (reported) | gate |
|---|---|---|---|---|---|---|
| `r_over_l` | 9.1847685 | 9.18477162 | 3.387e-07 | 9.18593564 | 1.271e-04 | PASS |
| `l_over_d_mult` | -28.6875478 | -28.6875485 | 2.570e-08 | -28.6877506 | 7.070e-06 | PASS |

Both gated hull parameters pass. The `h=0.001` relative errors
(1.27e-04 / 7.07e-06)
are ~300x the gated-step residuals, the signature of second-order central differences
converging on the exact AD derivative.

> Harness note (a real trap, kept for the next reader): the central difference must hold
> **every other gated parameter at its base value (1.0)**. The mother-geometry default of
> `r_over_l` is `0.0583`, so a harness that leaves it unset evaluates the FD at a 17x
> smaller-radius hull than the AD base point and reports a spurious factor-5 disagreement
> for `l_over_d_mult`. The example's `cd_at` pins all gated parameters to 1.0.

## Scope and limits

* This is a **software-derivative** verification (AD vs FD of the discrete loss), not a
  continuum-accuracy or performance validation. The `L=12` / 20-step case is a
  micro-scale smoke of the differentiable path; production shape-optimisation runs use
  larger `L` and longer rollouts (see `examples/suboff_ad_big.py`).
* The drag at 20 steps is still developing (not stationary); the gradient is of the
  *window-mean* drag over the rollout, which is the quantity an optimiser would use.
* Hardware is referred to by role only (the CPU runner / the GPU / the accelerator);
  no site, vendor, node, or model identifiers appear in this guide or the example.
