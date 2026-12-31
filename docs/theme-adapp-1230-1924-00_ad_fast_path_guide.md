# Differentiable SUBOFF fast path — usage guide

This guide is the minimal onboarding for the differentiable bare-hull drag chain in
`tensorlbm.suboff_ad`.  It shows how to (1) run the chain, (2) read the drag
coefficient and its exact shape gradient, and (3) cross-validate that gradient
against a central finite difference.  Everything here runs on a CPU runner; no
accelerator is required for the minimal case.

The chain differentiates the *simulated* drag, so `d(Cd)/d(shape parameter)` is the
exact derivative of the quantity a shape-optimisation loop would follow.  It is the
lowest reproducible unit for the SUBOFF geometric-optimisation confirmation run.

## What the fast path is

The production SUBOFF grid is built by `SuboffGrid.big(L)` (`nx = 6 L`,
`ny = nz = 2.1 L`, hull centred at `cx = 2 L`).  The differentiable chain is:

```
DiffParams (7 zero-dim leaf tensors)
    -> hull SDF (ft, negative inside) -> / ft_per_lu
    -> sigmoid(phi / epsilon), saturated beyond |phi / epsilon| = 30   -> w (nz, ny, nx)
    -> f0 = w feq(u_in) + (1 - w) feq(0)                                ("rest" initial field)
    -> rollout(step_fn=differentiable_step_gemm, step_kwargs={"weight": w})
    -> obstacle_force(probe, 1 - w) per step -> window mean
    -> Cd = fx / (0.5 rho0 u_in^2 pi D L),  D = 2 r_over_l L
```

With `solver="gemm"` the fluid weight is evaluated **once** per rollout and shared by
every step (the eager chain re-evaluates the SDF on every step).  The weight stays
graph-connected, so the shape gradient is exact, while the SDF graph is built once
instead of once per step.

## The four public objects

| Object | Role |
|---|---|
| `SuboffAdConfig` | One differentiable run: `L`, `n_steps`, `re`, `u_in`, `rho0`, `epsilon`, `solver` (`"gemm"`/`"eager"`), `form` (`"split"`/`"packed"`), `weight_mode` (`"sdf"`/`"field"`), `checkpoint`, `wall_method`, `device`, `dtype`, `backward_precision`, `mults`. |
| `SuboffAdGeometry` | The bare hull as the soft solid.  Holds `params` (the 7 differentiable shape multipliers) and `fluid_weight(...)` (the graph-connected weight map). |
| `suboff_bare_hull_rollout(geom, cfg)` | Rolls the hull and returns `SuboffAdResult(f, probes, weight, r_over_l)`. |
| `suboff_drag_loss(run, cfg)` | Window-mean drag coefficient of the rollout (graph-connected). |

### `SuboffAdConfig` fields (defaults)

| Field | Default | Meaning |
|---|---|---|
| `L` | `60.0` | Hull length in lattice units (grid is `6 L` long). |
| `n_steps` | `1000` | Rollout length. |
| `re` | `1000.0` | Reynolds number; `tau = 0.5 + 3 u_in L / re`. |
| `u_in` | `0.06` | Inlet speed (lattice units). |
| `rho0` | `1.0` | Rest density. |
| `epsilon` | `0.5` | SDF temperature in lattice units. |
| `init` | `"rest"` | `"rest"` (solid interior at rest) or `"uniform"`. |
| `solver` | `"gemm"` | `"gemm"` (GEMM-form step) or `"eager"` (production step). |
| `form` | `"split"` | Collision form: `"split"` or `"packed"`. |
| `weight_mode` | `"sdf"` | `"sdf"` (weight graph-connected to params) or `"field"` (detached leaf; backward returns `d(loss)/d(w)`). |
| `checkpoint` | `True` | Time-for-memory checkpointing of the rollout. |
| `wall_method` | `"free-slip"` | `"periodic"`, `"free-slip"` or `"freestream"`. |
| `device` | `"cuda"` | Torch device string (`"cpu"` for the CPU runner). |
| `dtype` | `"float32"` | Forward dtype. |
| `backward_precision` | `"float64"` | Reverse-pass precision (`"float64"`/`"float32"`/`"bfloat16"`); mixed backward requires an FP64 GEMM forward. |
| `mults` | `{}` | Shape-multiplier overrides (each becomes a zero-dim leaf with `requires_grad=True`). |

### `SuboffAdGeometry` weight dtype

The float32 weight map has a known pathology at the stern tip (a spurious float32
derivative that corrupts the length-parameter gradient).  `SuboffAdGeometry`
therefore evaluates the SDF -> sigmoid map **and its backward** in float64 by default
(`weight_dtype="float64"`) and hands a float32 weight of *bit-identical forward value*
to the solver: the float32 map is what the forward pass sees, the float64 map is what
the backward pass differentiates.  `weight_dtype=None` restores the single-precision
map (legacy behaviour).

## Minimal runnable example

The smallest self-contained entry point is
`examples/theme-adapp-1230-1924-00_minimal_ad.py`.  It runs on a CPU runner, rolls a
small hull for a few steps, differentiates `Cd` with respect to `l_over_d_mult`, and
cross-validates the AD gradient against a central finite difference.  Run from the
repository root:

```bash
PYTHONPATH=src python examples/theme-adapp-1230-1924-00_minimal_ad.py \
    --out docs/evidence/ad_fast_path_minimal/theme-adapp-1230-1924-00_minimal_ad.json
```

On a CPU runner the minimal case (L=12, 6 steps, float64) takes about 10 s
(3 rollouts: one AD with backward, two forward-only for the finite difference).
The script prints a JSON record and exits 0 when the AD vs FD relative error is below
the pre-declared threshold (`--rel-err-max`, default `1e-4`), 1 otherwise.

### The five-line core

```python
from tensorlbm.suboff_ad import (
    SuboffAdConfig, SuboffAdGeometry, suboff_bare_hull_rollout, suboff_drag_loss)

cfg  = SuboffAdConfig(L=12, n_steps=6, device="cpu", dtype="float64")
geom = SuboffAdGeometry(cfg.grid, cfg.mults, device=cfg.device, dtype=cfg.dt)
run  = suboff_bare_hull_rollout(geom, cfg)
loss = suboff_drag_loss(run, cfg)
loss.backward()                       # gradients now on geom.params.*
cd   = loss.detach().item()
g    = geom.params.l_over_d_mult.grad.detach().item()
```

## Gradient criterion (AD vs FD)

A gradient claim is only useful if it is checked.  The minimal example cross-validates
the AD gradient against a central finite difference:

```
fd_grad = (Cd(x0 + h) - Cd(x0 - h)) / (2 h),   h = 1e-3
rel_err = |ad_grad - fd_grad| / max(|ad_grad|, 1e-30)
```

The pre-declared acceptance threshold is `rel_err < 1e-4`.  For the minimal case the
measured value is `1.44e-6`, well inside the threshold.  The threshold is fixed before
the run and is not tuned after seeing the result.  This is the same criterion the
SUBOFF geometric-optimisation confirmation run uses to trust a shape gradient before
following it.

## Scaling up

- **Larger hull / more steps**: raise `L` and `n_steps` in `SuboffAdConfig`.  The grid
  grows as `6 L x 2.1 L x 2.1 L`, so memory and wall time grow with `L^3`; use
  `checkpoint=True` (the default) to trade time for memory on the reverse pass.
- **Accelerator**: set `device="cuda"` and `dtype="float32"` (the production dtype).
  The same code runs unchanged on the GPU or the accelerator; only the device string
  and dtype change.
- **Mixed-precision reverse**: set `backward_precision="bfloat16"` (requires an FP64
  GEMM forward) to reduce reverse-pass cost; see the mixed-precision example for the
  error bound.
- **Sensitivity over all 7 parameters**: call `loss.backward()` once and read
  `geom.params.<name>.grad` for each of the 7 multipliers; the minimal example
  differentiates one (`l_over_d_mult`) to stay small.

## Files

| File | Role |
|---|---|
| `examples/theme-adapp-1230-1924-00_minimal_ad.py` | Minimal runnable example (CPU, AD vs FD self-check, JSON evidence). |
| `docs/evidence/ad_fast_path_minimal/theme-adapp-1230-1924-00_minimal_ad.json` | Measured evidence record of the minimal case. |
| `tests/test_theme-adapp-1230-1924-00_minimal_ad.py` | Pytest gate: example runs, JSON schema complete, AD vs FD below threshold. |

The [minimal AD benchmark](../benchmarks/ad_fast_path_minimal/benchmark_case.json)
indexes the historical results and a [native CPU replay](../benchmarks/ad_fast_path_minimal/replays/2026-12-31-native-cpu.json).
The replay checks the six-step `l_over_d_mult` sensitivity against the
existing central-difference threshold.
