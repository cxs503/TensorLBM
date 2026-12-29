# Differentiable fast path (`differentiable_step_gemm`) — usage guide

Companion to the minimal runnable example
[`examples/theme_adapp_1229_2154_42_min_ad_example.py`](../../examples/theme_adapp_1229_2154_42_min_ad_example.py)
and its contract tests
[`tests/test_theme_adapp_1229_2154_42_min_ad_example.py`](../../tests/test_theme_adapp_1229_2154_42_min_ad_example.py).

## 1. What it is

`tensorlbm.gemm_step.differentiable_step_gemm` is the production differentiable
fast path: one autograd-clean D3Q19 LBM step in which the collision is written as
GEMMs (matrix products) instead of a chain of elementwise moment operations. It is a
drop-in for `tensorlbm.autograd_path.differentiable_step` with the same phase order:

```
collide -> soft NoDynamics mix -> periodic streaming -> walls -> inlet -> outlet -> probe -> soft bounce-back
```

Use it when you need a *gradient* of a flow quantity (drag-like functional, probe
momentum, macroscopic field) with respect to a model parameter (`tau`, relaxation
rates, fluid weight) or a geometry parameter, at a fraction of the activation
traffic of the eager chain. The eager chain remains available for cross-checking
(`autograd_path.differentiable_step` with an explicit `collide` callable).

## 2. Quickstart

From the repository root:

```bash
PYTHONPATH=src python3 examples/theme_adapp_1229_2154_42_min_ad_example.py --output /tmp/min_ad.json
```

The example runs a 10x10x10 D3Q19 float64 box with a hard solid sphere (136 solid
cells), 20 differentiable steps, and a learnable `tau`. The objective is the
x-momentum of the final probe field, `J = sum_q c_x[q] * probe[q]`. Exit code 0
means every predeclared gate passed:

| gate | value (measured) |
|---|---|
| loss finite | 15.072727035747006 |
| AD gradient dJ/dtau | -20.42605985520393 |
| AD vs centred FD, eps=1e-4 | relative error 1.4059407814097273e-08 |
| AD vs centred FD, eps=1e-5 | relative error 2.115008124347826e-10 |
| tolerance (both) | <= 1e-6 |
| negative control | |grad| > 1e-12 |

The JSON record (schema `tensorlbm.adapp.min-ad-example/v1`) carries the loss, the
AD and FD gradients, both FD step sizes, sha256 digests of the initial/final fields
and the final probe, and the wall time. The contract tests re-run the example
in-process and as a subprocess and pin all of the above.

## 3. API reference

```python
from tensorlbm.gemm_step import differentiable_step_gemm

f_new = differentiable_step_gemm(
    f,                      # (19, nz, ny, nx) populations, float32 or float64
    tau,                   # float or 0-dim tensor; finite, strictly > 0.5
    mask=None,             # boolean solid mask (hard solid, s = mask)
    *,
    collide=None,          # must be None: the collision is the GEMM
    return_probe=False,    # True -> returns (f_new, probe)
    inlet=None,            # InletSpec
    outlet=None,           # OutletSpec
    walls=None,            # WallSpec
    outlet_prev=None,      # previous outlet state (convective-outlet time recursion)
    soft=None,             # SoftGeometry (fluid_weight evaluated on every call)
    weight=None,           # fluid weight w(x) in [0, 1]; wins over `soft`
    band="auto",           # "auto" or a precomputed BandPlan of the same solid/grid
    form="split",          # "split" (default) or "packed"
    backward_precision="float64",
    collision="bgk",       # "bgk" | "mrt" | "cumulant"
    collision_rates=None,  # dict of relaxation rates for mrt/cumulant
)
```

Parameter notes:

* **`tau`** — a plain float is cached; a 0-dim tensor keeps its autograd
  connection, so `tau = torch.tensor(0.8, requires_grad=True)` makes the
  relaxation time a learnable parameter. Non-finite or `tau <= 0.5` raises
  `ValueError`.
* **Solid** — either a boolean `mask` (hard solid) or a fluid weight `weight`
  (soft solid, values in `[0, 1]`; a weight that requires grad keeps its
  gradient). With neither, the step is the plain periodic chain.
* **`form`** — `"split"` (default) keeps the backward activation memory at ten
  moments per cell; `"packed"` is the single-GEMM form of the forward executor.
  The two forms agree to ~1e-12 relative on small boxes (see
  `examples/theme_adapp_1229_1625_81_gemm_gradient.py`).
* **`collision`** — `"bgk"` is the GEMM path; `"mrt"` and `"cumulant"` route the
  collision to the fused MRT / cumulant kernels with the same streaming/wall
  phases. Gradient equivalence of the MRT/cumulant GEMM steps against the eager
  chain is pinned by `tests/test_ad_mrt_cumulant_gemm_m35967.py` and
  `tests/test_theme_adapp_1229_1635_90_mrt_cumulant_ad.py` (forward <= 1e-12,
  backward <= 1e-9, AD vs FD <= 1e-6).
* **`return_probe`** — the probe is the field after streaming/outlet and before
  the bounce-back; it is the natural place to read forces and momenta
  differentiably.

## 4. Building a differentiable objective

Three patterns cover most use cases:

1. **Probe momentum (drag-like)** — with `return_probe=True`:
   `J = (probe * c_x).sum()` where `c_x` is the x-component of the D3Q19 lattice
   velocities (`tensorlbm.d3q19.C[:, 0]`, reshaped to `(19, 1, 1, 1)`). This is
   the objective of the minimal example.
2. **Macroscopic field** — `rho, ux, uy, uz = macroscopic3d(f_final)` and then any
   smooth functional of the fields (e.g. mean kinetic energy).
3. **Force** — the band-restricted Ladd momentum-exchange force is available as
   `gemm_step.soft_force(probe, plan, c)` / `band_momentum(probe, plan)` for the
   soft-solid case.

Learnable parameters are 0-dim tensors (`tau`, entries of `collision_rates`) or
fields (`weight`). Keep the objective a single scalar; `torch.autograd.grad`
then gives the full gradient in one backward.

## 5. Gradient validation protocol

Every gradient claim in this repository must carry a cross-check. The protocol
used by the minimal example (and pinned by its tests):

1. **AD vs centred finite differences** at two predeclared step sizes
   (`eps = 1e-4` and `1e-5`): relative error `<= 1e-6` in float64.
2. **Negative control**: the AD gradient must be nonzero
   (`|g| > 1e-12`) so the gate cannot pass on a dead graph.
3. **Determinism**: the initial/final field sha256 digests must be stable across
   runs.
4. **Forward parity** (when comparing two implementations, e.g. GEMM vs eager or
   split vs packed): relative error `<= 1e-12` in float64.

Do not tune the tolerances to the run; they are predeclared in the test file.

## 6. Memory and time

* **Activation memory** — the backward of the GEMM step saves the ten moments per
  cell in `"split"` form; `"packed"` trades that for a single larger GEMM. For
  long rollouts, wrap steps in checkpointing:
  * per-step: `autograd_path.rollout(..., checkpoint=True)` (flat memory, replays
    every step in the backward);
  * segment: `examples/theme-adapp-1229-1538-45_ckpt_segment.py` wraps K steps in
    one checkpoint call — peak memory `O(K)`, replay cost `(n/K - 1) * K` extra
    forward steps, gradient-consistent with the plain graph to 1e-6 relative.
* **Mixed precision** — `backward_precision` selects the GEMM precision of the
  backward; the mixed-precision VJP wrapper overhead study
  (`docs/theme-adapp-1229-1651-08_mixed_vjp/report.md`) measured an 8.09% total
  wall-time reduction of the optimized FP32-VJP wrapper over the legacy wrapper
  with bitwise-identical forward and gradient, and found the optimized wrapper
  still 12.5% slower than raw FP64 on the CPU runner — treat FP32 VJP as an
  overhead-reduction tool, not a speedup, on CPU workloads.
* **Where it runs** — the example and tests run on any torch installation (CPU
  runner or the accelerator); no site-specific code is involved.

## 7. What is not covered here

* Distributed (multi-rank) differentiable rollouts: see
  `docs/suboff_ad_shard_dist.md` and `examples/suboff_ad_shard_dist.py`.
* Full-scale SUBOFF shape-optimisation loops: `examples/suboff_shape_opt.py`
  (container micro-loop) and `docs/evidence/ad_opt120/` (L=120 loop evidence).
* Mixed-precision (split-BF16) AD: `examples/suboff_mixed_ad.py` and
  `docs/gemm_sme_bf16.md`.
