# Float32 autodiff of the SUBOFF shape parameters: length-parameter gradient deviation from finite differences (ADW32-1)

## 1. Symptom

`tensorlbm.suboff_ad` differentiates the drag coefficient of the SUBOFF bare hull with respect to
the seven CAD shape parameters through `SuboffAdGeometry` (`sdf -> sigmoid(phi / epsilon) -> w ->
rollout -> obstacle_force(1 - w)`).  In the float32 production path the autodiff gradient of the
length parameters disagreed with both the float32 central difference of the same model and the
float64 autodiff gradient, while the radius parameter was unaffected:

* float32 autodiff returned exact binary fractions (`l_over_d_mult` = -11.75, -13.0, -5.125,
  -3.234375 for different lengths and solvers) where float64 returned -12.5713 (L = 12),
  -5.2106 (L = 40), -3.2476 (L = 60), -5.1526 (L = 120) (first report; its step counts differ
  from the runs below);
* the deviation was 0.4 %-18 % and grew for shorter averaging windows;
* the float32 central difference (relative step 1e-2 and 1e-3) agreed with the float64 autodiff
  gradient to 0.005 %-0.3 %;
* the float32 weight field itself was fine: `|w32 - w64| <= 1.1e-7`.

Reproduced on the current main (4 or 10 steps, rest initial field): `l_over_d_mult` deviates by
3.4 % (eager) / 6.5 % (gemm) at L = 12, 0.76 % / 1.64 % at L = 40 and 1.64 % / 0.87 % at L = 60;
`stern_len_mult` by 21 % / 23 % at L = 12, 0.56 % / 0.16 % at L = 40 and 0.41 % / 0.14 % at L = 60.

## 2. Judgement experiments

Each experiment changes one thing; `chainXX upYY` means "weight map and its backward in dtype XX,
`d(loss)/d(w)` taken from the dtype YY rollout".  Evidence: `docs/evidence/adw32/mechanism_L12.json`
(eager) and `mechanism_L12_gemm.json` (gemm), produced by
`benchmarks/suboff_ad_fp32_gradient_probe.py mechanism`.

| hypothesis | experiment | outcome |
| --- | --- | --- |
| H0 dtype-conditional code path | static scan of `suboff_ad.py` and the SDF path of `diff_voxelize.py` for `detach()`, `.item()`, `no_grad`, numpy fallbacks and dtype branches | none in the `params -> sdf -> sigmoid -> w` path (`straight_through_mask` uses `detach()` but is not used here) |
| H1 float32 saturation cut-off | contribution of the cells that are soft in float64 but exactly 0/1 in float32 (19 056 cells at L = 12) | -2.4e-4 of -12.5713 (1.9e-5 relative): excluded |
| H2 bow/stern cancellation of the reduction | partial sums over the upstream and the downstream half of the hull | both halves have the same sign, cancellation factor 1.000: excluded in this form |
| H3 float32 rounding flips a `where` / `clamp` branch | segment masks (bow / mid / taper / tail) in both dtypes; forward-mode per-cell tangents `dw/dp` in both dtypes | no segment-mask flip, but 32 cells on the stern-tip plane carry a spurious float32 tangent (table below): **confirmed** |
| H4 float32 upstream field `d(loss)/d(w)` | float32 against float64 field-mode rollout; `chain64 up32` against float64 | relative L2 difference 8e-7 (eager) / 1.2e-6 (gemm); `chain64 up32` reproduces float64 to 2.5e-7: excluded |

Precision bisection (L = 12, 4 steps; "vs AD64" is the relative deviation from the float64
autodiff gradient):

<!-- BEGIN table:bisection -->
| solver | parameter | chain32 up32 (= AD32) | chain32 up64 | chain64 up32 | chain64 up64 (= AD64) | AD32 vs AD64 | chain32 up64 vs AD64 | chain64 up32 vs AD64 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| eager | r_over_l | 173.452 | 173.452 | 173.452 | 173.452 | 0.000146% | 0.000111% | 3.6e-05% |
| eager | l_over_d_mult | -11.25 | -11.75 | -12.5713 | -12.5713 | 10.5% | 6.53% | 2.52e-05% |
| eager | nose_len_mult | -0.474732 | -0.474732 | -0.474732 | -0.474732 | 7.1e-06% | 7.1e-06% | 9.93e-06% |
| eager | stern_len_mult | -1.52696 | -1.51719 | -1.23399 | -1.23399 | 23.7% | 23% | 6.06e-05% |
| gemm | r_over_l | 173.452 | 173.452 | 173.452 | 173.452 | 0.000172% | 0.000111% | 6.28e-05% |
| gemm | l_over_d_mult | -11.75 | -11.75 | -12.5713 | -12.5713 | 6.53% | 6.53% | 4.78e-05% |
| gemm | nose_len_mult | -0.474731 | -0.474732 | -0.474731 | -0.474732 | 9.96e-05% | 7.1e-06% | 0.00012% |
| gemm | stern_len_mult | -1.51719 | -1.51719 | -1.23399 | -1.23399 | 23% | 23% | 2.51e-06% |
<!-- END table:bisection -->

Reading: the float32 *chain* (map backward and reduction onto the parameters) is what is wrong --
with the float64 upstream field it still returns -11.75 / -1.5172, with the float64 chain the
float32 upstream field returns the float64 answer.

Per-bin contribution to the gradient (the float32 chain loses terms inside the soft band, not at
its edge):

<!-- BEGIN table:bins_stern -->
Parameter `stern_len_mult`, solver eager, L=12, 4 steps.

| phi/eps bin | cells | soft FP32 | soft FP64 | chain32 up32 | chain64 up64 | chain64 up32 | FP32 - FP64 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [0, 1) | 44 | 44 | 44 | 0.00465292 | 0.00465271 | 0.00465312 | 2.107e-07 |
| [1, 2) | 76 | 76 | 76 | -0.0907638 | -0.00531486 | -0.00531487 | -0.0854489 |
| [2, 4) | 196 | 196 | 196 | -1.06399 | -0.954128 | -0.954128 | -0.109862 |
| [4, 8) | 884 | 884 | 884 | -0.340611 | -0.267369 | -0.267369 | -0.0732427 |
| [8, 16.6) | 5480 | 5480 | 5480 | -0.0143497 | -0.0118266 | -0.0118266 | -0.0025231 |
| [16.6, 30) | 19056 | 0 | 19056 | -0 | -3.179e-06 | -3.179e-06 | 3.179e-06 |
| [30, inf) | 19264 | 0 | 0 | -0 | -0 | -0 | 0 |
<!-- END table:bins_stern -->

Forward-mode per-cell tangents of the plain map (`torch.func.jvp`, same parameter values):

<!-- BEGIN table:tangent -->
| parameter | cells with abs diff > 1e-3 | x columns | max abs diff | sum abs diff | sum dw32 | sum dw64 |
| --- | --- | --- | --- | --- | --- | --- |
| l_over_d_mult | 32 | 30 | 0.0789913 | 0.546046 | 33.7139 | 34.2594 |
| nose_len_mult | 0 |  | 1.746e-08 | 5.019e-06 | 1.33479 | 1.33479 |
| stern_len_mult | 32 | 30 | 0.0765228 | 0.528471 | 4.00908 | 3.48062 |

Stern-tip argument `val = 1 - (3.2 x_ft - 44.733333)^2` at the tip plane x = 30: FP32 val = 0 (sqrt derivative 5.000e+05, d val/dx = -6.4); FP64 val = -2.800e-06 (sqrt derivative 5.000e+05). Reverse pass of the plain map (upstream g = 1): largest intermediate gradient FP32 1.184e+06 (sum |g| 1.383e+07), FP64 87468.3 (sum |g| 9.518e+05).

<!-- END table:tangent -->

## 3. Root cause

The stern cap of the hull profile is `r_tail = sqrt(clamp(val, min=0) + eps) * 0.1175` with
`val = 1 - (3.2 x_ft - 44.733333)^2` and the softening `eps = 1e-12`, i.e. the derivative of the
square root at the tip is `1 / (2 sqrt(eps)) = 5e5`.  In exact arithmetic `val` is slightly
negative at the stern tip plane, so `clamp` blocks the gradient and the tip cells contribute
nothing.  In float32 the argument rounds to exactly `0.0`, and `clamp(min=0)` passes the gradient
at exactly 0, so the 32 cells of the tip plane receive a spurious derivative of 5e5 x 6.4 x
(chain) ~ 0.08 each.  The weight value is unaffected (sqrt(eps) = 1e-6), which is why the forward
fields agree to 1e-7 and the finite difference never sees the kink.

Two consequences:

1. the spurious tip tangents sum to 0.55 (`l_over_d_mult`) and 0.53 (`stern_len_mult`), i.e. 1.6 %
   and 15 % of `d(sum w)/d(parameter)`; weighted with the upstream field `d(loss)/d(w)` they give
   the observed 3.4 %-6.5 % and 21 %-23 % deviations of the loss gradient;
2. the same tip cells push the intermediate gradients of the float32 reverse pass to 1.2e6
   (sum |g| 1.4e7 against 8.7e4 / 9.5e5 in float64).  The reduction onto the leaf then adds
   partial sums of ~1e5 with a quantum of 2^-7, which is why the float32 results are exact
   multiples of 2^-7 (-11.75, -13.0, -5.125, -3.234375) and why the answer depends on the
   accumulation order (eager rollout -13.0, gemm rollout -11.75, single-map vjp -11.25).

The finite difference of the float32 model does not show the deviation because a step of 1e-2 or
1e-3 moves the rounding-induced kink away from the evaluation point; the float64 map is the
smooth function the finite difference samples.

## 4. Fix

`SuboffAdGeometry` evaluates the SDF -> sigmoid map **and its backward** in float64 by default
(`weight_dtype="float64"`) and hands the solver a float32 weight whose forward value is bit
identical to the float32 map:

```python
w_lo = suboff_fluid_weight(grid, params, eps, dtype=float32)          # no_grad, unchanged value
w_hi = suboff_fluid_weight(grid, params.to(float64), eps, dtype=float64)
w = w_lo + (w_hi - w_hi.detach()).to(float32)                          # straight-through
```

`d(loss)/d(w)` arrives in float32, is up-cast at the `.to(float32)` node, and the sigmoid
derivative, the whole SDF backward and the reduction onto the parameters run in float64.  The
parameter leaves keep their dtype (float32 request -> float32 leaves and float32 `.grad`).
`weight_dtype=None` restores the single-precision map (legacy behaviour) and is the positive
control of the regression test.  Only `src/tensorlbm/suboff_ad.py` changed.

Cost: one extra float64 map (forward and backward) per weight evaluation.  With `solver="gemm"`
the weight is evaluated once per rollout, so the overhead is a one-off (+24 % of a four-step run at
L = 12, +16 % of a ten-step run at L = 40, +24 % at L = 60); with `solver="eager"` and
`weight_mode="sdf"` the chain re-evaluates the map every step, so the overhead does not amortise
(+49 % at L = 12 with 4 steps, +55 % at L = 40 and +58 % at L = 60 with 10 steps on a shared node).
The float64 map graph also doubles the per-step map memory of the eager chain.

## 5. Before / after

Container, L = 12, 4 steps, `init="rest"` (`repro_L12.json`, `verify_L12.json`):

<!-- BEGIN table:repro -->
| solver | parameter | AD32 legacy | AD32 fixed | AD64 | FD32 h=1e-2 | FD32 h=1e-3 | AD32 legacy vs AD64 | AD32 fixed vs AD64 | AD32 fixed vs FD32 h=1e-2 | AD32 fixed vs FD32 h=1e-3 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| eager | r_over_l | 173.452 | 173.452 | 173.452 | -272.259 | -272.161 | 0.000128% | 4.9e-05% | 164% | 164% |
| eager | l_over_d_mult | -13 | -12.5713 | -12.5713 | -12.5679 | -12.5542 | 3.41% | 2.76e-05% | 0.0271% | 0.137% |
| eager | nose_len_mult | -0.474732 | -0.474732 | -0.474732 | -0.474262 | -0.477791 | 1.34e-05% | 5.45e-06% | 0.099% | 0.64% |
| eager | stern_len_mult | -1.49789 | -1.23399 | -1.23399 | -1.23405 | -1.23405 | 21.4% | 4.89e-05% | 0.00537% | 0.00537% |
| gemm | r_over_l | 173.452 | 173.452 | 173.452 | -272.257 | -272.193 | 0.000172% | 6.66e-05% | 164% | 164% |
| gemm | l_over_d_mult | -11.75 | -12.5713 | -12.5713 | -12.5677 | -12.5532 | 6.53% | 5.04e-05% | 0.0286% | 0.144% |
| gemm | nose_len_mult | -0.474731 | -0.474731 | -0.474732 | -0.474548 | -0.475883 | 9.96e-05% | 0.000125% | 0.0386% | 0.242% |
| gemm | stern_len_mult | -1.51719 | -1.23399 | -1.23399 | -1.23425 | -1.23692 | 23% | 6.4e-07% | 0.0208% | 0.237% |

`r_over_l`: the finite difference of `Cd` contains the `-Cd / r_over_l` term of the normalisation, which is outside the autograd graph (section 7); the gradient of the raw force agrees with its finite difference to 1.5e-4 (L = 12).

Weight census at L=12 (cells = 45000): soft band 0<w<1 FP32 6680 / FP64 25736; soft in FP64 but exactly saturated in FP32 19056; max |w32-w64| = 1.090e-07.

<!-- END table:repro -->

Remote verification (one 608-core Armv9 CPU node with 16 NUMA domains, SVE-512 and SME matrix
units; 37 threads pinned to one NUMA domain, gradient checkpointing; `remote_L*.json`).  A single
domain holds about 32 GB, so the L = 40 gemm case ran with memory bound to that domain and the
other cases with memory interleaved over all domains (legacy and fixed map are timed back to back
in the same process, so the overhead column is unaffected by the policy):

<!-- BEGIN table:remote -->
| L | steps | solver | parameter | AD32 legacy | AD32 fixed | AD64 | FD32 h=1e-2 | FD32 h=1e-3 | legacy vs AD64 | fixed vs AD64 | fixed vs FD32 h=1e-2 | fixed vs FD32 h=1e-3 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 40 | 10 | gemm | r_over_l | 105.423 | 105.423 | 105.423 | -37.4617 | -37.4323 | 0.000332% | 9.28e-05% | 381% | 382% |
| 40 | 10 | gemm | l_over_d_mult | -5.125 | -5.21055 | -5.21056 | -5.20973 | -5.20754 | 1.64% | 0.000108% | 0.0157% | 0.0578% |
| 40 | 10 | gemm | nose_len_mult | -0.358781 | -0.358782 | -0.358782 | -0.358963 | -0.356674 | 0.000419% | 0.000128% | 0.0505% | 0.591% |
| 40 | 10 | gemm | stern_len_mult | -0.784243 | -0.78547 | -0.785469 | -0.785875 | -0.787258 | 0.156% | 5.14e-05% | 0.0516% | 0.227% |
| 40 | 10 | eager | r_over_l | 105.423 | 105.423 | 105.423 | -37.4584 | -37.465 | 0.000389% | 0.000114% | 381% | 381% |
| 40 | 10 | eager | l_over_d_mult | -5.25 | -5.21055 | -5.21056 | -5.20988 | -5.20849 | 0.757% | 9.92e-05% | 0.013% | 0.0395% |
| 40 | 10 | eager | nose_len_mult | -0.358781 | -0.358782 | -0.358782 | -0.358915 | -0.354767 | 0.000377% | 6.15e-05% | 0.0372% | 1.13% |
| 40 | 10 | eager | stern_len_mult | -0.781076 | -0.785469 | -0.785469 | -0.785828 | -0.785828 | 0.559% | 6.25e-05% | 0.0456% | 0.0456% |
| 60 | 10 | gemm | r_over_l | 103.554 | 103.554 | 103.554 | -22.595 | -22.7005 | 0.000464% | 4.45e-05% | 558% | 556% |
| 60 | 10 | gemm | l_over_d_mult | -4.9375 | -4.98079 | -4.98079 | -4.98075 | -4.97985 | 0.869% | 6.29e-05% | 0.000699% | 0.0189% |
| 60 | 10 | gemm | nose_len_mult | -0.359979 | -0.35998 | -0.359981 | -0.359964 | -0.358582 | 0.000342% | 8.54e-05% | 0.00444% | 0.39% |
| 60 | 10 | gemm | stern_len_mult | -0.785233 | -0.786364 | -0.786363 | -0.786757 | -0.785351 | 0.144% | 9.95e-05% | 0.05% | 0.129% |
| 60 | 10 | eager | r_over_l | 103.554 | 103.554 | 103.554 | -22.5926 | n/a | 0.000391% | 7.67e-06% | 558% | n/a |
| 60 | 10 | eager | l_over_d_mult | -5.0625 | -4.98079 | -4.98079 | -4.98052 | n/a | 1.64% | 3.41e-05% | 0.00551% | n/a |
| 60 | 10 | eager | nose_len_mult | -0.35998 | -0.35998 | -0.359981 | -0.360203 | n/a | 0.000301% | 5.23e-05% | 0.0617% | n/a |
| 60 | 10 | eager | stern_len_mult | -0.783176 | -0.786363 | -0.786363 | -0.786805 | n/a | 0.405% | 1.42e-05% | 0.0562% | n/a |

| L | steps | solver | AD run s legacy | AD run s fixed | overhead | max rel fx history diff | max rel AD64 fixed vs legacy |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 40 | 10 | gemm | 2.57 | 2.992 | 16.4% | 0 | 0 |
| 40 | 10 | eager | 23.74 | 36.82 | 55.1% | 0 | 0 |
| 60 | 10 | gemm | 11.56 | 14.29 | 23.6% | 0 | 0 |
| 60 | 10 | eager | 73.48 | 116.2 | 58.1% | 0 | 0 |
<!-- END table:remote -->

AD run time (forward + backward of the whole rollout, best of the repeats) and invariance checks:

<!-- BEGIN table:timing -->
| machine | L | steps | solver | AD run s legacy | AD run s fixed | overhead | max rel fx history diff | max rel AD64 fixed vs legacy |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| container, 4 threads | 12 | 4 | eager | 0.7505 | 1.12 | 49.2% | 0 | 0 |
| container, 4 threads | 12 | 4 | gemm | 0.2955 | 0.3673 | 24.3% | 0 | 0 |
<!-- END table:timing -->

## 6. Reproduction

```bash
# container / CPU: L=12, 4 steps (about 15 s per subcommand on 4 threads)
TORCH_DEVICE_BACKEND_AUTOLOAD=0 PYTHONPATH=$PWD/src OMP_NUM_THREADS=4 \
  python benchmarks/suboff_ad_fp32_gradient_probe.py repro    --L 12 --steps 4 --solvers eager gemm \
  --out docs/evidence/adw32/repro_L12.json
TORCH_DEVICE_BACKEND_AUTOLOAD=0 PYTHONPATH=$PWD/src OMP_NUM_THREADS=4 \
  python benchmarks/suboff_ad_fp32_gradient_probe.py mechanism --L 12 --steps 4 --solver eager \
  --out docs/evidence/adw32/mechanism_L12.json
TORCH_DEVICE_BACKEND_AUTOLOAD=0 PYTHONPATH=$PWD/src OMP_NUM_THREADS=4 \
  python benchmarks/suboff_ad_fp32_gradient_probe.py verify   --L 12 --steps 4 --solvers eager gemm \
  --out docs/evidence/adw32/verify_L12.json
# larger lengths (37 threads on one NUMA domain, gradient checkpointing)
python benchmarks/suboff_ad_fp32_gradient_probe.py verify --L 40 --steps 10 --solvers gemm eager \
  --eps 1e-2 1e-3 --threads 37 --repeat 1 --checkpoint --out docs/evidence/adw32/remote_L40.json
# regression tests and table injection
TORCH_DEVICE_BACKEND_AUTOLOAD=0 PYTHONPATH=$PWD/src OMP_NUM_THREADS=4 \
  python -m pytest -q tests/test_suboff_ad_fp32_gradient.py
python benchmarks/suboff_ad_fp32_gradient_probe.py render
```

## 7. Scope, limits, open items

* Verified: float32 autodiff against float64 autodiff (length parameters <= 5e-3, measured
  <= 1.3e-6), float32 autodiff against the float32 central difference (measured 0.005 %-0.64 %,
  finite-difference limited), float64 gradients bit-identical to the legacy path, float32 forward
  trajectory bit-identical (probe drag history difference exactly 0).
* The float32 central difference is rounding-limited for the smallest gradient (`nose_len_mult`,
  |g| = 0.47 against a loss of 26 with ulp 1.9e-6): its noise is `ulp(loss) / (2 h |g|)`, i.e. 2e-4
  at h = 1e-2 and 2e-3 at h = 1e-3.  The regression test uses h = 1e-2 and a 1 % tolerance for the
  finite-difference check; the 0.5 % criterion is applied to the autodiff-vs-autodiff comparison.
* Secondary finding, not fixed here: `SuboffAdConfig.drag_coefficient` normalises by a plain
  float copy of `r_over_l`, so the autodiff gradient of `Cd` with respect to `r_over_l` omits the
  `-Cd / r_over_l` term (173.45 against -272.2 at L = 12, both dtypes).  The gradient of the raw
  force is right (16.4810 against a finite difference of 16.4786, 1.5e-4), so only the
  normalisation is outside the graph.
* The stern-tip kink itself (a float64 map with `val` exactly 0 would show the same spurious
  tangent) is left in the profile; a robust fix would move the softening or the clamp boundary
  away from the evaluated point, which changes the geometry and is out of scope here.
* The eager `weight_mode="sdf"` path re-evaluates the map (now float32 + float64) every step;
  sharing the once-evaluated weight across the steps of the eager chain would remove that cost and
  is a possible follow-up.
* The finite difference at h = 1e-3 is rounding-limited for `nose_len_mult` in the float32 forward
  (1.1 % at L = 40, eager); the h = 1e-2 column is the usable one.
* Remote budget: the eager solver costs 24-116 s per ten-step autodiff rollout with interleaved
  memory, so the L = 60 eager case was run with a reduced set (one finite difference step, no timing
  loop, no legacy float64 rollout) and **L = 120 was attempted but not obtained**: the node-hour
  budget expired during its first weight-map evaluation.  No L = 120 numbers are claimed.
  See `docs/evidence/adw32/remote_job_ledger.md`.
