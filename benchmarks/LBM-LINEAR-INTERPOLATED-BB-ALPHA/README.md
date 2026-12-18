# LBM-LINEAR-INTERPOLATED-BB-ALPHA

**R1 benchmark case (mission 31407, anchor `BENCH-LBM-LINEAR-INTERPOLATED-BB-ALPHA`).**

Force-driven plane-Poiseuille flow between two straight walls placed a sub-grid
distance `delta` from the first/last fluid node, used to test the OSS
`alpha`-scheme family of the 2-point linear interpolated bounce-back:

```
H(delta) = (N - 1) + 2*delta ,      y_j = delta + (j - 1),  j = 1..N
u(y)     = g/(2 nu) * y * (H - y)  (exact, Stokes/Poiseuille)
```

## Arms (168 = 2 resolutions x 7 deltas x 3 carriers x 4 closures)

| dimension | values | meaning |
|---|---|---|
| `N` | 8, 16 | number of fluid rows (`nx = 2` periodic in x, 3 solid rows per wall) |
| `delta` | 0.125 … 0.875 | wall offset from the first/last fluid node (lattice units) |
| carrier | `bgk` | BGK, `Lambda+ = Lambda- = 3 nu` |
| | `trt_c` | TRT with `Lambda+ Lambda- = 3/16` (classical half-way magic number) |
| | `trt_d2` | TRT with `Lambda+ Lambda- = delta^2 / 2` (OSS exactness recipe) |
| closure | `halfway` | `alpha = 2` member of the alpha family (control) |
| | `bfl` | BFL rule (`alpha = 2` for `q <= 1/2`, else `1/q`), no post-collision correction |
| | `bfl_par` | BFL + post-collision correction `K_hat = 1 - alpha_hat` |
| | `cli` | central linear interpolation (`alpha = 4/(1+2q)`; `alpha_hat = 1` so `K_hat = 0`) |

Fixed settings: `nu = 0.1`, body force `Gx = 1e-5` per unit mass added **after**
the collision with the isotropic weights (`s_i = 3 w_i c_ix g`), reported
velocity = stored momentum − `F/2` (OSS convention), 4000 steps, steady
criterion `max|du| < 1e-12 * u_max` evaluated over 200 steps.

## One-click reproduction

```bash
PYTHONPATH=src python3 benchmarks/LBM-LINEAR-INTERPOLATED-BB-ALPHA/run.py \
    --N 8,16 --delta 0.125,0.25,0.375,0.5,0.625,0.75,0.875 \
    --out benchmarks/LBM-LINEAR-INTERPOLATED-BB-ALPHA/artifacts/sweep
```

The full 168-arm sweep is ~1.7 h of single-core CPU (≈30 s/arm at `N=8`,
≈45 s/arm at `N=16`), so it is submitted to the cluster queue sharded:

```bash
# one shard (24 shards => 7 arms each, ~6 min wall time)
PYTHONPATH=src python3 benchmarks/LBM-LINEAR-INTERPOLATED-BB-ALPHA/run.py \
    --shard 0/24 --out benchmarks/LBM-LINEAR-INTERPOLATED-BB-ALPHA/artifacts/sweep
# merge the shards and write the verdict
PYTHONPATH=src python3 benchmarks/LBM-LINEAR-INTERPOLATED-BB-ALPHA/run.py \
    --merge --out benchmarks/LBM-LINEAR-INTERPOLATED-BB-ALPHA/artifacts/sweep
```

`--refs-only` recomputes the reference block alone (cheap, local).

## Implementation (reuse, no re-invention)

* time march, channel geometry, collision, reference profile:
  `benchmarks/cross_validation/linear_interpolated_bounce_back/xval_history/XVAL-LBM-LINEAR-INTERPOLATED-BB-ALPHA-SCHEME/verify_v5.py` (V5 harness;
  `Channel`/`collide`/`stream`/`reference_profile` from `verify_v4.py`);
* wall operator: the production module
  `tensorlbm.boundary.interpolated_bounce_back`
  (`alpha_bfl`, `alpha_cli`, `post_collision_correction`);
* this driver adds only: the sweep grid, the reference re-verification, the
  comparison, the figures and the verdict.

## Reference values (re-verified, zero hand copy)

`run.py --refs-only` writes `artifacts/sweep/reference_recompute.json`:

* **OSS claim** — read from the OSS source
  `~/oss-cache/pylbm/tests/test_linear_bounce_back.py::poiseuille`:
  `lam_m = 0.5*delta**2/lam_p` (`Lambda+ Lambda- = delta^2/2`), wall value
  `m[qx] = lam_m*force` (`u_w = Lambda- F`), velocity `momentum - F/2`,
  assertion `atol = 1e-12*max(exact)`. The case's `1e-10` is the *upper bound*
  used by this benchmark, consistent with (looser than) the OSS tolerance.
* **Owner acceptance line** — `0.15`, read from the in-repo
  `benchmarks/cross_validation/linear_interpolated_bounce_back/xval_history/XVAL-LBM-LINEAR-INTERPOLATED-BB-ALPHA-SCHEME/PREREG.md`.
* **Analytic reference** — recomputed four independent ways (closed form;
  symbolic ODE residual `u'' + g/nu = 0` with `u(0)=u(H)=0` → residual exactly 0;
  flux `Q = g H^3/(12 nu)` vs. an independent Simpson quadrature on the
  non-uniform node grid, relative deviation ~1e-16; identity
  `u_max = g H^2/(8 nu)`), plus the geometry gate (`H`, node positions, wall
  distance, SDF signs) and the carrier contract (`Lambda+ Lambda-`, effective
  viscosity) for every configuration used.

Both refs are **upper bounds (thresholds)**, not target values: the gate is
`got <= ref`. The `rel_error` field of `verdict.json` still follows the mission
template literally (`|got - ref| / ref`).

## Predeclared gate

| gate | quantity | threshold | source |
|---|---|---|---|
| Q1 | `l2_rel` max over the delta sweep, `closure=bfl_par`, `carrier=trt_d2` | `1e-10` | OSS exactness claim |
| Q2 | `l2_rel` max over the delta sweep, `closure=bfl_par`, `carrier=bgk` | `0.15` | owner acceptance line |

`PASS` iff both hold and every arm produced a finite profile; a non-finite
(NaN/Inf) arm counts as an infinite error and is reported with
`failure_mode = divergence`.

Controls: **C1** at `delta = 0.5` every closure must collapse onto the same
profile (`max|u(closure) - u(halfway)| <= 1e-10 * u_max`); **C2** geometry gate;
**C3** the four-route reference recomputation.
Sensitivity: **S1** march length 4000 vs 40000 steps (separates scheme error
from residual drift), **S2** `N = 8` vs `16`, **S3** carrier.

## R1 判定（2026-12-11，mission 31407）

**FAIL**（论文级报告见平台 `/tensor/reports` id 30673）。Git 中保留
[14 臂 S1 结果](artifacts/sweep_s1/results.json)及[对应判定](artifacts/sweep_s1/comparison.json)。
下列 168 臂统计来自历史报告，完整扫参数据未随之全部入库。

| gate | 量 | 基准 | 实测 | 判定 |
|---|---|---|---|---|
| Q1 | `l2_rel` max over δ, `bfl_par` + `trt_d2`（Λ+Λ-=δ²/2） | ≤ 1e-10（OSS 机器精度） | `null`（2 臂发散：δ=0.125，N=8/16）；有限臂最大 **5.3396e-02** | ✘ |
| Q2 | `l2_rel` max over δ, `bfl_par` + `bgk` | ≤ 0.15（owner 验收线） | **4.2882e-02** | ✔ |

* 168 臂全部产出；**4 臂发散（NaN）**：`N∈{8,16}, δ=0.125, trt_d2` 上的 `bfl_par` 与 `cli`。
  同网格的 `bfl`（无 K̂ 修正）与 `halfway` 稳定；`cli` 的 K̂≡0（α̂=1），故该失稳**不能**只归因于
  K̂ 修正，更可能是 OSS 配方在 δ→0 时把 τ- 压到 0.5+Λ-=0.526（Λ-=δ²/(2Λ+)=0.0260，
  反对称模近乎无阻尼）。→ 求解器审计建议另立单（本单不修求解器）。
* 全部有限臂的 `l2_rel` 落在 **1.5 %–8.7 %**：远高于 OSS 的机器精度，但**全部低于** owner 的 15 % 验收线。
  最优臂：`N=16, δ=0.875, bgk/halfway` → `l2_rel = 7.2447e-03`。
* **C1 δ=0.5 塌缩对照通过**（三载体下各闭包与 halfway 的最大剖面差 = 0.0，阈值 1e-10）；
  附加内洽检查：`halfway` 与 `bfl` 在 δ≤0.5 上逐位相同（该区间 α_BFL≡2），δ>0.5 上分离。
* **S1 收敛敏感性**（4000 → 40000 步，N=8 主臂）：`l2_rel` 变化 ≤ 0.03 %，残差漂移稳定在
  ~9.2e-9 → 被测误差**不是**未收敛假象。
* **参考值**：OSS 源文件（`~/oss-cache/pylbm/tests/test_linear_bounce_back.py::poiseuille`，
  sha256 入档）与仓内 `PREREG.md` 的 owner 验收线原文均已读出核对；解析参考四路独立复算
  （闭式 / sympy ODE 残差=0 / 独立 Simpson 通量（相对偏差 ~1e-16）/ u_max 恒等），
  几何门与载体契约门（Λ+Λ-、有效黏性）全过。

## Files

* `case.json` — machine-readable case specification (params, refs, tolerance,
  predeclared decision/gate/controls/sensitivity/stopping rule);
* `run.py` — one-click driver (sweep + reference verification + comparison +
  figures + verdict);
* [`verdict.json`](verdict.json) — R3 spot-check verdict (mission 31492), with two arms
  at `N=8, delta=0.375`. Its Q2 `rel_error` field records the ratio to the owner limit.
* [`artifacts/sweep_s1/`](artifacts/sweep_s1) — the 14 retained R1 sensitivity arms,
  comparison, reference recomputation and shards. The tracked `artifacts/sweep/results.json`
  also contains 14 arms.
