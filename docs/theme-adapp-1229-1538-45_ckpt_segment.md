# Segment-based gradient checkpointing for the differentiable LBM rollout (AD_APP / T07)

## 1. What this is

The differentiable LBM rollout (`tensorlbm.autograd_path.rollout`, and the SUBOFF AD chain
`tensorlbm.suboff_ad.suboff_bare_hull_rollout`) wraps *every* step in
`torch.utils.checkpoint` (`use_reentrant=False`) when `checkpoint=True`.  That is the
`K = 1` end of the Griewank/Walther checkpoint-replay tradeoff: minimum activation memory,
but the backward replays the forward of every single step.

This work adds the missing middle of the curve — a **segment-based** scheme where one
`torch.utils.checkpoint` call wraps a *segment* of `K` steps:

| `K` | meaning | peak activation memory | backward replay |
|---|---|---|---|
| `0` | plain autograd (no checkpoint) | `O(n_steps · state)` | none |
| `1` | per-step (existing behaviour) | `O(1 · state)` | `n_steps` steps |
| `K` | one checkpoint per `K`-step segment | `O(K · state)` | `n_steps` steps |

The prototype (`examples/theme-adapp-1229-1538-45_ckpt_segment.py`,
`segment_checkpoint_rollout`) is a drop-in for the same step functions as `rollout`
(`differentiable_step` / `differentiable_step_gemm`), with the same boundary / soft-solid /
probe semantics, and supports the convective-outlet time recursion (the chained outlet face
is an explicit segment input/output).

## 2. A real torch limitation found and worked around

`torch.utils.checkpoint` (`use_reentrant=False`) in this torch release **rejects a graph
whose checkpointed segments have unequal lengths**: a tail segment shorter than `K` raises
`CheckpointError` ("A different number of tensors was saved during the original forward and
recomputation") — the `weak_holders` / `recomp_counter` bookkeeping assumes every segment
saves the same number of tensors.  Reproduced with a trivial `f → f·1.01` step: `K = 16`
over 40 steps (segments 16, 16, 8) fails; `K = 20` (20, 20) and `K = 8` (8×5) pass.

The prototype therefore checkpoints only the **full** `K`-step segments and runs the tail
`n_steps % K` steps as plain autograd (their activations stay in the graph, so the peak is
`O(K + (n_steps % K))` — still independent of the total step count).  For `K` that divides
`n_steps` there is no tail and the peak is exactly `O(K)`.

## 3. Gradient consistency (the acceptance gate)

On a plain periodic D3Q19 grid, `loss = mean(f_final²)`, fp64 — every `K` reproduces the
plain-autograd (`K = 0`) loss and the `f0` / `τ` gradients **bit-identically** (relative
difference `0.0`, far below the `1e-6` gate).  The `K = 1` per-step mode is also bit-identical
to the existing per-step `torch.utils.checkpoint` loop.  The same bit-identity was confirmed
on a second (remote) node for the `(19, 32, 32, 64)` grid (job `cj16904`, rc 0).

## 4. Peak-memory / wall-time accounting

Per-`K` subprocess (so each `ru_maxrss` reading is process-local), plain periodic D3Q19 grid,
40 steps, fp64.  `rollout_rss_mb` = process peak minus the ~1.0 GB setup baseline.

**Grid `(19, 32, 32, 64)` = 1.25 M cells** (`runs/theme-adapp-1229-1538-45_ckpt_segment_big.json`):

| `K` | `rollout_rss_mb` | vs `K=0` | `wall_s` | vs `K=0` | `g_f0_rel_diff` |
|---|---|---|---|---|---|
| 0 | 5678 | — | 7.84 | — | — |
| 1 | 4125 | −27 % | 8.85 | 1.13× | 0.0 |
| 4 | 3613 | **−36 %** | 11.39 | 1.45× | 0.0 |
| 40 | 7849 | **+38 %** | 18.10 | 2.31× | 0.0 |

**Grid `(19, 24, 24, 48)` = 262 K cells, full `K ∈ {0,1,2,4,8,10,20,40}`**
(`runs/theme-adapp-1229-1538-45_ckpt_segment.json`): checkpointing (`K = 1..4`) cuts the
rollout peak by ~0.7–1.6 MB-scale (16–28 %) at ~1.1–1.4× wall time; the `K = 8` row is a
noisy outlier.

## 5. Interpretation and limits

* **The useful regime is small `K` (`1..8`)**: the *backward* of a `K`-step segment holds
  `O(K)` recomputed states (in `frame.recomputed[gid]`), so `K = n_steps` (whole-rollout) is
  the *worst* of both worlds — `O(n_steps)` memory (here **+38 %** over plain) plus a full
  replay (**2.3×** wall time).  `K = 4` on the 1.25 M-cell grid is the measured sweet spot:
  **−36 %** peak memory at **1.45×** time.
* `ru_maxrss` is a process-lifetime proxy; the ~1.0 GB setup baseline is subtracted to isolate
  the rollout's own contribution, but the reading is still node-dependent and noisy (the
  remote node's absolute values differ; the *relative* gradient identity and the
  `K = 40`-is-worst ordering are consistent).
* The tail-as-plain fallback means `K` that does not divide `n_steps` keeps `O(n_steps % K)`
  states in the graph — for production rollouts pick `K` that divides `n_steps` (or accept
  the bounded tail).

## 6. Files

* `examples/theme-adapp-1229-1538-45_ckpt_segment.py` — prototype + accounting driver
  (`--mode single` / `--mode all`, one subprocess per `K`).
* `tests/test_theme_adapp_1229_1538_45_ckpt_segment.py` — 5 gradient-consistency /
  validation tests (all pass).
* `runs/theme-adapp-1229-1538-45_ckpt_segment.json` — 262 K-cell accounting table.
* `runs/theme-adapp-1229-1538-45_ckpt_segment_big.json` — 1.25 M-cell spot table
  (`K ∈ {0,1,4,40}`).
