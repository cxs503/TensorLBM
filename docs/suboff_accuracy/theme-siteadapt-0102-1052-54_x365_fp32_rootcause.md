# X365 fp32 GEMM-vs-eager divergence: root-cause verdict (H1 roundoff, H2 falsified)

Task key: `theme-siteadapt-0102-1052-54` · Lane: X365-rootcause · Scenario: suboff

## 1. Question

X365 (merged, `docs/suboff_accuracy/X365_production_gemm_equiv.json`) measured the
production SUBOFF chain (L=12, Re=1000, u_in=0.06, soft geometry, 8-operator phase
order) with the GEMM-wrapped collision vs the eager collision:

| dtype | max_rel_diff (30 steps) | gate | result |
|---|---|---|---|
| fp64 | 2.60e-14 | 1e-6 | PASS |
| fp32 | 1.19e-5 (10/20/30: 7.4e-6 / 9.25e-6 / 1.19e-5) | 1e-5 | **partial FAIL** |

X365 recorded the symptom but not the cause. The open question: is the fp32
divergence (a) inherent floating-point roundoff from the reformulated collision
(matrix product vs elementwise sums) — **H1** — or (b) a systematic per-step
algorithmic difference in the GEMM path (missing term / different collision form /
boundary handling) — **H2**? The answer decides whether the code must be fixed or
the gate must be made dtype-aware (relaxing a gate without falsifying H2 would be
an unacceptable precision relaxation).

## 2. Method (pre-registered)

Four arms, identical production chain, 10 warmup steps, measure at 10/20/30 steps
(plus a 60-step fp32 extension at 10/20/30/40/50/60):

- A: eager fp64 · B: gemm fp64 · C: eager fp32 · D: gemm fp32
- per measure step: full f field (19×72×25×25) + force proxy `(f[2]-f[8]).sum()`
- fixed 8 threads on all arms (threading is not a confound)

Decision rule (pre-registered in the claim):

- `R = d_fp32(s_ref) / d_fp64(s_ref)` with `s_ref = 30`
- `eps_ratio = eps_fp32 / eps_fp64 = 5.369e8` (from `torch.finfo`, not hardcoded)
- **H1** ⇔ `R ∈ [0.1, 10] × eps_ratio` **and** growth law `d(n) ~ n^alpha` with `alpha ≤ 1.2`
- otherwise **H2** (report first violating step, worst channel, force-proxy diff)

## 3. Results (this run, 8 threads, container CPU)

| n (steps) | d_fp64 max_rel | d_fp32 max_rel | force_rel fp64 | force_rel fp32 |
|---|---|---|---|---|
| 10 | 1.34e-14 | 6.64e-6 | 8.74e-16 | 4.69e-7 |
| 20 | 1.93e-14 | 1.01e-5 | 1.53e-15 | 9.38e-7 |
| 30 | 2.22e-14 | 1.10e-5 | 2.40e-15 | 1.17e-6 |
| 40 | — | 1.19e-5 | — | — |
| 50 | — | 1.51e-5 | — | — |
| 60 | — | 1.42e-5 | — | — |

Key ratios:

- `R = d_fp32(30)/d_fp64(30) = 4.957e8` vs `eps_ratio = 5.369e8` → **R/eps_ratio = 0.92**
  (inside the [0.1, 10] band, within 8% of the machine-eps prediction)
- force-proxy ratio at 30 steps: `1.17e-6 / 2.40e-15 = 4.88e8 ≈ eps_ratio` (independent channel)
- growth law: `alpha_fp32 = 0.475` (3-pt) / `0.434` (6-pt), `alpha_fp64 = 0.467` —
  sublinear (random-walk-like, ~n^0.5), decelerating, saturating near 1.4–1.5e-5 by 60 steps
- X365 reproducibility (this run / archived): 0.90× / 1.09× / 0.92× at 10/20/30 steps

## 4. Verdict

**H1 (inherent roundoff) holds; H2 (algorithmic defect) is falsified.**

The fp32 GEMM-vs-eager divergence scales exactly as the machine-eps ratio between
the two dtypes (0.92× the theoretical value), grows sublinearly with step count in
both dtypes with the same exponent, and is confirmed on an independent observable
(force proxy). There is no systematic per-step bias in the GEMM path on the
production chain.

Consequence for the gate: X365's fixed fp32 gate of 1e-5 is **too tight for fp32** —
it does not scale with dtype. The fp32 roundoff floor of the GEMM reformulation is
~1.1e-5 at 30 steps (saturating ~1.4–1.5e-5 by 60 steps). A dtype-aware gate
(e.g. fp32 gate ≈ observed floor × safety factor, or the fp64 gate scaled by
`eps_ratio`) is the correct fix; no code change to the GEMM path is indicated by
this evidence.

## 5. Evidence & reproduction

- Main results (30 steps): `docs/suboff_accuracy/theme-siteadapt-0102-1052-54_x365_fp32_rootcause.json`
- Long run (60 steps, fp32 pair): `docs/suboff_accuracy/theme-siteadapt-0102-1052-54_x365_fp32_rootcause_long60.json`
- Re-runnable tool: `tools/suboff_accuracy/theme-siteadapt-0102-1052-54_x365_fp32_rootcause.py`
  - one arm: `python <tool> arm --path {eager|gemm} --dtype {fp32|fp64} --steps 30 --out /tmp/arm.npz`
  - analysis: `python <tool> analyze --a <eager_fp64.npz> --b <gemm_fp64.npz> --c <eager_fp32.npz> --d <gemm_fp32.npz> --out <results.json>`
- Regression test: `tests/test_theme-siteadapt-0102-1052-54_x365_fp32_rootcause.py`
  (re-derives the verdict from the archived raw numbers; asserts evidence↔verdict consistency)

## 6. Scope & limits

- L=12, Re=1000, u_in=0.06, 10 warmup + ≤60 measure steps, container CPU (8 threads).
  The verdict is about the *cause* of the divergence (roundoff vs algorithm), which
  is scale-invariant to first order; it does not re-measure the production anchor.
- The force proxy `(f[2]-f[8]).sum()` is X365's momentum-exchange proxy, not the
  wall-stress force; it is used only as an independent divergence channel.
- Per the maturation protocol, this is a development-lane root-cause result:
  **deviation + reference-qualification statement, pending independent verification**
  (a different-model verification lane should re-run the four arms before the
  dtype-aware gate is adopted in production).
