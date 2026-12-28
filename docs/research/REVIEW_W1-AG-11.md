# [锚点=RV-W1-AG11] docs(research): cross-model review of the SUBOFF Fr=0.2 solver-route report (PR #3949)

Status: **DONEREVIEW** — independent cross-model review of PR #3949
(`examples/suboff_fr02_solver_route/`, `docs/research/REPORT_W1P-AG-11.md`,
`docs/suboff_smooth_boundary.md` §8, `docs/evidence/w1p11/`). The reviewed
files are read-only; this review adds only the review report and the
machine-readable verdict.

## ① 复核对象 (reviewed artifact)

- **Merge commit**: `582ad271e` ("Merge #3949 (m35801) via merge-master",
  2026-12-28 22:02:20 +0800), 6 files, +495 lines:
  - `examples/suboff_fr02_solver_route/{run.sh, run.py, README.md}`
  - `docs/research/REPORT_W1P-AG-11.md` (six-section HONEST-FAIL report)
  - `docs/suboff_smooth_boundary.md` (appended §8)
  - `docs/evidence/w1p11/L60_Re5.025e6_fx_history.txt` (raw fx history)
- **Claim under review**: the L=60 tier at the physical Re = 5.025e6
  (`tau = 0.500002`) diverges to NaN at step ~1500; no valid Ct, no two-tier
  trend, no second-process reproduction; attribution = laminar BGK
  instability + laminar-vs-turbulent gap + under-resolved boundary layer.
- **Review scope**: B1 (reproducibility), B2 (mesh-trend internal
  consistency), B3 (geometry gate), B4 (second-process reproduction),
  B5 (HONEST-FAIL attribution evidence), B6 (wall-clock magnitude),
  B7 (content hygiene).

## ② 怎么做的 (method)

- Located the merge commit via `git log origin/main`, listed the PR files via
  `git show --stat <sha>` (the GitHub API cross-check was not reachable from
  this environment; the local merge-commit record is authoritative).
- Read `run.sh` / `run.py` / `README.md` / `REPORT_W1P-AG-11.md` /
  `suboff_smooth_boundary.md` §8 / the fx-history artifact.
- Re-ran the cheapest tier (L=60, same grid `126x126x360`, same physics
  Re = 5.025e6, `u_in = 0.06`, `eps = 0.5`, `--init rest`) on a CPU compute
  lane for **1600 steps** (enough to reach the reported divergence at
  step ~1500; the full 4000-step tier is ~15 min and exceeds the 10-min
  review budget — see ⑤). **Two independent processes** were run to check
  determinism (B4).
- Independent re-computation of the geometry gate (L/B, Cb, r_over_l,
  Re, Fr, Cf-ITTC-1957, tau) from the case definition in `run.py`.
- site_gate scan of every reviewed file (all empty).

## ③ 复跑结果数字表 (re-run results)

| tier | L | grid | steps | Ct (tail mean) | wall | 执行方值 | 复核值 | 相对差 |
|---|---|---|---|---|---|---|---|---|
| 1 | 60 | 126x126x360 | 1600* | NaN (diverged) | 481–548 s | NaN @ ~1500 | NaN @ step 1600 | n/a (both NaN) |

*1600 steps = the shortest run that reaches the reported divergence point;
the report's full tier is 4000 steps (~15 min, over the 10-min review budget).

**fx history — 复核值 (run 1) vs 执行方值 (committed artifact)**:

| step | 执行方 fx | 复核 fx (run 1) | 复核 fx (run 2) |
|---|---|---|---|
| 1 | 7.5746254e+01 | 7.574625e+01 | 7.574625e+01 |
| 200 | 4.6184540e-01 | 4.618454e-01 | 4.618454e-01 |
| 400 | 2.9609680e-01 | 2.960968e-01 | 2.960968e-01 |
| 600 | 2.4232480e-01 | 2.423248e-01 | 2.423248e-01 |
| 800 | 2.1109772e-01 | 2.110977e-01 | 2.110977e-01 |
| 1000 | 1.9536591e-01 | 1.953659e-01 | 1.953659e-01 |
| 1200 | 1.9947052e-01 | 1.994705e-01 | 1.994705e-01 |
| 1400 | 1.9838715e-01 | 1.983871e-01 | 1.983871e-01 |
| 1600 | nan | nan | nan |

All 9 data points match to the printed precision (6 significant figures);
both re-runs diverge to NaN at step 1600, exactly as the committed artifact.
**The report's numbers are real and reproducible.**

## ④ 结果图 (figure)

**No figure** — the re-run reproduces the reported divergence to NaN, so
there is no valid Ct to plot and no two-tier trend to show. A
Ct-vs-resolution figure would be a single invalid point; the review's
"figure" is the fx-history comparison (step 1..1600) against the committed
artifact, which is a table (③), not a plot.

## ⑤ 注意点 (notes)

- **Review budget**: the full 4000-step tier is ~15 min on the 16-thread CPU
  lane (per the report's own wall clock); the 10-min review budget allows
  only the 1600-step run that reaches the divergence point. The full-tier
  wall clock is therefore **not re-measured**; the report's 15.2-min figure
  is consistent with the measured per-step rate (see ⑥ B6).
- **README vs report inconsistency**: `README.md` §"Reproduction" claims a
  second-process run "reproduces Ct to solver round-off" and points to the
  report for "the second-process reproduction", but the report's results
  table says the second-process reproduction was **not run**. The README was
  written in the P0 commit and not updated after the HONEST-FAIL result.
  (The route *is* deterministic — the two re-runs here are bit-for-bit
  identical — but there is no Ct to reproduce, and the report does not
  contain the "second-process reproduction" the README points to.)
- **run.py `--route` vs run.sh**: `run.py --route` runs L=60/4500 + L=120/560,
  while `run.sh` (the documented one-click route) runs L=60/4000 + L=80/7000
  and the README documents "L=60 + L=80". The two entry points disagree on
  the second tier and the step counts.
- **"1.9x" attribution claim**: the report attributes a ~1.9x overprediction
  to "the task brief" (a prior L=60 Re=1000 laminar result). No in-repo
  artifact matching this claim was found (the in-repo Re=1000 family gives
  Cd ≈ 0.0415 vs the Blasius reference, and the smooth-boundary arms give
  0.0741 / 0.1442 — neither is 1.9x the experimental Ct = 0.00315); the
  claim is unverifiable from the reviewed files (see ⑥ B5).

## ⑥ 逐条判定与总判定 (verdicts)

| # | claim | verdict | evidence |
|---|---|---|---|
| B1 | solver route reproducible (cheapest tier) | **PASS** | re-run fx history matches the committed artifact at all 9 points; both diverge to NaN at step 1600 |
| B2 | mesh-trend table internally consistent | **PASS** | report table (tier 1 = NaN, tier 2 = not run) matches the committed fx-history artifact; "no two-tier trend" statement matches the data |
| B3 | geometry gate (Cb, L/B, volume) | **PASS** (L/B, r_over_l) + **UNVERIFIABLE** (Cb/volume) | L/B = 8.5748, r_over_l = 0.058343, B/2/L = 0.058310 all match; no volume artifact in the PR to independently check Cb = 0.556 |
| B4 | second-process reproduction | **PASS** (determinism) + **FIX** (README wording) | two re-runs are bit-for-bit identical (deterministic); but no Ct exists (both NaN) and the README's pointer to "the second-process reproduction" in the report is wrong (report says "not run") |
| B5 | HONEST-FAIL attribution evidenced | **FIX** (partial) | divergence + tau = 0.500002 are evidenced (reproducible); the "1.9x" quantitative comparison is unverifiable (no in-repo artifact; attributed to an external task brief) |
| B6 | wall-clock magnitude consistent | **PASS** | re-run per-step rate 297–339 ms (16 threads) vs report ~210 ms — same order of magnitude; report's 15.2 min for 4000 steps is consistent; hardware described only in generic terms |
| B7 | content hygiene | **PASS** (site_gate, no mock, §8 consistency) + **FIX** (README) + **UNVERIFIABLE** (PR title) | all 6 PR files pass site_gate; fx history is real (reproduced); §8 matches the report; README "Reproduction" contradicts the report; PR title not checkable (no GitHub access; commit messages use "docs(bench)" vs the task book's "feat(bench)") |

**总判定**: **APPROVE WITH NOTES** — the reviewed report is an honest
HONEST-FAIL: the divergence to NaN at the physical Re is **real and
reproducible** (the re-run matches the committed fx history at all 9 points),
the geometry gate is consistent, and the wall-clock magnitude is in the same
ballpark. The HONEST-FAIL conclusion (no valid Ct, 15% criterion not
evaluable) is **correct**. Non-blocking fixes: (1) the README's
"Reproduction" section overstates a second-process reproduction that the
report says was not run; (2) the "1.9x" attribution claim is unverifiable
from the repo and should be sourced or marked unverified; (3) `run.py
--route` and `run.sh` disagree on the second tier (L=120 vs L=80) and the
step counts.
