# [锚点=W1-AG-11-FIX] docs(bench): align the Fr=0.2 solver-route README and report with the reviewed evidence and drop the unsourced 1.9x claim

Status: **DONE** — documentation-only alignment of the SUBOFF Fr=0.2
solver-route case README and report with the cross-model review (PR #3952,
merged to main). No result data, scripts or solver code were touched.

## ① 目标与口径 (goal and criteria)

Per the cross-model review of PR #3949 (`docs/research/REVIEW_W1-AG-11.md`,
`docs/research/review_w1_ag11.json`, verdict **APPROVE WITH NOTES**), fix the
documented defects:

- **B4/B7**: the case README's "Reproduction" section claims a second-process
  reproduction that the report says was **not run** — the two contradict.
- **B5**: the report's "~1.9x" quantitative comparison has no in-repo
  artifact behind it (attributed to an external task brief).

Scope (per the task book): only the case `README.md`
(`examples/suboff_fr02_solver_route/README.md`) and
`docs/research/REPORT_W1P-AG-11.md` (plus this file). No `.py`, no
`result/` or historical data files, no review files. No compute: the solver
is not re-run. The "1.9x" figure is not replaced by any new number — it is
marked as an unsourced estimate, not a conclusion.

**The two contradictory original sentences (quoted verbatim):**

README `examples/suboff_fr02_solver_route/README.md`, §"Reproduction":

> The route is deterministic for a fixed (L, steps, threads, seed-free BGK); a
> second process run with the same parameters reproduces `Ct` to solver
> round-off. See `docs/research/REPORT_W1P-AG-11.md` for the pinned commit,
> geometry gate and the second-process reproduction.

Report `docs/research/REPORT_W1P-AG-11.md`, §③ results table (tier 1 row,
last column) and §⑥ "Not done":

> | 1 | 60 | 126x126x360 | 4000 | 5.025e6 | **NaN (diverged at step ~1500)** | n/a | ~210 (pre-divergence) | 15.2 min | not run |
>
> … the L=80 second tier, the two-tier mesh trend, and the second-process
> reproduction were not run …

The README points to "the second-process reproduction" in the report; the
report says it was **not run**. No in-repo artifact of a second-process
reproduction exists (the review PR #3952 added only the review report and the
machine-readable verdict).

The unsourced "1.9x" sentences (report §⑤ and §⑥, quoted verbatim):

> The task brief notes the prior in-repo L=60 laminar result (at the stable
> default Re = 1000) was ~1.9x the experimental value; that overprediction is
> the laminar-vs-turbulent + under-resolved-boundary-layer gap, and it is the
> motivation for the follow-on turbulence-closure agenda item.

> The prior in-repo L=60 laminar result (stable Re = 1000) overpredicted the
> experimental Ct by ~1.9x, consistent with this gap.

## ② 方法 (method)

1. Read the review files (`REVIEW_W1-AG-11.md`, `review_w1_ag11.json`) and
   located the PR #3949 artifacts via the merge commit (`git show --stat`):
   `examples/suboff_fr02_solver_route/{run.sh,run.py,README.md}`,
   `docs/research/REPORT_W1P-AG-11.md`, `docs/suboff_smooth_boundary.md` §8,
   `docs/evidence/w1p11/L60_Re5.025e6_fx_history.txt`.
2. Verified the review's findings against the in-repo files: the README
   "Reproduction" wording, the report's "2nd-process delta: not run", the two
   "1.9x" occurrences, and the committed fx-history artifact (finite to step
   1400, NaN from step 1600 — consistent with "diverged at step ~1500").
3. Re-derived the lattice viscosity from the solver's own formula
   (`tau = 0.5 + 3*u_in*L/Re` in `tensorlbm.suboff_fast_cpu`):
   `u_in*L/Re = 0.06*60/5.025e6 = 7.2e-7`, so `tau = 0.500002` — the report's
   intermediate value "7.2e-4" is a documentation typo (0.5 + 3*7.2e-4 would
   be 0.50216, not the solver's 0.500002). The committed data (tau, fx
   history) are correct; only the prose was wrong.
4. Edited the documentation only (README "Reproduction" section; report §⑤,
   §⑥, and a new §⑤ note bullet). No data, script or solver change.
5. `site_gate` scan of every changed file (must be empty).

## ③ 结果表 (edits made)

| # | file | section | change |
|---|---|---|---|
| 1 | `examples/suboff_fr02_solver_route/README.md` | Reproduction | "second process … reproduces Ct to solver round-off … the second-process reproduction" → "second-process reproduction was **not run** (no valid Ct exists; the run diverged to NaN); determinism confirmed by the two bit-for-bit identical re-runs in review PR #3952" |
| 2 | `docs/research/REPORT_W1P-AG-11.md` | ⑤ notes (1.9x) | "~1.9x the experimental value … that overprediction is the … gap" → marked as an unsourced task-brief estimate with no in-repo artifact, **not used as a conclusion**; the qualitative gap statement kept |
| 3 | `docs/research/REPORT_W1P-AG-11.md` | ⑥ error verdict (1.9x) | "overpredicted the experimental Ct by ~1.9x, consistent with this gap" → parenthetical: figure has no in-repo artifact, not used as a conclusion, see ⑤ |
| 4 | `docs/research/REPORT_W1P-AG-11.md` | ⑤ notes (tau typo) | `nu = u_in*L/Re = 7.2e-4` → `7.2e-7` (typo; the solver's tau = 0.500002 is unchanged and was already correct) |
| 5 | `docs/research/REPORT_W1P-AG-11.md` | ⑤ notes (new bullet) | added the documentation-alignment note listing (a)–(e) below |

## ④ 与议程假设的对照 (agenda check)

The task book assumed the contradictions were documentation-only (the data
right, the prose wrong). **Confirmed**: the review re-ran the L=60 tier twice
in independent processes; both re-runs are bit-for-bit identical to the
committed fx-history artifact at all 9 sampled points and both diverge to NaN
at step 1600, so the data (tau = 0.500002, divergence at step ~1500, wall
clock) is real and reproducible. Every contradiction found is in the
documentation wording, not in the data — hence **DONE**, not HONEST-FAIL.

One additional documentation defect not listed in the review was found and
fixed: the `nu = 7.2e-4` typo (edit #4 above).

## ⑤ 注意点 / 未做 (notes, not done)

- (a) README "Reproduction" now states the second-process reproduction was
  not run and points to review PR #3952 for the determinism evidence.
- (b) Both "1.9x" occurrences are marked as unsourced estimates, not
  conclusions; no new number was invented and none was substituted.
- (c) The `7.2e-4` → `7.2e-7` typo fix is prose-only; the committed
  `tau = 0.500002` and the fx-history artifact are untouched.
- (d) `run.py --route` still carries the stale default tiers
  (L=60/4500 + L=120/560) while `run.sh` and the report use L=60/4000 +
  L=80/7000 (already noted in the review §⑤). Code is out of scope for this
  documentation fix; flagged here for a follow-up.
- (e) `docs/suboff_smooth_boundary.md` §8 repeats the unsourced ~1.9x
  figure; that file is outside this task's scope (only the case README and
  `docs/research/*.md` may be touched) and is flagged for a follow-up.
- Not done: no solver run (no compute needed); no change to any `.py`,
  result or evidence file; no change to the review files.

## ⑥ 结论 (conclusion)

**DONE.** README changed in 1 place (Reproduction section); report changed in
4 places (2× "1.9x" de-sourcing, 1× tau typo, 1× new note bullet). No
data-level contradiction was found: the reviewed data are correct and
reproducible, and all defects were documentation wording, now aligned with
the reviewed evidence.
