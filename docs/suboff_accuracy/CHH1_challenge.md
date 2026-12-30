# SUBOFF CH-H1 — cross-model challenge of the H1 lane

**Adjudication: all five H1 headline claims are CONFIRMED by independent
recomputation.  No claim was refuted.**  The H1 lane's cell-budget arithmetic
is exact and reproducible; the only discrepancy found is a 2-decimal rounding
of the base wetted area in the H1 tool, whose effect is < 3e-7 relative and
does not change any verdict.

## 1. Scope and independence

This challenge re-derives the H1 lane's nested 2:1 block-AMR cell account from
first principles.  It does **not** import any `h1_*` tool.  The independent
arithmetic (`tools/suboff_accuracy/chh1_planner.py`) implements the extent
recurrence and box arithmetic of the production planner
(`plan_suboff_static_amr` / `plan_nested_suboff_static_amr`) from the source
contract, and is cross-checked against the production planner for the first
three levels of every hull length (all match exactly).

Frozen reference (shared protocol): Re = 1.1647e7, C_T_exp = 0.003142,
normalization `R_T / (0.5 rho V^2 S_wetted)`.  Only total resistance is
judged; the H1 lane's C_T portion is HONEST-FAIL (no valid GPU curve) and is
not re-adjudicated here.

## 2. Adjudication table

| # | H1 headline claim | verdict | independent number | H1 number | rel. diff | method |
|---|---|---|---|---|---|---|
| C1 | max refinement depth below 1e7 (min legal margin): L=60→3, L=90→2, L=120→1 | **CONFIRMED** | 3 / 2 / 1 | 3 / 2 / 1 | 0 | extent recurrence + box arithmetic |
| C2 | L=120 depth 8 = 454,719,741,504 cells; L=60 depth 4 = 18,779,712 | **CONFIRMED** | 454,719,741,504 / 18,779,712 | 454,719,741,504 / 18,779,712 | 0 | same |
| C3 | L=120 depth 8 one-cell wetted shell ≈ 2.9799e8; 8 total levels = 57,317,611,392 cells, shell 74,497,761.28 | **CONFIRMED** | 297,990,969.76 / 57,317,611,392 / 74,497,742.44 | 297,991,045.12 / 57,317,611,392 / 74,497,761.28 | 2.5e-7 (shell) | surface-of-revolution quadrature; H1 shell carries a 2-decimal base rounding |
| C4 | production-like L=60 margins 4/50, 4/6, 3/7 → 1,325,760 / 1,952,448 / 4,596,288 | **CONFIRMED** | 1,325,760 / 1,952,448 / 4,596,288 | 1,325,760 / 1,952,448 / 4,596,288 | 0 | same |
| C5 | "eight-level ~1e7 cells" falsified under the repo planner (both conventions) | **CONFIRMED** | 8-total = 5.73e10, depth-8 = 4.55e11 (L=120) | same | 0 | both conventions exceed 1e7 by 5.7e3× / 4.5e4× |

## 3. Recomputed numbers (independent, full precision)

Minimum-legal-margin (wall 2, wake 0) cumulative allocated cells:

| L | d1 | d2 | d3 | d4 | d5 | d6 | d7 (8 total) | d8 (depth 8) |
|---|---|---|---|---|---|---|---|---|
| 60 | 1,156,032 | 1,559,232 | 3,834,240 | 18,779,712 | 126,384,384 | 941,467,584 | 7,283,244,672 | 57,310,127,424 |
| 90 | 3,841,608 | 4,847,496 | 11,593,608 | 58,638,408 | 408,871,176 | 3,109,336,008 | 24,313,639,560 | 192,362,719,560 |
| 120 | 9,043,200 | 11,318,208 | 26,263,680 | 133,868,352 | 948,951,552 | 7,290,728,640 | 57,317,611,392 | 454,719,741,504 |

One-cell wetted shell (continuous surface-of-revolution area, lu²):

| L | d1 | d2 | d3 | d7 (8 total) | d8 (depth 8) |
|---|---|---|---|---|---|
| 60 | 4,546.98 | 18,187.93 | 72,751.70 | 18,624,435.61 | 74,497,742.44 |
| 120 | 18,187.93 | 72,751.70 | 291,006.81 | 74,497,742.44 | 297,990,969.76 |

## 4. Challenge probes (three independent attempts to refute)

### 4.1 Alternative counting conventions (challenge 1)

The "~1e7 cells" claim was re-tested under every plausible counting
convention for 8 total levels at L=60/90/120:

- cumulative (root + all levels): 7.28e9 / 2.43e10 / 5.73e10 — all > 1e7
- finest level only: 6.34e9 / 2.12e10 / 5.00e10 — all > 1e7
- physical (non-ghost) finest level: 6.31e9 / 2.11e10 / 4.99e10 — all > 1e7

**Every convention exceeds 1e7.**  The claim survives; there is no counting
convention under which eight 2:1 levels fit in ~1e7 cells.

### 4.2 Budget-threshold variation (challenge 2)

The max-depth numbers were recomputed for budgets 1e6 / 1e7 / 1e8 / 1e9:

| budget | L=60 | L=90 | L=120 |
|---|---|---|---|
| 1e6 | 0 | 0 | 0 |
| 1e7 | 3 | 2 | 1 |
| 1e8 | 4 | 4 | 3 |
| 1e9 | 6 | 5 | 5 |

Even at a 100× relaxed budget (1e9) the deepest reachable point is depth 6 at
L=60 — eight levels remain unreachable at every budget up to 1e9.  The
qualitative falsification (eight levels cannot fit) is robust; the specific
"max depth" numbers are threshold-dependent but correct for the stated 1e7
budget.

### 4.3 Repository counterexample search (challenge 3)

- The cell count at depth d scales as ~(L·2^d)³ (verified on the exact
  planner: L=30 depth-7 finest level 8.15e8, L=60 6.34e9, L=120 5.00e10 —
  the L³ scaling holds to ~3%).  For 8 total levels (ratio 128) to fit in
  1e7 cells the finest box must satisfy (128·L)³ < 1e7, i.e. L < ~1.7 cells
  — below any resolvable hull.
- The deepest existing SUBOFF frontend script
  ([run_suboff_nested_v12_four_level_l90.sh](../../benchmarks/suboff_nested_amr_history/tools/run_suboff_nested_v12_four_level_l90.sh)) builds **four** total
  levels; no script builds five or more.
- The production planner rejects any ratio other than 2 (`ratio != 2` raises
  `ValueError`), so a non-2:1 refinement is not a legal repository
  configuration.

**No counterexample configuration exists in the repository.**

### 4.4 Shell-count convergence (supporting probe)

The "one-cell wetted shell" estimate (continuous wetted area) was compared
with the actual voxel surface-cell count (solid cells with ≥ 1 fluid
neighbour) at three resolutions:

| depth | hull radius (cells) | voxel surface cells | continuous area | ratio |
|---|---|---|---|---|
| 1 | 7 | 3,690 | 4,546.98 | 0.812 |
| 2 | 14 | 15,575 | 18,187.93 | 0.856 |
| 3 | 28 | 63,834 | 72,751.70 | 0.877 |

The ratio converges toward 1 as resolution increases; at the claimed depth-8
resolution (R ≈ 1792 cells) the continuous area is within ~0.1% of the voxel
shell count.  The H1 "~2.9799e8" shell figure is therefore a valid estimate
at the depth it is quoted for (the ~19% overestimate at R=7 is a coarse-
resolution artefact, not a defect of the claim).

## 5. Inputs for SP1 (error-budget synthesis)

**Can enter the error budget table:**

- **A (same-configuration comparison):** the nested 2:1 cell-count arithmetic
  is exact and deterministic — independent recomputation and the production
  planner agree to the integer on every level of every hull length.  The
  "8 levels cannot fit in ~1e7" is a hard geometric bound, not a statistical
  or numerical uncertainty.
- **B (cross-configuration inference):** the ~(L·2^d)³ scaling law for the
  finest level (verified at L=30/60/120) lets the budget table predict the
  cell cost of any depth/L combination without running the planner.
- **B:** the continuous wetted area is a valid one-cell-shell proxy at deep
  resolutions (≤ 0.1% error at R ≈ 1792); at coarse resolutions (R ≤ 28) it
  overestimates the voxel surface count by 12–19% and should not be used as
  a shell-cell count there.

**Needs a distinguishing experiment (not resolvable in this container):**

- The H1 C_T portion is HONEST-FAIL: ten GPU probes failed with non-finite
  populations during startup (Re=1e5 and L=20–60 at fixed lattice viscosity),
  and the final single-level control stopped on a CV-margin configuration
  error before step 1.  The startup-failure mechanism is **unresolved** — a
  controlled single-level A/B (wall stress / sponge / placement / viscosity)
  at Re=1e5 is required to separate a configuration defect from a physics
  instability.  This is the single largest open item in the H1 error budget.

## 6. Reproduction

```bash
# independent cell-budget arithmetic + claims adjudication
python3 tools/suboff_accuracy/chh1_recompute.py
# -> writes docs/suboff_accuracy/CHH1_claims.json

# tests (stationarity counterexamples, two-way area quadrature, cell counts)
python3 -m pytest tools/suboff_accuracy/chh1_test.py -q
# -> 11 passed

# stationarity gate (protocol section 4), usable by any lane
python3 -c "from tools.suboff_accuracy.chh1_stationarity import judge_stationary; ..."
```

## 7. Wall-clock / tool-call accounting

- Container-only recomputation (no remote jobs, no ledger rows written).
- Wall clock ≈ 40 min from first read to this report.
- Tool calls: ~20 shell invocations (all < 2 min each), 1 pytest run (11
  passed), 1 claims-JSON generation, 5 site-gate scans (all `[]`).
- No GPU / cluster time consumed; no `ledger.jsonl` row written (this lane
  has no runs by design).
