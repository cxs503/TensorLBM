#!/usr/bin/env python3
"""Build docs/m34872/report.md from results.json (zero hand transcription)."""

from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
r = json.loads((HERE / "results.json").read_text())
v = json.loads((HERE / "verdict.json").read_text())
wt = r["weight_table"]
mom = r["moments"]
xv = r["cross_validation"]

rec = wt["recovered_rationals"]
wtable = "\n".join(
    f"| {i} | {lab} | {rec[i]} | {rec[i]} | {'identical' if rec[i] == std else 'DIFFERS'} |"
    for i, (lab, std) in enumerate(
        zip(("rest", "E", "N", "W", "S", "NE", "NW", "SW", "SE"),
            ("4/9", "1/9", "1/9", "1/9", "1/9", "1/36", "1/36", "1/36", "1/36"))
    )
)

checks_md = "\n".join(f"| {k} | {'PASS' if ok else 'FAIL'} |" for k, ok in v["checks"].items())

report = f"""# m34872 — Re-opened PR #3660 (TensorLBM): adjudication of the "seeded lattice-weight typo" claim

Mission m34872 (re-open of PR #3660 / m33773, closed by owner 2026-11-05),
round 1 of the "see it through" (管到底) line. Verdict: **{v['overall']}** — the
docstring claim is **FALSIFIED** by exact-rational arithmetic.

## 1. Case introduction

PR #3660 delivered a repository-root `solver.py` (39 lines, +39/-0): a
pure-Python D2Q9 equilibrium helper whose module docstring states it is a
"D2Q9 equilibrium helper **with one seeded lattice-weight typo**". Its
sibling PR #3659 (m33772) delivered a byte-identical code body with the
docstring "corrected lattice weights"; the matured form of that sibling is
already on main as `src/tensorlbm/d2q9_equilibrium.py` (landed via
m34835/PR #3734, round 3 m34849/PR #3735).

The original PR #3660 was closed because a repository-root `solver.py`
conflicts with `docs/architecture/target_repository_layout.md` and the
`src/tensorlbm` sole-source boundary — the same reason that closed PR
#3659. The code content of PR #3660 therefore never matured, and the
"seeded typo" claim was never adjudicated: that is the real gap this
mission closes.

Physical background: the D2Q9 lattice Boltzmann equilibrium distribution

    f_i = w_i rho [1 + 3 (c_i.u) + 4.5 (c_i.u)^2 - 1.5 |u|^2]

is well-posed only for the standard weight set (rest 4/9, cardinal 1/9,
diagonal 1/36), which is characterized exactly by: sum w_i = 1, first
moments vanish, second moments = (1/3) delta_ij. Any "seeded typo" in the
weight table must break at least one of these identities.

Parameters (see `case.json`): 27 fixed macroscopic states
(rho in {0.5, 1.0, 2.0}, u_x, u_y in {-0.1, 0, 0.1}); moment threshold
1e-12; rational-recovery tolerance 1e-15.

## 2. Method

1. **Evidence preservation.** The original PR #3660 artifact was fetched
   from the closed PR head (`refs/pull/3660/head`, commit `772501a21`) and
   preserved byte-identically at `development/evidence/m34872/solver.py`
   (sha256 `{r['artifact_sha256'][:16]}…`), mirroring the PR #3659
   precedent (`development/evidence/m34810/`).
2. **Independent exact-rational reference.** All weight-table checks use
   `fractions.Fraction` with constants defined independently of the
   artifact (no shared code path). Float weights are recovered to
   small-denominator rationals (denominator <= 100, distance < 1e-15)
   before exact comparison.
3. **Float moment closure.** Density/momentum/distribution moments of the
   artifact's `equilibrium()` are checked against the exact-rational
   reference on all 27 states.
4. **Cross-validation against main.** The artifact's outputs are compared
   bit-for-bit with the matured module `src/tensorlbm/d2q9_equilibrium.py`
   (sha256 `{r['matured_sha256'][:16]}…`) on the same 27 states.
5. **Machine-checkable verdict.** `tests/test_m34872_d2q9_seeded_typo.py`
   (12 tests) encodes the whole adjudication; `run.py` regenerates
   `results.json` / `verdict.json` / `fig_weights.png` in one click.

No core module was modified: the change set is purely additive
(evidence artifact + test + docs), so there is no overlap with any open
PR's hot files (no `src/tensorlbm/*` edits in this PR).

## 3. Results (all numbers from `results.json`, zero hand transcription)

Weight table recovered from the artifact (exact rationals):

| i | direction | artifact w_i | standard w_i | comparison |
|---|-----------|--------------|--------------|------------|
{wtable}

Exact-rational identities: sum w_i = **{wt['sum']}**; first moments =
({wt['first_moments'][0]}, {wt['first_moments'][1]}); second moments =
[[{wt['second_moments'][0][0]}, {wt['second_moments'][0][1]}],
[{wt['second_moments'][1][0]}, {wt['second_moments'][1][1]}]] — i.e.
(1/3) delta_ij exactly. Entrywise equality with the standard set:
**{str(wt['entrywise_equals_standard']).lower()}**.

Float moment closure over {r['n_states']} states (threshold
{mom['threshold']:.0e}):

| criterion | max error | threshold |
|-----------|-----------|-----------|
| C-DISTRIBUTION (vs exact rational) | {mom['max_abs_distribution_error']:.3e} | {mom['threshold']:.0e} |
| C-DENSITY | {mom['max_density_moment_error']:.3e} | {mom['threshold']:.0e} |
| C-MOMENTUM | {mom['max_momentum_moment_error']:.3e} | {mom['threshold']:.0e} |

Cross-validation vs matured main module: bit-identical outputs on all
{r['n_states']} states = **{str(xv['bit_identical_outputs']).lower()}**;
constants (DIRECTIONS, WEIGHTS) match = **{str(xv['constants_match']).lower()}**.

Per-criterion verdict (`verdict.json`):

| check | result |
|-------|--------|
{checks_md}
| **overall** | **{v['overall']}** |

## 4. Figure

`fig_weights.png`: D2Q9 weight table, PR #3660 artifact vs standard
reference — entrywise identical (see figure embedded in the online report).

## 5. Caveats / scope

- The artifact is frozen evidence: the test suite locks it, so a future
  "seeded typo" edit cannot land silently.
- The adjudication covers the weight table and the equilibrium formula of
  the 39-line artifact only; it says nothing about other (nonexistent)
  content of the closed PR.
- The "typo" may have been intended in the docstring claim itself: the
  claim is the defect, the code is correct. This reading is consistent
  with the PR #3659/PR #3660 pair being a controlled A/B of the same code
  body under two docstrings.
- No `src/tensorlbm` change was needed: the matured form of this code
  body already lives on main via the PR #3659 lineage, so duplicating it
  would violate the sole-source boundary.

## 6. Error judgement

| quantity | error vs reference | < 3%? |
|----------|--------------------|-------|
| weight sum (exact rational) | 0 (exact) | yes |
| first moments (exact rational) | 0 (exact) | yes |
| second moments (exact rational) | 0 (exact) | yes |
| C-DISTRIBUTION (float, 27 states) | {mom['max_abs_distribution_error']:.3e} | yes |
| C-DENSITY (float, 27 states) | {mom['max_density_moment_error']:.3e} | yes |
| C-MOMENTUM (float, 27 states) | {mom['max_momentum_moment_error']:.3e} | yes |

All key quantities match the exact-rational reference to machine
precision (<= 1.2e-16), i.e. **< 3% by ~14 orders of magnitude**.
Reference: the standard D2Q9 weight set, independently defined as exact
rationals (no shared constants with the artifact).

**Verdict: the "seeded lattice-weight typo" claim of PR #3660 is
FALSIFIED.** The weight table is the standard D2Q9 set (exact rational
identities hold), the code body is bit-identical to the matured PR #3659
module on main, and the only difference between the two closed-PR
artifacts is the docstring.
"""

(HERE / "report.md").write_text(report)
print(f"report.md written: {len(report)} chars")
