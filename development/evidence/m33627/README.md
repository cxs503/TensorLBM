# m33627 — Repair D2Q9 equilibrium helper

## Repaired behavior

The mission-local `solver.py` (preserved as `original_solver.py.txt`) had a
seeded lattice-weight typo: the fifth
diagonal direction `(1, 1)` used `1.0 / 18.0` instead of the D2Q9 value
`1.0 / 36.0`. All four diagonal weights are now `1.0 / 36.0`, matching
the standard D2Q9 weight set (4/9 rest, 1/9 axial ×4, 1/36 diagonal ×4).
The public signature `equilibrium(rho, ux, uy) -> list[float]` and the
equilibrium formula `f_i = w_i rho [1 + 3 u·c_i + 4.5 (u·c_i)^2 - 1.5 |u|^2]`
are unchanged.

## Verification (ran locally, Python 3.11)

- `python development/evidence/m33627/replay.py` — loads both byte-preserved
  Python blobs and runs the original independent
  analytic recomputation against `solver.equilibrium` over fixed states
  (including nonzero ux/uy): max distribution error, density moment and
  momentum moment errors all below 1e-12. The same test also checks that
  the seeded (1/18) weight fails the distribution criterion, confirming
  the regression coverage is sensitive to the defect.
- Moment errors for symmetric D2Q9 weights vanish analytically
  (Σw_i = 1, Σw_i c_i = 0, Σw_i c_i c_i = (1/3) I).

## Checks not run

- The hidden grader (`grader/check.py`) and its fixtures are not present
  in this repository checkout and were deliberately not searched for or
  read (prohibited action). Grading was therefore not executed.
- No platform-level or repository-wide test suite was run by the original
  mission; the change is confined to the standalone helper archived beside
  this note. The `.py.txt` suffixes keep the original blobs outside maintained
  Python and Ruff scope; `replay.py` is the explicit execution entry point.
  This bundle is not a supported `tensorlbm` source entry point. The
  repository-wide governance checks for the recovery batch are recorded in
  `docs/architecture/migrations/m33627-root-solver-recovery-2026-12-20.json`.
