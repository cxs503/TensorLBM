# LBM-POISSON-MMS-2D

2D Poisson manufactured-solution benchmark (method of manufactured solutions).

Solve `-laplacian(u) = f` on `(0,1)^2` with Dirichlet data `u=0` on
left/bottom and `u=0.1*x*y` on right/top, using the manufactured solution

```
u(x, y) = sin(pi*x)*sin(pi*y) + 0.1*x*y,   f = 2*pi^2*sin(pi*x)*sin(pi*y)
```

(`-laplacian(0.1*x*y) = 0`, so the linear component only enters through the
boundary data.)

## Method

- Second-order five-point finite differences on an `N x N` interior grid,
  `h = 1/(N+1)`; boundary contributions are moved to the right-hand side
  (`solver._rhs_with_boundary`).
- The symmetric positive-definite system is solved with
  Jacobi-preconditioned conjugate gradients to a relative residual tolerance
  of `1e-13` (2000-iteration cap) — `solver.solve`.
- Pure NumPy + standard library; no external solver dependency.

## Convergence ladder

`run.py` solves N = 32 / 64 / 128, computes the relative discrete L2 error
against the analytic manufactured solution and the observed convergence
orders, and writes `results.json`, `verdict.json`, `convergence.png` and
`fields.npz` next to this file.

Predeclared gates (fixed before running; no threshold tuning afterwards):

| gate | criterion | threshold |
|------|-----------|-----------|
| G1 | relative L2 error at N=64 | <= 1e-3 |
| G2 | observed order 32->64 | >= 1.9 |
| G3 | observed order 64->128 | >= 1.9 |

## Reproduce

```
python run.py        # exit 0 iff all gates pass
pytest tests/test_poisson_mms_2d.py
```

## Provenance

Re-landing of closed PR #3658 (mission m33768, anchor
AGENTBENCH-T1-L2-poisson-mms-rep2) under mission m34608: the verified
`solver.py` is reused verbatim (its sha256 is recorded in `results.json` and
must match the PR #3658 anchor `e7fd8c94...`), the deliverables are moved out
of the repository root into this benchmark directory, and a test suite is
added.
