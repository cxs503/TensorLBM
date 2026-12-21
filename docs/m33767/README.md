# T1-L2-poisson-mms — 2D Poisson manufactured-solution solver

## Problem
`-laplacian(u) = f` on `(0,1)^2`, homogeneous Dirichlet on `x=0` and `y=0`,
`u = 0.1*x*y` on `x=1` and `y=1`.
Manufactured solution `u = sin(pi*x)sin(pi*y) + 0.1*x*y`,
so `f = 2*pi^2*sin(pi*x)sin(pi*y)`.

## Method
- Second-order five-point finite differences on `N x N` interior nodes
  `x_i = (i+1)/(N+1)`, `y_j = (j+1)/(N+1)` (indexing `ij`).
- Non-homogeneous top/right boundary values are folded into the RHS.
- Matrix-free conjugate gradients, residual tolerance `1e-13` (relative),
  max iterations `50*N^2`; only NumPy + stdlib.

## Results (from `result.json`, produced by `python run.py`)
| N | relative discrete L2 error |
|---|---|
| 32 | 7.253956960821456e-04 |
| 64 | 1.868848060985031e-04 |

Observed order `log(e32/e64)/log(2)` = 1.9566.

## Acceptance
- C-L2-64: `1.87e-4 <= 1e-3` — PASS
- C-ORDER: `1.9566 >= 1.9` — PASS

## Independent verification
- Linear-system residual `max |A u - b|` = 9.0e-12 (N=32), 4.1e-11 (N=64)
  against `max|f| ~ 19.7`.
- Boundary values on all four edges checked against the specified data.
- `result.json.source_sha256` equals `sha256(solver.py)`.
- `fields.npz` keys: `x_32, y_32, u_32, x_64, y_64, u_64` with `u_N` shape `(N,N)`.
