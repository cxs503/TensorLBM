# R36 · Differentiable Bouzidi links from an implicit surface

This optional benchmark extends [the surface driver](SURFACE.md). The installed TensorLBM API and both packet formats stay unchanged. The Python adapter takes a batch evaluator F in units of nominal diameter. A negative value is solid. For each fluid node p with a solid neighbour, set e = cᵢ/D. Solve F(p+q e,t) = 0 in 0 < q < 1. Implicit differentiation at fixed lattice coordinates gives

    dq/dt = −F_t / (∇F · e).

F_t is the partial derivative of the field at a fixed spatial position. For an implicit surface carried by an imposed velocity V it is −∇F · V. The existing quadratic boundary takes 2q and 2dq/dt, then differentiates the interpolation, momentum exchange, collision and all time steps. The shape seed holds nominal area and viscosity fixed. The driver uses the same 19 velocities, ordering, transverse symmetry and cell centers as the original sphere. CUT1 retains a sharp interface even for a neural field. There is no IBM offset in the cut geometry.

## Minimal run from this directory

The following ellipsoid preserves volume and is independent of the neural evaluator used by the paper. It exercises the same interface.

```sh
set -eu
out=$(mktemp -d)
g++ -std=c++17 -O3 -fopenmp-simd -ffp-contract=off surface.cpp -o "$out/flow"
python - "$out/shape.txt" <<'PY'
from pathlib import Path
import sys
import numpy as np
from cut_shape import cuts, local_stencil

def at(t):
    rate = np.array([-2., 1., 1.])
    w = np.exp(t * rate)
    def field(x, grad):
        value = (x*x) @ w - 0.25
        if grad:
            return value, 2*x*w, (x*x) @ (rate*w)
        return value
    return cuts(field, 8)

left, wall, right, trials = local_stencil(at, [1e-4, 1e-5, 1e-6])
print(wall.diagnostics(), trials)
Path(sys.argv[1]).write_text(wall.packet())
PY
"$out/flow" 8 4 0.0064 1600 50 shape "$out/shape.txt"
python test_cut_shape.py -v
python test_surface.py -v
python test_open.py -v
python test_wall_alignment.py -v
```

## Domain of use

- Stationary, centered, resolved near-spheres only. The callback must enforce transverse symmetry. We query a bounded box, require a closed sampled body, and reject ambiguous nodes, nonfinite results, grazing links and sampled reversals. The C++ reader separately verifies upstream fluid stencils. Quarter probes cannot prove uniqueness or detect an interface hidden between two equal-sign sites. Resolve thin features independently.
- An occupancy or link change invalidates a centered derivative. Even when occupancy is fixed, q = 1/2 changes the interpolation expression. Compare the actual signed topology and branch arrays via their hashes, never just counts. The local step finder shrinks perturbations using geometry only. Its three samples cannot rule out a pair of intervening events. No smoothing or derivative across a jump is claimed.
- For equal Re, geometry, time, box and normalization, two_grid(D1,D2,C1,C2,order=2) is the extrapolation (D2² C2 − D1² C1)/(D2² − D1²). It assumes a leading squared mesh term. Keep raw grids, alternate pairs and an order-one sensitivity check. The extrapolation also carries residual time and domain errors.
- Default odd relaxation rate is one. Optional compiler flags -DADNUM_TRT_16=0, 2 or 3 select BGK, Λ=1/8 or Λ=3/16. Λ=(τ_even−1/2)(τ_odd−1/2), τ_even=1/2+3ν. These research controls change the bulk operator. Do not reuse the default IBM planar offset with a different collision. In the neural D8 test at Re 100 the 3/16 build stopped as unstable. No automatic fallback or universal recommendation is provided.

## Evidence

R36 in TensorPapers contains the frozen-field callback, paired data and NS comparisons. With 16 cells per diameter at Re 100, the default cut result 1.130229 is 3.41% above the 112×80 fitted comparison. The D8/D16 second-order estimate differs by −0.37%. This is a finite-domain research result. The local tests cover analytic roots, branch and site changes, the derivative of the force history and independent full-box kinetic updates over 52 steps.

Method references are Bouzidi, Firdaouss and Lallemand, [Physics of Fluids (2001)](https://doi.org/10.1063/1.1399290) and Marson et al., [Physical Review E (2021), equations 7–9](https://doi.org/10.1103/PhysRevE.103.053308).
