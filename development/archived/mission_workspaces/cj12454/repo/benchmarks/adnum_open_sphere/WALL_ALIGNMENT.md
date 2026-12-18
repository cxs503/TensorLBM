# ADNUM R34 · Effective wall of a Keys projection

This is an optional preprocessing experiment for [IBM1](SURFACE.md).
It moves the coupling points while keeping the reference area and physical
radius. The C++ solver, defaults and CUT1 path are unchanged. Use Python
3.10+ and NumPy. From this directory run

```sh
export OPENBLAS_NUM_THREADS=1
python -B test_wall_alignment.py -v
python -B planar_shear.py
python -B test_surface.py -v
python -B test_open.py -v
```

## Reference problem

Consider steady linear shear, one marker per unit tangential cell in a
plane at phase t in [0,1]. Tangential interpolation sums to one. Let p be
the four weights of the normal Keys kernel at nodes −1 through 2. The odd
relaxation rate is one, the even time is τ = 1/2 + 3ν. Write u for the
post-projection axial velocity, s for the outgoing shear mode and λ for
the sheet impulse. In the linearized D3Q19 update the incoming axial
momenta from the two neighboring planes are

    P_i = u_(i−1)/6 + s_(i−1)/2
    M_i = u_(i+1)/6 − s_(i+1)/2
    u_i/3 = P_i + M_i − p_i λ
    s_i = (1−1/τ)(P_i − M_i)
    pᵀu = ε λ

Use zero gradient below the sheet, unit gradient above it and constant
far-field s on each side. The diagnostic in planar_shear.py solves this
system directly, constructing p independently. It measures the upper
linear intercept relative to t. To obtain the closed form, eliminating s
gives a second difference of u proportional to the spread impulse plus
a local second difference of p. Substitution gives λ = ν and

    u_i = C + i/2 + [Σ_j p_j |i−j| + (1−τ) p_i]/2.

The constraint fixes C. Since Σp = 1 and Σj p_j = t, the upper line is
u = y − t − b, with

    b = [Σ_ij p_i p_j |i−j| + (1−τ) Σ_i p_i²]/2 − ν ε
    ∂b/∂ν = −1.5 Σ_i p_i² − ε.

Average over t with four Gauss points. The integrands have degree at most
six. No flow labels enter the average. The steady planar solution tests
the algebra and its implementation, not the transfer to a curved surface.

## Use with radial zero sets

Supply fixed unit rays in the stored quadrant. Arrays radius and rate
have one entry per ray, in lattice units and per unit seed, respectively.
Keep the original nominal radius in the driver. For a changing viscosity
the tangent of the displacement must be included even for a fixed field.

```python
import numpy as np
from wall_alignment import EPS, aligned_rays

def packet(unit_rays, radius, rate, nu, dnu):
    rows = aligned_rays(unit_rays, radius, rate, nu, dnu)
    return f"IBM1 {len(rows)} {EPS}\n" + "".join(
        " ".join(map(str, row)) + "\n" for row in rows
    )

# r seed uses the field's actual radial rate and dnu=0.
# nu seed uses np.zeros_like(radius) and dnu=1 for a frozen field.
```

The returned coordinates are (radius − mean b) times the ray, and the
rate is (rate − mean ∂b/∂ν times dnu) times the same ray. Use this once,
on the original surface. The approximation assumes a locally planar
wall and a near-radial normal. Tangential marker density, curvature,
lattice orientation, interior circulation and the finite outer boundary
can all invalidate that transfer. Always compare unchanged geometry
and multiple marker spacings. A co-dilating grid changes the viscosity
in lattice units and keeps the shape sampling fixed. It cannot test the
response to a local shape edit.
