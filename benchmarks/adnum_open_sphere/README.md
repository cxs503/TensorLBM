# ADNUM R33b · Finite-inertia sphere with a transient tangent

This standalone TensorLBM verification case uses an open streamwise box.
It tests the momentum-exchange drag and its parameter derivatives at finite
diameter Reynolds number. The earlier [spectral sphere](../adnum_shape)
remains a separate zero-inertia method. Neither the installed solver, the
public API, nor the [sphere registry case](../LBM-SPHERE-DRAG-SN-REFINED)
is changed. The R33b input matrix, time histories, auxiliary stress
reconstruction and axisymmetric Navier–Stokes comparator belong in the
TensorPapers ADNUM evidence archive.

## Run on CPU

Use Python with NumPy, g++ with C++17 and a fresh output directory.
From this directory on x86-64:

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -B test_open.py -v
out=$(mktemp -d)
g++ -std=c++17 -O3 -march=native -mprefer-vector-width=512 -fopenmp-simd \
    -Wall -Wextra -ffp-contract=off open_sphere.cpp -o "$out/sphere"
"$out/sphere" 8 4 8 8 0.08 0.0064 4 1600 50 r quadratic "$out/band.csv" > "$out/history.csv"
```

Arguments, in order, are nominal even D, upstream distance, downstream
distance and full transverse width (last three in D), inlet speed U,
kinematic viscosity nu, physical sphere radius a (cells), total steps,
output interval, seed (off, r, nu), wall (linear or quadratic), and an
optional **new** file path for the final fluid band. A supplied band path
is opened for writing. The seed is the derivative with respect to a single
scalar, with all other inputs held fixed. D sets the box dimensions and
does not change when a is perturbed. Re = 2aU/nu. Exit 2 denotes bad input
or an exception. Exit 3 is a force or probe guard stop. Discard incomplete
histories. The guard is local and does not certify global stability.

## Scheme and output

- Start with uniform flow. Pull D3Q19 populations as deviations from a unit
  rest state. Use constant reference density in the quadratic equilibrium,
  even relaxation time 1/2 + 3 nu, odd relaxation time 1. A stationary
  interpolated wall uses either the linear or quadratic Bouzidi rule.
  The axial momentum exchange sums outgoing and returned populations
  with their signed link directions. The rest-state terms cancel by symmetry.
- Both transverse midplanes and both outer transverse walls are specular.
  Only one quarter of the box is stored. The upstream incoming populations
  are equilibrium values. The downstream incoming populations extrapolate
  the last plane with the density perturbation removed. This is a finite
  domain with an approximate open boundary. Uniform kinetic inflow does
  not enforce an exact integrated mass flux. Symmetry excludes asymmetric wakes.
- A two-component forward jet propagates through viscosity, collision,
  streaming, boundaries, the sphere intersection and force normalization.
  Values at a new fluid/solid classification or interpolation branch need
  separate one-sided checks. The solver does not differentiate the wake root.
- The v1 CSV contains step, solid count in the quarter box, cut-link count,
  number with 2q below one, smallest |2q−1|, interval means of Cd and its
  derivative, axial force and its derivative, then instantaneous recirculation
  length in actual diameters, density perturbation and axial velocity at the
  near-axis probe just beyond 2D. Cd = Fx/(0.5 π a² U²). For seed off, zero
  derivative fields are placeholders for inactive storage, never measured
  gradients. The wake estimate extrapolates the axis speed in squared
  transverse distance and linearly interpolates the first downstream
  negative-to-positive crossing. Zero means no resolved near-sphere reversal,
  −1 denotes an unresolved exit. The final band stores positions and all
  four moment perturbations/velocities plus tangents within five exterior cells.
- The principal arrays occupy 38 scalars per padded cell, twice that with a
  tangent. For D16 and the example box, allow about 260 MB for the primal.

## Verification limits

The NumPy test independently streams a complete box, assigns double
reflections from the physical cells, and compares every axial force for
52 steps. It caught stale yz corner data in the first candidate. All
y reflections must precede z reflections. Other tests cover the early
unbounded stencil, finite differences of complete runs, both wall
choices, inactive tangent parity, fluid samples and invalid arguments.

Before drawing physical conclusions compare successive late windows, box
sizes, D, speed at fixed Re, the pressure and shear contributions and
independent references. An accurate derivative of this discrete trajectory
may still be inaccurate for an unbounded continuum sphere. This experiment
does not establish accuracy for arbitrary bodies, high-Re drag or GPU cost.

### External surfaces

The optional [R33c surface driver](SURFACE.md) accepts cut link positions
or moving surface markers and their directional derivatives. It reuses
the box and TRT update above. The original CLI remains unchanged.
