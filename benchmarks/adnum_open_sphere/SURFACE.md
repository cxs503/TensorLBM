# ADNUM R33c · External surfaces in a symmetric open box

This optional CPU experiment compares two coupling methods on the R33b
D3Q19 lattice. The source of the surface can be analytic or learned.
The flow solver consumes a plain text packet. It never loads a neural
network or needs a private cross-repository import. The companion study
in TensorPapers produces both kinds of packet using the same TensorCAD
conditional TSDF. This module only changes an optional benchmark.

## Run

From this directory use a C++17 compiler, Python 3 and NumPy.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -B test_open.py -v
python -B test_surface.py -v
out=$(mktemp -d)
g++ -std=c++17 -O3 -march=native -mprefer-vector-width=512 -fopenmp-simd \
    -Wall -Wextra -ffp-contract=off surface.cpp -o "$out/solver"
# Small projection test with a reflected marker, no claim of a closed body.
printf 'IBM1 1 1e-5\n1.50 .3 .50 .2 1.22 .4\n' > "$out/marker.txt"
"$out/solver" 6 3 .009 24 1 r "$out/marker.txt"
```

Compile only surface.cpp for this entry point. It includes open_sphere.cpp
with its main suppressed and omits the default sphere initialization.
Running open_sphere.cpp by itself preserves the R33b argument list and wall.
Numerical results for complete bodies require a complete surface packet.

## Arguments and scaling

Provide nominal diameter D in cells, reference radius a, lattice viscosity
nu, number of steps, sampling interval, seed and packet path. The box uses
4D upstream, 8D downstream, 8D transverse width, speed 0.08, symmetric
quarter storage, the R33b inlet and outlet and slip outer walls. D must
be even in [6,24], 0.41D < a < 0.59D. The cut wall or markers define the
body. The radius argument sets the reference area, never the zero set.
Cd = Fx / (0.5 pi a^2 U^2). Evolve a new flow for each changed geometry.

- off disables tangent propagation, including the payload tangents.
- r supplies da=1 and dnu=0. Set the packet tangents to the derivative
  with respect to the state in lattice radius units.
- joint supplies da=1 and dnu=nu/a. This preserves nominal Re.
- nu supplies da=0 and dnu=1. Use an all-zero geometry tangent for a pure
  viscosity direction. Each active mode propagates all supplied tangents.
- shape (R35) supplies da=0 and dnu=0 with tangent propagation enabled.
  Use this mode for an independently deformed boundary at fixed reference
  area and viscosity. Supply derivatives of the coordinates in IBM1 or
  of the doubled link fractions in CUT1 with respect to the design parameter.
  Both the nominal lattice box and reference radius stay fixed. A zero
  geometry tangent must give a zero force and coefficient tangent. As in
  other modes, derivatives across changes of the cut topology are invalid.

For example, with the marker and executable from the run section above,

```sh
"$out/solver" 6 3 .009 24 1 shape "$out/marker.txt"
```

For the same marker payload, the r and shape force derivatives agree.
The shape coefficient derivative exceeds the r derivative by 2 Cd / a
because only r differentiates the reference area. Marker motion tangent
to a smooth surface can still affect a finite set of discrete constraints.
Check this effect separately from finite differences of the same program.

## Surface packet v1

All coordinates are relative to the same center. Cell (i,j,k) is at
(i+0.5,j+0.5,k+0.5), with i signed and j,k nonnegative. Symmetry reflects
the two transverse coordinates. The streamwise coordinate is not reflected.

**CUT1** begins with CUT1, number of solid cells and zero. Supply that
many rows of integer i j k, then the count of oriented cut links. Supply
one row per link with fluid i j k, D3Q19 direction index q (1..18 in the
included cx,cy,cz tables), twice the fraction along the link and twice its
directional derivative. Fractions are strictly inside (0,1). The driver
checks coverage and both upstream stencil nodes. It uses R33b quadratic
Bouzidi reconstruction and momentum exchange. A changed list of solids
invalidates differentiation across the event. The driver cannot tell if
a source field has multiple roots between two adjacent sites.

**IBM1** begins with IBM1, marker count (1..512) and a positive Gram
regularization up to 0.1. Each row holds x dx y dy z dz in cells and
directional derivatives. Markers in this study are ordered on polar rings,
with fixed count and correspondence during perturbations. They need not
coincide with any lattice sites.

After the ordinary update, interpolate each velocity component using a
tensor product of the interpolating Keys cubic kernel (parameter −1/2).
Fold the transverse stencil into the stored quadrant, reversing the normal
velocity across each symmetry plane. Call the resulting component operator J.
Solve (J Jᵀ + ε I) λ = J u using a single Cholesky factorization per
component and geometry. Transfer Jᵀ λ back to the lattice by subtracting
3 wq cq·(Jᵀ λ) from the populations. The velocity correction conserves
density. Its discrete axial impulse is 4 sum λx because the axial rows
partition unity. Differentiate the kernel, factorization, solves, spread,
entire trajectory and normalization with the forward jet. No parameter in
this procedure was fitted to a drag target.

## Outputs and limitations

CSV contains the time step, interval mean Cd, its tangent, interval mean
axial force and tangent, solid/link/lower-branch/marker counts, instantaneous
largest post-projection slip component, cumulative maximum absolute
impulse or projection residual (including tangents), and density
perturbation and axial velocity at the downstream probe. Zero is a
placeholder for inactive diagnostics, including slip in CUT1. Exit code 2
includes invalid data and probe or residual guard stops. Discard incomplete
histories. A local probe does not establish global stability.

The full-box test independently advances eight steps with four reflected
sets of markers. Additional tests cover a kernel support change, combined
radius/viscosity changes, viscosity only, inactive seeds, cut topology and
rejected records. These are implementation checks. For the immersed method
the fictitious interior fluid also receives impulse. The initial impulse
and transient force are not interchangeable with a solid-wall traction
integral. Small marker slip alone cannot establish no leakage between
markers. Test marker spacing, grid, time and domain separately. The study
does not validate wall stress, arbitrary asymmetric shapes or high-Re flows.
