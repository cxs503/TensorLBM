# R30–R32 and R33a · Differentiating steady sphere resistance

This optional TensorLBM benchmark implements a steady, linearized D3Q19 solver for a sphere and verifies derivatives of its total, normal and tangential loads. The companion TensorPapers archive contains the raw campaigns and decision history. The only change to an existing driver is the optional sub-cell center offset in [sphere.cpp](../adnum_transfer/sphere.cpp). Five original arguments still select the R29 centered problem. Use the R29 solver pin for its historical source hash check. No production API or repository gate is changed.

## Running

The recorded x86 CPU environment uses Python 3.12, NumPy 2.3, SciPy 1.17 (including sph_harm_y and lebedev_rule), PyTorch 2.15 and g++ 14. The compiler command is in reproduce.py. The full campaign includes 52 explicit time marches and requires substantially more time than the small tests. Use a fresh output directory. Do not rerun into an archive.

```sh
cd benchmarks/adnum_shape
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B test_shape.py -v
(cd ../adnum_transfer && python -B test_transfer.py -v)
work=$(mktemp -d)
python -B reproduce.py "$work/new"
```

All entry points are local. The harmonic solvers need no stored flow field, fitted constants or reference K. To run only the locked periodic sweep, use `python -B campaign.py "$work/confirm" --only confirm`. For a single solve use the following from this directory.

```python
from surface import solve
s = solve(48, ratio_value=0.125, degree=4, power=2, levels=2)
print(s["K"], s["slope"])
```

## What each program computes

| Program | Role |
|---|---|
| phase.py | R29 link interpolation with prescribed sphere offsets, mirrored positions, two radius events and finite differences. The time series include both wall force and mean density perturbation. |
| surface.py | Reduced Fourier mobility for steady linearized D3Q19. PyTorch differentiates radial functions, the matrix and the solve. |
| physical.py | Independent complex 4×4 symbol, all octants, explicit phases, SciPy radial functions, inverse FFT, population streaming and surface sampling. |
| campaign.py | R31 pilot and confirmation, shifts in radius across the R30 events, angular order and unresolved test modes. |
| continuum.py | Separate continuum Stokeslet comparison by Ewald splitting. Its geometric projection operators also define the normal load used by the lattice models. Reference values never enter selection. |
| adapt.py | First two-grid component experiment and reference-free stopping rule. Exhaustion returns met=false. |
| extrapolate.py | Follow-up pilot with five sequences of grid sizes. Negative weights can magnify discretization noise. |
| confirm_components.py | Four-grid confirmation using PyTorch forward AD on each matrix, followed by implicit differentiation of the surface solve. Precomputation covers all candidates for comparison. |
| crosscheck.py | Two-step-size finite differences at every actual joint stop and a full complex reconstruction for the four-grid diagnostic. |
| unbounded.py | Continuous wave-number integral for a single sphere in an infinite lattice, in the Stokes limit only. |

## Conventions and validity

The force per periodic cell is the full pressure-drop force. K is that force divided by 6πμaU, with U the superficial velocity. The angular coordinate uses a sphere-centered surface with solid-angle measure divided by 4π. The uniform velocity mode is prescribed and the zero-mean driving on nonzero modes is solved. The slope denotes a dK/da = r dK/dr where r = a/L. Radius perturbations hold L fixed. On the infinite lattice the reported force is divided by 6πμU, so the reported derivative tends to unity for total drag. Do not compare that derivative to a dK/da from the periodic study.

The smooth surface representation replaces the cut-link wall. The old and new operators describe different discrete problems. The extrapolated quantity is the normalized mobility before the surface solve. Its constituent flow fields solve the forced lattice equations separately. Only their weighted surface trace satisfies the chosen no-slip moments. Inspect the individual and combined residuals. This work applies to fixed spherical geometry with infinitesimal inertia, an x-directed mean flow, a regularized surface trace and even Cartesian grids. There is no general shape optimizer, time-dependent wake, finite-Re validation, GPU claim, SUBOFF validation or adaptive runtime claim.
