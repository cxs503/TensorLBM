# R37 · Two continuous return rules and a discrete event diagnostic

These opt-in flags apply to the stationary quadratic path of the research drivers [surface.cpp](surface.cpp) and [open_sphere.cpp](open_sphere.cpp). The installed library, input formats, linear path and default quadratic Bouzidi calculation remain unchanged. The [CUT1 contract](CUT_SHAPE.md) supplies h = 2q and its tangent in lattice link units. A changed wall rule **must** be matched to its build. A packet has no build identifier.

## Return interpolation

Let A be the outgoing population at the fluid node, N and F those one and two nodes behind it. Let B and R denote the reverse population here and one node behind. The interpolation target on the reflected characteristic is h−1.

- No flag gives the original two quadratic Bouzidi polynomials from [1]. The left polynomial uses nodes −2,−1,0 with values F,N,A. The right one uses 0,h,h+1 with values A,B,R.
- `-DADNUM_RETURN=1` selects `central`. Use the fixed interpolation nodes −1,0,h with values N,A,B. This gives A + (1−h)(N−B)/(1+h), the stationary central linear interpolation (CLI) formula [2]. No claim of a new CLI scheme is intended.
- `-DADNUM_RETURN=2` selects `smooth`. Retain the original left formula for h ≤ 0.75 and the right one for h ≥ 1.25. Within the interval let u = 2(h−0.75). Use L + u²(3−2u)(RHS−L). Both formulas return A at the midpoint. The weight and its first derivative join the outer constants. The width was fixed for a research comparison, without fitting any force targets.

The adaptive stencil accepts half-link changes only with the corresponding smooth rule. Use `local_stencil(sample, trial_steps, rule="smooth")` and `wall.packet(rule="smooth")` with the matching binary. A change of **sites or links** remains disqualifying. For the original default, half-link events remain disqualifying too. These checks cover interpolation signatures at sampled locations. They cannot detect a nonsmooth user callback. In particular, folding a learned field using absolute coordinates may create a derivative jump where a link meets a symmetry plane. The R37 study separates this effect using TensorCAD's optional even extension.

## Finite change through one isolated site event

Call `event_balance(width, outer, inner, slope_left, slope_right, change_outer, change_inner)`. Center all quantities on a resolved event. The width is half the prediction interval and the slopes are the local AD values at its two half-interval midpoints. Supply measured right-minus-left changes at two nested offsets, using the same grid, normalization, averaging time and solver. The helper estimates a jump by extrapolating those changes linearly to zero. It returns the integrated regular contribution, the jump and their sum. The endpoint change must be measured separately for validation. With multiple events, ambiguous links or large variation within an interval, first subdivide and inspect the stencils. This is a diagnostic of a discrete finite load change. It does not assign a classical derivative to a jump.

## Reproduce

From this directory on a C++17 and NumPy host, use the following commands.

```sh
set -eu
out=$(mktemp -d)
g++ -std=c++17 -O2 -ffp-contract=off -DADNUM_RETURN=2 open_sphere.cpp -o "$out/flow"
"$out/flow" 6 2 3 4 0.06 0.02 3 52 1 r quadratic
python test_smooth_return.py -v
python test_cut_shape.py -v
python test_open.py -v
python test_surface.py -v
python test_wall_alignment.py -v
```

Tests include an independent full-box NumPy update using direct polynomial reconstruction over 52 steps, radius tangents, the two blending endpoints and exact half link, failure handling and an affine jump identity. The earlier R36 default build and the enlarged-box build matched byte-for-byte on the originating compiler and CPU. These comparisons cannot establish physical validity.

In a neural D8 case at Re 100 the original return gave one-sided stretch slopes differing by 0.004534 at a half-step of 1e−6 around one half-link crossing. The blended return reduced this to 0.0000791 on the hard-folded field. At a different crossing with an extra solid site the same blended return still changed Cd by about 0.00170. The separate TensorPapers R37 evidence records geometry, raw intervals, three fitted reference grids and the limits of these claims. The new formulas have not been verified on moving walls, near-contact geometry, general ship surfaces or high-Re flows.

## Method sources

1. Bouzidi, Firdaouss and Lallemand (2001), [Momentum transfer of a Boltzmann-lattice fluid with boundaries](https://doi.org/10.1063/1.1399290).
2. Ginzburg, Verhaeghe and d’Humières (2008), Commun. Comput. Phys. 3, 427 ff. The stationary CLI formula is reproduced in E. Fattahi Evati, [TUM dissertation, Eq. 3.60](https://mediatum.ub.tum.de/doc/1338827/381052.pdf#page=57).
