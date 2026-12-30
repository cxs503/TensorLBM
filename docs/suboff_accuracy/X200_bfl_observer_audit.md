# X200 BFL force-observer ordering audit

## Scope and method

This audit evaluates pre-wall and post-wall control-volume force observers on
identical D3Q19 BGK SUBOFF trajectories.  The primary L=20 arm isolates the
observer algebra and has 794 analytic
BFL links.  Because its voxel Cb differs from the analytic value by
13.6585621608%, its C_T is diagnostic
only.  A paired L=30 arm provides the geometry-qualified diagnostic with Cb
difference 0.719601306375%.
The stair arm is the negative control.  Only total x force and its C_T
normalization are reported; no pressure/friction split is used.

## Results

| quantity | L=20 BFL | L=20 stair |
|---|---:|---:|
| pre-wall mean C_T | 0.226174902591 | 0.199263039249 |
| post-wall mean C_T | 0.151344777338 | 0.199263039249 |
| mean post-minus-pre Fx | -0.015752482228 | 0 |
| max identity absolute residual | 0 | 0 |
| max identity relative residual | 0 | 0 |
| stationarity | 未定常 | 未定常 |

The BFL identity is `F_post - F_pre + delta_P_BFL = 0`.  The maximum absolute
residual is 0 lattice momentum units and
the maximum relative residual is 0.
The stair pre/post difference is at most
0 lattice momentum units.

The predeclared positive mean sign was **falsified**: the L=20 BFL samples have
12 positive,
18 negative, and
0 zero post-minus-pre differences.  The
signed identity itself remains exact, so the observer-order correction is
supported without claiming a universal force sign.

## Geometry-qualified diagnostic at L=30

| quantity | BFL | stair |
|---|---:|---:|
| pre-wall mean C_T | -0.0956779617914 | 0.176405951396 |
| post-wall mean C_T | 0.180095769425 | 0.176405951396 |
| max identity absolute residual | 0 | 0 |
| stationarity | 未定常 | 未定常 |

## Geometry and stationarity qualification

- L=30 requested/analytic L/D: 8.57 /
  8.57.
- L=30 voxel Cb difference: 0.719601306375%.
- Warm-up: 0.006415002991 flow-through times.
- Sample-window fraction: 0.75.
- Complete flow-through blocks: 0.

All C_T values are **未定常** and are not eligible for an error budget or an
experimental-accuracy claim.  No experimental reference is used at Re=1000.

## Disposition

The paired identity supports the H5-r2 observer-order correction: BFL momentum
transfer must be included by observing after the wall operator, while stair is
order-invariant.  The predicted mean sign is falsified.  Status: pending
independent review.
