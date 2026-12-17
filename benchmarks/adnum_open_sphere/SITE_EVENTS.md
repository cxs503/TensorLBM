# Translating a shape average across stationary site events

The research utility [site_events.py](site_events.py) acts on the scalar path coordinate of a **stationary** implicit wall. It takes numerical callbacks or arrays. There is no dependency on a particular CAD model. The installed solver and the CUT1, IBM1 and time history column layouts are unchanged.

## What is differentiated

Let C(t) denote one discrete scalar load or a complete history along a prescribed one-dimensional shape path. A fixed site in the lattice can switch occupancy at t = b. Treat b as fixed in this path coordinate. For a window centered at a with constant positive half-width h, define

    Q(a) = ∫ K((t−a)/h) C(t) dt / h
    K(s) = 15 (1−s²)² / 16 on [−1,1] and zero elsewhere.

The support runs from a−h to a+h. Integrate separately between sorted, distinct interior event coordinates. The two outer boundaries have derivative one with respect to a. Interior boundaries have derivative zero. On each piece [l,r] with Legendre pair (x,w),

    tᵢ = (1−x) l/2 + (1+x) r/2
    Wᵢ = w (r−l) K((tᵢ−a)/h) / (2h)
    Q′ ≈ Σ [Wᵢ tᵢ′ C′(tᵢ) + Wᵢ′ C(tᵢ)].

The derivative of the kernel argument is (tᵢ′−1)/h. The rule differentiates both the affine coordinates and the quadrature weights. Only within-piece evaluations are required. The kernel is quartic so three or more nodes integrate its normalization exactly in exact arithmetic. Values are centered before contraction with zero-sum derivative weights to reduce cancellation.

`evaluate` returns five fields.

| Field | Meaning |
|---|---|
| mean | Piecewise quadrature of the average |
| local | Weighted pointwise tangents alone |
| derivative | Full derivative of the quadrature as the center translates |
| correction | Full minus local, including quadrature error |
| by_parts | Independent estimate of −∫ K′((t−a)/h) C(t) dt / h² using only loads |

For piecewise smooth C, exact integration gives a correction Σ K((b−a)/h) [C(b+)−C(b−)] / h over all jumps. Limit values at b need not be queried. With a single centered event this identity gives an independent check against nested direct perturbations. Finite quadrature can introduce additional discrepancies. Refine the rule and compare with centered differences of the **same averaged objective**. A small width can amplify sensitivity to a grid jump. Choose width in physical design units, report it and vary it separately.

## Event-detection contract and known blind spots

`scan_sites` is a **sampled sign-change detector**, not a complete root-isolation
algorithm. It only brackets a site when the sampled signs at adjacent panel
endpoints differ. The bisection iteration count refines an existing bracket; it
does not improve the initial event-discovery resolution.

Consequences that must remain explicit in any scientific use:

- An even-multiplicity root (a tangency) has no sign change and can be missed
  even when it lies inside a panel.
- Two or more crossings inside one panel can be missed when the endpoint signs
  agree. Increasing `panels` may reveal them, but no finite panel count proves
  completeness for an unrestricted callback.
- A root exactly at the start, stop, or any sampled panel point is rejected
  with `ValueError("zero on panel")`; it is not returned as an event.
- A close pair may be unresolved at one panelization and resolved at a finer
  one. Report the panel count and a panel-refinement study with every event
  list used in a derivative calculation.

The regression tests record these behaviors, including the tangency miss and
sample-point rejection. They are limitation tests, not evidence that the
detector is complete. A caller requiring guaranteed event isolation must add
problem-specific derivative/interval bounds or a certified root-isolation
method; this generic callback API has neither. Do not silently interpret an
empty event list as proof that the path has no topology changes.

## Runnable example

Run in this directory with Python and NumPy. A unit jump superimposed on a decreasing ramp reverses the sign of the derivative near the jump.

```python
import numpy as np
from site_events import scan_sites, split_rule

def field(indices, t):
    return 0.013 - t

events = scan_sites(field, [[1, 0, 0]], -0.1, 0.1, panels=16)
b = events[0].t
rule = split_rule(b, 0.05, [b], order=5)
v = -rule.nodes + (rule.nodes > b)
out = rule.evaluate(v, -np.ones_like(v))
np.testing.assert_allclose(out["local"], -1.)
np.testing.assert_allclose(out["derivative"], -1. + 15./(16*0.05))
```

For neural walls supply a callback evaluated on integer indices and matching parameter arrays. Apply the cell-center coordinate shift and scale in that callback. Negative values denote solid sites. A sign change is bracketed, then bisected in a batch. A zero on a panel boundary raises an exception. Resample with different panels. Coincident events must be grouped by the caller after examining the geometry. Repeated or unordered quadrature breaks are rejected. Nodes are strictly interior. Events at support endpoints require a new partition. Verify the site and link signatures at the sampled quadrature nodes. A sign scan can miss a tangency or a pair contained in a single panel. The test suite includes this failure mode.

## Large-domain and parallel surface runs

```sh
out=$(mktemp -d)
g++ -std=c++17 -O3 -march=native -ffp-contract=off -Wall -Wextra \
    -fopenmp -DADNUM_PARALLEL -DADNUM_WIDE surface.cpp -o "$out/flow"
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python test_site_events.py -v
```

- `ADNUM_PARALLEL` requires OpenMP. The regular collision and pull sweep partition z planes with one writer per lattice cell. Force, boundary, halo and marker operations stay ordered. Serial builds remain available.
- `ADNUM_WIDE` selects 6D upstream, 12D downstream and full width 12D. The original box uses 4D, 8D and 8D. Only the wide, unseeded surface executable allows even D above 24 up to 32. Above 24 it accepts up to 768 IBM1 markers. The geometric cut extractor permits up to D32. The separate planar alignment convenience routine retains its 512-ray cap. Supply a valid IBM1 packet directly for larger counts. The R38 fixed-ray driver in TensorPapers performs the marker placement.
- Surface command syntax is `flow D radius nu steps interval seed packet`. See [the original study](README.md), [shape packets](CUT_SHAPE.md) and [interpolants](SMOOTH_RETURN.md). Keep the binary flags with the input record. Inlet speed is 0.08. The D32 wide box has 21,753,608 padded sites. Two sets of nineteen FP64 populations alone consume about 6.16 GiB per run. Run the two methods serially on small-memory hosts and allow additional headroom. Use the original small box and ADNUM_RETURN=2 to reproduce the separate R38 smooth event test.
- Nine additional unit tests cover signed events, misses, analytic jumps, multi-component histories, rejected inputs, D32 geometry, oversize rejection and serial/OpenMP histories including AD. With the earlier five test modules, 42 local CPU tests passed. In the R38 D20 pair the first 32 interval records from the wide parallel build matched R37 byte for byte. See cxs503/TensorPapers, papers/adnum-classical-numerics/evidence/R38 for inputs, time and grid comparisons. No general speedup is assumed.

The raw force can remain discontinuous. This utility does not give its pointwise derivative at a switch. Varying the underlying path, moving the events independently of the window, differentiating the half-width, general moving-body dynamics and high-Reynolds-number hull validation are outside this contract.
