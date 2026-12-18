# Resolving stationary wall events along one design coordinate

The optional ADNUM module `bounded_events.py` provides solver-local diagnostics for a finite displacement along a scalar design path. Existing `scan_sites`, `split_rule`, CUT1/IBM1 and installation defaults are unchanged. The condition tested is occupancy at a lattice site. Changes in reflection branches, moving walls, bifurcations of the flow solution and the continuous derivative of drag are outside the isolation contract.

## Excluding or isolating a root

For a site function F, take its midpoint value and derivative on a panel of radius r. Assume an upper bound M on |F''| there, plus an absolute evaluation error allowance e for both F and F'. Exclude zero when |F(c)| > e + r (|F'(c)| + e) + M r²/2. When |F'(c)| > Mr + e, monotonicity reduces the question to the signs of the endpoints outside their error bands. An opposite pair brackets exactly one simple crossing. Otherwise subdivide or record an unresolved box. A root on a shared endpoint may be recorded twice as unresolved. Depth and work limits never silently turn an undecided interval into a negative decision.

This is conditional numerical screening, not outward-rounded interval arithmetic. It cannot certify a curvature bound or floating-point error supplied by the caller. Resolve all boxes before interpreting the roots as an exhaustive list. Refine the monotone brackets independently and group simultaneous crossings by their geometry, not by proximity alone. Validate that the supplied sites cover the entire possible solid.

## Reconstructing a finite change

For a known event b and radius r, sample the load and its local AD slope at b−r and b+r. Extrapolate each side to b. The difference of the two one-sided traces estimates the jump with absolute error bounded by (M_left + M_right) r²/2 for bounds on the second derivatives of the **load** on those two open branches. These differ from the geometric curvature bounds used in root isolation. The two probes must lie on the correct branches. Noise, event location error, or additional knots can dominate as r decreases.

`increment` integrates local slopes by composite midpoint on each segment and adds one jump per distinct event coordinate. On smooth pieces with third derivative of the load bounded by B, the midpoint contribution to the absolute error is at most the sum of B L³/(24 p²) over segments of length L with p panels. Include all relevant knots before using that bound. No endpoint load enters this prediction. Reverse traversal flips its sign. Compare its prediction with separately computed endpoints. It does not create a derivative at the jump.

Run from this directory with NumPy installed.

```sh
python test_bounded_events.py -v
python test_site_events.py -v
```

A minimal example with a descending local derivative and an increasing total load is

```python
from bounded_events import increment

def probe(t):
    return -t + 3 * (t > 0.1), -1.0

result = increment(probe, -1, 1, [0.1], 1e-4)
assert abs(result["smooth"] + 2) < 1e-12
assert abs(result["total"] - 1) < 1e-12
```

The matched numerical experiment belongs to the TensorPapers ADNUM R40 evidence directory. The validation target is the discrete finite increment on static geometries. No Reynolds-number transfer or engineering accuracy follows from the unit tests.
