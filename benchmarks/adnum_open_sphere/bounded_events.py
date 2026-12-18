"""One-parameter, stationary walls. Optional ADNUM research utilities.

An exclusion is conditional on valid derivative bounds and evaluation errors.
Do not use the output as a proof for a general neural implicit surface.
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Isolation:
    roots: tuple  # (site number, lower parameter, upper parameter, enters)
    unresolved: tuple  # (site number, lower parameter, upper parameter)
    excluded: int
    visited: int


def isolate(level, curvature, start, stop, *, depth=22, guard=1e-12, budget=1000000):
    """Isolate simple sign changes or retain undecided boxes.

    level(ids,t) returns values and path derivatives at indexed sites.
    curvature[i] bounds |F_i''| over the entire interval. guard bounds the
    absolute error of each value and derivative. Caller supplies both bounds.
    The root enclosures are the *initial* monotone brackets, not point roots.
    Exact endpoints, tangencies and exhausted boxes need separate handling.
    """
    m = np.asarray(curvature, dtype=float)
    if m.ndim != 1 or not len(m) or not np.isfinite(m).all() or np.any(m < 0):
        raise ValueError("curvature")
    if not np.isfinite([start, stop, guard]).all() or start >= stop or guard < 0:
        raise ValueError("interval or guard")
    if (
        not isinstance(depth, int)
        or not 0 <= depth <= 48
        or not isinstance(budget, int)
        or budget < len(m)
    ):
        raise ValueError("limits")

    def evaluate(i, a):
        v, g = (np.asarray(x, dtype=float) for x in level(i, a))
        if v.shape != i.shape or g.shape != i.shape or not np.isfinite([v, g]).all():
            raise ValueError("level")
        return v, g

    ids = np.arange(len(m))
    a = np.full(len(ids), float(start))
    b = np.full(len(ids), float(stop))
    left, right = evaluate(ids, a)[0], evaluate(ids, b)[0]
    roots, pending = [], []
    excluded = visited = 0
    for k in range(depth + 1):
        if not len(ids):
            break
        if visited + len(ids) > budget:
            pending.extend(zip(ids.tolist(), a.tolist(), b.tolist(), strict=True))
            break
        visited += len(ids)
        c = a / 2 + b / 2
        r = np.maximum(c - a, b - c)
        v, g = evaluate(ids, c)
        slope = np.abs(g)
        bound = (slope + guard) * r + 0.5 * m[ids] * r**2 + guard
        empty = np.abs(v) > bound
        monotone = slope > m[ids] * r + guard
        reliable = (np.abs(left) > guard) & (np.abs(right) > guard)
        different = (left < 0) != (right < 0)
        found = monotone & reliable & different
        if np.any(empty & found):
            raise ValueError("inconsistent bound")
        for j in np.flatnonzero(found):
            roots.append((int(ids[j]), float(a[j]), float(b[j]), bool(right[j] < 0)))
        empty |= monotone & reliable & ~different
        excluded += int(empty.sum())
        keep = ~(empty | found)
        end = keep & ((k == depth) | (c <= a) | (c >= b) | (monotone & ~reliable))
        for j in np.flatnonzero(end):
            pending.append((int(ids[j]), float(a[j]), float(b[j])))
        keep &= ~end
        ids = np.tile(ids[keep], 2)
        a, b = np.r_[a[keep], c[keep]], np.r_[c[keep], b[keep]]
        left, right = np.r_[left[keep], v[keep]], np.r_[v[keep], right[keep]]
    return Isolation(tuple(sorted(roots)), tuple(sorted(pending)), excluded, visited)


def trace_jump(left, right, radius):
    """Extrapolate two one-sided traces to a fixed interface with local AD.

    Supply (load, slope) at b-radius and b+radius on adjacent branches.
    This estimates a finite jump, never a point derivative at b.
    """
    z = np.asarray([left, right], dtype=float)
    if z.shape != (2, 2) or not np.isfinite(z).all() or not 0 < radius < np.inf:
        raise ValueError("two finite traces and a positive radius required")
    return float((z[1, 0] - z[0, 0]) - radius * (z[1, 1] + z[0, 1]))


def increment(sample, start, stop, events, radius, *, panels=1):
    """Composite midpoint plus independently estimated jumps on an ordered path.

    sample(t) returns (load, local slope). events contains distinct interior
    coordinates, one per simultaneous group. Never samples either endpoint.
    Reverse traversal reverses both signed terms. Budget is 2m+p(m+1)
    samples for m events and p panels per smooth segment.
    """
    if not np.isfinite([start, stop, radius]).all() or start == stop or radius <= 0:
        raise ValueError("path")
    if not isinstance(panels, int) or not 1 <= panels <= 10000:
        raise ValueError("panels")
    ev = np.asarray(events, dtype=float)
    if ev.ndim != 1 or not np.isfinite(ev).all():
        raise ValueError("events")
    bounds = np.r_[min(start, stop), ev, max(start, stop)]
    gaps = np.diff(bounds)
    if np.any(gaps <= 0) or (ev.size and np.any(gaps <= 2 * radius)):
        raise ValueError("unresolved groups")
    direction = 1 if stop > start else -1
    regular = 0.0
    for a, b in zip(bounds[:-1], bounds[1:], strict=True):
        h = (b - a) / panels
        for k in range(panels):
            t = a + (k + 0.5) * h
            if not a < t < b:
                raise ValueError("unresolved midpoint")
            pair = np.asarray(sample(float(t)), dtype=float)
            if pair.shape != (2,) or not np.isfinite(pair).all():
                raise ValueError("sample")
            regular += h * pair[1]
    jumps = []
    for t in ev:
        if not t - radius < t < t + radius:
            raise ValueError("unresolved traces")
        jumps.append(trace_jump(sample(float(t - radius)), sample(float(t + radius)), radius))
    return dict(
        smooth=float(direction * regular),
        jumps=[direction * j for j in jumps],
        total=float(direction * (regular + sum(jumps))),
    )
