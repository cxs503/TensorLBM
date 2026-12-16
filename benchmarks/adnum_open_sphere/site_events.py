"""Site events for scalar shape paths and a differentiated local average.

The scalar parameter translates the integration window along a fixed path.
The event locations in path coordinates must therefore stay fixed. This
module neither changes the LBM state nor smooths the raw pointwise force.
"""

from dataclasses import dataclass

import numpy as np
from numpy.polynomial.legendre import leggauss


def _require(condition, reason):
    if not condition:
        raise ValueError(reason)


@dataclass(frozen=True)
class Crossing:
    site: tuple[int, int, int]
    t: float
    enters: bool
    bracket: tuple[float, float]


def scan_sites(field, sites, start, stop, panels=32, iterations=42):
    """Bisect sign changes at stationary lattice sites (negative means solid).

    field receives (N,3) integer lattice indices and N parameters and must
    return one finite scalar per row. The caller owns all coordinate maps.
    A sample exactly on the surface is ambiguous. Reject and change the
    panelization. Compare at multiple resolutions to check detection.
    """
    pts = np.asarray(sites)
    _require(
        pts.ndim == 2 and pts.shape[1] == 3 and len(pts) > 0 and pts.dtype.kind in "iu", "sites"
    )
    _require(len(np.unique(pts, axis=0)) == len(pts), "duplicate site")
    _require(np.isfinite([start, stop]).all() and start < stop, "path")
    _require(
        isinstance(panels, int)
        and 1 <= panels <= 100000
        and isinstance(iterations, int)
        and 1 <= iterations <= 60,
        "sampling",
    )

    def evaluate(p, t):
        v = np.asarray(field(p, t), dtype=float)
        _require(v.shape == (len(p),) and np.isfinite(v).all(), "field")
        return v

    ids, lower, upper, incoming = [], [], [], []
    old = None
    prev = start
    for t in np.linspace(start, stop, panels + 1):
        v = evaluate(pts, np.full(len(pts), t))
        _require(np.all(v != 0), "zero on panel")
        sign = v < 0
        if old is not None:
            changed = np.flatnonzero(sign != old)
            ids.extend(changed)
            lower.extend([prev] * len(changed))
            upper.extend([t] * len(changed))
            incoming.extend(sign[changed])
        prev = t
        old = sign
    if not ids:
        return []
    points = pts[ids]
    a, b = np.array(lower), np.array(upper)
    direction = np.array(incoming)
    for _ in range(iterations):
        mid = 0.5 * (a + b)
        val = evaluate(points, mid)
        same = (val < 0) == direction
        a = np.where(same & (val != 0), a, mid)
        b = np.where(same | (val == 0), mid, b)
    return sorted(
        [
            Crossing(
                tuple(map(int, p)), float((lo + hi) * 0.5), bool(enter), (float(lo), float(hi))
            )
            for p, lo, hi, enter in zip(points, a, b, direction, strict=True)
        ],
        key=lambda e: (e.t, e.site),
    )


@dataclass(frozen=True)
class SplitRule:
    nodes: np.ndarray
    weights: np.ndarray
    node_rates: np.ndarray
    weight_rates: np.ndarray
    kernel_rates: np.ndarray

    def _sum(self, data, weights):
        a = np.asarray(data, dtype=float)
        _require(
            a.ndim > 0 and len(a) == len(self.nodes) and a.size and np.isfinite(a).all(), "samples"
        )
        # Center differences for the two derivative formulas whose weights sum to zero.
        return np.tensordot(weights, a, axes=(0, 0))

    def mean(self, values):
        return self._sum(values, self.weights)

    def evaluate(self, values, slopes):
        """Leading dimension follows nodes. Other dimensions are observables."""
        _require(np.shape(values) == np.shape(slopes), "matching samples")
        mean = self.mean(values)
        local = self.mean(slopes)
        diff = np.asarray(values, dtype=float) - mean
        total = self._sum(slopes, self.weights * self.node_rates) + self._sum(
            diff, self.weight_rates
        )
        return dict(
            mean=mean,
            local=local,
            derivative=total,
            correction=total - local,
            by_parts=self._sum(diff, self.kernel_rates),
        )


def split_rule(center, width, events, order=5):
    """Integrate the biweight average on center ± width with fixed inner events.

    No finite differences or premeasured jumps enter this derivative. Each
    subinterval uses Legendre quadrature and evaluates a local load/tangent.
    The result differentiates this quadrature with respect to center. The
    integration-by-parts estimator has a distinct quadrature error.
    """
    _require(np.isfinite([center, width]).all() and width > 0, "window")
    _require(isinstance(order, int) and 3 <= order <= 64, "order")
    a, b = center - width, center + width
    inner = np.asarray(events, dtype=float)
    _require(
        inner.ndim == 1 and np.isfinite(inner).all() and (inner > a).all() and (inner < b).all(),
        "interior events",
    )
    edges = np.r_[a, inner, b]
    _require((np.diff(edges) > 0).all(), "strict event order")
    rate = np.r_[1.0, np.zeros(len(inner)), 1.0]
    x, w = leggauss(order)
    left = (1 - x) * 0.5
    right = (1 + x) * 0.5

    def interpolate(u):
        return (u[:-1, None] * left + u[1:, None] * right).ravel()

    nodes = interpolate(edges)
    dx = interpolate(rate)
    _require(
        np.all(nodes.reshape(-1, order) > edges[:-1, None])
        and np.all(nodes.reshape(-1, order) < edges[1:, None]),
        "unresolved interval",
    )
    z = (nodes - center) / width
    kernel = 15.0 / 16 * (1 - z * z) ** 2
    dk = -15.0 / 4 * z * (1 - z * z)
    scale = (np.diff(edges)[:, None] * w / (2 * width)).ravel()
    dscale = (np.diff(rate)[:, None] * w / (2 * width)).ravel()
    weights = kernel * scale
    dweights = dk * (dx - 1) / width * scale + kernel * dscale
    by_parts = -dk * scale / width
    _require(
        np.isfinite([weights, dweights, by_parts]).all()
        and abs(sum(weights) - 1) < 1.0e-11
        and abs(sum(dweights) * width) < 1.0e-10
        and abs(sum(by_parts) * width) < 1.0e-10,
        "kernel normalization",
    )
    return SplitRule(nodes, weights, dx, dweights, by_parts)
