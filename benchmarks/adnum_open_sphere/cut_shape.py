"""D3Q19 CUT1 shape packets from an implicit field in diameter units.

Field(x, False) returns F at Nx3 positions. Field(x, True) returns
(F, spatial gradient, partial F/partial design at fixed x). The field
must be even in the two transverse coordinates. No CAD imports here.
"""

import hashlib
from dataclasses import dataclass

import numpy as np

C = np.array(
    [
        [0, 0, 0],
        [1, 0, 0],
        [-1, 0, 0],
        [0, 1, 0],
        [0, -1, 0],
        [0, 0, 1],
        [0, 0, -1],
        [1, 1, 0],
        [-1, -1, 0],
        [1, -1, 0],
        [-1, 1, 0],
        [1, 0, 1],
        [-1, 0, -1],
        [1, 0, -1],
        [-1, 0, 1],
        [0, 1, 1],
        [0, -1, -1],
        [0, 1, -1],
        [0, -1, 1],
    ],
    dtype=int,
)


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def digest(a):
    return hashlib.sha256(np.asarray(a, dtype="<i4").tobytes()).hexdigest()


@dataclass(frozen=True)
class Cuts:
    solid: np.ndarray
    links: np.ndarray
    q: np.ndarray
    dq: np.ndarray
    residual: float
    min_incidence: float

    def signature(self):
        return (digest(self.solid), digest(self.links), digest(self.q < 0.5))

    def diagnostics(self):
        a, b, c = self.signature()
        return dict(
            solid=len(self.solid),
            links=len(self.q),
            low=int(np.sum(self.q < 0.5)),
            sites_sha=a,
            links_sha=b,
            branches_sha=c,
            min_end=float(np.min(np.minimum(self.q, 1 - self.q))),
            min_half=float(np.min(abs(self.q - 0.5))),
            max_slope=float(np.max(abs(self.dq))),
            residual=self.residual,
            min_incidence=self.min_incidence,
        )

    def packet(self, active=True, *, rule="bfl"):
        """The caller must select the matching compiled return rule."""
        check(rule in ("bfl", "central", "smooth"), "wall rule")
        if active and rule == "bfl":
            check(np.min(abs(self.q - 0.5)) > 1.0e-12, "ambiguous half-link derivative")
        rows = [f"CUT1 {len(self.solid)} 0"]
        rows.extend(" ".join(map(str, s)) for s in self.solid)
        rows.append(str(len(self.links)))
        for link, u, v in zip(self.links, self.q, self.dq, strict=True):
            rows.append(" ".join(map(str, link)) + f" {2 * u:.17g} {2 * v if active else 0:.17g}")
        return "\n".join(rows) + "\n"


def stencil_status(left, center, right, *, rule="bfl"):
    """Necessary checks for a centered tangent. No certification between samples."""
    check(rule in ("bfl", "central", "smooth"), "wall rule")
    sig = [v.signature() for v in (left, center, right)]
    if any(s[:2] != sig[1][:2] for s in sig):
        return "topology"
    if rule != "bfl":
        return "local"
    if any(s[2] != sig[1][2] for s in sig) or any(
        np.min(abs(v.q - 0.5)) <= 1.0e-12 for v in (left, center, right)
    ):
        return "branch"
    return "local"


def cuts(field, d):
    """Find all fluid-to-solid links in the symmetric box for a near-sphere."""
    check(isinstance(d, (int, np.integer)) and 6 <= d <= 24 and d % 2 == 0, "grid")
    b = int(np.floor(0.8 * d + 0.5))
    z, y, x = np.indices((b, b, 2 * b))
    idx = np.stack((x.ravel() - b, y.ravel(), z.ravel()), axis=1)
    vals = field((idx + 0.5) / d, False)
    check(
        vals.shape == (len(idx),) and np.isfinite(vals).all() and np.min(abs(vals)) > 1.0e-13,
        "ambiguous site",
    )
    solid = idx[vals < 0]
    check(len(solid) > 0 and abs(solid + 0.5).max() < b - 1, "open or empty")
    occupied = set(map(tuple, solid))
    edges = []
    close = idx[(vals > 0) & (abs(idx + 0.5).max(axis=1) <= abs(solid + 0.5).max() + 1)]
    for i, j, k in close:
        for q, (dx, dy, dz) in enumerate(C[1:], 1):
            if (i + dx, max(j + dy, -1 - j - dy), max(k + dz, -1 - k - dz)) in occupied:
                edges.append([i, j, k, q])
    links = np.array(edges, dtype=int)
    check(0 < len(edges) <= 100000, "cut count")
    p = (links[:, :3] + 0.5) / d
    e = C[links[:, 3]] / d

    def values(t):
        v = field(p + t * e, False)
        check(v.shape == (len(p),) and np.isfinite(v).all(), "invalid field")
        return v

    prev = values(0.0)
    check((prev > 0).all(), "fluid sign")
    for s in (0.25, 0.5, 0.75, 1.0):
        v = values(s)
        check(not ((prev <= 0) & (v > 0)).any(), "multiple crossings")
        prev = v
    check((prev < 0).all(), "solid sign or symmetry")
    lo = np.zeros(len(p))
    hi = np.ones(len(p))
    for _ in range(44):
        mid = (lo + hi) / 2
        outside = values(mid[:, None]) > 0
        lo = np.where(outside, mid, lo)
        hi = np.where(outside, hi, mid)
    q = (lo + hi) / 2
    v, g, a = field(p + q[:, None] * e, True)
    check(v.shape == a.shape == q.shape and g.shape == p.shape, "shape")
    check(np.isfinite(g).all() and np.isfinite(a).all() and np.max(abs(v)) < 1.0e-10, "gradient")
    slope = (g * e).sum(axis=1)
    normal = np.linalg.norm(g, axis=1) * np.linalg.norm(e, axis=1)
    check((normal > 0).all() and (-slope > 1.0e-7 * normal).all(), "grazing or reversed")
    dq = -a / slope
    check(np.isfinite(dq).all(), "derivative")
    return Cuts(solid, links, q, dq, float(np.max(abs(v))), float(np.min(-slope / normal)))


def local_stencil(sample, trial_steps, *, rule="bfl"):
    """Reduce the difference interval using geometry only, never a target force."""
    center = sample(0.0)
    trials = []
    previous = float("inf")
    for h in trial_steps:
        check(0 < h < previous and np.isfinite(h), "probe order")
        previous = h
        left, right = sample(-h), sample(h)
        state = stencil_status(left, center, right, rule=rule)
        trials.append((h, state))
        if state == "local":
            return left, center, right, trials
    raise ValueError(f"no local stencil found: {trials}")


def two_grid(coarse_d, fine_d, coarse, fine, order):
    """Fixed-order extrapolation. Caller must match physics, box and horizon."""
    check(order in (1, 2) and 0 < coarse_d < fine_d and np.isfinite(fine_d), "grid pair")
    a, b = np.asarray(coarse, dtype=float), np.asarray(fine, dtype=float)
    check(
        a.shape == b.shape and a.size > 0 and np.isfinite(a).all() and np.isfinite(b).all(),
        "values",
    )
    ratio = (coarse_d / fine_d) ** order
    return (b - ratio * a) / (1.0 - ratio)


def event_balance(width, outer, inner, slope_left, slope_right, change_outer, change_inner):
    """Predict a finite change through one resolved occupancy event, not a derivative.

    For [event-width,event+width], supply AD at the two half-interval
    midpoints. Each change is the measured value at +offset minus that
    at -offset. Two nested offsets estimate the jump by a linear intercept.
    The caller must isolate the event and check both side signatures.
    """
    scale = np.asarray([width, outer, inner], dtype=float)
    check(scale.shape == (3,) and np.isfinite(scale).all(), "event scales")
    check(0 < inner <= outer / 2 and outer < width / 2, "nested event probes")
    values = [
        np.asarray(x, dtype=float) for x in (slope_left, slope_right, change_outer, change_inner)
    ]
    check(
        all(x.shape == values[0].shape and x.size and np.isfinite(x).all() for x in values),
        "event samples",
    )
    left, right, a, b = values
    integral = width * (left + right)
    jump = b + (b - a) * (inner / (outer - inner))
    predicted = integral + jump
    check(np.isfinite(predicted).all(), "event change")
    return integral, jump, predicted
