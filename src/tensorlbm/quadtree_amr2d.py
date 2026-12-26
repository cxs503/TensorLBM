"""Sparse 2D quadtree topology; no population stepping or ghost allocation."""

import math
from collections import Counter
from dataclasses import dataclass


@dataclass(frozen=True, order=True)
class Leaf:
    level: int
    x: int
    y: int

    def children(self):
        return tuple(
            Leaf(self.level + 1, 2 * self.x + i, 2 * self.y + j) for j in range(2) for i in range(2)
        )

    def bounds(self):
        h = 2.0 ** (-self.level)
        return self.x * h, self.y * h, (self.x + 1) * h, (self.y + 1) * h


def build_quadtree(nx, ny, max_depth, refine, *, max_leaves=2_000_000):
    """Refine selected leaves only, then enforce face and corner 2:1 balance.

    Coordinates in root cell units. max_depth excludes root.
    The predicate receives a Leaf; no dense finest-grid allocation.
    """
    if min(nx, ny) < 1 or not 0 <= max_depth <= 12 or nx * ny > max_leaves:
        raise ValueError("invalid topology budget")
    leaves = set()
    stack = [Leaf(0, x, y) for y in range(ny) for x in range(nx)]
    while stack:
        cell = stack.pop()
        if cell.level < max_depth and refine(cell):
            stack.extend(cell.children())
        else:
            leaves.add(cell)
        if len(stack) + len(leaves) > max_leaves:
            raise ValueError("leaf budget exceeded")

    def locate(x, y):
        if not (0 <= x < nx and 0 <= y < ny):
            return None
        for level in range(max_depth + 1):
            scale = 2**level
            key = Leaf(level, math.floor(x * scale), math.floor(y * scale))
            if key in leaves:
                return key
        raise RuntimeError("topology hole")

    # Probe each fine leaf face midpoint just across the face. Any
    # coarser face neighbor is found from the fine side.
    eps = 2.0 ** (-max_depth - 2)
    while True:
        split = set()
        for cell in leaves:
            x0, y0, x1, y1 = cell.bounds()
            xm, ym = (x0 + x1) / 2, (y0 + y1) / 2
            for x, y in (
                (x0 - eps, ym),
                (x1 + eps, ym),
                (xm, y0 - eps),
                (xm, y1 + eps),
                (x0 - eps, y0 - eps),
                (x0 - eps, y1 + eps),
                (x1 + eps, y0 - eps),
                (x1 + eps, y1 + eps),
            ):
                other = locate(x, y)
                if other is not None and cell.level - other.level > 1:
                    split.add(other)
        if not split:
            break
        if len(leaves) + 3 * len(split) > max_leaves:
            raise ValueError("balance exceeds leaf budget")
        for cell in split:
            leaves.remove(cell)
            leaves.update(cell.children())
    return tuple(sorted(leaves))


def topology_cost(leaves):
    counts = Counter(c.level for c in leaves)
    return dict(
        active_leaves=len(leaves),
        per_level=dict(sorted(counts.items())),
        root_step_leaf_updates=sum(n * 2**l for l, n in counts.items()),
        covered_area=sum(n * 4.0 ** (-l) for l, n in counts.items()),
    )


def circle_refinement(
    centre, radius, *, wall_depth, wake_depth, wake_length, wake_half_width, wall_cells=3
):
    """Geometry-only local refinement predicate, in root cell units.

    Refine boxes intersecting a level-dependent narrow wall band or a
    downstream wake corridor. No flow-based error claim.
    """
    if (
        radius <= 0
        or min(wake_length, wake_half_width, wall_cells) <= 0
        or not 0 <= wake_depth <= wall_depth
    ):
        raise ValueError("invalid circle refinement parameters")
    cx, cy = centre

    def refine(cell):
        x0, y0, x1, y1 = cell.bounds()
        dx = max(x0 - cx, 0, cx - x1)
        dy = max(y0 - cy, 0, cy - y1)
        rmin = math.hypot(dx, dy)
        rmax = max(math.hypot(x - cx, y - cy) for x in (x0, x1) for y in (y0, y1))
        band = wall_cells * 2.0 ** (-cell.level)
        wall = cell.level < wall_depth and rmin <= radius + band and rmax >= radius - band
        wake = (
            cell.level < wake_depth
            and x1 >= cx + radius
            and x0 <= cx + radius + wake_length
            and y1 >= cy - wake_half_width
            and y0 <= cy + wake_half_width
        )
        return wall or wake

    return refine


class LeafIndex:
    """Exact dyadic rectangle overlap queries for sparse leaf topology."""

    def __init__(self, leaves):
        self.leaves = tuple(leaves)
        self.depth = max(c.level for c in self.leaves)
        self.scale = 2**self.depth
        self.ids = {c: i for i, c in enumerate(self.leaves)}
        self.parents = set()
        for c in self.leaves:
            for l in range(c.level):
                shift = c.level - l
                self.parents.add(Leaf(l, c.x >> shift, c.y >> shift))

    def box(self, c):
        h = 2 ** (self.depth - c.level)
        return c.x * h, c.y * h, (c.x + 1) * h, (c.y + 1) * h

    def overlaps(self, box):
        """Return (leaf index, intersection area) in finest integer units."""
        x0, y0, x1, y1 = box
        if x1 <= x0 or y1 <= y0:
            raise ValueError("empty query")
        stack = [
            Leaf(0, x, y)
            for y in range(y0 // self.scale, (y1 - 1) // self.scale + 1)
            for x in range(x0 // self.scale, (x1 - 1) // self.scale + 1)
        ]
        out = []
        while stack:
            c = stack.pop()
            a, b, d, e = self.box(c)
            area = max(0, min(x1, d) - max(x0, a)) * max(0, min(y1, e) - max(y0, b))
            if not area:
                continue
            if c in self.ids:
                out.append((self.ids[c], area))
            elif c in self.parents:
                stack.extend(c.children())
        return sorted(out)

    def pull_stencil(self, i, cx, cy):
        """Geometric donor overlap for a one-local-cell translated footprint.

        Missing weight is exterior domain. Not a time-consistent LBM
        interface operator; temporal interpolation and reflux are separate.
        """
        if cx not in (-1, 0, 1) or cy not in (-1, 0, 1):
            raise ValueError("not a D2Q9 direction")
        x0, y0, x1, y1 = self.box(self.leaves[i])
        h = x1 - x0
        donors = self.overlaps((x0 - cx * h, y0 - cy * h, x1 - cx * h, y1 - cy * h))
        return [(j, a / (h * h)) for j, a in donors], 1 - sum(a for _, a in donors) / (h * h)


def acoustic_schedule(depth):
    """Recursive predictor/child/reconcile events in exact finest ticks.

    A predictor must retain old and provisional states for child temporal
    interpolation. Reconcile must restrict and reflux before the next
    parent interval. This scheduler does not implement those operators.
    """
    if not isinstance(depth, int) or not 0 <= depth <= 12:
        raise ValueError("invalid depth")

    def visit(level, start, width):
        yield ("predict", level, start, start + width)
        if level < depth:
            half = width // 2
            yield from visit(level + 1, start, half)
            yield from visit(level + 1, start + half, half)
            yield ("reconcile", level, start, start + width)

    yield from visit(0, 0, 2**depth)


def advance_acoustic_hierarchy(depth, predict, reconcile):
    """Execute callbacks in dependency order; propagate failures."""
    for phase, level, start, end in acoustic_schedule(depth):
        if phase == "predict":
            predict(level, start, end)
        else:
            reconcile(level, start, end)
