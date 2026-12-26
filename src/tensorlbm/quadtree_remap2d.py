"""Conservative geometric remap for a common physical displacement.

Not an acoustic multilevel LBM step: all donors translate by the same
distance. Useful for independently verifying sparse transport geometry.
"""

import torch

from .quadtree_amr2d import LeafIndex


class PeriodicRemap2D:
    def __init__(self, leaves, nx, ny, dx_ticks, dy_ticks, *, device="cpu"):
        idx = LeafIndex(leaves)
        lx, ly = nx * idx.scale, ny * idx.scale
        if abs(dx_ticks) > lx or abs(dy_ticks) > ly:
            raise ValueError("displacement exceeds domain")
        src = []
        dst = []
        weights = []
        for i, c in enumerate(idx.leaves):
            x0, y0, x1, y1 = idx.box(c)
            area = (x1 - x0) * (y1 - y0)
            total = 0
            for ox in (-lx, 0, lx):
                for oy in (-ly, 0, ly):
                    a, b, d, e = (
                        x0 - dx_ticks + ox,
                        y0 - dy_ticks + oy,
                        x1 - dx_ticks + ox,
                        y1 - dy_ticks + oy,
                    )
                    for j, w in idx.overlaps((a, b, d, e)):
                        src.append(j)
                        dst.append(i)
                        weights.append(w / area)
                        total += w
            if total != area:
                raise ValueError("incomplete periodic coverage")
        self.src = torch.tensor(src, dtype=torch.long, device=device)
        self.dst = torch.tensor(dst, dtype=torch.long, device=device)
        self.weights = torch.tensor(weights, dtype=torch.float64, device=device)
        self.n = len(leaves)

    def apply(self, f):
        if f.shape[-1] != self.n:
            raise ValueError("leaf count mismatch")
        return torch.zeros_like(f).index_add(
            -1, self.dst, f.index_select(-1, self.src) * self.weights.to(f.dtype)
        )
