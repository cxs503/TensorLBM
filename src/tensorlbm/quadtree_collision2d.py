"""Level-batched collision on active quadtree leaves, not a streaming solver."""

import math

import torch

from .gemm_collision import collide_bgk_backend


class LeafCollision2D:
    def __init__(self, leaves, tau_root, *, device="cpu", backend="direct"):
        if not math.isfinite(tau_root) or tau_root <= 0.5:
            raise ValueError("invalid root tau")
        self.n = len(leaves)
        self.backend = backend
        self.groups = {}
        self.taus = {}
        for level in sorted({c.level for c in leaves}):
            self.groups[level] = torch.tensor(
                [i for i, c in enumerate(leaves) if c.level == level],
                dtype=torch.long,
                device=device,
            )
            self.taus[level] = 0.5 + 2**level * (tau_root - 0.5)

    def collide_level(self, f, level):
        """Return only this level's post-collision populations and indices."""
        if f.ndim != 2 or f.shape != (9, self.n):
            raise ValueError("expected (9,number of leaves)")
        ids = self.groups[level]
        batch = f.index_select(1, ids).unsqueeze(1)
        post = collide_bgk_backend(batch, self.taus[level], lattice="D2Q9", backend=self.backend)
        return ids, post.squeeze(1)
