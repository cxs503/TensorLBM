"""Differentiable, stationary D2Q9 links for a closed symmetric section on CPU."""

from dataclasses import dataclass

import torch
from torch import Tensor

from ._boundary_primitives import bfl_interpolate
from .d2q9 import OPPOSITE, C


@dataclass(frozen=True)
class SectionLinks:
    solid: Tensor
    i: Tensor
    p: Tensor
    rear: Tensor
    q: Tensor

    def bounce(self, post: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Incoming indices, reflected populations, and force on the body."""
        if (
            post.shape != (9, *self.solid.shape)
            or post.dtype != self.q.dtype
            or post.device != self.q.device
        ):
            raise ValueError("post-collision field must match the D2Q9 link grid")
        flat = post.flatten(1)
        j = OPPOSITE[self.i]
        outgoing = flat[self.i, self.p]
        reflected = bfl_interpolate(
            self.q, outgoing, flat[self.i, self.rear], flat[j, self.p], self.q < 0.5, self.q >= 0.5
        )
        force = (C[self.i] * (outgoing + reflected)[:, None]).sum(0)
        return j, self.p, reflected, force

    def rest_correction(self, post: Tensor, reflected: Tensor) -> Tensor:
        """Return the optional stationary-wall repair to add to streamed f[0].

        Use the post-collision field and reflected vector from the same
        bounce. Each fluid site recovers the sum of outgoing minus returned
        mass over its wall links. The rest population carries no momentum.
        Neither input is modified. The caller must check positivity of the
        corrected state and validate stability for the intended flow.
        """
        if (
            post.shape != (9, *self.solid.shape)
            or post.dtype != self.q.dtype
            or post.device != self.q.device
            or not post.is_floating_point()
            or reflected.shape != self.q.shape
            or reflected.dtype != post.dtype
            or reflected.device != post.device
        ):
            raise ValueError("post and reflected must match the D2Q9 grid and link vector")
        imbalance = post.flatten(1)[self.i, self.p] - reflected
        repair = post.new_zeros(self.solid.numel()).scatter_add_(0, self.p, imbalance)
        # Check only affected sites, including overflow from coincident donors.
        if not torch.isfinite(repair.detach()[self.p]).all():
            raise ValueError("nonfinite stationary wall mass correction")
        return repair.view_as(self.solid)


def section_links(x: Tensor, height: Tensor, chord: int, shift: float = 0.37) -> SectionLinks:
    """Return fixed-topology cut links in a 7 x 4 chord channel.

    The wall interpolates the supplied half-height linearly in sqrt(x).
    Only the half-heights vary. The chord endpoints are pinned. Gradients
    are local to simple crossings, fixed table intervals and lattice masks.
    """
    if (
        x.ndim != 1
        or height.shape != x.shape
        or x.numel() < 3
        or x.requires_grad
        or x.device.type != "cpu"
        or height.device.type != "cpu"
        or x.dtype != torch.float64
        or height.dtype != x.dtype
        or not torch.isfinite(x).all()
        or not torch.isfinite(height).all()
        or not (x.diff() > 0).all()
        or x[0] != 0
        or x[-1] != 1
        or height[0] != 0
        or height[-1] != 0
        or not (height[1:-1] > 0).all()
        or height.max() >= 1
        or type(chord) is not int
        or not 8 <= chord <= 512
        or not 0 < shift < 1
    ):
        raise ValueError("closed positive unit-chord CPU FP64 section required")
    nx, ny = 7 * chord + 1, 4 * chord + 1
    root = x.sqrt()

    def lookup(position: Tensor) -> tuple[Tensor, Tensor]:
        u = position.clamp(0, 1).sqrt()
        k = torch.searchsorted(root, u).clamp(1, len(root) - 1)
        slope = (height[k] - height[k - 1]) / (root[k] - root[k - 1])
        return height[k - 1] + slope * (u - root[k - 1]), slope

    with torch.no_grad():
        xx = (torch.arange(nx, dtype=x.dtype) - 2 * chord - shift) / chord
        yy = (torch.arange(ny, dtype=x.dtype) - 2 * chord) / chord
        h = lookup(xx)[0]
        solid = (yy[:, None].abs() < h[None, :]) & (xx > 0) & (xx < 1)
        if not solid.any() or (yy[:, None].abs() == h[None, :])[:, (xx > 0) & (xx < 1)].any():
            raise ValueError("empty section or lattice site on wall")
        # Source neighbours of solid sites are strictly inside the box.
        cells = solid.flatten().nonzero().flatten()
        delta = C[1:, 0] + nx * C[1:, 1]
        src = cells[None, :] - delta[:, None]
        direction, index = (~solid.flatten()[src]).nonzero(as_tuple=True)
        p = src[direction, index]
        rear = p - delta[direction]
        i = direction + 1
        a, b = xx[p % nx], yy[p // nx]
        dx, dy = C[i].to(x.dtype).T / chord
        lo, hi = torch.zeros_like(a), torch.ones_like(a)
        for _ in range(48):
            mid = (lo + hi) / 2
            u = a + mid * dx
            inside = (u > 0) & (u < 1) & ((b + mid * dy).abs() < lookup(u)[0])
            hi, lo = torch.where(inside, mid, hi), torch.where(inside, lo, mid)
        q = (lo + hi) * 0.5
        axial = (b == 0) & (dy == 0)
        cross = a + q * dx
        y = b + q * dy
    wall, slope = lookup(cross)
    deriv = y.sign() * dy - slope.detach() * dx / (2 * cross.clamp_min(1e-24).sqrt())
    if (deriv[~axial] >= -1e-10).any():
        raise ValueError("grazing or invalid link")
    q = q - torch.where(axial, torch.zeros_like(y), y.abs() - wall) / torch.where(axial, 1.0, deriv)
    if (
        not torch.isfinite(q).all()
        or (q <= 0).any()
        or (q >= 1).any()
        or solid.flatten()[rear[q < 0.5]].any()
    ):
        raise ValueError("invalid fraction or unavailable fluid donor")
    return SectionLinks(solid, i, p, rear, q)
