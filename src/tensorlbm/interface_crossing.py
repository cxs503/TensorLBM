"""Common column-wise interface extraction for phase and fill fields."""
import math
import torch


def interface_crossings(phi: torch.Tensor, *, level: float = .5,
                        axis: int = -2, direction: str = "falling",
                        solid: torch.Tensor | None = None):
    """Return first crossing height and number of crossings per column.

    Coordinates are cell indices. No crossing returns NaN, not a wall
    height. Multiple crossings are reported so single-interface diagnostics
    can reject overturned or fragmented columns.
    """
    if not phi.is_floating_point() or phi.ndim < 2 or not math.isfinite(level):
        raise ValueError("expected floating phase field and finite level")
    if direction not in ("falling", "rising"):
        raise ValueError("invalid crossing direction")
    p = phi.movedim(axis, -1)
    if p.shape[-1] < 2:
        raise ValueError("need at least two cells")
    a, b = p[..., :-1], p[..., 1:]
    falling = (a >= level) & (b < level)
    rising = (a < level) & (b >= level)
    valid = torch.isfinite(a) & torch.isfinite(b)
    if solid is not None:
        if solid.shape != phi.shape or solid.dtype != torch.bool:
            raise ValueError("invalid solid mask")
        m = solid.movedim(axis, -1)
        valid = valid & ~m[..., :-1] & ~m[..., 1:]
    pair = (falling if direction == "falling" else rising) & valid
    count = ((falling | rising) & valid).sum(-1)
    idx = pair.to(torch.int64).argmax(-1, keepdim=True)
    lo = a.gather(-1, idx).squeeze(-1)
    hi = b.gather(-1, idx).squeeze(-1)
    found = pair.any(-1)
    denom = torch.where(found, hi-lo, torch.ones_like(lo))
    h = idx.squeeze(-1).to(phi.dtype) + (level-lo)/denom
    return torch.where(found, h, torch.full_like(h, float("nan"))), count
