"""Stationary exterior link reflection for D3Q19 (z, y, x) fields."""
import torch


def stationary_exterior_stream(f, closed, directions, opposite):
    """Return streamed populations and net impulse received by the walls.

    Closed axes are ordered (z,y,x); directions are ordered (x,y,z).
    A link crossing more than one closed face is reflected exactly once.
    """
    out = torch.zeros_like(f)
    impulse = f.new_zeros(3)
    for q, c in enumerate(directions):
        shift = tuple(reversed(c))
        mask = torch.zeros(f.shape[1:], dtype=torch.bool, device=f.device)
        for a, (wall, v) in enumerate(zip(closed, shift)):
            if wall and v:
                idx = [slice(None)] * 3
                idx[a] = -1 if v > 0 else 0
                mask[tuple(idx)] = True
        hit = torch.where(mask, f[q], 0)
        out[q] += torch.roll(torch.where(mask, 0, f[q]), shift, (0, 1, 2))
        out[opposite[q]] += hit
        impulse += 2 * hit.sum() * f.new_tensor(c)
    return out, impulse
