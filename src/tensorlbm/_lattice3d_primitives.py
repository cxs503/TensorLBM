"""Shared vectorized 3D lattice primitives; direction ordering is caller-owned."""
import torch


def equilibrium_3d(rho, ux, uy, uz, c, w, out=None):
    q = c.shape[0]
    cx, cy, cz = (c[:, axis].view(q,1,1,1) for axis in range(3))
    u_sq = ux * ux + uy * uy + uz * uz
    cu = cx * ux + cy * uy + cz * uz
    result = w.view(q,1,1,1) * rho.unsqueeze(0) * (
        1.0 + 3.0 * cu + 4.5 * cu * cu - 1.5 * u_sq.unsqueeze(0)
    )
    if out is not None:
        out.copy_(result)
        return out
    return result


def moments_3d(f, c):
    q = c.shape[0]
    rho = f.sum(dim=0)
    rho_safe = torch.clamp(rho, min=1e-12)
    ux, uy, uz = ((f * c[:, axis].view(q,1,1,1)).sum(dim=0) / rho_safe for axis in range(3))
    return rho, ux, uy, uz


def bgk_3d(f, tau, moments, equilibrium):
    """BGK using the selected lattice's moments and equilibrium."""
    return f - (f - equilibrium(*moments(f))) / tau


def roll_stream_3d(f, shifts):
    """Memory-light periodic streaming in caller's direction order."""
    out = torch.empty_like(f)
    for q, (sx, sy, sz) in enumerate(shifts):
        out[q] = f[q] if (sx, sy, sz) == (0, 0, 0) else torch.roll(
            f[q], shifts=(sz, sy, sx), dims=(0, 1, 2)
        )
    return out
