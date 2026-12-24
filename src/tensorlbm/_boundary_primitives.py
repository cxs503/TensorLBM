"""Layout-independent boundary arithmetic on gathered cut links."""
import torch


def bfl_stationary_links(q, outgoing, upstream, opposite, upstream_solid):
    """Stationary BFL reflection; solid donor falls back to local reflection.

    Caller supplies positive link fractions and gathered populations in its
    own direction convention. No spatial indexing or periodic wrap here.
    """
    near = 2.0 * q * outgoing + (1.0 - 2.0 * q) * upstream
    far = (1.0 / (2.0 * q)) * outgoing + ((2.0 * q - 1.0) / (2.0 * q)) * opposite
    return torch.where((q < 0.5) & ~upstream_solid, near,
                       torch.where(upstream_solid, outgoing, far))


def bfl_interpolate(q, outgoing, upstream, opposite, near_mask, far_mask, *, reciprocal=False):
    """Shared BFL arithmetic with safe inactive denominators.

    reciprocal preserves the dense backend's historical multiplication order.
    Masks are caller-owned; inactive values must not be scattered.
    """
    near = 2.0 * q * outgoing + (1.0 - 2.0 * q) * upstream
    safe_q = torch.where(far_mask, q, torch.ones_like(q))
    if reciprocal:
        inv = 1.0 / (2.0 * safe_q)
        far = outgoing * inv + (2.0 * safe_q - 1.0) * inv * opposite
    else:
        far = outgoing / (2.0 * safe_q) + (2.0 * safe_q - 1.0) / (2.0 * safe_q) * opposite
    return torch.where(near_mask, near, far)
