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
