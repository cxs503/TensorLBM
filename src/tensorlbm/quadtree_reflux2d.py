"""Local interface population flux ledger in root-cell area units.

Caller supplies signed net population transfers into each coarse cell
from the coarse predictor and the accumulated fine substeps. No global
mass-target correction; physical boundary flux must be accounted separately.
"""

import torch


def reconcile_interface(f, coarse_ids, areas, coarse_net, fine_net):
    """Replace predicted interface transfer by fine observed transfer.

    Inputs coarse_net/fine_net are (9, number of interface records), in
    physical population amount, oriented INTO the same coarse cell.
    Repeated coarse ids accumulate. Returns corrected state and the
    integrated population correction. No clipping or hidden fallback.
    """
    if f.ndim != 2 or f.shape[0] != 9 or areas.shape != (f.shape[1],):
        raise ValueError("invalid leaf state")
    if coarse_ids.ndim != 1 or coarse_ids.dtype != torch.long:
        raise ValueError("invalid interface indices")
    if coarse_net.shape != fine_net.shape or coarse_net.shape != (9, coarse_ids.numel()):
        raise ValueError("invalid interface ledger")
    if not bool((areas > 0).all()) or not bool(torch.isfinite(areas).all()):
        raise ValueError("invalid cell areas")
    if not bool(torch.isfinite(coarse_net).all() and torch.isfinite(fine_net).all()):
        raise ValueError("nonfinite flux")
    delta = fine_net - coarse_net
    correction = torch.zeros_like(f).index_add(1, coarse_ids, delta / areas[coarse_ids])
    return f + correction, delta.sum(1)
