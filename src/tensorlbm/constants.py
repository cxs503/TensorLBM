"""Lattice and model constants."""

import torch


class D2Q9:
    """Standard D2Q9 discrete velocity set and weights."""

    c = torch.tensor(
        [
            [0, 0],
            [1, 0],
            [0, 1],
            [-1, 0],
            [0, -1],
            [1, 1],
            [-1, 1],
            [-1, -1],
            [1, -1],
        ],
        dtype=torch.int64,
    )
    #: D2Q9 weights are exact rationals (4/9, 1/9, 1/36) that sum to exactly 1.
    #: Stored at float64 so that promoting to the working precision (e.g. float64
    #: simulations) keeps the weight sum == 1 exactly -- a float32 store rounds
    #: the sum to 1 + 7.45e-9, which breaks exact mass conservation of the BGK
    #: equilibrium (see LBM-CONSERVATION-PERIODIC-TGV).
    w = torch.tensor([4.0 / 9.0] + [1.0 / 9.0] * 4 + [1.0 / 36.0] * 4, dtype=torch.float64)
