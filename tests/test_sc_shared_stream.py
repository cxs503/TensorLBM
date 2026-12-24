import pytest
import torch

from tensorlbm.sc_d2q9_interface.sc_core import stream


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("walls", [False, True])
def test_sc_shared_stream(dtype, walls):
    f = torch.arange(9 * 5 * 7, dtype=dtype).reshape(9, 5, 7)
    shifts = [(0, 0), (0, 1), (1, 0), (0, -1), (-1, 0),
              (1, 1), (1, -1), (-1, -1), (-1, 1)]
    expected = torch.stack([torch.roll(f[i], shift, (0, 1)) for i, shift in enumerate(shifts)])
    mask = None
    if walls:
        mask = torch.zeros((5, 7), dtype=torch.bool)
        mask[0] = True
        mask[2, 3] = True
        for i, opp in enumerate([0, 3, 4, 1, 2, 7, 8, 5, 6]):
            expected[opp] = torch.where(mask, f[i], expected[opp])
    torch.testing.assert_close(stream(f, mask), expected, rtol=0, atol=0)
