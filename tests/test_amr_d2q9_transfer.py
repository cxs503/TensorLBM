import pytest
import torch

from tensorlbm.amr_population_transfer import rescale_nonequilibrium_d2q9
from tensorlbm.gemm_collision import _matrices


@pytest.mark.parametrize("regularize", [False, True])
def test_moments(regularize):
    torch.manual_seed(17)
    f = 0.02 + torch.rand(9, 31, dtype=torch.float64) * 0.03
    p, _ = _matrices("D2Q9", "cpu", f.dtype)
    g = rescale_nonequilibrium_d2q9(
        f, tau_source=0.6, tau_target=0.7, spatial_ratio=0.5, regularize=regularize
    )
    torch.testing.assert_close(p @ g, p @ f, atol=1e-12, rtol=1e-12)
    if not regularize:
        back = rescale_nonequilibrium_d2q9(g, tau_source=0.7, tau_target=0.6, spatial_ratio=2)
        torch.testing.assert_close(back, f, atol=1e-12, rtol=1e-12)
