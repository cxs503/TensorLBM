import numpy as np
import pytest
import torch

from tensorlbm.gemm_step import C, W, build_mats, collide_gemm, moment_matrices


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("tau", [0.501, 0.8, 1.0])
def test_legacy_matrices(dtype, tau):
    c = np.asarray(C, dtype=np.float64)
    x, y, z = c.T
    a = (
        np.stack(
            [
                np.ones(19),
                3 * x,
                3 * y,
                3 * z,
                4.5 * x * x - 1.5,
                4.5 * y * y - 1.5,
                4.5 * z * z - 1.5,
                9 * x * y,
                9 * x * z,
                9 * y * z,
            ],
            axis=1,
        )
        * np.asarray(W)[:, None]
    )
    p = np.vstack([np.ones((1, 19)), c.T])
    m = np.hstack([(1 - 1 / tau) * np.eye(19), a / tau])
    got_p, got_m = build_mats(tau, dtype)
    np.testing.assert_array_equal(got_p, p.astype(dtype))
    np.testing.assert_array_equal(got_m, m.astype(dtype))


def test_tensor_tau_split():
    tau = torch.tensor(0.8, dtype=torch.float64, requires_grad=True)
    p, m = moment_matrices(tau, dtype=torch.float64)
    f = (torch.rand(19, 3, 4, 5, dtype=torch.float64) * 0.01 + 0.03).requires_grad_()
    a = collide_gemm(f, p, m)
    b = collide_gemm(f, p, m, split=True)
    torch.testing.assert_close(a, b, rtol=1e-12, atol=1e-12)
    probe = torch.randn_like(f)
    ga = torch.autograd.grad((a * probe).sum(), (f, tau), retain_graph=True)
    gb = torch.autograd.grad((b * probe).sum(), (f, tau))
    for x, y in zip(ga, gb):
        torch.testing.assert_close(x, y, rtol=1e-12, atol=1e-12)
