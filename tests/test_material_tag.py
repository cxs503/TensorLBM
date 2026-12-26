import pytest
import torch

from tensorlbm.d2q9 import equilibrium
from tensorlbm.material_tag import advance_tagged_phase, redistribute_tag
from tensorlbm.solver import stream


def test_periodic_tag_transport():
    rho = torch.ones((5, 7), dtype=torch.float64)
    zero = torch.zeros_like(rho)
    f = equilibrium(rho, zero, zero)
    tag = torch.zeros_like(f)
    tag[:, 2, 3] = f[:, 2, 3]
    post = equilibrium(rho, 0.03 * rho, zero)
    carrier, transported = advance_tagged_phase(
        f, tag, post, streaming=stream, boundary=lambda x: x
    )
    torch.testing.assert_close(carrier, stream(post))
    torch.testing.assert_close(transported.sum(), tag.sum(), rtol=1e-12, atol=1e-12)
    assert (transported <= carrier).all()
    assert (transported.sum(0) > 0).sum() == 9


def test_reject_nonconservative_or_signed():
    f = torch.ones((9, 2, 2), dtype=torch.float64)
    with pytest.raises(ValueError):
        redistribute_tag(f, f * 0.5, f * 2)
    with pytest.raises(ValueError):
        redistribute_tag(f, -f, f)
