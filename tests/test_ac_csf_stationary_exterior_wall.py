"""Full-package acceptance tests for opt-in stationary AC-CSF walls."""

import itertools

import pytest
import torch

from tensorlbm.d3q19 import OPPOSITE, W_EXACT64, C
from tensorlbm.phasefield.ac_csf_force_chain import ForceChainConfig, ac_csf_step
from tensorlbm.phasefield.exterior_wall import stationary_exterior_stream


@pytest.mark.parametrize("shape", [(1, 1, 1), (1, 3, 5), (3, 4, 5), (4, 5, 6), (5, 6, 7)])
@pytest.mark.parametrize("closed", list(itertools.product([False, True], repeat=3)))
def test_link_reference(shape, closed):
    f = (
        torch.rand((19, *shape), generator=torch.Generator().manual_seed(4389), dtype=torch.float64)
        - 0.5
    )
    f /= f.abs().sum()
    c, opposite = C.tolist(), OPPOSITE.tolist()
    out, impulse = stationary_exterior_stream(f, closed, c, opposite)
    ref = torch.zeros_like(f)
    for q, v in enumerate(c):
        for p in itertools.product(*(range(n) for n in shape)):
            d = tuple(x + u for x, u in zip(p, v[::-1]))
            if any(w and not 0 <= x < n for w, x, n in zip(closed, d, shape)):
                ref[(opposite[q],) + p] += f[(q,) + p]
            else:
                ref[(q,) + tuple(x % n for x, n in zip(d, shape))] += f[(q,) + p]
    torch.testing.assert_close(out, ref, atol=1e-12, rtol=0)
    torch.testing.assert_close(out.sum(), f.sum(), atol=1e-12, rtol=0)
    j = torch.einsum("qa,qzyx->a", C.to(f), out - f)
    torch.testing.assert_close(j + impulse, torch.zeros_like(j), atol=1e-12, rtol=0)


def test_api_wall_force_ledger_and_default():
    shape = (3, 4, 5)
    phi = torch.ones(shape, dtype=torch.float64)
    f = W_EXACT64[:, None, None, None].expand(19, *shape).clone() * 0.1
    kwargs = dict(beta=0.01, kappa=0.01, advance_phase_field=False, gravity=(1e-5, 0, 0))
    default, _, diag = ac_csf_step(f, phi, **kwargs)
    explicit, _, _ = ac_csf_step(
        f, phi, config=ForceChainConfig(hydro_closed_axes=(False, False, False)), **kwargs
    )
    torch.testing.assert_close(default, explicit, rtol=0, atol=0)
    assert "wall_impulse" not in diag
    new, phase, diag = ac_csf_step(
        f, phi, config=ForceChainConfig(hydro_closed_axes=(False, True, False)), **kwargs
    )
    torch.testing.assert_close(phase, phi, rtol=0, atol=0)
    j = torch.einsum("qa,qzyx->a", C.to(f), new - f)
    torch.testing.assert_close(
        j - diag["force"].sum(dim=(1, 2, 3)) + diag["wall_impulse"],
        torch.zeros_like(j),
        rtol=0,
        atol=1e-12,
    )
    torch.testing.assert_close(new.sum(), f.sum(), rtol=0, atol=1e-12)


def test_reject_unvalidated_wall_modes():
    phi = torch.ones((3, 4, 5), dtype=torch.float64)
    f = torch.zeros((19, *phi.shape), dtype=phi.dtype)
    cfg = ForceChainConfig(hydro_closed_axes=(True, True, True))
    with pytest.raises(ValueError, match="frozen uniform pure phase"):
        ac_csf_step(f, phi, config=cfg, beta=0.01, kappa=0.01)
    phi[0] = -1
    with pytest.raises(ValueError, match="frozen uniform pure phase"):
        ac_csf_step(f, phi, config=cfg, beta=0.01, kappa=0.01, advance_phase_field=False)
    with pytest.raises(ValueError, match="three bools"):
        ForceChainConfig(hydro_closed_axes=(True, False))
