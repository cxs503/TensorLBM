import torch

from tensorlbm import d3q19, d3q27
from tensorlbm.interpolated_bc_suboff import compute_q_suboff
from tensorlbm.interpolated_bc_suboff_d3q27 import compute_q_suboff_27


def test_suboff_common_directions():
    args = (48, 16, 16, 24.1, 8.2, 8.3, 32.0)
    mask19, q19 = compute_q_suboff(*args)
    mask27, q27 = compute_q_suboff_27(*args)
    directions = d3q27.C.tolist()
    assert mask19.any()
    assert int(mask27.sum()) > int(mask19.sum())
    for d, c in enumerate(d3q19.C.tolist()):
        e = directions.index(c)
        assert torch.equal(mask19[d], mask27[e])
        assert torch.equal(q19[d], q27[e])
    active = q27[mask27]
    assert ((active > 0) & (active <= 1)).all()
    assert (active != 0.5).any()
