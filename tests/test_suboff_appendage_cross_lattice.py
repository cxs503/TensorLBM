import torch

from tensorlbm import d3q19, d3q27
from tensorlbm.interpolated_bc_suboff import compute_q_suboff, refine_q_suboff_appendages
from tensorlbm.interpolated_bc_suboff_d3q27 import compute_q_suboff_27
from tensorlbm.suboff_cad import SuboffHullType, build_suboff_mask


def test_appendage_cross_lattice():
    nx, ny, nz = 96, 32, 32
    center = (48.0, 16.0, 16.0)
    length = 64.0
    kw = dict(
        nx=nx, ny=ny, nz=nz, cx=center[0], cy=center[1], cz=center[2], length=length, device="cpu"
    )
    solid, _ = build_suboff_mask(SuboffHullType("full"), **kw)
    bare, _ = build_suboff_mask(SuboffHullType("bare_hull"), **kw)
    assert (solid & ~bare).any()
    args = (nx, ny, nz, *center, length)
    m19, q19 = compute_q_suboff(*args, hull_type="full", solid_mask=solid)
    m27, q27 = compute_q_suboff_27(*args, hull_type="full", solid_mask=solid)
    r19, a19 = refine_q_suboff_appendages(m19, q19, solid, bare, center=center, length=length)
    r27, a27 = refine_q_suboff_appendages(
        m27, q27, solid, bare, center=center, length=length, lattice="D3Q27"
    )
    assert a19.target_links > 0
    assert a27.target_links >= a19.target_links
    for d, c in enumerate(d3q19.C.tolist()):
        e = d3q27.C.tolist().index(c)
        assert torch.equal(m19[d], m27[e])
        assert torch.equal(r19[d], r27[e])
    assert ((r27[m27] > 0) & (r27[m27] <= 1)).all()
