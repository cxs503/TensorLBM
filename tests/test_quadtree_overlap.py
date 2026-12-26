from tensorlbm.quadtree_amr2d import Leaf, LeafIndex, build_quadtree


def test_overlap():
    leaves = build_quadtree(3, 3, 1, lambda c: c.x == 1 and c.y == 1)
    idx = LeafIndex(leaves)
    i = idx.ids[Leaf(0, 2, 1)]
    donors, missing = idx.pull_stencil(i, 1, 0)
    assert missing == 0
    assert len(donors) == 4
    assert all(w == 0.25 for _, w in donors)
    j = idx.ids[Leaf(1, 3, 2)]
    donors, missing = idx.pull_stencil(j, -1, 0)
    assert missing == 0
    assert donors == [(i, 1.0)]
    i = idx.ids[Leaf(0, 0, 0)]
    assert idx.pull_stencil(i, 1, 1) == ([], 1.0)


def test_all_directions():
    leaves = build_quadtree(4, 4, 4, lambda c: c.x == 1 and c.y == 1)
    idx = LeafIndex(leaves)
    for i in range(len(leaves)):
        for x in (-1, 0, 1):
            for y in (-1, 0, 1):
                donors, missing = idx.pull_stencil(i, x, y)
                assert 0 <= missing <= 1
                assert sum(w for _, w in donors) + missing == 1
