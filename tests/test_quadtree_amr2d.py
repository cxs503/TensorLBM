import pytest

from tensorlbm.quadtree_amr2d import build_quadtree, topology_cost


def test_local_depth():
    leaves = build_quadtree(4, 4, 7, lambda c: c.x == 0 and c.y == 0)
    cost = topology_cost(leaves)
    assert max(c.level for c in leaves) == 7
    assert cost["covered_area"] == 16
    assert len(leaves) < 1000
    for a in leaves:
        ax, ay, bx, by = a.bounds()
        for b in leaves:
            cx, cy, dx, dy = b.bounds()
            face = ((bx == cx or dx == ax) and min(by, dy) > max(ay, cy)) or (
                (by == cy or dy == ay) and min(bx, dx) > max(ax, cx)
            )
            corner = (bx == cx or dx == ax) and (by == cy or dy == ay)
            if face or corner:
                assert abs(a.level - b.level) <= 1


def test_budget():
    with pytest.raises(ValueError):
        build_quadtree(2, 2, 7, lambda c: True, max_leaves=100)


def test_circle_refinement():
    from tensorlbm.quadtree_amr2d import circle_refinement

    refine = circle_refinement(
        (4, 4), 1, wall_depth=7, wake_depth=3, wake_length=4, wake_half_width=1
    )
    leaves = build_quadtree(12, 8, 7, refine)
    cost = topology_cost(leaves)
    assert cost["covered_area"] == 96
    assert max(c.level for c in leaves) == 7
    assert min(c.level for c in leaves) == 0
    assert cost["active_leaves"] < 96 * 4**7 // 10
