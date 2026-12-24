import pytest
from tensorlbm.quadtree_amr2d import build_quadtree,topology_cost

def test_local_depth():
    leaves=build_quadtree(4,4,7,lambda c:c.x==0 and c.y==0)
    cost=topology_cost(leaves)
    assert max(c.level for c in leaves)==7
    assert cost["covered_area"]==16
    assert len(leaves)<1000
    for a in leaves:
        ax,ay,bx,by=a.bounds()
        for b in leaves:
            cx,cy,dx,dy=b.bounds()
            face=((bx==cx or dx==ax) and min(by,dy)>max(ay,cy)) or ((by==cy or dy==ay) and min(bx,dx)>max(ax,cx))
            if face:
                assert abs(a.level-b.level)<=1

def test_budget():
    with pytest.raises(ValueError):
        build_quadtree(2,2,7,lambda c:True,max_leaves=100)
