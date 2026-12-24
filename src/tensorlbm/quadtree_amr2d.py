"""Sparse 2D quadtree topology; no population stepping or ghost allocation."""
from dataclasses import dataclass
from collections import Counter
import math

@dataclass(frozen=True,order=True)
class Leaf:
    level: int
    x: int
    y: int

    def children(self):
        return tuple(Leaf(self.level+1,2*self.x+i,2*self.y+j)
                     for j in range(2) for i in range(2))

    def bounds(self):
        h=2.0**(-self.level)
        return self.x*h,self.y*h,(self.x+1)*h,(self.y+1)*h


def build_quadtree(nx,ny,max_depth,refine,*,max_leaves=2_000_000):
    """Refine selected leaves only, then enforce face-neighbor 2:1 balance.

    Coordinates in root cell units. max_depth excludes root.
    The predicate receives a Leaf; no dense finest-grid allocation.
    """
    if min(nx,ny)<1 or not 0<=max_depth<=12 or nx*ny>max_leaves:
        raise ValueError("invalid topology budget")
    leaves=set()
    stack=[Leaf(0,x,y) for y in range(ny) for x in range(nx)]
    while stack:
        cell=stack.pop()
        if cell.level<max_depth and refine(cell):
            stack.extend(cell.children())
        else:
            leaves.add(cell)
        if len(stack)+len(leaves)>max_leaves:
            raise ValueError("leaf budget exceeded")
    def locate(x,y):
        if not (0<=x<nx and 0<=y<ny):
            return None
        for level in range(max_depth+1):
            scale=2**level
            key=Leaf(level,math.floor(x*scale),math.floor(y*scale))
            if key in leaves:
                return key
        raise RuntimeError("topology hole")
    # Probe each fine leaf face midpoint just across the face. Any
    # coarser face neighbor is found from the fine side.
    eps=2.0**(-max_depth-2)
    while True:
        split=set()
        for cell in leaves:
            x0,y0,x1,y1=cell.bounds()
            xm,ym=(x0+x1)/2,(y0+y1)/2
            for x,y in ((x0-eps,ym),(x1+eps,ym),(xm,y0-eps),(xm,y1+eps)):
                other=locate(x,y)
                if other is not None and cell.level-other.level>1:
                    split.add(other)
        if not split:
            break
        if len(leaves)+3*len(split)>max_leaves:
            raise ValueError("balance exceeds leaf budget")
        for cell in split:
            leaves.remove(cell)
            leaves.update(cell.children())
    return tuple(sorted(leaves))


def topology_cost(leaves):
    counts=Counter(c.level for c in leaves)
    return dict(active_leaves=len(leaves),per_level=dict(sorted(counts.items())),
                root_step_leaf_updates=sum(n*2**l for l,n in counts.items()),
                covered_area=sum(n*4.0**(-l) for l,n in counts.items()))
