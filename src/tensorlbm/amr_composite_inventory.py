"""Independent owned-volume inventory of a synchronized nested AMR hierarchy.

This is a measurement of stored populations, not the interface reflux ledger.
Ghost cells and parent cells replaced by descendants are excluded. All volumes
are in root-cell units. Closed, periodic, fluid-only cases may compare time
snapshots directly; open/solid/forced cases need their own boundary budget.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch

from .static_block_amr import StaticBlockAMRConfig
from .kinetic_flux_register import conserved_population_moments


@dataclass(frozen=True)
class CompositeInventory:
    volume: float
    mass: float
    momentum: tuple[float, float, float]
    owned_cells: tuple[int, ...]
    minimum_population: float
    finite: bool


def measure_composite_inventory(
    populations: Sequence[torch.Tensor],
    configs: Sequence[StaticBlockAMRConfig],
) -> CompositeInventory:
    """Measure each finest-owned cell once, with its physical cell volume."""
    if len(populations) != len(configs) + 1 or not populations:
        raise ValueError("one population tensor per hierarchy level is required")
    root = populations[0]
    if root.ndim != 4 or root.shape[0] not in (19, 27):
        raise ValueError("a D3Q19 or D3Q27 root is required")
    q = root.shape[0]
    total = torch.zeros(q, dtype=torch.float64, device="cpu")
    volume = 0.
    cell_volume = 1.
    counts = []
    minimum = float("inf")
    finite = True
    for level, f in enumerate(populations):
        if f.ndim != 4 or f.shape[0] != q or not f.is_floating_point():
            raise ValueError("all levels must have matching lattice and floating populations")
        mask = torch.ones(f.shape[1:], dtype=torch.bool, device=f.device)
        g = 0
        if level:
            parent = configs[level-1]
            g = parent.ghost
            b = parent.box
            expected = tuple(parent.ratio*n+2*g for n in (b.z1-b.z0,b.y1-b.y0,b.x1-b.x0))
            if tuple(f.shape[1:]) != expected:
                raise ValueError("child shape does not match its parent box and ghost width")
            cell_volume /= parent.ratio**3
            mask.zero_()
            if g:
                mask[g:-g,g:-g,g:-g] = True
            else:
                mask.fill_(True)
        if level < len(configs):
            b = configs[level].box
            z,y,x = f.shape[1:]
            if not (g <= b.z0 < b.z1 <= z-g and g <= b.y0 < b.y1 <= y-g
                    and g <= b.x0 < b.x1 <= x-g):
                raise ValueError("child box must lie within physical parent cells")
            mask[b.z0:b.z1,b.y0:b.y1,b.x0:b.x1] = False
        owned = f[:,mask]
        n = int(owned.shape[1])
        counts.append(n)
        volume += n*cell_volume
        if n:
            finite = finite and bool(torch.isfinite(owned).all())
            minimum = min(minimum,float(owned.min().item()))
            total += owned.sum(dim=1,dtype=torch.float64).cpu()*cell_volume
    expected_volume = int(root[0].numel())
    if abs(volume-expected_volume) > 1e-12*expected_volume:
        raise ValueError("owned volume does not tile the root domain")
    mass,momentum = conserved_population_moments(total)
    return CompositeInventory(volume,float(mass),tuple(float(v) for v in momentum),
                              tuple(counts),minimum,finite)
