"""Differentiable full SUBOFF geometry (hull, sail and fins) for AD rollouts.

The production :class:`tensorlbm.suboff_ad.SuboffAdGeometry` intentionally uses
only the bare-hull SDF.  Consequently the three appendage axes are structural
zeros in that path.  This module reuses the same solver interface but evaluates
the differentiable union SDF returned by
:func:`tensorlbm.diff_voxelize.suboff_component_sdfs` under the ``"solid"`` key.

The forward mapping is identical in spirit to the bare-hull path:
``w = sigmoid(phi_lu / epsilon)`` with exact saturation outside 30 temperature
widths.  The optional high-precision straight-through map preserves the
requested-dtype forward value while differentiating the SDF/sigmoid map in the
selected ``weight_dtype``.
"""

from __future__ import annotations

from typing import Any

import torch

from .diff_voxelize import DIFF_PARAM_NAMES, DiffParams, suboff_component_sdfs
from .suboff_ad import (
    SuboffAdConfig,
    SuboffAdGeometry,
    SuboffAdResult,
    suboff_bare_hull_rollout,
    suboff_drag_loss,
)

__all__ = [
    "FullSuboffAdGeometry",
    "full_suboff_drag_loss",
    "full_suboff_fluid_weight",
    "full_suboff_rollout",
]


def full_suboff_fluid_weight(
    grid: Any,
    params: DiffParams,
    epsilon: float | torch.Tensor,
    *,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float64,
) -> torch.Tensor:
    """Fluid weight of the smooth union of hull, sail and cruciform fins.

    ``epsilon` is in lattice units.  The SDF produced by ``diff_voxelize`` is in
    feet, so it is converted with the same production scale as the bare-hull
    weight before applying the sigmoid.
    """

    sdf_ft = suboff_component_sdfs(
        grid=grid,
        params=params,
        smooth_k=0.01,
        device=device,
        dtype=dtype,
    )["solid"]
    eps = epsilon.to(dtype=dtype, device=device) if isinstance(epsilon, torch.Tensor) else epsilon
    if isinstance(eps, torch.Tensor):
        if eps.ndim != 0 or eps.is_complex() or eps.dtype == torch.bool:
            raise ValueError("epsilon must be a real scalar")
        if not bool(torch.isfinite(eps.detach())) or not bool(eps.detach() > 0):
            raise ValueError("epsilon must be finite and positive")
    elif isinstance(eps, bool) or not isinstance(eps, (int, float)):
        raise ValueError("epsilon must be a real scalar")
    elif not torch.isfinite(torch.tensor(float(eps))) or float(eps) <= 0.0:
        raise ValueError("epsilon must be finite and positive")

    # _SUBOFF_L_FT is intentionally imported lazily to keep the public mapping
    # close to suboff_ad.suboff_fluid_weight without duplicating its constant.
    from .diff_voxelize import _SUBOFF_L_FT

    ratio = sdf_ft / (float(_SUBOFF_L_FT) / float(grid.length)) / eps
    weight = torch.sigmoid(ratio)
    return torch.where(
        ratio > 30.0,
        torch.ones_like(weight),
        torch.where(ratio < -30.0, torch.zeros_like(weight), weight),
    )


class FullSuboffAdGeometry(SuboffAdGeometry):
    """:class:`SuboffAdGeometry` interface backed by the full solid union SDF."""

    def fluid_weight(
        self,
        nz: int | None = None,
        ny: int | None = None,
        nx: int | None = None,
        *,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
    ) -> torch.Tensor:
        dt = dtype if dtype is not None else self.dtype
        dev = device if device is not None else self.device
        hi = self.weight_dtype
        if hi is None or hi == dt:
            return full_suboff_fluid_weight(
                self.grid, self.params, self.epsilon, device=dev, dtype=dt
            )
        with torch.no_grad():
            weight_lo = full_suboff_fluid_weight(
                self.grid, self.params, self.epsilon, device=dev, dtype=dt
            )
        params_hi = DiffParams.from_values(
            {name: getattr(self.params, name) for name in DIFF_PARAM_NAMES},
            device=dev,
            dtype=hi,
        )
        weight_hi = full_suboff_fluid_weight(
            self.grid, params_hi, self.epsilon, device=dev, dtype=hi
        )
        return weight_lo + (weight_hi - weight_hi.detach()).to(dt)

    def hard_mask(self) -> torch.Tensor:
        """Boolean full-solid inside test for diagnostics."""

        return (
            suboff_component_sdfs(
                grid=self.grid,
                params=self.params,
                smooth_k=0.01,
                device=self.device,
                dtype=self.dtype,
            )["solid"]
            <= 0.0
        )


def full_suboff_rollout(
    geom: FullSuboffAdGeometry,
    config: SuboffAdConfig | None = None,
    *,
    n_steps: int | None = None,
    return_probes: bool = True,
    f0: torch.Tensor | None = None,
) -> SuboffAdResult:
    """Run the existing differentiable rollout with a full-solid geometry."""

    return suboff_bare_hull_rollout(
        geom,
        config,
        n_steps=n_steps,
        return_probes=return_probes,
        f0=f0,
    )


def full_suboff_drag_loss(
    run: SuboffAdResult, config: SuboffAdConfig | None = None
) -> torch.Tensor:
    """Momentum-exchange drag loss on the full solid weight."""

    return suboff_drag_loss(run, config)
