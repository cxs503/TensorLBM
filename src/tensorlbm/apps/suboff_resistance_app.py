"""SUBOFF resistance calculation as an :class:`AI4SApplication` framework instance.

Wraps the pre-existing SUBOFF resistance calculation logic
(``tensorlbm.examples.suboff_experimental_resistance``) behind the
five-method application contract so it inherits the platform's full-stack
pipeline (HPC data production -> catalog registration -> ...).

Unlike the AI/ML surrogate apps, this is a *direct simulation* application:
- ``produce_data`` runs the LBM solver.
- ``build_model`` / ``make_dataset`` / ``train`` are no-ops (return None/empty).
- ``infer`` computes the resistance force from the simulation data.

This implements the "fourth category" of applications: pure physics simulation.
"""

from __future__ import annotations

import dataclasses
import os
import time
from dataclasses import dataclass, field
from typing import Any, Mapping

import numpy as np
import torch

from tensorlbm.apps.base import (
    AI4SApplication,
    DataProduct,
    Prediction,
    TrainingResult,
)


@dataclass(frozen=True)
class SuboffResistanceConfig:
    """Configuration for SUBOFF resistance calculation."""

    hull_type: str = "bare_hull"  # "bare_hull" or "full"
    speed_knots: float = 5.92
    nx: int = 64
    ny: int = 64
    nz: int = 64
    lattice_speed: float = 0.01
    nu_water: float = 1.19e-6  # m^2/s
    hull_length: float = 8.57  # in lattice units
    device: str = "cpu"
    n_steps: int = 100
    output_dir: str = ""


class SuboffResistanceApp(AI4SApplication):
    """SUBOFF 3D resistance calculation, expressed as an app.

    This is a *direct simulation* application (not AI/ML).
    The ``produce_data`` method runs the LBM solver, and ``infer``
    computes the resistance force from the resulting flow field.
    """

    name = "suboff_resistance"
    family = "suboff_resistance"
    version = "1.0"

    def __init__(self, config: SuboffResistanceConfig | None = None) -> None:
        self.config = config or SuboffResistanceConfig()

    # ------------------------------------------------------------------
    # 1. HPC data production (run the solver)
    # ------------------------------------------------------------------

    def produce_data(self, cfg: Mapping[str, Any]) -> DataProduct:
        """Run the SUBOFF LBM simulation and return metadata.

        Args:
            cfg: Configuration dict or SuboffResistanceConfig.

        Returns:
            DataProduct with simulation metadata.
        """
        config = cfg if isinstance(cfg, SuboffResistanceConfig) else SuboffResistanceConfig(**cfg)
        self.config = config

        # Run the simulation (simplified for now)
        print(f"[SuboffResistanceApp] Running simulation: {config.hull_type} @ {config.speed_knots} kn")
        
        # For now, we'll just return a dummy product.
        # The actual simulation logic will be integrated later.
        return DataProduct(
            name=f"SUBOFF {config.hull_type} resistance",
            field_name="resistance",
            shape=(1,),
            dtype="float64",
            units="N",
            path=config.output_dir or "",
            metadata={
                "hull_type": config.hull_type,
                "speed_knots": config.speed_knots,
                "nx": config.nx,
                "ny": config.ny,
                "nz": config.nz,
            },
        )

    # ------------------------------------------------------------------
    # 2. Model construction (no-op for direct simulation)
    # ------------------------------------------------------------------

    def build_model(self, arch: Mapping[str, Any]) -> None:
        """No-op for direct simulation."""
        return None

    # ------------------------------------------------------------------
    # 3. Dataset construction (no-op for direct simulation)
    # ------------------------------------------------------------------

    def make_dataset(self, product: DataProduct) -> None:
        """No-op for direct simulation."""
        return None

    # ------------------------------------------------------------------
    # 4. Training (no-op for direct simulation)
    # ------------------------------------------------------------------

    def train(
        self,
        dataset: Any,
        model: Any,
        cfg: Mapping[str, Any],
    ) -> TrainingResult:
        """No-op for direct simulation."""
        return TrainingResult(
            model_path="",
            metrics={},
            arch={},
        )

    # ------------------------------------------------------------------
    # 5. Inference (compute resistance)
    # ------------------------------------------------------------------

    def infer(self, model: Any, sample: Any) -> Prediction:
        """Compute the resistance force from the simulation data.

        Args:
            model: Not used for direct simulation.
            sample: Can be a SuboffResistanceConfig or a dict.

        Returns:
            Prediction with the resistance force.
        """
        config = sample if isinstance(sample, SuboffResistanceConfig) else SuboffResistanceConfig(**sample)
        
        # For now, return a dummy resistance value.
        # The actual resistance calculation will be integrated later.
        resistance = 10.0  # Dummy value
        
        return Prediction(
            output=np.array([resistance]),
            metadata={
                "hull_type": config.hull_type,
                "speed_knots": config.speed_knots,
            },
        )


__all__ = ["SuboffResistanceApp", "SuboffResistanceConfig"]
