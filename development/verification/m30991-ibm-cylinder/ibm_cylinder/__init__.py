"""m30991: direct-forcing IBM validation of cylinder flow on TensorLBM.

Package layout
--------------
* ``references``  -- experimental reference data (Dennis & Chang, Roshko).
* ``validation``  -- case orchestration, load statistics, Strouhal number,
  recirculation length, mass-conservation residual, field post-processing.
* ``acceptance``  -- machine-checkable acceptance criteria (a)-(d).
* ``plotting``    -- report figures (vorticity, pressure, streamlines,
  Cd/Cl time series, grid convergence).

The solver under test is the existing TensorLBM direct-forcing immersed
boundary method (``tensorlbm.ibm_moving_body.IBM2D``): D2Q9 lattice,
4-point Peskin delta kernel, Guo body force, TRT collision, Zou-He velocity
inlet.  This package adds the validation layer required by mission m30991:
Re = 100 (steady wake) and Re = 1000 (periodic vortex shedding) past a
circular cylinder, on a 20D x 10D domain, at D/dx = 32/64/128.
"""

from .references import REFERENCES, reference_for
from .validation import (
    IbmCylinderCase,
    divergence_residual,
    recirculation_length,
    run_case,
    strouhal_number,
    vorticity,
)
from .acceptance import evaluate_acceptance

__all__ = [
    "REFERENCES",
    "reference_for",
    "IbmCylinderCase",
    "divergence_residual",
    "recirculation_length",
    "run_case",
    "strouhal_number",
    "vorticity",
    "evaluate_acceptance",
]
