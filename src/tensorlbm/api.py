"""Stable public API surface for TensorLBM.

This module provides a curated subset intended for long-term compatibility.
For experimental features and rapid-evolution interfaces, use
``tensorlbm.experimental``.
"""

from __future__ import annotations

from ._version import __version__
from .audit.intl_bench import run_audit as intl_bench_audit
from .audit.intl_bench import scorecard as intl_bench_scorecard
from .autograd_calib import (
    BoxCase,
    CalibResult,
    DragHistory,
    DragTarget,
    HullCase,
    bounded_drag,
    calibrate,
    cd_from_force,
    cs_power,
    drag_targets_from_sidecars,
    evaluate,
    load_drag_history,
    synthetic_targets,
    windowed_cd,
)
from .autograd_path import differentiable_step, obstacle_force, rollout
from .boundaries import (
    apply_simple_channel_boundaries,
    apply_zou_he_channel_boundaries,
    bounce_back_cells,
    cylinder_mask,
    make_channel_wall_mask,
    zou_he_inlet_velocity,
    zou_he_outlet_pressure,
)
from .d2q9 import OPPOSITE, C, W, equilibrium, macroscopic
from .d3q19 import OPPOSITE as OPPOSITE3D
from .d3q19 import C as C3D
from .d3q19 import W as W3D
from .d3q19 import equilibrium3d, macroscopic3d
from .example_harness import (
    CASE_REGISTRY,
    CaseSpec,
    analytic_reference,
    available_cases,
    get_case,
    record_digest,
    run_case,
)
from .instruction_dsl import (
    DSLSemanticError,
    DSLSyntaxError,
)
from .instruction_dsl import (
    Program as InstructionProgram,
)
from .instruction_dsl import (
    Scheme as InstructionScheme,
)
from .instruction_dsl import (
    build_scheme as build_instruction_scheme,
)
from .instruction_dsl import (
    parse as parse_instruction_program,
)
from .instruction_dsl import (
    run as run_instruction_program,
)
from .models.ci_unit import build_unit as model_unit_build
from .models.ci_unit import discover_units as list_model_units
from .models.ci_unit import run_all as run_model_unit_ci
from .models.ci_unit import write_artifacts as write_model_unit_artifacts
from .soft_geometry import FunctionalGeometry, SampledGeometry, SoftGeometry
from .solver import collide_bgk, collide_mrt, collide_rlbm, collide_trt, correct_mass, stream
from .solver3d import (
    collide_bgk3d,
    collide_mrt3d,
    collide_rlbm3d,
    collide_trt3d,
    correct_mass3d,
    stream3d,
)
from .utils import (
    DiagnosticPoint,
    flow_step_image_path,
    get_reproducibility_metadata,
    legacy_snapshot_image_path,
    prepare_run_dir,
    resolve_device,
    write_legacy_snapshot_alias,
)
from .zoo import KNOWN_TASKS, ModelInfo, ModelZoo, ZooValidation, resolve_zoo_root
from .zoo import info as zoo_info
from .zoo import list_models as zoo_list_models
from .zoo import load as zoo_load
from .zoo import register as zoo_register
from .zoo import validate as zoo_validate

__all__ = [
    "__version__",
    "C",
    "W",
    "OPPOSITE",
    "equilibrium",
    "macroscopic",
    "C3D",
    "W3D",
    "OPPOSITE3D",
    "equilibrium3d",
    "macroscopic3d",
    "cylinder_mask",
    "make_channel_wall_mask",
    "bounce_back_cells",
    "zou_he_inlet_velocity",
    "zou_he_outlet_pressure",
    "apply_simple_channel_boundaries",
    "apply_zou_he_channel_boundaries",
    "collide_bgk",
    "collide_mrt",
    "collide_rlbm",
    "collide_trt",
    "stream",
    "correct_mass",
    "collide_bgk3d",
    "collide_mrt3d",
    "collide_rlbm3d",
    "collide_trt3d",
    "stream3d",
    "correct_mass3d",
    "differentiable_step",
    "obstacle_force",
    "rollout",
    "FunctionalGeometry",
    "SampledGeometry",
    "SoftGeometry",
    # closure calibration (solver-in-the-loop)
    "BoxCase",
    "CalibResult",
    "DragHistory",
    "DragTarget",
    "HullCase",
    "bounded_drag",
    "calibrate",
    "cd_from_force",
    "cs_power",
    "drag_targets_from_sidecars",
    "evaluate",
    "load_drag_history",
    "synthetic_targets",
    "windowed_cd",
    "DiagnosticPoint",
    "resolve_device",
    "prepare_run_dir",
    "get_reproducibility_metadata",
    "flow_step_image_path",
    "legacy_snapshot_image_path",
    "write_legacy_snapshot_alias",
    # model zoo (training-artifact registry)
    "KNOWN_TASKS",
    "ModelInfo",
    "ModelZoo",
    "ZooValidation",
    "resolve_zoo_root",
    "zoo_register",
    "zoo_load",
    "zoo_list_models",
    "zoo_info",
    "zoo_validate",
    # declarative example runtime (XVAL-LBM-EXAMPLE-PER-MAIN-ANTIPATTERN)
    "CaseSpec",
    "CASE_REGISTRY",
    "get_case",
    "available_cases",
    "run_case",
    "analytic_reference",
    "record_digest",
    # model-directory build and verification
    "list_model_units",
    "model_unit_build",
    "run_model_unit_ci",
    "write_model_unit_artifacts",
    # evidence-driven maturity audit (GAP-LBM-INTL-BENCH)
    "intl_bench_audit",
    "intl_bench_scorecard",
]

# declarative instruction DSL (XVAL-LBM-INSTRUCTION-DSL-TESTS-SH) -----------
__all__ += [
    "InstructionProgram",
    "InstructionScheme",
    "DSLSemanticError",
    "DSLSyntaxError",
    "build_instruction_scheme",
    "parse_instruction_program",
    "run_instruction_program",
]
