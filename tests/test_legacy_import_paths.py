"""Real-runtime compatibility contracts for the boundary/turbulence extraction."""

import ast
import importlib
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1] / "src" / "tensorlbm"
# Explicit contract from 9533c566 (October 26, 2026): 30 relocated flat
# modules, plus the separately tested turbulence package delegation.
# A new nested module is not evidence that a flat module ever existed.
RELOCATIONS = [
    ("boundaries", "boundary.boundaries"),
    ("boundaries3d", "boundary.boundaries3d"),
    ("boundaries_d3q27", "boundary.boundaries_d3q27"),
    ("boundary_capability_contract", "boundary.boundary_capability_contract"),
    ("boundary_registry", "boundary.boundary_registry"),
    ("des_turbulence", "turbulence.des_turbulence"),
    ("inlet_profiles", "turbulence.inlet_profiles"),
    ("navier_slip_bc", "boundary.navier_slip_bc"),
    ("rans_common", "turbulence.rans_common"),
    ("rans_ke", "turbulence.rans_ke"),
    ("rans_wall_bc", "turbulence.rans_wall_bc"),
    ("sponge_bc", "boundary.sponge_bc"),
    ("sponge_layer", "boundary.sponge_layer"),
    ("synthetic_inflow", "turbulence.synthetic_inflow"),
    ("turbulence_capability_contract", "turbulence.turbulence_capability_contract"),
    ("turbulence_stats", "turbulence.turbulence_stats"),
    ("wall_chain", "boundary.wall_chain"),
    ("wall_checkpoint_diagnostics", "boundary.wall_checkpoint_diagnostics"),
    ("wall_exchange_yplus", "boundary.wall_exchange_yplus"),
    ("wall_function_admission", "boundary.wall_function_admission"),
    ("wall_function_common", "boundary.wall_function_common"),
    ("wall_function_contract", "boundary.wall_function_contract"),
    ("wall_model", "boundary.wall_model"),
    ("wall_pressure_gradient", "boundary.wall_pressure_gradient"),
    ("wall_pressure_gradient_filter", "boundary.wall_pressure_gradient_filter"),
    ("wall_refinement_combination_gate", "boundary.wall_refinement_combination_gate"),
    ("wall_resolved_channel3d", "boundary.wall_resolved_channel3d"),
    ("wall_shear", "boundary.wall_shear"),
    ("wall_shear_profile", "boundary.wall_shear_profile"),
    ("wall_surface_bfl", "boundary.wall_surface_bfl"),
]
CANONICAL_ONLY = [
    f"{package}.{path.stem}"
    for package in ("boundary", "turbulence")
    for path in sorted((ROOT / package).glob("*.py"))
    if path.stem not in ("__init__", package)
    and f"{package}.{path.stem}" not in {new for _, new in RELOCATIONS}
]


@pytest.mark.parametrize(("old", "new"), RELOCATIONS)
def test_legacy_module_is_canonical_module(old, new):
    # Fresh interpreters expose import-order bugs hidden by a warmed sys.modules.
    for order in ((old, new), (new, old)):
        script = f"""
import importlib
import tensorlbm
first = importlib.import_module('tensorlbm.{order[0]}')
second = importlib.import_module('tensorlbm.{order[1]}')
assert first is second
assert getattr(tensorlbm, '{old}') is first
"""
        result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
        assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("module", CANONICAL_ONLY)
def test_new_nested_module_has_working_canonical_import(module):
    # Test the actual public namespace without inventing nonexistent flat aliases.
    script = f"import importlib; importlib.import_module('tensorlbm.{module}')"
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("first_import", ("attribute", "submodule"))
def test_gemm_collision_export_is_submodule(first_import):
    script = """
import importlib
import sys

import tensorlbm

if sys.argv[1] == "attribute":
    first = tensorlbm.gemm_collision
else:
    first = importlib.import_module("tensorlbm.gemm_collision")
from tensorlbm import gemm_collision

assert first is gemm_collision is tensorlbm.gemm_collision
assert first is importlib.import_module("tensorlbm.gemm_collision")
assert callable(gemm_collision.collide_bgk_gemm)
assert tensorlbm.__all__.count("gemm_collision") == 1
"""
    result = subprocess.run(
        [sys.executable, "-c", script, first_import], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr


def test_d2q9_distinct_flat_and_boundary_modules():
    # The flat D2Q9 solver and boundary helper are two distinct implementations.
    assert importlib.import_module("tensorlbm.d2q9") is not importlib.import_module(
        "tensorlbm.boundary.d2q9"
    )


def test_turbulence_symbols_and_private_helpers():
    package = importlib.import_module("tensorlbm.turbulence")
    implementation = importlib.import_module("tensorlbm.turbulence.turbulence")
    # Preserve every old LES export in its original order. The package also
    # deliberately added these two public nested modules (87f741f5).
    extra_exports = ["sgs_verification", "sgs_lbm_kernel"]
    assert package.__all__ == implementation.__all__ + extra_exports
    for name in extra_exports:
        assert getattr(package, name) is importlib.import_module(f"tensorlbm.turbulence.{name}")
    for name in implementation.__all__ + ["_nu_t_to_tau_eff", "_get_d3q19_mrt_matrices"]:
        assert getattr(package, name) is getattr(implementation, name)
    # Exact syntax used by existing consumers, including star imports.
    namespace = {}
    exec("from tensorlbm.turbulence import *", namespace)
    assert namespace["collide_smagorinsky_bgk"] is implementation.collide_smagorinsky_bgk
    for name in extra_exports:
        assert namespace[name] is getattr(package, name)


def test_turbulence_remains_lazy():
    script = "import sys; import tensorlbm.turbulence; assert 'torch' not in sys.modules"
    subprocess.run([sys.executable, "-c", script], check=True)


def test_alias_inventory_covers_all_moved_modules():
    assert len(RELOCATIONS) == 30
    for old, new in RELOCATIONS:
        alias = ROOT / f"{old}.py"
        assert alias.is_file(), new
        assert (ROOT / (new.replace(".", "/") + ".py")).is_file(), old
        # Require the documented target, not merely any flat file.
        tree_alias = ast.parse(alias.read_text())
        assert any(
            isinstance(node, ast.Constant) and node.value == f"tensorlbm.{new}"
            for node in ast.walk(tree_alias)
        ), old
    # Keep the lazy package's static star-import list synchronized.
    tree = ast.parse((ROOT / "turbulence" / "__init__.py").read_text())
    assert any(
        isinstance(node, ast.FunctionDef) and node.name == "__getattr__" for node in tree.body
    )
