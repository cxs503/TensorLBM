"""Regression tests for the Re=1000 Ghia cavity benchmark implementation.

R1 exposed two case-layer defects: solid bounce-back nodes were scored as
fluid velocities, and the verdict ignored the steady-state gate.  These
tests are intentionally small and do not rerun the production benchmark.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
import torch

_RUN_PY = Path(__file__).resolve().parents[1] / "benchmarks" / "LBM-CAVITY-RE1000-GHIA" / "run.py"
_SPEC = importlib.util.spec_from_file_location("lbm_cavity_re1000_ghia_run", _RUN_PY)
assert _SPEC is not None and _SPEC.loader is not None
RUN = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(RUN)


def test_coarse_grid_auto_selects_stable_lattice_velocity() -> None:
    assert RUN.resolve_u_lid(65, 1000.0, None) == pytest.approx(0.07)
    assert RUN.resolve_u_lid(129, 1000.0, None) == pytest.approx(0.06)
    with pytest.raises(ValueError, match="stability floor"):
        RUN.resolve_u_lid(65, 1000.0, 0.06)


def test_solid_nodes_are_masked_before_ghia_scoring() -> None:
    # A two-step run is enough: raw macroscopic velocities on the solid
    # bottom/left/right nodes are non-zero, but the no-slip profile is zero.
    result = RUN.run_case(
        nx=16,
        ny=16,
        re=100.0,
        u_lid=0.1,
        steps=2,
        device=torch.device("cpu"),
        max_steps=2,
        check_interval=1,
    )
    assert result["u_cl"][0] == 0.0
    assert result["u_cl"][-1] == pytest.approx(1.0)
    assert result["v_cl"][0] == 0.0
    assert result["v_cl"][-1] == 0.0


def test_wall_mask_removes_spurious_wall_error() -> None:
    import numpy as np

    ny, nx = 129, 129
    planes = RUN.cavity_wall_planes(nx, ny)
    y_pos = np.asarray(RUN.centreline_coordinates_between(ny, planes["y_lower"], planes["y_upper"]))
    x_pos = np.asarray(RUN.centreline_coordinates_between(nx, planes["x_lower"], planes["x_upper"]))
    ref = RUN.GHIA_RE1000
    u_profile = np.interp(y_pos, ref["y"][::-1], ref["u"][::-1])
    v_profile = np.interp(x_pos, ref["x"], ref["v"])
    ux = torch.from_numpy(np.repeat(u_profile[:, None], nx, axis=1))
    uy = torch.zeros((ny, nx))
    uy[ny // 2, :] = torch.from_numpy(v_profile)
    wall = torch.zeros((ny, nx), dtype=torch.bool)
    wall[0, :] = True
    wall[:, 0] = True
    wall[:, -1] = True
    ux[0, :] = 0.184425  # the exact R1 spurious bottom-node value
    raw = RUN.compare_profiles(ux[:, nx // 2].numpy(), uy[ny // 2, :].numpy(), y_pos, x_pos)
    _, _, u_cl, v_cl, y_pos, x_pos = RUN.centreline_profiles(ux, uy, wall, 1.0)
    metrics = RUN.compare_profiles(u_cl, v_cl, y_pos, x_pos)
    assert raw["max_abs_dev_pct"] > 8.0
    assert u_cl[0] == 0.0
    assert metrics["max_abs_dev_pct"] < 2.0


def test_verdict_requires_steady_state() -> None:
    base = {
        "u_mid": -0.0608,
        "u_mid_ghia": -0.0608,
        "v_mid": 0.02526,
        "v_mid_ghia": 0.02526,
        "rmse_u": 0.01,
        "rmse_v": 0.01,
        "max_abs_dev_pct": 1.0,
        "last_resid": 1e-5,
        "converged": False,
    }
    assert RUN.build_verdict(base)["verdict"] == "FAIL"
    base["converged"] = True
    assert RUN.build_verdict(base)["verdict"] == "PASS"


def test_nonfinite_verdict_is_fail() -> None:
    result = {
        "u_mid": float("nan"),
        "u_mid_ghia": -0.0608,
        "v_mid": float("nan"),
        "v_mid_ghia": 0.02526,
        "rmse_u": float("nan"),
        "rmse_v": float("nan"),
        "max_abs_dev_pct": float("nan"),
        "last_resid": None,
        "converged": False,
    }
    verdict = RUN.build_verdict(result)
    assert verdict["verdict"] == "FAIL"
    assert verdict["checks"]["finite"] is False


def test_metric_coordinates_match_recipe_wall_planes() -> None:
    ny, nx = 33, 33
    ux = torch.zeros((ny, nx))
    uy = torch.zeros((ny, nx))
    wall = torch.zeros((ny, nx), dtype=torch.bool)
    _, _, _, _, y_pos, x_pos = RUN.centreline_profiles(ux, uy, wall, 1.0)
    assert y_pos[0] == pytest.approx(-0.5 / (ny - 1.5))
    assert y_pos[-1] == pytest.approx(1.0)
    assert x_pos[0] == pytest.approx(-0.5 / (nx - 2.0))
    assert x_pos[-1] == pytest.approx((nx - 1.5) / (nx - 2.0))
