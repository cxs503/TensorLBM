"""AD vs FD cross-validation gates for the six differentiable collision paths (AD_APP T04).

Predeclared acceptance (see ``examples/theme-adapp-1230-1152-55_ad_fd_harness.py``):

* state gradient ``grad_f`` (all components) against the FP64 centred-FD
  reference: max relative error <= 1e-6 (FP64) and <= 1e-3 (FP32);
* scalar ``tau`` gradient: FP64 step-halved/Richardson reference with mixed
  criterion ``|AD - FD64| <= atol + rtol*|FD64|``; ``atol`` combines the
  measured FP64 loss roundoff and AD arithmetic floor, while ``rtol`` is
  ``1e-6`` (FP64) / ``1e-3`` (FP32);
* every path must keep ``tau`` graph-connected (no inert entries) — regression
  guard for the ``collide_mrt_gemm`` rate-vector materialisation defect.

Runs on a 3x3x3 D3Q19 box (container-scale); the full 4x4x4 evidence bundle is
``docs/theme-adapp-1230-1152-55/results.json``.
"""

import importlib.util
from pathlib import Path

import pytest
import torch

_HARNESS = (
    Path(__file__).resolve().parents[1] / "examples" / "theme-adapp-1230-1152-55_ad_fd_harness.py"
)
_spec = importlib.util.spec_from_file_location("ad_fd_harness", _HARNESS)
H = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(H)

PATHS = ("mrt_eager", "mrt_gemm", "cumulant_eager", "cumulant_gemm", "gemm_bgk_step", "bgk_eager")
DTYPES = ("float64", "float32")
GRID = (3, 3, 3)


@pytest.mark.parametrize("path_id", PATHS)
@pytest.mark.parametrize("dtype_name", DTYPES)
def test_ad_fd_cross_validation(path_id, dtype_name):
    case = H.run_case(path_id, dtype_name, GRID)
    tol = H.TOLERANCES[dtype_name]

    # State gradient: pure relative criterion (predeclared).
    assert case["grad_f"]["gated"] is True
    assert case["grad_f"]["ad_fd_max_rel"] <= tol, (
        f"{path_id}/{dtype_name}: grad_f rel {case['grad_f']['ad_fd_max_rel']:.3e} > {tol:.1e}"
    )
    assert case["grad_f"]["pass"] is True

    # tau must stay graph-connected (regression guard for the mrt_gemm defect).
    assert case["grad_tau"]["inert"] is False, (
        f"{path_id}/{dtype_name}: tau gradient is inert (AD=0, FD!=0)"
    )
    assert case["grad_tau"]["gated"] is True

    # Scalar tau gradient: mixed criterion (predeclared, first-principles atol).
    gt = case["grad_tau"]
    bound = gt["atol"] + gt["rtol"] * gt["fd_max_abs"]
    assert gt["ad_fd_abs_diff"] <= bound, (
        f"{path_id}/{dtype_name}: |AD-FD| {gt['ad_fd_abs_diff']:.3e} > {bound:.3e}"
    )
    assert gt["pass"] is True


def test_all_paths_gated_pass():
    results = H.run_all(GRID)
    assert results["all_gated_pass"] is True
    assert len(results["cases"]) == len(PATHS) * len(DTYPES)
