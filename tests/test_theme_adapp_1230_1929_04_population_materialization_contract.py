"""Regression tests for the differentiable GEMM population materialization gate."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest
import torch

from tensorlbm.gemm_step import differentiable_step_gemm

ROOT = Path(__file__).resolve().parents[1]
TOOL = ROOT / "tools" / "theme_adapp_1230_1929_04_population_materialization_contract.py"
SPEC = importlib.util.spec_from_file_location("population_materialization_contract", TOOL)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)
BASELINE = json.loads(
    (ROOT / "docs" / "theme_adapp_1230_1929_04" / "baseline.json").read_text(
        encoding="utf-8"
    )
)


@pytest.mark.parametrize("name,value,message_fragment", MODULE.invalid_cases())
def test_invalid_population_fails_closed(
    name: str, value: torch.Tensor, message_fragment: str
) -> None:
    del name
    with pytest.raises(ValueError, match=message_fragment):
        differentiable_step_gemm(value, tau=MODULE.TAU)


@pytest.mark.parametrize("dtype", MODULE.DTYPES)
@pytest.mark.parametrize("form", MODULE.FORMS)
@pytest.mark.parametrize("layout", MODULE.LAYOUTS)
def test_valid_population_forward_and_gradients_are_bitwise_unchanged(
    dtype: torch.dtype, form: str, layout: str
) -> None:
    key = f"{str(dtype).split('.')[-1]}/{form}/{layout}"
    current = MODULE._valid_case(dtype, form, layout)
    expected = BASELINE["valid"][key]
    assert current["output"] == expected["output"]
    assert current["grad_f"] == expected["grad_f"]
    assert current["grad_tau"] == expected["grad_tau"]
    assert current["finite"] is True


@pytest.mark.parametrize("form", MODULE.FORMS)
@pytest.mark.parametrize("layout", MODULE.LAYOUTS)
def test_fp64_tau_gradient_matches_centered_difference(form: str, layout: str) -> None:
    case = MODULE._valid_case(torch.float64, form, layout)
    assert case["tau_ad_fd_rel_error"] <= MODULE.FD_LIMIT


def test_unavailable_mkldnn_case_is_explicitly_not_run() -> None:
    payload = MODULE.collect()
    assert payload["unavailable_cases"] == [
        {
            "name": "mkldnn",
            "status": "not_run",
            "reason": "MKLDNN tensor construction is unavailable in this build",
        }
    ]
