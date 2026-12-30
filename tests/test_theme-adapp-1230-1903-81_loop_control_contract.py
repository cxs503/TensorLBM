"""Contract tests for the SUBOFF shape-optimisation loop controls."""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import pytest

from tensorlbm.diff_voxelize import DIFF_PARAM_NAMES
from tensorlbm.suboff_shape_opt import HULL_PARAMS, Evaluator, LoopOptions, run_loop

ROOT = Path(__file__).resolve().parents[1]
AUDIT_TOOL = ROOT / "tools" / "theme-adapp-1230-1903-81_loop_control_audit.py"
SPEC = importlib.util.spec_from_file_location("theme_adapp_1903_81_audit", AUDIT_TOOL)
assert SPEC is not None and SPEC.loader is not None
AUDIT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(AUDIT)


class ForbiddenEvaluator:
    """Fail the test if a rejected request reaches the solver evaluator."""

    def __init__(self) -> None:
        self.calls = 0

    def __call__(self, mode: str, **kwargs: object) -> dict[str, object]:
        self.calls += 1
        raise AssertionError("invalid loop request reached evaluation")


def _theta0() -> dict[str, float]:
    return {name: 1.0 for name in DIFF_PARAM_NAMES}


def _ref0() -> dict[str, float]:
    return {"V0": 1.0, "S_ref": 1.0, "lam": 0.0}


@pytest.mark.parametrize("case", AUDIT.invalid_cases(), ids=lambda case: case["name"])
def test_invalid_loop_controls_fail_before_evaluation(case):
    evaluator = ForbiddenEvaluator()
    theta0 = _theta0()
    ref0 = _ref0()
    if case["name"] == "theta_nonpositive":
        theta0["r_over_l"] = 0.0
    if case["name"] == "reference_negative_penalty":
        ref0["lam"] = -1.0

    with pytest.raises(ValueError):
        opts = LoopOptions(**case["options"])
        run_loop(evaluator, theta0, ref0, opts)
    assert evaluator.calls == 0


@pytest.mark.parametrize("case", AUDIT.valid_cases(), ids=lambda case: case["name"])
def test_valid_loop_controls_are_accepted(case):
    opts = LoopOptions(**case["options"])
    assert opts.window >= 1
    assert opts.active
    assert set(opts.active) <= set(HULL_PARAMS)


@pytest.mark.parametrize(
    "field,value",
    [
        ("iters", True),
        ("window", True),
        ("backtracks", True),
        ("alpha0", True),
        ("tol_volume", True),
        ("bound", True),
        ("c1", True),
        ("margin", True),
        ("lam_rel", True),
        ("lam", True),
    ],
)
def test_boolean_controls_are_rejected(field, value):
    kwargs = AUDIT._base_options(**{field: value})
    with pytest.raises(ValueError):
        LoopOptions(**kwargs)


@pytest.mark.parametrize(
    "field,value",
    [
        ("iters", math.inf),
        ("window", math.nan),
        ("backtracks", -1),
        ("alpha0", math.inf),
        ("tol_volume", -math.inf),
        ("bound", math.nan),
        ("c1", math.inf),
        ("margin", math.nan),
        ("lam_rel", -math.inf),
        ("lam", math.inf),
    ],
)
def test_nonfinite_or_out_of_range_controls_are_rejected(field, value):
    kwargs = AUDIT._base_options(**{field: value})
    with pytest.raises(ValueError):
        LoopOptions(**kwargs)


def test_mutated_options_are_revalidated_at_public_entry():
    opts = LoopOptions(**AUDIT._base_options())
    opts.alpha0 = math.nan
    evaluator = ForbiddenEvaluator()
    with pytest.raises(ValueError):
        run_loop(evaluator, _theta0(), _ref0(), opts)
    assert evaluator.calls == 0


def test_duplicate_active_parameter_is_rejected():
    kwargs = AUDIT._base_options(active=("r_over_l", "r_over_l"))
    with pytest.raises(ValueError):
        LoopOptions(**kwargs)


def test_resume_extra_key_is_rejected_before_evaluation():
    x_start = {name: 1.0 for name in DIFF_PARAM_NAMES}
    x_start["extra"] = 1.0
    opts = LoopOptions(**AUDIT._base_options(x_start=x_start))
    evaluator = ForbiddenEvaluator()
    with pytest.raises(ValueError):
        run_loop(evaluator, _theta0(), _ref0(), opts)
    assert evaluator.calls == 0


@pytest.mark.parametrize("missing", ["r_over_l", "sail_scale"])
def test_theta_missing_key_is_rejected_before_evaluation(missing):
    theta0 = _theta0()
    theta0.pop(missing)
    evaluator = ForbiddenEvaluator()
    with pytest.raises(ValueError):
        run_loop(evaluator, theta0, _ref0(), LoopOptions(**AUDIT._base_options()))
    assert evaluator.calls == 0


@pytest.mark.parametrize("missing", ["V0", "S_ref"])
def test_reference_missing_key_is_rejected_before_evaluation(missing):
    ref0 = _ref0()
    ref0.pop(missing)
    evaluator = ForbiddenEvaluator()
    with pytest.raises(ValueError):
        run_loop(evaluator, _theta0(), ref0, LoopOptions(**AUDIT._base_options()))
    assert evaluator.calls == 0


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_real_micro_loop_remains_finite(dtype, tmp_path):
    cfg = {
        "L": 12.0,
        "n_steps": 1,
        "device": "cpu",
        "dtype": dtype,
        "init": "rest",
        "checkpoint": True,
    }
    evaluator = Evaluator(cfg, 1, str(tmp_path), threads=2, bind="none")
    geometry = evaluator("geometry", grad=True)
    ref = {"V0": geometry["volume"], "S_ref": geometry["wetted_area"], "lam": 0.0}
    opts = LoopOptions(iters=1, window=1, backtracks=1, bound=0.10)
    out = run_loop(evaluator, geometry["theta"], ref, opts)
    assert len(out["history"]) == 2
    assert out["stop"] == ""
    for rec in out["history"]:
        assert math.isfinite(rec["J"])
        assert math.isfinite(rec["cs"])
        assert math.isfinite(rec["dv"])
        assert abs(rec["dv"]) <= opts.tol_volume + 1.0e-9
