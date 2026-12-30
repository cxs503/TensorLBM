"""Regression tests for the Guo-force dtype-conversion finite contract."""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from tensorlbm.gemm_step import differentiable_step_gemm
from tensorlbm.theme_adapp_1229_2056_93_forced_step import validate_force

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "tools" / "theme-adapp-1230-0121-64_force_cast_audit.py"
BASELINE = ROOT / "docs" / "evidence" / "theme-adapp-1230-0121-64" / "force_cast_baseline.json"

_SPEC = importlib.util.spec_from_file_location("force_cast_audit", SCRIPT)
assert _SPEC is not None and _SPEC.loader is not None
AUDIT = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(AUDIT)

INVALID_CASES = AUDIT._invalid_cases()
ENTRY_INVALID_CASES = [case for case in INVALID_CASES if abs(case["value"]) == 1.0e300]
LEGAL_CASES = AUDIT._legal_cases()


def _ids(cases: list[dict]) -> list[str]:
    return [str(case["name"]) for case in cases]


@pytest.mark.parametrize("case", ENTRY_INVALID_CASES, ids=_ids(ENTRY_INVALID_CASES))
def test_step_rejects_force_that_overflows_state_dtype(case: dict) -> None:
    f0 = AUDIT._state(torch.float32)
    force = AUDIT._force(float(case["value"]), torch.float64, str(case["shape_kind"]))
    with pytest.raises(ValueError, match="remain finite after conversion"):
        AUDIT._rollout(f0, force, str(case["form"]))


@pytest.mark.parametrize("case", INVALID_CASES, ids=_ids(INVALID_CASES))
def test_validate_force_rejects_post_cast_overflow(case: dict) -> None:
    force = AUDIT._force(float(case["value"]), torch.float64, str(case["shape_kind"]))
    with pytest.raises(ValueError, match="remain finite after conversion"):
        validate_force(force, AUDIT.SHAPE, torch.float32, torch.device("cpu"))


def test_overflow_is_rejected_before_collision(monkeypatch: pytest.MonkeyPatch) -> None:
    import tensorlbm.theme_adapp_1229_2056_93_forced_step as forced_step

    def forbidden_collision(*args, **kwargs):
        pytest.fail("collision must not run for a force that overflows the state dtype")

    monkeypatch.setattr(forced_step, "collide_gemm_forced", forbidden_collision)
    f0 = AUDIT._state(torch.float32)
    force = torch.tensor([1.0e300, 0.0, 0.0], dtype=torch.float64)
    with pytest.raises(ValueError, match="remain finite after conversion"):
        differentiable_step_gemm(f0, AUDIT.TAU, force=force)


@pytest.mark.parametrize("case", LEGAL_CASES, ids=_ids(LEGAL_CASES))
def test_legal_force_cast_is_exact_and_keeps_gradient(case: dict) -> None:
    source_dtype = getattr(torch, str(case["source_dtype"]))
    target_dtype = getattr(torch, str(case["target_dtype"]))
    force = AUDIT._force(AUDIT.LEGAL_FORCE, source_dtype, str(case["shape_kind"])).requires_grad_(True)
    validated = validate_force(force, AUDIT.SHAPE, target_dtype, torch.device("cpu"))
    expected = force.to(dtype=target_dtype)
    if expected.ndim == 1 or expected.shape[1:] == (1, 1, 1):
        expected = expected.reshape(3, 1)
    else:
        expected = expected.reshape(3, -1)
    assert torch.equal(validated, expected)
    (grad,) = torch.autograd.grad(validated.sum(), force)
    assert torch.isfinite(grad).all()
    assert float(grad.abs().sum()) > 0.0


@pytest.mark.parametrize(
    "case",
    [case for case in LEGAL_CASES if case["target_dtype"] == "float64"],
    ids=_ids([case for case in LEGAL_CASES if case["target_dtype"] == "float64"]),
)
def test_legal_float64_state_gradient_matches_central_difference(case: dict) -> None:
    source_dtype = getattr(torch, str(case["source_dtype"]))
    f0 = AUDIT._state(torch.float64)
    generator = torch.Generator().manual_seed(1729)
    probe = torch.randn(f0.shape, generator=generator, dtype=torch.float64)
    force = AUDIT._force(AUDIT.LEGAL_FORCE, source_dtype, str(case["shape_kind"])).requires_grad_(True)
    value = AUDIT._objective(f0, force, str(case["form"]), probe)
    (grad,) = torch.autograd.grad(value, force)
    direction = torch.randn(
        force.shape, generator=torch.Generator().manual_seed(43), dtype=source_dtype
    )
    direction = direction / direction.norm()
    ad = float((grad * direction).sum())
    eps = 1.0e-6
    with torch.no_grad():
        plus = AUDIT._objective(f0, force + eps * direction, str(case["form"]), probe)
        minus = AUDIT._objective(f0, force - eps * direction, str(case["form"]), probe)
        fd = float((plus - minus) / (2.0 * eps))
    rel = abs(ad - fd) / max(abs(ad), abs(fd), 1.0e-30)
    assert rel <= 1.0e-4


def test_committed_baseline_records_the_pre_fix_defect() -> None:
    baseline = json.loads(BASELINE.read_text(encoding="utf-8"))
    assert baseline["mode"] == "pre_fix_record"
    assert baseline["summary"] == {
        "invalid_total": 24,
        "invalid_accepted": 24,
        "invalid_nonfinite_outputs": 24,
        "legal_total": 24,
        "legal_finite": 24,
    }


def test_cli_check_reproduces_fixed_contract_and_legal_baseline(tmp_path: Path) -> None:
    output = tmp_path / "audit.json"
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "src")
    completed = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "check",
            "--baseline",
            str(BASELINE),
            "--output",
            str(output),
        ],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    result = json.loads(output.read_text(encoding="utf-8"))
    assert result["summary"]["all_passed"] is True
    assert result["summary"]["invalid_fail_closed"] == 24
    assert result["summary"]["legal_forward_bitwise_match"] == 24
    assert result["summary"]["legal_gradient_bitwise_match"] == 24
