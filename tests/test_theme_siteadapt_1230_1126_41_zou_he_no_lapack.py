"""Regression tests for the no-LAPACK Zou/He face-projector runtime path."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from tensorlbm.boundary import zou_he_3d as zh
from tensorlbm.d3q19 import C as C19

_ROOT = Path(__file__).resolve().parents[1]
_TOOL_PATH = _ROOT / "tools" / "theme_siteadapt_1230_1126_41_zou_he_no_lapack.py"
_DOCS = _ROOT / "docs" / "theme_siteadapt_1230_1126_41"
_SPEC = importlib.util.spec_from_file_location("theme_siteadapt_1230_1126_41_zou_he_no_lapack", _TOOL_PATH)
assert _SPEC is not None and _SPEC.loader is not None
_TOOL = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_TOOL)


def _case_id(case: dict[str, object]) -> str:
    return f"{case['lattice']}-{case['face']}"


def _call_id(case: dict[str, object]) -> str:
    return f"{case['lattice']}-{case['name']}"


def test_before_evidence_reproduces_four_spec_and_eight_call_failures() -> None:
    evidence = json.loads((_DOCS / "before.json").read_text(encoding="utf-8"))
    assert evidence["phase"] == "before"
    assert evidence["summary"] == {
        "call_count": 8,
        "call_runtime_failures": 8,
        "passed": True,
        "spec_count": 4,
        "spec_runtime_failures": 4,
    }
    assert all(row["exception"] == "RuntimeError" for row in evidence["specs"])
    assert all(row["exception"] == "RuntimeError" for row in evidence["calls"])


def test_after_evidence_passes_and_binds_current_source() -> None:
    evidence = json.loads((_DOCS / "after.json").read_text(encoding="utf-8"))
    assert _TOOL.check(_DOCS / "after.json") is True
    assert evidence["summary"]["passed"] is True
    assert evidence["source_sha256"] == _TOOL._sha256(_TOOL.SOURCE)


@pytest.mark.parametrize("case", _TOOL._spec_cases(), ids=_case_id)
def test_unique_face_spec_is_finite_and_exact_without_lapack(case: dict[str, object]) -> None:
    c = case["c"]
    assert isinstance(c, torch.Tensor)
    s = int(case["s"])
    reference = _TOOL._projector_reference(c, s)
    zh._SPECS.clear()
    with _TOOL._without_lapack() as calls:
        spec = zh.west_spec(c) if case["face"] == "west" else zh.east_spec(c)
    actual = spec.projector.detach().cpu().numpy()
    assert calls["numpy_det"] == 0
    assert calls["torch_inv"] == 1
    assert calls["numpy_inv"] == 1
    assert bool(torch.isfinite(spec.projector).all())
    assert float(np.abs(actual - reference).max()) == 0.0


@pytest.mark.parametrize("case", _TOOL._public_calls(), ids=_call_id)
def test_public_boundary_call_matches_lapack_reference_without_lapack(case: dict[str, object]) -> None:
    lattice = str(case["lattice"])
    fn = case["fn"]
    kwargs = case["kwargs"]
    assert callable(fn) and isinstance(kwargs, dict)
    field = _TOOL._field(lattice)
    zh._SPECS.clear()
    reference = fn(field, **kwargs)
    reference_moments = _TOOL._moments(lattice, reference)
    zh._SPECS.clear()
    with _TOOL._without_lapack():
        actual = fn(field, **kwargs)
    actual_moments = _TOOL._moments(lattice, actual)
    assert bool(torch.isfinite(actual).all())
    assert float((actual - reference).abs().max()) <= _TOOL.OUTPUT_ATOL
    assert float((actual_moments - reference_moments).abs().max()) <= _TOOL.MOMENT_ATOL


def test_degenerate_face_closure_is_fail_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    def singular(_matrix: object) -> object:
        raise RuntimeError("singular")

    monkeypatch.setattr(zh, "inverse_f64", singular)
    zh._SPECS.clear()
    with pytest.raises(RuntimeError, match="degenerate face closure"):
        zh._build_spec("west", 0, +1, C19)


def test_check_rejects_source_hash_tamper(tmp_path: Path) -> None:
    evidence = json.loads((_DOCS / "after.json").read_text(encoding="utf-8"))
    evidence["source_sha256"] = "0" * 64
    path = tmp_path / "tampered.json"
    path.write_text(json.dumps(evidence), encoding="utf-8")
    with pytest.raises(AssertionError):
        _TOOL.check(path)


def test_check_rejects_summary_tamper(tmp_path: Path) -> None:
    evidence = json.loads((_DOCS / "after.json").read_text(encoding="utf-8"))
    evidence["summary"]["call_runtime_failures"] = 1
    path = tmp_path / "tampered.json"
    path.write_text(json.dumps(evidence), encoding="utf-8")
    with pytest.raises(AssertionError):
        _TOOL.check(path)
