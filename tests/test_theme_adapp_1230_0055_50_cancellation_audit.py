"""Regression gates for the cancellation-aware BF16 long-horizon audit."""

from __future__ import annotations

import copy
import importlib.util
import json
import math
from pathlib import Path

import pytest
import torch

_TOOL_PATH = (
    Path(__file__).resolve().parents[1]
    / "tools"
    / "theme_adapp_1230_0055_50_cancellation_audit.py"
)
_SPEC = importlib.util.spec_from_file_location(
    "theme_adapp_1230_0055_50_cancellation_audit", _TOOL_PATH
)
assert _SPEC is not None and _SPEC.loader is not None
_TOOL = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_TOOL)

_EVIDENCE_PATH = (
    Path(__file__).resolve().parents[1]
    / "docs"
    / "theme_adapp_1230_0055_50"
    / "results.json"
)


@pytest.fixture(scope="module")
def payload() -> dict:
    return json.loads(_EVIDENCE_PATH.read_text(encoding="utf-8"))


def test_schema_and_predeclared_contract(payload: dict) -> None:
    assert payload["schema"] == _TOOL.SCHEMA
    assert payload["contract"]["shape"] == [6, 6, 6]
    assert payload["contract"]["heldout_seeds"] == list(range(94001, 94025))
    assert payload["contract"]["heldout_checkpoints"] == [40, 80, 160, 320]
    assert payload["contract"]["cancellation_steps"] == 320
    assert payload["contract"]["cancellation_seeds"] == [95001, 95002, 95003]
    assert payload["contract"]["cancellation_count"] == 3


def test_archived_reproduction_is_exact(payload: dict) -> None:
    section = payload["archived_reproduction"]
    assert section["case_count"] == 18
    assert section["max_relative_difference"] <= 1.0e-12
    assert section["pass"] is True


def test_heldout_sweep_has_full_cartesian_coverage(payload: dict) -> None:
    section = payload["heldout"]
    keys = [(row["seed"], row["steps"]) for row in section["rows"]]
    expected = [
        (seed, step) for seed in range(94001, 94025) for step in (40, 80, 160, 320)
    ]
    assert keys == expected
    assert section["case_count"] == 96
    assert section["all_finite"] is True


def test_heldout_metrics_are_finite_and_nonnegative(payload: dict) -> None:
    for row in payload["heldout"]["rows"]:
        assert row["finite"] is True
        for key in ("reference_l2", "approximate_l2", "absolute_l2", "relative_l2"):
            assert math.isfinite(float(row[key]))
            assert float(row[key]) >= 0.0


def test_three_real_cancellation_counterexamples(payload: dict) -> None:
    rows = payload["cancellation"]["rows"]
    assert len(rows) == 3
    assert len({tuple(row["wavevector"]) for row in rows}) == 3
    assert [row["seed"] for row in rows] == [95001, 95002, 95003]
    for row in rows:
        assert row["steps"] == 320
        assert row["reference_l2"] <= 1.0e-10
        assert row["relative_l2"] >= 1.0e-2
        assert row["absolute_l2"] <= 1.0e-2
        assert row["cancellation_detected"] is True


def test_legacy_gate_rejects_all_cancellation_cases(payload: dict) -> None:
    rows = payload["cancellation"]["rows"]
    assert all(row["legacy_gate_pass"] is False for row in rows)
    assert payload["cancellation"]["legacy_false_rejections"] == 3


def test_joint_gate_accepts_all_cancellation_cases(payload: dict) -> None:
    rows = payload["cancellation"]["rows"]
    assert all(row["joint_gate_pass"] is True for row in rows)
    assert payload["cancellation"]["joint_acceptances"] == 3


def test_raw_gradients_reproduce_stored_metrics(payload: dict) -> None:
    for row in payload["cancellation"]["rows"]:
        metrics = _TOOL._raw_metrics(row)
        for key, value in metrics.items():
            assert float(row[key]) == pytest.approx(value, rel=1.0e-12, abs=1.0e-15)


def test_verifier_accepts_real_evidence(payload: dict) -> None:
    assert _TOOL.verify_payload(payload) == {
        "pass": True,
        "archived_cases": 18,
        "heldout_cases": 96,
        "cancellation_cases": 3,
        "review_status": "pending_independent_review",
    }


def test_markdown_is_generated_from_verified_evidence(payload: dict) -> None:
    markdown = _TOOL.render_markdown(payload)
    assert "Cancellation-aware BF16 long-horizon audit" in markdown
    assert "Archived maximum relative difference" in markdown
    assert "legacy" in markdown.lower()
    assert "joint" in markdown.lower()
    assert len(markdown.encode("utf-8")) < 5_000_000


@pytest.mark.parametrize("steps", [0, -1, True, 1.5])
def test_split_envelope_rejects_invalid_steps(steps) -> None:
    with pytest.raises(ValueError):
        _TOOL.split_envelope(steps)


def test_split_envelope_matches_archived_formula() -> None:
    assert _TOOL.split_envelope(1) == pytest.approx(2.5e-5)
    assert _TOOL.split_envelope(320) == pytest.approx(1.62e-3)


def test_joint_gate_uses_absolute_error_for_cancellation() -> None:
    assert _TOOL.joint_gate(1.0e-18, 1.0, 1.0e-18, 320) is True


def test_joint_gate_still_rejects_large_absolute_error() -> None:
    assert _TOOL.joint_gate(1.0e-18, 1.0, 1.0e-1, 320) is False


def test_joint_gate_keeps_relative_gate_for_normal_scale() -> None:
    assert _TOOL.joint_gate(1.0, 1.0e-4, 1.0e-4, 320) is True
    assert _TOOL.joint_gate(1.0, 1.0e-2, 1.0e-2, 320) is False


def test_metrics_define_zero_reference_semantics() -> None:
    zero = torch.zeros(4, dtype=torch.float64)
    assert _TOOL._metrics(zero, zero)["relative_l2"] == 0.0
    assert _TOOL._metrics(torch.ones(4, dtype=torch.float64), zero)["relative_l2"] == "Infinity"


def test_cancellation_probe_selection_is_deterministic() -> None:
    left = _TOOL.cancellation_probes(count=3)
    right = _TOOL.cancellation_probes(count=3)
    assert [row["wavevector"] for row in left] == [row["wavevector"] for row in right]
    assert len({tuple(row["wavevector"]) for row in left}) == 3
    assert all(tuple(row["wavevector"]) != (0, 0, 0) for row in left)


def test_collision_matrix_preserves_mass_columns() -> None:
    matrix = _TOOL._collision_matrix(_TOOL._equilibrium_state(_TOOL.SHAPE))
    assert torch.allclose(matrix.sum(dim=0), torch.ones(19, dtype=torch.float64), atol=1e-12)


def test_cancellation_count_cannot_exceed_declared_seeds() -> None:
    with pytest.raises(ValueError):
        _TOOL.run_cancellation_cases(count=4)


def test_real_one_step_cancellation_rollout_is_finite() -> None:
    rows = _TOOL.run_cancellation_cases(steps=1, count=1)
    assert len(rows) == 1
    assert math.isfinite(rows[0]["reference_l2"])
    assert math.isfinite(float(rows[0]["relative_l2"]))
    assert math.isfinite(rows[0]["absolute_l2"])


def _mutate(payload: dict, name: str) -> dict:
    mutated = copy.deepcopy(payload)
    if name == "schema":
        mutated["schema"] = "wrong"
    elif name == "archived_difference":
        mutated["archived_reproduction"]["max_relative_difference"] = 1.0e-3
    elif name == "archived_pass":
        mutated["archived_reproduction"]["pass"] = False
    elif name == "heldout_missing":
        mutated["heldout"]["rows"].pop()
    elif name == "heldout_nonfinite":
        mutated["heldout"]["rows"][0]["finite"] = False
    elif name == "heldout_duplicate":
        mutated["heldout"]["rows"][1] = copy.deepcopy(mutated["heldout"]["rows"][0])
    elif name == "heldout_envelope":
        mutated["heldout"]["rows"][0]["envelope"] += 1.0
    elif name == "cancellation_gradient":
        mutated["cancellation"]["rows"][0]["reference_gradient"][0] += 1.0
    elif name == "cancellation_length":
        mutated["cancellation"]["rows"][0]["approximate_gradient"].pop()
    elif name == "cancellation_flag":
        mutated["cancellation"]["rows"][0]["legacy_gate_pass"] = True
    elif name == "source_hash":
        mutated["source_sha256"][next(iter(mutated["source_sha256"]))] = "0" * 64
    elif name == "verdict":
        mutated["verdict"]["pass"] = False
    else:  # pragma: no cover - test contract guard
        raise AssertionError(name)
    return mutated


@pytest.mark.parametrize(
    "name",
    [
        "schema",
        "archived_difference",
        "archived_pass",
        "heldout_missing",
        "heldout_nonfinite",
        "heldout_duplicate",
        "heldout_envelope",
        "cancellation_gradient",
        "cancellation_length",
        "cancellation_flag",
        "source_hash",
        "verdict",
    ],
)
def test_verifier_rejects_predeclared_mutations(payload: dict, name: str) -> None:
    with pytest.raises(ValueError):
        _TOOL.verify_payload(_mutate(payload, name))
