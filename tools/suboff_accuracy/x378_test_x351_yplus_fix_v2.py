"""X378 tests — v2 fail-closed fix for the X351 wall y+ applicability defect.

Evidence pattern (same class as X351/X353): static audit + counterexample
tests.  No solver runs, no remote jobs.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import torch

TOOLS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TOOLS_DIR.parents[1]
sys.path.insert(0, str(TOOLS_DIR))
sys.path.insert(0, str(REPO_ROOT / "src"))

from x378_x351_yplus_fix_v2 import (  # noqa: E402
    REPO_ROOT as X378_REPO_ROOT,
    apply_fix,
    archived_replay,
    extract_inserted_gate_code,
    gate_behavior,
    gate_placement_report,
)

from tensorlbm.boundary.wall_exchange_yplus import (  # noqa: E402
    summarize_wall_exchange_yplus,
)

WALL_MODEL = REPO_ROOT / "src" / "tensorlbm" / "boundary" / "wall_model.py"
WALL_EXCHANGE = REPO_ROOT / "src" / "tensorlbm" / "boundary" / "wall_exchange_yplus.py"
ARCHIVED = REPO_ROOT / "docs" / "suboff_accuracy" / "X351_wall_yplus_applicability_audit.json"


@pytest.fixture(scope="module")
def sources() -> dict[str, str]:
    return {
        "wall_model.py": WALL_MODEL.read_text(encoding="utf-8"),
        "wall_exchange_yplus.py": WALL_EXCHANGE.read_text(encoding="utf-8"),
    }


@pytest.fixture(scope="module")
def patched(sources: dict[str, str]) -> dict[str, str]:
    return apply_fix(sources)


# ---------------------------------------------------------------------------
# 1. The v2 diff applies cleanly and the patched source compiles
# ---------------------------------------------------------------------------


def test_v2_diff_applies_cleanly(patched: dict[str, str]) -> None:
    for name, text in patched.items():
        import ast

        ast.parse(text)  # raises on syntax error
    assert "class WallYPlusApplicabilityError(RuntimeError):" in patched["wall_exchange_yplus.py"]
    assert "raise WallYPlusApplicabilityError(_gate_summary.to_dict())" in patched["wall_model.py"]


def test_double_application_is_detectable(sources: dict[str, str]) -> None:
    # applying the fix twice inserts two gates; the placement report must
    # show 2 raise sites so a double-merge is detectable in review
    once = apply_fix(sources)
    twice = apply_fix(once)
    report = gate_placement_report(twice["wall_model.py"])
    assert report["compiles"] is True
    assert report["raise_sites"] == 2


# ---------------------------------------------------------------------------
# 2. AST reachability: the v2 gate is on the default path
# ---------------------------------------------------------------------------


def test_v2_gate_on_default_path(patched: dict[str, str]) -> None:
    report = gate_placement_report(patched["wall_model.py"])
    assert report["compiles"] is True
    assert report["raise_sites"] == 1
    assert report["nested_sites"] == 0
    assert report["gate_on_default_path"] is True


def test_current_source_has_no_gate(sources: dict[str, str]) -> None:
    report = gate_placement_report(sources["wall_model.py"])
    assert report["compiles"] is True
    assert report["raise_sites"] == 0
    assert report["gate_on_default_path"] is False


# ---------------------------------------------------------------------------
# 3. Negative control: X351's original diff fails the same check
# ---------------------------------------------------------------------------


def test_x351_diff_fails_placement_check(sources: dict[str, str]) -> None:
    from x378_x351_yplus_fix_v2 import _apply_x351_diff

    x351_patched = _apply_x351_diff(sources["wall_model.py"])
    assert x351_patched is not None, "X351 diff must apply to current main for the control to be valid"
    report = gate_placement_report(x351_patched)
    assert report["compiles"] is True
    assert report["raise_sites"] == 1
    assert report["nested_sites"] == 1, "X351 raise must be nested under return_wall_diagnostics"
    assert report["gate_on_default_path"] is False


# ---------------------------------------------------------------------------
# 4. Behaviour of the verbatim inserted gate code (exec, import excluded)
# ---------------------------------------------------------------------------


def _gate_namespace(**overrides):
    from tensorlbm.boundary.wall_exchange_yplus import WallExchangeYPlusSummary  # noqa: F401

    ns = {
        "torch": torch,
        "summarize_wall_exchange_yplus": summarize_wall_exchange_yplus,
        "WallYPlusApplicabilityError": RuntimeError,  # placeholder, replaced below
        "f": torch.zeros(19, 4, 4, 4),
        "stress_y": torch.ones(4, 4, 4, 4),
        "nu": 0.01,
        "y_plus_lower_bound": 30.0,
        "y_plus_upper_bound": 1000.0,
        "minimum_y_plus_in_range_fraction": 0.9,
    }
    ns.update(overrides)
    return ns


def _real_error_class():
    # the patched wall_exchange_yplus.py defines the real class; load it
    # from the patched text so the test exercises the proposed class itself
    import ast
    import types

    patched_src = apply_fix(
        {
            "wall_model.py": WALL_MODEL.read_text(encoding="utf-8"),
            "wall_exchange_yplus.py": WALL_EXCHANGE.read_text(encoding="utf-8"),
        }
    )["wall_exchange_yplus.py"]
    tree = ast.parse(patched_src)
    # extract just the class definition
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "WallYPlusApplicabilityError":
            module = ast.Module(body=[node], type_ignores=[])
            namespace: dict = {}
            exec(compile(module, "<patched>", "exec"), namespace)
            return namespace["WallYPlusApplicabilityError"]
    raise AssertionError("WallYPlusApplicabilityError class not found in patched source")


def test_inserted_code_is_verbatim_except_import() -> None:
    code = extract_inserted_gate_code()
    assert "from .wall_exchange_yplus import" not in code
    assert "raise WallYPlusApplicabilityError(_gate_summary.to_dict())" in code
    assert "summarize_wall_exchange_yplus(" in code
    assert "if int(stress_near.sum().item()):" in code


def test_gate_raises_when_y_plus_out_of_range() -> None:
    err_cls = _real_error_class()
    mask = torch.zeros(4, 4, 4, 4, dtype=torch.bool)
    mask[:, :, 0, 0] = True  # 16 active nodes
    # y+ = distance * u_tau / nu = 1.0 * 10.0 / 0.01 = 1000 -> at upper bound (in range)
    # use u_tau = 100.0 -> y+ = 10000 -> above upper bound 1000
    ns = _gate_namespace(
        stress_near=mask,
        u_tau=torch.full((4, 4, 4, 4), 100.0),
        WallYPlusApplicabilityError=err_cls,
    )
    with pytest.raises(err_cls):
        gate_behavior(**ns)


def test_gate_passes_when_y_plus_in_range() -> None:
    err_cls = _real_error_class()
    mask = torch.zeros(4, 4, 4, 4, dtype=torch.bool)
    mask[:, :, 0, 0] = True
    # y+ = 1.0 * 0.3 / 0.01 = 30 -> at lower bound (in range, inclusive)
    ns = _gate_namespace(
        stress_near=mask,
        u_tau=torch.full((4, 4, 4, 4), 0.3),
        WallYPlusApplicabilityError=err_cls,
    )
    gate_behavior(**ns)  # must not raise


def test_gate_noop_when_no_active_nodes() -> None:
    err_cls = _real_error_class()
    mask = torch.zeros(4, 4, 4, 4, dtype=torch.bool)
    ns = _gate_namespace(
        stress_near=mask,
        u_tau=torch.full((4, 4, 4, 4), 100.0),  # would be out of range if active
        WallYPlusApplicabilityError=err_cls,
    )
    gate_behavior(**ns)  # must not raise: no active wall nodes


def test_gate_partial_out_of_range_below_fraction() -> None:
    err_cls = _real_error_class()
    # 10 active nodes: 2 out of range -> in_range_fraction = 0.8 < 0.9 -> raise
    mask = torch.zeros(4, 4, 4, 4, dtype=torch.bool)
    mask[:, :, 0, :2] = True  # 16 active; make 4 out of range -> 0.75
    u_tau = torch.full((4, 4, 4, 4), 0.3)  # in range: y+ = 30
    u_tau[:, :, 0, 0] = 100.0  # y+ = 10000 (16 of 32 nodes out of range)
    ns = _gate_namespace(
        stress_near=mask,
        u_tau=u_tau,
        WallYPlusApplicabilityError=err_cls,
    )
    with pytest.raises(err_cls):
        gate_behavior(**ns)


# ---------------------------------------------------------------------------
# 5. Archived fail-open signatures are caught by the gate
# ---------------------------------------------------------------------------


def test_archived_runs_not_admitted() -> None:
    results = archived_replay(ARCHIVED)
    assert len(results) == 4
    for row in results:
        assert row["archived_fail_open_signature"] is True
        assert row["admitted"] is False, f"{row['run_id']} must be not admitted"
        assert row["in_range_fraction"] < 0.9


def test_archived_replay_matches_json() -> None:
    data = json.loads(ARCHIVED.read_text(encoding="utf-8"))
    results = archived_replay(ARCHIVED)
    by_id = {row["run_id"]: row for row in results}
    for run in data["runs"]:
        row = by_id[run["run_id"]]
        assert row["y_plus_min"] == pytest.approx(run["y_plus_min"])
        assert row["y_plus_max"] == pytest.approx(run["y_plus_max"])
        assert row["samples"] == run["samples"]


# ---------------------------------------------------------------------------
# 6. End-to-end static verdict
# ---------------------------------------------------------------------------


def test_full_check_verdict_discriminates() -> None:
    from x378_x351_yplus_fix_v2 import run_check

    report = run_check()
    assert report["verdict"]["v2_gate_on_default_path"] is True
    assert report["verdict"]["x351_gate_on_default_path"] is False
    assert report["verdict"]["discriminates"] is True
    assert report["current_source"]["raise_sites"] == 0
    assert report["v2_patched"]["wall_exchange_compiles"] is True
