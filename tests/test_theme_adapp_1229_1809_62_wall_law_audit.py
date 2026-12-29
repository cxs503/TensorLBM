"""Tests for the independent audit of the merged WMLES implicit u_tau change.

The full audit blocks run once in
``tools/theme_adapp_1229_1809_62_wall_law_audit.py`` and their evidence is
committed under ``docs/theme_adapp_1229_1809_62/``.  These tests check the
committed evidence against the invariants the audit claims and re-derive a
few cheap quantities live, so the evidence cannot drift away from
the production code without a failure.

Two tests are marked ``xfail`` on purpose: they encode the invariants that the
audit found to be violated.  They are expected to fail until the findings are
fixed and to pass afterwards.
"""

from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

TOOL_PATH = ROOT / "tools" / "theme_adapp_1229_1809_62_wall_law_audit.py"
EVIDENCE_DIR = ROOT / "docs" / "theme_adapp_1229_1809_62"


def _load_tool():
    spec = importlib.util.spec_from_file_location("wall_law_audit_tool", TOOL_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


audit = _load_tool()

from tensorlbm.theme_adapp_1229_1732_31_implicit_wall_ad import (  # noqa: E402
    differentiable_solve_u_tau,
)
from tensorlbm.wall_model_les.laws import solve_u_tau  # noqa: E402


@pytest.fixture(scope="module")
def evidence():
    return json.loads((EVIDENCE_DIR / "audit.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def frozen():
    return json.loads(audit.FROZEN.read_text(encoding="utf-8"))


def test_evidence_is_complete_and_strict_json(evidence):
    text = (EVIDENCE_DIR / "audit.json").read_text(encoding="utf-8")

    def reject_constant(name):
        raise AssertionError(f"non-finite JSON constant {name}")

    json.loads(text, parse_constant=reject_constant)
    assert evidence["schema"] == "tensorlbm.wall_law_audit.v1"
    assert evidence["partial"] is False
    assert evidence["missing_blocks"] == []
    assert evidence["non_finite_paths"] == []
    for block in audit.BLOCK_ORDER:
        assert block in evidence
    for name in ("REVIEW.md", "table.md"):
        assert (EVIDENCE_DIR / name).stat().st_size > 0


def test_published_claims_are_reproduced(evidence):
    claims = evidence["claims"]
    forward = claims["forward"]
    assert forward["rows"] == 12
    assert forward["actual_matches"] == forward["rows"]
    assert forward["expected_matches"] == forward["rows"]
    assert forward["bitwise_equal_recomputed"] == forward["rows"]
    assert forward["max_abs_residual_fp64"] <= 1.0e-13
    gradient = claims["gradient"]
    assert gradient["rows"] == 48
    assert gradient["pass_recomputed"] == gradient["rows"]
    assert gradient["pass_stored"] == gradient["rows"]
    assert gradient["max_abs_diff_ad"] == 0.0
    assert gradient["max_abs_diff_fd"] == 0.0
    assert gradient["expected_zero_rows"] == 16
    assert gradient["nonzero_rows"] == 32
    bracket = claims["bracket_negative_control"]
    assert bracket["legacy_root_matches_stored"]
    assert bracket["fixed_root_matches_stored"]
    assert bracket["legacy_residual_matches_stored"]
    assert bracket["fixed_residual_matches_stored"]
    assert bracket["legacy_endpoint_count_recomputed"] == 2
    assert bracket["fixed_max_abs_residual_recomputed"] <= 1.0e-13


def test_regression_matrix_invariants(evidence):
    matrix = evidence["regression_matrix"]
    assert matrix["points"] == 216
    per_law = matrix["per_law"]
    for law in ("spalding", "reichardt"):
        entry = per_law[law]
        assert entry["material_nonzero_u"] == 0
        assert entry["classes"]["identical"] == 66
        assert entry["classes"]["zero_velocity_clamp"] == 6
    log_entry = per_law["log"]
    assert log_entry["material_nonzero_u"] > 0
    assert log_entry["material_nonzero_endpoint"] == log_entry["material_nonzero_u"]
    assert log_entry["material_nonzero_other"] == 0
    assert log_entry["max_abs_residual_legacy"] > 1.0e-3
    assert log_entry["max_abs_residual_new"] <= 1.0e-13


def test_reichardt_bracket_defect_is_recorded(evidence):
    reference = evidence["reference_roots"]["per_law"]
    assert reference["log"]["material_error_points"] == 0
    assert reference["spalding"]["material_error_points"] == 0
    reichardt = reference["reichardt"]
    assert reichardt["collapsed_points"] > 0
    assert reichardt["material_error_points"] == reichardt["collapsed_points"]
    assert reichardt["max_rel_err"] > 1.0e-3
    assert 0.0 < reichardt["affected_y_plus_min"] < reichardt["affected_y_plus_max"] < 30.0


def test_zero_velocity_jump_matches_analytic_limit(evidence):
    log_law = evidence["zero_velocity"]["laws"]["log"]
    assert log_law["roots"]["0"] == 0.0
    assert log_law["root_limit_rel_error"] <= 1.0e-9
    assert log_law["grad_u_limit_rel_error"] <= 1.0e-6
    assert log_law["grad_nu_limit_rel_error"] <= 1.0e-9
    assert log_law["gradients"]["0"]["du_tau_du"] == 0.0
    assert log_law["gradients"]["0"]["du_tau_dnu"] == 0.0
    assert log_law["spurious_grad_nu_ratio"] > 1.0e3
    floor = evidence["zero_velocity"]["viscous_estimate_clamp_floor"]
    for law in ("spalding", "reichardt"):
        # The composite laws have no zero-velocity jump beyond the clamp floor
        # of the viscous estimate, sqrt(1e-24), which bounds the bracket from below.
        jump = abs(evidence["zero_velocity"]["laws"][law]["jump_at_zero"])
        assert jump <= floor * (1.0 + 1.0e-9)


def test_untested_directions_pass(evidence):
    block = evidence["new_directions"]
    assert block["same_point_rows"] == 12
    assert block["same_point_pass"] == block["same_point_rows"]
    assert block["max_rel_err_u_fp64"] <= audit.NEW_DIRECTION_TOL["fp64"]
    assert block["max_rel_err_y_fp64"] <= audit.NEW_DIRECTION_TOL["fp64"]
    assert block["max_rel_err_u_fp32"] <= audit.NEW_DIRECTION_TOL["fp32"]
    assert block["max_rel_err_y_fp32"] <= audit.NEW_DIRECTION_TOL["fp32"]


def test_reviewed_difference_step_sits_on_its_plateau(evidence):
    block = evidence["fd_step_scan"]
    assert block["rows"] == len(audit.SCAN_ROWS)
    assert block["max_rel_err_at_reviewed_scale"] <= 1.0e-8
    assert block["rows_within_10x_of_best"] == block["rows"]


def test_naive_production_autograd_is_not_usable(evidence):
    assert evidence["production_autograd"]["max_rel_err"] > 1.0e-2


def test_findings_and_disposition(evidence):
    ids = [finding["id"] for finding in evidence["findings"]]
    assert ids == ["F1", "F2", "F3", "F4", "F5", "F6", "P1", "P2"]
    severity = {finding["id"]: finding["severity"] for finding in evidence["findings"]}
    assert severity["F1"] == "medium"
    assert severity["F4"] == "medium"
    assert evidence["disposition"]["merged_production_change"] == "approve with notes"
    assert evidence["disposition"]["probe_contract"] == "request changes"
    assert len(evidence["input_probes"]["probes"]) >= 12


def test_legacy_solver_reproduces_frozen_negative_control(frozen):
    bracket = frozen["bracket_regression"]
    base = frozen["experiment_plan"]["fixed_variables"]["baselines"]["inactive_floor"]
    u = torch.tensor(bracket["u"], dtype=torch.float64)
    legacy_root, _low, _high = audit.legacy_solve_u_tau(
        u, base["y"], base["nu"], law="log", kappa=base["kappa"], b=base["b"]
    )
    assert [float(x) for x in legacy_root] == bracket["legacy_root"]
    residual = audit.root_residual(
        legacy_root, u, base["y"], base["nu"], law="log", kappa=base["kappa"], b=base["b"]
    )
    assert float(residual.abs().max()) == bracket["legacy_max_abs_residual"]
    viscous = torch.sqrt(u * base["nu"] / base["y"])
    assert int((legacy_root <= viscous * (1.0 + 1.0e-9)).sum()) == bracket["legacy_endpoint_count"]


def test_production_residual_on_published_states(frozen):
    fixed = frozen["experiment_plan"]["fixed_variables"]
    u = torch.tensor(fixed["u"], dtype=torch.float64)
    for law in audit.LAWS:
        for base in fixed["baselines"].values():
            nu_eff = max(base["nu"], base["nu_floor"])
            roots = solve_u_tau(u, base["y"], nu_eff, law=law, kappa=base["kappa"], b=base["b"])
            residual = audit.root_residual(
                roots, u, base["y"], nu_eff, law=law, kappa=base["kappa"], b=base["b"]
            )
            assert float(residual.abs().max()) <= 1.0e-13


def test_composite_laws_are_bitwise_unchanged_away_from_zero():
    u = torch.tensor([value for value in audit.GRID_U if value > 0.0], dtype=torch.float64)
    for law in ("spalding", "reichardt"):
        for y in audit.GRID_Y:
            for nu in audit.GRID_NU:
                new = solve_u_tau(u, y, nu, law=law, kappa=audit.KAPPA, b=audit.B)
                legacy, _low, _high = audit.legacy_solve_u_tau(u, y, nu, law=law)
                assert torch.equal(new, legacy)


def test_log_law_zero_velocity_jump_is_analytic():
    y = 1.5
    nu = 1.0e-3
    zero = float(
        solve_u_tau(
            torch.tensor([0.0], dtype=torch.float64), y, nu, law="log", kappa=audit.KAPPA, b=audit.B
        )
    )
    limit = float(
        solve_u_tau(
            torch.tensor([1.0e-300], dtype=torch.float64),
            y,
            nu,
            law="log",
            kappa=audit.KAPPA,
            b=audit.B,
        )
    )
    assert zero == 0.0
    analytic = math.exp(-audit.KAPPA * audit.B) * nu / y
    assert abs(limit - analytic) <= 1.0e-12 * analytic


def test_velocity_and_wall_distance_gradients_match_central_differences():
    y = 1.5
    nu = 1.0e-3
    u = torch.tensor([0.03, 0.08, 0.15], dtype=torch.float64)
    weights = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64)
    for law in audit.LAWS:
        u_tensor = u.clone().requires_grad_(True)
        y_tensor = torch.tensor(y, dtype=torch.float64, requires_grad=True)
        out = differentiable_solve_u_tau(
            u_tensor, y_tensor, nu, law=law, kappa=audit.KAPPA, b=audit.B
        )
        loss = (out.square() * weights).sum()
        grad_u, grad_y = torch.autograd.grad(loss, (u_tensor, y_tensor))
        variants = []
        steps = []
        for index in range(u.numel()):
            step = abs(float(u[index])) * 1.0e-5
            up = u.clone()
            up[index] += step
            down = u.clone()
            down[index] -= step
            variants.extend([up, down])
            steps.append(step)
        roots = solve_u_tau(torch.stack(variants), y, nu, law=law, kappa=audit.KAPPA, b=audit.B)
        for index in range(u.numel()):
            fd = (
                weights[index]
                * (float(roots[2 * index, index]) ** 2 - float(roots[2 * index + 1, index]) ** 2)
                / (2.0 * steps[index])
            )
            assert abs(float(grad_u[index]) - fd) <= 1.0e-6 * abs(fd)

        def objective(y_value):
            roots_y = solve_u_tau(u, y_value, nu, law=law, kappa=audit.KAPPA, b=audit.B)
            return float((roots_y.square() * weights).sum())

        step_y = y * 1.0e-5
        fd_y = (objective(y + step_y) - objective(y - step_y)) / (2.0 * step_y)
        assert abs(float(grad_y) - fd_y) <= 1.0e-6 * abs(fd_y)


def test_reichardt_reference_mismatch_is_reproduced():
    y = 0.05
    nu = 1.0e-4
    u_value = 1.0e-2
    production = float(
        solve_u_tau(
            torch.tensor([u_value], dtype=torch.float64),
            y,
            nu,
            law="reichardt",
            kappa=audit.KAPPA,
            b=audit.B,
        )
    )
    reference = float(
        audit.independent_root(torch.tensor([u_value], dtype=torch.float64), y, nu, law="reichardt")
    )
    viscous = math.sqrt(u_value * nu / y)
    assert abs(production - viscous) <= 1.0e-9 * viscous
    assert abs(production - reference) / reference > 1.0e-3


@pytest.mark.xfail(
    strict=False,
    reason="open audit finding F1: the zero clamp makes the log-law forward map discontinuous",
)
def test_log_law_forward_is_continuous_at_zero_velocity():
    y = 1.5
    nu = 1.0e-3
    zero = float(
        solve_u_tau(
            torch.tensor([0.0], dtype=torch.float64), y, nu, law="log", kappa=audit.KAPPA, b=audit.B
        )
    )
    limit = float(
        solve_u_tau(
            torch.tensor([1.0e-300], dtype=torch.float64),
            y,
            nu,
            law="log",
            kappa=audit.KAPPA,
            b=audit.B,
        )
    )
    assert zero == limit


@pytest.mark.xfail(
    strict=False,
    reason="open audit finding F4: the Reichardt lower bracket is invalid for small y+",
)
def test_reichardt_root_matches_independent_reference():
    y = 0.05
    nu = 1.0e-4
    u_value = 1.0e-2
    production = float(
        solve_u_tau(
            torch.tensor([u_value], dtype=torch.float64),
            y,
            nu,
            law="reichardt",
            kappa=audit.KAPPA,
            b=audit.B,
        )
    )
    reference = float(
        audit.independent_root(torch.tensor([u_value], dtype=torch.float64), y, nu, law="reichardt")
    )
    assert production == pytest.approx(reference, rel=1.0e-9)
