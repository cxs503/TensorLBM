"""Tests for the SUBOFF sensitivity objective-contract audit."""

from __future__ import annotations

import copy
import json
import math
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools import theme_adapp_1229_2107_02_sensitivity_ranking_audit as audit


def _perturbation(J: float, e: float, delta: float) -> dict[str, float]:
    plus = J * (1.0 + delta * e + 1e-5)
    minus = J * (1.0 - delta * e + 2e-5)
    rel_plus = (plus - J) / J
    rel_minus = (minus - J) / J
    pred_plus = delta * e
    pred_minus = -delta * e
    secant = (plus - minus) / (2.0 * delta * J)
    return {
        "J_plus": plus,
        "J_minus": minus,
        "relative_response_plus": rel_plus,
        "relative_response_minus": rel_minus,
        "first_order_plus": pred_plus,
        "first_order_minus": pred_minus,
        "plus_error": rel_plus - pred_plus,
        "minus_error": rel_minus - pred_minus,
        "secant_elasticity": secant,
        "secant_minus_ad": secant - e,
    }


def _fixture() -> dict:
    L = 12.0
    r = 0.058343057176196034
    ratio = 1.004
    s_ref = math.pi * 2.0 * r * L * L * ratio
    theta = {
        "r_over_l": r,
        "sail_scale": 1.0,
        "fin_scale": 1.0,
        "l_over_d_mult": 1.0,
        "nose_len_mult": 1.0,
        "stern_len_mult": 1.0,
        "sail_x_mult": 1.0,
    }
    cs_grads = {
        4: {
            "r_over_l": 173.40562057801571,
            "l_over_d_mult": -12.567950485341404,
            "nose_len_mult": -0.4746049134539878,
            "stern_len_mult": -1.2336586831944665,
        },
        8: {
            "r_over_l": 120.3111459,
            "l_over_d_mult": -9.025893973,
            "nose_len_mult": -0.331597591,
            "stern_len_mult": -0.834357425,
        },
        50: {
            "r_over_l": 34.0,
            "l_over_d_mult": -3.191990111071964,
            "nose_len_mult": -0.09176279836589636,
            "stern_len_mult": -0.231895107225695,
        },
    }
    cd_J = {4: 26.000988975898156, 8: 19.265363940462567, 50: 7.363095725079262}
    delta = 0.01
    windows = []
    for steps in (4, 8, 50):
        J_cd = cd_J[steps]
        J_cs = J_cd / ratio
        grads: dict[str, dict[str, float]] = {"cd": {}, "cs": {}}
        for name in audit.DIFF_PARAM_NAMES:
            if name in audit.APPENDAGE_PARAMS:
                grads["cd"][name] = 0.0
                grads["cs"][name] = 0.0
            else:
                grads["cs"][name] = cs_grads[steps][name]
                grads["cd"][name] = grads["cs"][name]
        grads["cd"]["r_over_l"] = ratio * grads["cs"]["r_over_l"] - J_cd / r
        objectives = {}
        for objective, J in (("cd", J_cd), ("cs", J_cs)):
            perturbations = {
                name: _perturbation(
                    J,
                    audit.elasticity(theta[name], grads[objective][name], J),
                    delta,
                )
                for name in audit.HULL_PARAMS
            }
            objectives[objective] = audit._objective_block(
                objective, J, theta, grads[objective], grads[objective], perturbations
            )
        windows.append({"steps": steps, "objectives": objectives})
    checks = audit.build_checks(windows, theta0=theta, s_ref=s_ref, L=L)
    return {
        "schema": audit.SCHEMA,
        "task_key": audit.TASK_KEY,
        "source_commit": "unit-test",
        "config": {
            "L": L,
            "windows": [4, 8, 50],
            "dtype": "float64",
            "solver": "gemm",
            "form": "split",
            "init": "rest",
            "weight_mode": "sdf",
            "objectives": ["cd", "cs"],
            "re": 1000.0,
            "u_in": 0.06,
            "rho0": 1.0,
            "epsilon": 0.5,
            "threads": 1,
            "fd_rel_step": 0.001,
            "perturb_rel_step": delta,
            "ad_fd_rtol": audit.AD_FD_RTOL,
            "identity_rtol": audit.IDENTITY_RTOL,
            "zero_tol": audit.ZERO_TOL,
        },
        "theta0": theta,
        "s_ref": s_ref,
        "windows": windows,
        "checks": checks,
        "overall_pass": all(checks.values()),
    }


def test_elasticity_definition_and_validation() -> None:
    assert audit.elasticity(2.0, 3.0, 4.0) == pytest.approx(1.5)
    with pytest.raises(ValueError):
        audit.elasticity(0.0, 3.0, 4.0)
    with pytest.raises(ValueError):
        audit.elasticity(2.0, 3.0, -4.0)
    with pytest.raises(ValueError):
        audit.elasticity(2.0, math.inf, 4.0)


def test_rank_names_requires_complete_unique_parameter_set() -> None:
    block = _fixture()["windows"][0]["objectives"]["cd"]
    assert audit.rank_names(block["rows"], "raw")[0] == "r_over_l"
    with pytest.raises(ValueError):
        audit.rank_names(block["rows"][:-1], "raw")
    with pytest.raises(ValueError):
        audit.rank_names(block["rows"], "unknown")


def test_reverse_top_two_is_order_sensitive() -> None:
    assert audit._reverse_top_two(["a", "b"], ["b", "a"])
    assert not audit._reverse_top_two(["a", "b"], ["a", "b"])
    assert not audit._reverse_top_two(["a"], ["a"])


def test_fixture_passes_all_predeclared_checks() -> None:
    results = _fixture()
    assert results["overall_pass"] is True
    assert all(results["checks"].values())
    assert results["checks"]["r_gradient_normalization_identity"] is True
    assert results["checks"]["objective_choice_reverses_elasticity_top2"] is True


def test_check_evidence_accepts_fixture() -> None:
    assert audit.check_evidence(_fixture()) == []


def test_check_evidence_rejects_gradient_mutation() -> None:
    results = _fixture()
    results["windows"][0]["objectives"]["cd"]["rows"][0]["g_ad"] += 1.0
    assert audit.check_evidence(results)


def test_check_evidence_rejects_ranking_mutation() -> None:
    results = _fixture()
    rankings = results["windows"][0]["objectives"]["cs"]["rankings"]
    rankings["raw"][0], rankings["raw"][1] = rankings["raw"][1], rankings["raw"][0]
    assert "windows[0].objectives.cs.rankings" in audit.check_evidence(results)


def test_check_evidence_rejects_nonfinite_value() -> None:
    results = _fixture()
    results["windows"][0]["objectives"]["cd"]["J"] = math.nan
    assert any("windows[0].objectives.cd.J" in error for error in audit.check_evidence(results))


def test_check_evidence_rejects_missing_objective() -> None:
    results = _fixture()
    del results["windows"][0]["objectives"]["cs"]
    assert any("invalid_evidence:KeyError" in error for error in audit.check_evidence(results))


def test_check_evidence_rejects_check_flag_mutation() -> None:
    results = _fixture()
    results["checks"]["ad_fd_all_pass"] = False
    assert "checks" in audit.check_evidence(results)



def test_check_evidence_rejects_threshold_mutation() -> None:
    results = _fixture()
    results["config"]["ad_fd_rtol"] = 1.0
    assert "config.ad_fd_rtol" in audit.check_evidence(results)
    results = _fixture()
    results["config"]["dtype"] = "float32"
    assert "config.dtype" not in audit.check_evidence(results)
    results["config"]["dtype"] = "invalid"
    assert "config.dtype" in audit.check_evidence(results)

def test_normalization_identity_detects_wrong_objective_contract() -> None:
    results = _fixture()
    windows = copy.deepcopy(results["windows"])
    row = next(
        item
        for item in windows[0]["objectives"]["cd"]["rows"]
        if item["param"] == "r_over_l"
    )
    row["g_ad"] = row["g_fd"] = 173.40562057801571
    checks = audit.build_checks(
        windows,
        theta0=results["theta0"],
        s_ref=results["s_ref"],
        L=results["config"]["L"],
    )
    assert checks["r_gradient_normalization_identity"] is False


def test_real_small_scale_ad_fd_and_objective_identity() -> None:
    torch.set_num_threads(1)
    cfg = audit._config(8.0, 2, "float64")
    theta = audit.baseline_theta(cfg)
    s_ref = audit.reference_area(cfg, theta)
    window = audit.measure_window(cfg, theta, s_ref, with_perturbations=False)
    for objective in audit.OBJECTIVES:
        block = window["objectives"][objective]
        hull = [row for row in block["rows"] if row["family"] == "hull"]
        assert max(row["relative_error"] for row in hull) < audit.AD_FD_RTOL
        assert all(row["ad_fd_pass"] for row in block["rows"])
    checks = audit.build_checks([window], theta0=theta, s_ref=s_ref, L=8.0)
    assert checks["ad_fd_all_pass"] is True
    assert checks["normalization_ratio_identity"] is True
    assert checks["r_gradient_normalization_identity"] is True
    assert window["objectives"]["cd"]["rankings"]["elasticity"][:2] == [
        "r_over_l",
        "l_over_d_mult",
    ]
    assert window["objectives"]["cs"]["rankings"]["elasticity"][:2] == [
        "l_over_d_mult",
        "r_over_l",
    ]


def test_reference_area_and_theta_are_finite() -> None:
    cfg = audit._config(8.0, 1, "float64")
    theta = audit.baseline_theta(cfg)
    assert set(theta) == set(audit.DIFF_PARAM_NAMES)
    assert all(math.isfinite(value) and value > 0.0 for value in theta.values())
    assert audit.reference_area(cfg, theta) > 0.0


def test_cli_check_pass_and_fail(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = tmp_path / "results.json"
    path.write_text(json.dumps(_fixture()), encoding="utf-8")
    assert audit.main(["--check", str(path)]) == 0
    assert "errors" in capsys.readouterr().out
    results = _fixture()
    results["windows"][0]["objectives"]["cd"]["rows"][0]["g_ad"] += 1.0
    path.write_text(json.dumps(results), encoding="utf-8")
    assert audit.main(["--check", str(path)]) == 2


def test_render_report_contains_identity_and_limitations() -> None:
    report = audit.render_report(_fixture())
    assert "g_cd = (J_cd/J_cs)*g_cs - J_cd/r_over_l" in report
    assert "do not establish steady SUBOFF" in report
    assert "pending independent review" in report


def test_run_experiment_rejects_invalid_windows(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        audit.run_experiment(tmp_path / "unused.json", windows=())
    with pytest.raises(ValueError):
        audit.run_experiment(tmp_path / "unused.json", windows=(2, 2))
