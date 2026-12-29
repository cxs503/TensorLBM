"""Tests for the task-prefixed SUBOFF AD geometry-sensitivity audit."""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
TOOL = ROOT / "tools" / "theme_adapp_1229_1717_22_shape_sensitivity.py"
SPEC = importlib.util.spec_from_file_location("theme_adapp_1229_1717_22_shape_sensitivity", TOOL)
assert SPEC is not None and SPEC.loader is not None
MOD = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MOD)


def _theta0() -> dict[str, float]:
    values = {name: 1.0 for name in MOD.DIFF_PARAM_NAMES}
    values["r_over_l"] = 2.0
    return values


def _window(steps: int, objective: float, grads: dict[str, float]) -> dict:
    return {
        "steps": steps,
        "J": objective,
        "cs": objective,
        "volume": 10.0,
        "wetted_area": 20.0,
        "grads": grads,
        "fd": {name: {"0.001": {"g_fd": value}} for name, value in grads.items()},
    }


def _raw(windows: list[dict]) -> dict:
    return {
        "theta0": _theta0(),
        "rel_step": 1e-3,
        "source_commit": "unit-test",
        "config": {
            "L": 12.0,
            "dtype": "float64",
            "solver": "gemm",
            "form": "split",
            "init": "rest",
            "re": 1000.0,
            "u_in": 0.06,
            "epsilon": 0.5,
            "threads": 1,
        },
        "reference": {},
        "audit": {"windows": windows},
    }


def _grads() -> dict[str, float]:
    return {
        "r_over_l": 5.0,
        "sail_scale": 0.0,
        "fin_scale": 0.0,
        "l_over_d_mult": -4.0,
        "nose_len_mult": 1.0,
        "stern_len_mult": 0.5,
        "sail_x_mult": 0.0,
    }


def test_mixed_error_rule_boundary_and_nonfinite() -> None:
    assert MOD.mixed_error_pass(1.25, 1.0, atol=0.1, rtol=0.2) is True
    assert MOD.mixed_error_pass(1.31, 1.0, atol=0.1, rtol=0.2) is False
    assert MOD.mixed_error_pass(math.nan, 1.0, atol=0.1, rtol=0.2) is False
    assert MOD.mixed_error_pass(1.0, math.inf, atol=0.1, rtol=0.2) is False
    with pytest.raises(ValueError):
        MOD.mixed_error_pass(1.0, 1.0, atol=-1.0, rtol=0.2)


def test_elasticity_definition_and_invalid_inputs() -> None:
    assert MOD.elasticity(2.0, 3.0, 4.0) == pytest.approx(1.5)
    with pytest.raises(ValueError):
        MOD.elasticity(0.0, 3.0, 4.0)
    with pytest.raises(ValueError):
        MOD.elasticity(2.0, 3.0, 0.0)
    with pytest.raises(ValueError):
        MOD.elasticity(2.0, math.inf, 4.0)


def test_summarize_window_ranks_and_normalizes() -> None:
    summary = MOD.summarize_window(_window(4, 10.0, _grads()), _theta0())
    rows = summary["rows"]
    assert [row["param"] for row in rows[:4]] == [
        "r_over_l",
        "l_over_d_mult",
        "nose_len_mult",
        "stern_len_mult",
    ]
    assert rows[0]["rank"] == 1
    assert rows[0]["scaled_g_ad"] == pytest.approx(10.0)
    assert rows[0]["elasticity_ad"] == pytest.approx(1.0)
    assert rows[0]["predicted_rel_change_plus_1pct"] == pytest.approx(0.01)
    assert all(row["ad_fd_pass"] for row in rows)
    assert all(row["zero_pass"] for row in rows if row["family"] == "appendage")


def test_summarize_window_rejects_missing_evidence() -> None:
    window = _window(4, 10.0, _grads())
    del window["fd"]["nose_len_mult"]
    with pytest.raises(ValueError, match="nose_len_mult"):
        MOD.summarize_window(window, _theta0())


def test_summarize_window_marks_ad_fd_failure() -> None:
    window = _window(4, 10.0, _grads())
    window["grads"]["r_over_l"] = 5.1
    summary = MOD.summarize_window(window, _theta0())
    row = next(row for row in summary["rows"] if row["param"] == "r_over_l")
    assert row["ad_fd_pass"] is False
    assert row["abs_error"] == pytest.approx(0.1)


def test_window_drift_zero_and_nonzero() -> None:
    first = MOD.summarize_window(_window(4, 10.0, _grads()), _theta0())
    changed = _grads()
    changed["r_over_l"] = 4.0
    second = MOD.summarize_window(_window(8, 10.0, changed), _theta0())
    drift = MOD.window_drift([first, second])
    assert drift["r_over_l"]["relative_change"] == pytest.approx(-0.2)
    assert drift["sail_scale"]["relative_change"] == 0.0
    with pytest.raises(ValueError):
        MOD.window_drift([first])


def test_build_results_checks_and_top_two_stability() -> None:
    raw = _raw([_window(4, 10.0, _grads()), _window(8, 10.0, _grads())])
    results = MOD.build_results(raw, script_sha256="a" * 64, raw_sha256="b" * 64)
    assert results["overall_pass"] is True
    assert results["checks"]["top_two_stable"] is True
    assert results["max_relative_error_nonzero"] == 0.0

    changed = _grads()
    changed["r_over_l"] = 1.0
    changed["l_over_d_mult"] = -10.0
    raw_fail = _raw([_window(4, 10.0, _grads()), _window(8, 10.0, changed)])
    failed = MOD.build_results(raw_fail, script_sha256="a" * 64, raw_sha256="b" * 64)
    assert failed["checks"]["top_two_stable"] is False
    assert failed["overall_pass"] is False


def test_render_report_answers_three_percent_question() -> None:
    raw = _raw([_window(4, 10.0, _grads()), _window(8, 10.0, _grads())])
    results = MOD.build_results(raw, script_sha256="a" * 64, raw_sha256="b" * 64)
    report = MOD.render_report(results)
    assert "below 3% is **YES**" in report
    assert "no experimental or literature drag reference" in report
    assert "pending independent review" in report


def test_run_experiment_rejects_invalid_configuration() -> None:
    with pytest.raises(ValueError):
        MOD.run_experiment(Path("/tmp/unused-shape-sensitivity"), windows=[])
    with pytest.raises(ValueError):
        MOD.run_experiment(Path("/tmp/unused-shape-sensitivity"), windows=(2, 2))
    with pytest.raises(ValueError):
        MOD.run_experiment(Path("/tmp/unused-shape-sensitivity"), rel_step=1.0)


def test_run_experiment_real_small_scale(tmp_path: Path) -> None:
    results = MOD.run_experiment(
        tmp_path,
        L=8.0,
        windows=(1, 2),
        threads=1,
        dtype="float64",
        checkpoint=False,
        rel_step=1e-3,
    )
    assert (tmp_path / "raw_audit.json").is_file()
    assert (tmp_path / "results.json").is_file()
    assert (tmp_path / "report.md").is_file()
    assert len(results["windows"]) == 2
    assert all(len(summary["rows"]) == 7 for summary in results["windows"])
    assert results["checks"]["ad_fd_all_pass"] is True
    assert results["checks"]["hull_nonzero_all_pass"] is True
    assert results["checks"]["appendage_zero_all_pass"] is True
    assert len(results["script_sha256"]) == 64
    assert len(results["raw_audit_sha256"]) == 64
    saved = json.loads((tmp_path / "results.json").read_text(encoding="utf-8"))
    assert saved["schema"] == "suboff-ad-shape-sensitivity/v1"
