"""Tests for the multi-step full-VJP finite-difference audit."""

from __future__ import annotations

import copy
import importlib.util
import json
import math
import subprocess
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "benchmarks" / "theme_adapp_1229_2204_51_full_vjp_fd.py"
SPEC = importlib.util.spec_from_file_location("theme_adapp_1229_2204_51_full_vjp_fd", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)

from tensorlbm.autograd_path import differentiable_step
from tensorlbm.gemm_step import differentiable_step_gemm
from tensorlbm.suboff_ad import WeightField


@pytest.fixture(scope="module")
def report() -> dict[str, object]:
    return MODULE.run_benchmark(shape=(3, 4, 5), steps=3, git_sha="a" * 40)


def _rows(report: dict[str, object]) -> list[dict[str, object]]:
    return [row for item in report["workloads"] for row in item["directions"]]


def test_report_has_six_real_chains_and_fifteen_directions(report):
    MODULE.validate_report(report)
    assert report["summary"]["workload_count"] == 6
    assert report["summary"]["direction_count"] == 15
    assert report["summary"]["all_gates_passed"] is True
    assert report["summary"]["duration_within_budget"] is True


def test_all_directional_derivatives_match_central_fd(report):
    rows = _rows(report)
    assert len(rows) == 15
    assert all(row["pass"] is True for row in rows)
    assert all(row["nonzero"] is True for row in rows)
    assert max(float(row["relative_error"]) for row in rows) <= MODULE.FD_TOLERANCE
    assert report["summary"]["max_fd_relative_error"] == pytest.approx(
        max(float(row["relative_error"]) for row in rows), rel=1.0e-12
    )


def test_gemm_forward_fields_match_eager(report):
    gemm = [item for item in report["workloads"] if item["implementation"] == "gemm"]
    assert len(gemm) == 4
    assert all(item["forward_pass"] is True for item in gemm)
    assert max(float(item["forward_relative_max_error"]) for item in gemm) <= MODULE.FORWARD_TOLERANCE


def test_gemm_directional_adjoints_match_eager(report):
    rows = [row for row in _rows(report) if row["eager_ad"] is not None]
    assert len(rows) == 10
    assert max(float(row["gemm_eager_relative_error"]) for row in rows) <= 1.0e-12


def test_negative_controls_change_every_direction(report):
    rows = _rows(report)
    assert all(row["negative_control_pass"] is True for row in rows)
    assert min(float(row["negative_control_delta"]) for row in rows) > MODULE.NEGATIVE_CONTROL_TOLERANCE


def test_independent_state_direction_recomputation():
    """Recompute one soft GEMM state VJP without the audit helper functions."""
    shape = (3, 4, 5)
    steps = 3
    seed = 9917
    generator = torch.Generator().manual_seed(seed)
    f0 = torch.randn((19, *shape), generator=generator, dtype=torch.float64) * 0.01 + 0.1
    tau = torch.tensor(0.9, dtype=torch.float64)
    weight = torch.sigmoid(torch.randn(shape, generator=generator, dtype=torch.float64) * 0.35)
    cotangent = torch.randn((19, *shape), generator=generator, dtype=torch.float64)
    direction = torch.randn((19, *shape), generator=generator, dtype=torch.float64)
    direction /= direction.abs().max().clamp_min(1.0e-30)

    def rollout(f_value, tau_value, weight_value):
        for _ in range(steps):
            f_value = differentiable_step_gemm(
                f_value, tau_value, weight=weight_value, form="split"
            )
        return (f_value * cotangent).sum()

    f = f0.clone().requires_grad_(True)
    tau_leaf = tau.clone().requires_grad_(True)
    weight_leaf = weight.clone().requires_grad_(True)
    loss = rollout(f, tau_leaf, weight_leaf)
    (grad_f,) = torch.autograd.grad(loss, f)
    ad = float((grad_f * direction).sum())
    h = 1.0e-6
    with torch.no_grad():
        plus = rollout(f0 + h * direction, tau, weight)
        minus = rollout(f0 - h * direction, tau, weight)
    fd = float((plus - minus) / (2.0 * h))
    relative = abs(ad - fd) / max(abs(ad), abs(fd), 1.0e-30)
    assert relative <= MODULE.FD_TOLERANCE
    assert abs(ad) > MODULE.NONZERO_TOLERANCE


def test_cli_roundtrip_and_check(tmp_path):
    out = tmp_path / "result.json"
    markdown = tmp_path / "result.md"
    command = [
        sys.executable,
        str(SCRIPT),
        "--shape",
        "2,3,4",
        "--steps",
        "2",
        "--out",
        str(out),
        "--markdown-out",
        str(markdown),
        "--git-sha",
        "b" * 40,
    ]
    proc = subprocess.run(command, capture_output=True, text=True, check=False, timeout=120)
    assert proc.returncode == 0, proc.stderr[-1200:]
    result = json.loads(out.read_text(encoding="utf-8"))
    MODULE.validate_report(result)
    assert result["summary"]["all_gates_passed"] is True
    assert markdown.read_text(encoding="utf-8").startswith("# tensorlbm.adapp.full_vjp_fd.v1")
    checked = subprocess.run(
        [sys.executable, str(SCRIPT), "--out", str(out), "--check"],
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    assert checked.returncode == 0, checked.stderr[-1200:]


def test_cli_check_rejects_tampered_report(tmp_path):
    out = tmp_path / "result.json"
    proc = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--shape",
            "2,3,4",
            "--steps",
            "2",
            "--out",
            str(out),
            "--git-sha",
            "b" * 40,
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    assert proc.returncode == 0, proc.stderr[-1200:]
    result = json.loads(out.read_text(encoding="utf-8"))
    result["workloads"][0]["directions"][0]["relative_error"] += 1.0
    out.write_text(json.dumps(result), encoding="utf-8")
    checked = subprocess.run(
        [sys.executable, str(SCRIPT), "--out", str(out), "--check"],
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    assert checked.returncode != 0


def test_cli_check_rejects_valid_format_wrong_input_hash(tmp_path):
    out = tmp_path / "result.json"
    proc = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--shape",
            "2,3,4",
            "--steps",
            "2",
            "--out",
            str(out),
            "--git-sha",
            "b" * 40,
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    assert proc.returncode == 0, proc.stderr[-1200:]
    result = json.loads(out.read_text(encoding="utf-8"))
    result["input_hashes"]["f"] = "0" * 64
    out.write_text(json.dumps(result), encoding="utf-8")
    checked = subprocess.run(
        [sys.executable, str(SCRIPT), "--out", str(out), "--check"],
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    assert checked.returncode != 0
    assert "input hashes do not match" in checked.stderr


def test_markdown_is_generated_from_validated_report(report):
    text = MODULE.render_markdown(report)
    assert "| workload | target | AD | central FD | relative error |" in text
    for item in report["workloads"]:
        assert item["workload_id"] in text


def test_seed_changes_input_hashes():
    first = MODULE._make_inputs((2, 3, 4), 11)
    second = MODULE._make_inputs((2, 3, 4), 12)
    assert MODULE._input_hashes(first)["f"] != MODULE._input_hashes(second)["f"]
    assert MODULE._input_hashes(first)["weight_direction"] != MODULE._input_hashes(second)["weight_direction"]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"shape": (1, 3, 4)},
        {"shape": (2, 3)},
        {"steps": 0},
        {"steps": True},
        {"seed": True},
        {"fd_step": 0.0},
        {"fd_step": float("nan")},
        {"max_duration_s": -1.0},
        {"git_sha": "xyz"},
    ],
)
def test_invalid_configuration_fails_before_compute(kwargs):
    with pytest.raises(ValueError):
        MODULE.run_benchmark(**kwargs)


def _mutate_schema(report):
    report["schema_version"] = "wrong"


def _mutate_git_sha(report):
    report["git_sha"] = "xyz"


def _mutate_input_hash(report):
    report["input_hashes"]["f"] = "not-a-hash"


def _mutate_shape_cells(report):
    report["config"]["cells"] += 1


def _mutate_workload_pop(report):
    report["workloads"].pop()


def _mutate_duplicate_workload(report):
    report["workloads"][1]["workload_id"] = report["workloads"][0]["workload_id"]


def _mutate_forward_error(report):
    report["workloads"][2]["forward_relative_max_error"] += 1.0


def _mutate_direction_pop(report):
    report["workloads"][0]["directions"].pop()


def _mutate_direction_order(report):
    row = report["workloads"][1]["directions"]
    row[0], row[1] = row[1], row[0]


def _mutate_ad_nan(report):
    report["workloads"][0]["directions"][0]["ad"] = float("nan")


def _mutate_relative_error(report):
    report["workloads"][0]["directions"][0]["relative_error"] += 1.0


def _mutate_nonzero_flag(report):
    report["workloads"][0]["directions"][0]["nonzero"] = False


def _mutate_negative_flag(report):
    report["workloads"][0]["directions"][0]["negative_control_pass"] = False


def _mutate_pass_flag(report):
    report["workloads"][0]["directions"][0]["pass"] = False


def _mutate_eager_control(report):
    report["workloads"][2]["directions"][0]["gemm_eager_relative_error"] += 1.0


def _mutate_summary_count(report):
    report["summary"]["direction_count"] = 14


def _mutate_summary_fd(report):
    report["summary"]["max_fd_relative_error"] += 1.0


def _mutate_duration_flag(report):
    report["summary"]["duration_within_budget"] = False


def _mutate_all_gates(report):
    report["summary"]["all_gates_passed"] = False


@pytest.mark.parametrize(
    "mutate",
    [
        _mutate_schema,
        _mutate_git_sha,
        _mutate_input_hash,
        _mutate_shape_cells,
        _mutate_workload_pop,
        _mutate_duplicate_workload,
        _mutate_forward_error,
        _mutate_direction_pop,
        _mutate_direction_order,
        _mutate_ad_nan,
        _mutate_relative_error,
        _mutate_nonzero_flag,
        _mutate_negative_flag,
        _mutate_pass_flag,
        _mutate_eager_control,
        _mutate_summary_count,
        _mutate_summary_fd,
        _mutate_duration_flag,
        _mutate_all_gates,
    ],
    ids=lambda fn: fn.__name__.removeprefix("_mutate_"),
)
def test_validator_rejects_predeclared_mutations(report, mutate):
    mutated = copy.deepcopy(report)
    mutate(mutated)
    with pytest.raises(ValueError):
        MODULE.validate_report(mutated)
