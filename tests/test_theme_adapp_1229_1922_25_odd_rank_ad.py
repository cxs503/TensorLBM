"""Regression tests for odd-rank distributed AD gradient consistency."""

from __future__ import annotations

import copy
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
TOOL = REPO / "tools" / "theme_adapp_1229_1922_25_odd_rank_probe.py"
EVIDENCE = (
    REPO
    / "docs"
    / "theme_adapp_1229_1922_25"
    / "theme_adapp_1229_1922_25_results.json"
)


def _load_tool():
    spec = importlib.util.spec_from_file_location("odd_rank_probe", TOOL)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _evidence() -> dict:
    return json.loads(EVIDENCE.read_text(encoding="utf-8"))


def test_archived_six_case_evidence_passes_independent_recomputation() -> None:
    probe = _load_tool()
    data = _evidence()
    assert probe.validate_results(data, full=True) == []
    assert data["summary"]["cases"] == 6
    assert data["summary"]["all_return_codes_zero"] is True
    assert data["summary"]["max_loss_rel"] <= 1e-12
    assert data["summary"]["max_fx_rel"] <= 1e-12
    assert data["summary"]["max_grad_rel"] <= 1e-12
    three_plain = next(
        case
        for case in data["cases"]
        if case["world_size"] == 3 and case["mode"] == "plain"
    )
    assert three_plain["halo_calls"] == [6, 6, 6]
    fd_values = [
        entry["0.001"]["rel_err"]
        for entry in three_plain["record"]["fd"].values()
    ]
    assert min(fd_values) <= 1e-6


@pytest.mark.parametrize("world_size", [3, 5, 7])
def test_odd_rank_planner_covers_domain_exactly(world_size: int) -> None:
    probe = _load_tool()
    plans = probe.plan_shards(25, world_size)
    assert [plan.z0 for plan in plans] == [
        (rank * 25) // world_size for rank in range(world_size)
    ]
    assert [plan.nzl for plan in plans] == [
        ((rank + 1) * 25) // world_size - (rank * 25) // world_size
        for rank in range(world_size)
    ]
    assert plans[0].z0 == 0
    assert plans[-1].z0 + plans[-1].nzl == 25
    assert all(plan.nzl >= 1 for plan in plans)
    assert max(plan.nzl for plan in plans) - min(plan.nzl for plan in plans) <= 1


def test_validator_rejects_nonzero_rank_return_code() -> None:
    probe = _load_tool()
    data = copy.deepcopy(_evidence())
    data["cases"][0]["return_codes"][0] = 1
    errors = probe.validate_results(data, full=True)
    assert any("return code" in error for error in errors)


def test_validator_rejects_gradient_and_nonfinite_tampering() -> None:
    probe = _load_tool()
    data = copy.deepcopy(_evidence())
    case = data["cases"][0]
    name = next(name for name, value in case["record"]["grads"].items() if value is not None)
    case["record"]["grads"][name] += 1.0
    errors = probe.validate_results(data, full=True)
    assert any("gradient" in error or "raw recomputation" in error for error in errors)
    data["reference"]["loss"] = float("inf")
    errors = probe.validate_results(data, full=True)
    assert any("loss" in error for error in errors)


def test_validator_rejects_slab_partition_tampering() -> None:
    probe = _load_tool()
    data = copy.deepcopy(_evidence())
    data["cases"][0]["record"]["ranks"][0]["nzl"] += 1
    errors = probe.validate_results(data, full=True)
    assert any("slab" in error or "cover" in error for error in errors)


def test_validator_rejects_checkpoint_halo_count_tampering() -> None:
    probe = _load_tool()
    data = copy.deepcopy(_evidence())
    case = next(case for case in data["cases"] if case["mode"] == "checkpoint")
    case["halo_calls"][0] -= 1
    errors = probe.validate_results(data, full=True)
    assert any("halo call" in error for error in errors)


def test_validator_rejects_ad_fd_tampering() -> None:
    probe = _load_tool()
    data = copy.deepcopy(_evidence())
    case = next(
        case
        for case in data["cases"]
        if case["world_size"] == 3 and case["mode"] == "plain"
    )
    for entry in case["record"]["fd"].values():
        entry["0.001"]["rel_err"] = 1e-2
    errors = probe.validate_results(data, full=True)
    assert any("AD/FD" in error for error in errors)


@pytest.mark.slow
def test_live_three_rank_plain_probe(tmp_path: Path) -> None:
    out = tmp_path / "theme_adapp_1229_1922_25_live_results.json"
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        part for part in (str(REPO / "src"), env.get("PYTHONPATH", "")) if part
    )
    proc = subprocess.run(
        [
            sys.executable,
            str(TOOL),
            "--world-sizes",
            "3",
            "--modes",
            "plain",
            "--out",
            str(out),
        ],
        cwd=REPO,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-3000:]
    data = json.loads(out.read_text(encoding="utf-8"))
    probe = _load_tool()
    assert probe.validate_results(data, full=False) == []
    assert data["summary"]["cases"] == 1
    assert data["summary"]["max_grad_rel"] <= 1e-12
