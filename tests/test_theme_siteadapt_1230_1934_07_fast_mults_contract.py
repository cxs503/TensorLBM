"""Regression tests for the SUBOFF fast-path geometry-multiplier contract."""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
TOOL_PATH = ROOT / "benchmarks" / "theme_siteadapt_1230_1934_07_fast_mults_contract.py"
SPEC = importlib.util.spec_from_file_location("fast_mults_contract_probe", TOOL_PATH)
assert SPEC and SPEC.loader
probe = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(probe)

from tensorlbm import suboff_cad as cad  # noqa: E402
from tensorlbm import suboff_fast_cpu as cpu  # noqa: E402
from tensorlbm.suboff_fast_cpu import SuboffFastConfig, _validate_fast_config  # noqa: E402
from tensorlbm.suboff_fast_dist import SuboffFastDistConfig, _validate_dist_config  # noqa: E402


def _env() -> dict[str, str]:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    return env


def test_inventories_are_predeclared() -> None:
    assert len(probe.INVALID_CASES) == 50
    assert len(probe.VALID_CASES) == 6
    assert len(probe.PARITY_CASES) == 200
    assert set(cpu._FAST_MULT_NAMES) == set(probe.DIFF_PARAM_NAMES)


def test_fast_path_layout_constants_match_cad() -> None:
    assert cpu._FAST_SUBOFF_L_FT == cad._SUBOFF_L_FT
    assert cpu._FAST_BOW_END_FT == cad._BOW_END_FT
    assert cpu._FAST_MID_END_FT == cad._MID_END_FT
    assert cpu._FAST_STERN_END_FT == cad._STERN_END_FT
    assert cpu._FAST_SAIL_X1_START == cad._SAIL_X1_START
    assert cpu._FAST_SAIL_X3_END == cad._SAIL_X3_END
    assert cpu._FAST_SAIL_X_CENTER == cad._SAIL_X_CENTER


def test_pre_fix_evidence_records_50_of_50_accepted() -> None:
    pre_fix = json.loads((ROOT / "docs" / probe.TASK_KEY / "pre_fix.json").read_text())
    assert pre_fix["invalid_total"] == 50
    assert pre_fix["old_accepted"] == 50
    assert pre_fix["valid_micro"]["sha256"] == probe.BASELINE_SHA256


@pytest.mark.parametrize(
    "name,mults",
    probe.INVALID_CASES,
    ids=[name for name, _ in probe.INVALID_CASES],
)
def test_cpu_rejects_invalid_multiplier(name: str, mults: dict) -> None:
    del name
    with pytest.raises(ValueError):
        cfg = probe._cpu_config(mults)
        _validate_fast_config(cfg)


@pytest.mark.parametrize(
    "name,mults",
    probe.INVALID_CASES,
    ids=[name for name, _ in probe.INVALID_CASES],
)
def test_dist_rejects_invalid_multiplier(name: str, mults: dict) -> None:
    del name
    with pytest.raises(ValueError):
        cfg = probe._dist_config(mults)
        _validate_dist_config(cfg, check_deadline=False)


def test_all_invalid_cases_are_value_errors_without_side_effects() -> None:
    result = probe._probe_invalid()
    assert result["classes"] == 50
    assert result["cpu_rejected"] == 50
    assert result["dist_rejected"] == 50
    assert result["accepted"] == 0
    assert all(row["value_error"] for row in result["rows"])


def test_valid_controls_and_snapshot_semantics() -> None:
    result = probe._probe_valid()
    assert result["classes"] == 6
    assert all(
        row["cpu_accepted"]
        and row["dist_accepted"]
        and row["cpu_snapshot"]
        and row["dist_snapshot"]
        for row in result["rows"]
    )
    assert probe._probe_snapshot_mutation()["external_mutation_isolated"] is True


def test_mutated_config_is_rejected_before_resource_allocation() -> None:
    result = probe._probe_preallocation_rejection()
    assert len(result["rows"]) == 2
    for row in result["rows"]:
        assert row["outcome"] == "raised"
        assert row["value_error"] is True
        assert row["resource_allocation_attempted"] is False


def test_fast_path_acceptance_matches_cad_on_200_combinations() -> None:
    result = probe._probe_parity()
    assert result["cases"] == 200
    assert result["mismatches"] == []
    assert result["fast_accepted"] > 0
    assert result["fast_rejected"] > 0


def test_parent_config_import_remains_torch_free() -> None:
    code = (
        "import sys; import tensorlbm.suboff_fast_cpu as m; "
        "m.SuboffFastConfig(L=4.0, steps=1, mults={'r_over_l': 0.06}); "
        "assert 'torch' not in sys.modules"
    )
    completed = subprocess.run(
        [sys.executable, "-c", code],
        cwd=ROOT,
        env=_env(),
        text=True,
        capture_output=True,
        timeout=60,
    )
    assert completed.returncode == 0, completed.stderr


def test_micro_run_is_bitwise_neutral(tmp_path: Path) -> None:
    output = tmp_path / "results.json"
    completed = subprocess.run(
        [sys.executable, str(TOOL_PATH), "--output", str(output)],
        cwd=ROOT,
        env=_env(),
        text=True,
        capture_output=True,
        timeout=120,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    report = json.loads(output.read_text())
    assert probe.validate_report(report) == []
    assert report["micro"]["sha256"] == probe.BASELINE_SHA256
    assert report["micro"]["finite"] is True


def test_committed_evidence_passes_strict_check() -> None:
    report = json.loads((ROOT / "docs" / probe.TASK_KEY / "results.json").read_text())
    assert probe.validate_report(report) == []
