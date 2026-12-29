"""Invariant tests for the X03 multi-level nested-interface contract."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import torch

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

import x03_multilevel_amr_contract as x03  # noqa: E402


def test_schedule_chain_levels_1_to_4_has_exact_ownership_and_two_substeps() -> None:
    chain = x03.build_schedule_chain(levels=4, root_size=16)
    assert len(chain) == 4
    for index, level in enumerate(chain, start=1):
        schedule = level.schedule
        assert level.index == index
        assert schedule.refinement_ratio == 2
        assert len(schedule.interface_faces) == 6
        assert len(schedule.fine_substeps) == 2
        assert schedule.coarse_coverage.volume == 8**3
        assert schedule.coarse_extent.volume == 16**3
        assert sum(extent.volume for extent in schedule.coarse_owned_extents) == 16**3 - 8**3
        assert all(
            schedule.coarse_extent.lower[axis]
            < schedule.coarse_coverage.lower[axis]
            < schedule.coarse_coverage.upper[axis]
            < schedule.coarse_extent.upper[axis]
            for axis in range(3)
        )
        if index > 1:
            assert schedule.coarse_extent == chain[index - 2].schedule.fine_extent


@pytest.mark.parametrize("levels", [0, 5, True, 1.5])
def test_invalid_level_counts_are_rejected(levels: object) -> None:
    with pytest.raises(ValueError):
        x03.build_schedule_chain(levels=levels)  # type: ignore[arg-type]


@pytest.mark.parametrize("root_size", [4, 7, 10, True])
def test_invalid_root_sizes_are_rejected(root_size: object) -> None:
    with pytest.raises(ValueError):
        x03.build_schedule_chain(root_size=root_size)  # type: ignore[arg-type]


@pytest.mark.parametrize("level", [1, 2, 3, 4])
def test_each_level_conserves_exchange_and_reflux_invariants(level: int) -> None:
    chain = x03.build_schedule_chain(levels=4, root_size=16)
    result = x03.evaluate_level(chain[level - 1], cycles=2)
    metrics = result["metrics"]
    assert metrics["partition_exact"] is True
    assert metrics["n_interfaces"] == 6
    assert metrics["n_fine_substeps"] == 2
    assert metrics["exchange_contract_max_abs"] <= x03.DEFAULT_TOLERANCE
    assert metrics["restriction_mass_error"] <= x03.DEFAULT_TOLERANCE
    assert metrics["restriction_momentum_max_abs"] <= x03.DEFAULT_TOLERANCE
    assert metrics["injection_mass_error"] <= x03.DEFAULT_TOLERANCE
    assert metrics["injection_momentum_max_abs"] <= x03.DEFAULT_TOLERANCE
    assert metrics["fine_retention_max_abs"] <= x03.DEFAULT_TOLERANCE
    assert metrics["coarse_retention_max_abs"] <= x03.DEFAULT_TOLERANCE
    assert metrics["corrected_flux_max_abs"] <= x03.DEFAULT_TOLERANCE
    assert metrics["owner_correction_mass_abs"] <= x03.DEFAULT_TOLERANCE
    assert metrics["owner_correction_momentum_max_abs"] <= x03.DEFAULT_TOLERANCE
    assert metrics["raw_mismatch_mass_abs"] > 0.0
    assert metrics["pass"] is True


@pytest.mark.parametrize("level", [1, 2, 3, 4])
def test_64_cycle_transfer_is_positive_finite_and_nonexpansive(level: int) -> None:
    chain = x03.build_schedule_chain(levels=4, root_size=16)
    result = x03.evaluate_level(chain[level - 1], cycles=64)
    metrics = result["metrics"]
    assert metrics["minimum_population"] >= 0.0
    assert metrics["l1_growth"] <= 1.0 + x03.DEFAULT_TOLERANCE
    assert metrics["finite"] is True
    assert all(row["cycles"] == 64 for row in result["faces"]["transfer_stability"])


def test_unbalanced_reflux_negative_control_has_nonzero_raw_mismatch() -> None:
    chain = x03.build_schedule_chain(levels=1, root_size=16)
    result = x03.evaluate_level(chain[0], cycles=1)
    assert result["metrics"]["raw_mismatch_mass_abs"] > 0.0
    assert result["metrics"]["raw_mismatch_momentum_max_abs"] > 0.0
    assert result["metrics"]["corrected_flux_max_abs"] <= x03.DEFAULT_TOLERANCE


def test_full_report_is_deterministic_and_explicitly_non_cfd() -> None:
    first = x03.build_report(levels=4, cycles=64, root_size=16, source_commit=None)
    second = x03.build_report(levels=4, cycles=64, root_size=16, source_commit=None)
    assert first == second
    assert first["summary"]["overall_pass"] is True
    assert first["summary"]["n_pass"] == 4
    assert first["scope"] == {
        "solver_run": False,
        "remote_run": False,
        "cfd_stability_claim": False,
        "suboff_ct_claim": False,
        "description": "Pure composed interface contract; no field solution or C_T is produced.",
    }
    json.dumps(first, allow_nan=False)


def test_cli_writes_machine_and_human_reports(tmp_path: Path) -> None:
    output = tmp_path / "result.json"
    markdown = tmp_path / "result.md"
    rc = x03.main(
        [
            "--levels",
            "4",
            "--cycles",
            "64",
            "--root-size",
            "16",
            "--output",
            str(output),
            "--markdown",
            str(markdown),
        ]
    )
    assert rc == 0
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["summary"]["n_pass"] == 4
    assert "Overall contract pass: **True**" in markdown.read_text(encoding="utf-8")


def test_cli_check_returns_zero_for_default_contract(capsys: pytest.CaptureFixture[str]) -> None:
    assert x03.main(["--check"]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["overall_pass"] is True
    assert summary["n_levels"] == 4


def test_transfer_stability_uses_float64_cpu_tensors() -> None:
    chain = x03.build_schedule_chain(levels=1, root_size=16)
    face = x03._make_face((8, 8), 0.1)
    assert face.dtype == torch.float64
    assert face.device.type == "cpu"
    assert float(face.min()) > 0.0
    assert chain[0].schedule.refinement_ratio == 2
