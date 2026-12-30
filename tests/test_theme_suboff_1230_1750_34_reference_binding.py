"""Tests for theme-suboff-1230-1750-34 (X224): AFF-1 reference binding fix.

The defect (pinned by X52/X144/X171): ``benchmarks/LBM-SUBOFF-BENCH/solver_run.py``
constructed ``SuboffWallModelLesConfig`` without ``ct_reference`` so every
bare-hull (AFF-1) run inherited the fully appended hull (AFF-8) default
``0.003667``.  The fix injects the per-anchor Table 14 configuration-1
reference in the driver and makes the runner config fail-closed when a
BARE_HULL configuration carries the AFF-8 anchor value.
"""

from __future__ import annotations

import importlib.util
import json
import pathlib
import sys

import pytest

REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

TOOL = REPO / "tools/suboff_accuracy/x224_aff1_reference_binding.py"
EVIDENCE = REPO / "docs/suboff_accuracy/X224_aff1_reference_binding.json"


def _load_tool():
    spec = importlib.util.spec_from_file_location("x224_tool", TOOL)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def x224():
    return _load_tool()


@pytest.fixture(scope="module")
def evidence() -> dict:
    return json.loads(EVIDENCE.read_text())


def test_table14_anchor_rows_are_configuration_1_bare_hull(x224, evidence) -> None:
    rows = evidence["table14_configuration1"]
    assert set(rows) == {"A1", "A3", "A5"}
    for anchor, rec in rows.items():
        assert rec["configuration"] == 1, anchor
        assert "Table 14" in rec["source_citation"]
        assert rec["ct_reference"] > 0.0


@pytest.mark.parametrize("anchor", ["A1", "A3", "A5"])
def test_independent_table14_matches_results_json(x224, evidence, anchor) -> None:
    cross = evidence["table14_vs_results_json"]
    run_id = {"A1": "S0-A1", "A3": "S0-A3", "A5": "S0-A5"}[anchor]
    assert cross[run_id]["rel_diff"] <= 1e-15


def test_archived_bare_hull_artifacts_document_the_pre_fix_defect(evidence) -> None:
    archived = evidence["archived_solver_runs"]
    assert len(archived) == 4
    for name, rec in archived.items():
        assert rec["ct_reference"] == 0.003667, name
    assert evidence["summary"]["archived_runs_aff8_default"] == 4


def test_pre_fix_driver_arm_reproduces_aff8_default(evidence) -> None:
    before = evidence["driver_arms"]["before"]
    assert set(before) == {"S0-A1", "S0-A3", "S0-A5"}
    for run_id, rec in before.items():
        assert rec["hull_type"] == "BARE_HULL", run_id
        assert rec["ct_reference"] == 0.003667, run_id


def test_pre_fix_bias_magnitude_matches_x144(evidence) -> None:
    bias = evidence["summary"]["before_aff8_bias_pct"]
    assert bias["S0-A1"] == pytest.approx(16.706641, abs=1e-6)
    assert bias["S0-A3"] == pytest.approx(22.561255, abs=1e-6)
    assert bias["S0-A5"] == pytest.approx(29.152559, abs=1e-6)


@pytest.mark.parametrize("run_id", ["S0-A1", "S0-A3", "S0-A5"])
def test_post_fix_driver_arm_binds_exact_table14_reference(evidence, run_id) -> None:
    rec = evidence["driver_arms"]["after"][run_id]
    assert rec["rel_diff_vs_table14"] <= 1e-15
    assert rec["ct_reference"] == rec["independent_table14_ct"]
    assert "Table 14" in rec["reference_source"]
    assert "configuration 1" in rec["reference_source"]


def test_validation_matrix_all_cases_match_expected(evidence) -> None:
    matrix = evidence["validation_matrix"]
    assert matrix["n_cases"] == 11
    assert matrix["n_matches_expected"] == 11
    for name, rec in matrix["cases"].items():
        assert rec["matches_expected"] is True, name


@pytest.mark.parametrize(
    "name",
    ["bare_default_aff8_value", "bare_aff8_derived_value",
     "bare_nan_reference", "bare_inf_reference", "bare_negative_reference"],
)
def test_bare_hull_with_aff8_or_invalid_reference_is_rejected(evidence, name) -> None:
    rec = evidence["validation_matrix"]["cases"][name]
    assert rec["accepted"] is False
    assert rec["error"]


@pytest.mark.parametrize(
    "name",
    ["bare_aff1_a1", "bare_aff1_a3", "bare_aff1_a5",
     "bare_reference_disabled_zero", "full_default_aff8_accepted",
     "full_with_sail_default_accepted"],
)
def test_legal_reference_combinations_are_accepted(evidence, name) -> None:
    assert evidence["validation_matrix"]["cases"][name]["accepted"] is True


def test_runner_config_rejects_aff8_default_for_bare_hull_directly() -> None:
    from tensorlbm.suboff_wallmodel_les_runner import SuboffWallModelLesConfig

    cfg = SuboffWallModelLesConfig(
        nx=32, ny=16, nz=16, hull_length=8.0, hull_type="BARE_HULL",
        mesh_source="suboff", reynolds=1.1647e7, resolved_reynolds=1200.0,
        lattice_speed=0.06, steps=4, warmup_steps=2, device="cpu",
    )
    with pytest.raises(ValueError, match="AFF-8"):
        cfg.validate()


def test_runner_config_accepts_explicit_aff1_reference() -> None:
    from tensorlbm.suboff_wallmodel_les_runner import SuboffWallModelLesConfig

    cfg = SuboffWallModelLesConfig(
        nx=32, ny=16, nz=16, hull_length=8.0, hull_type="BARE_HULL",
        mesh_source="suboff", reynolds=1.1647e7, resolved_reynolds=1200.0,
        lattice_speed=0.06, steps=4, warmup_steps=2, device="cpu",
        ct_reference=0.0031420662705313055,
        reference_source="Table 14 configuration 1",
    )
    cfg.validate()
    assert cfg.ct_reference == 0.0031420662705313055


def test_micro_smoke_artifact_carries_injected_reference(evidence) -> None:
    smoke = evidence["micro_smoke"]
    assert smoke["ct_reference_matches_injected"] is True
    assert smoke["reference_source_matches_injected"] is True
    assert smoke["n_series_samples"] == 2
    assert smoke["steps"] == 3


def test_evidence_check_reproduces(x224) -> None:
    assert x224.check(EVIDENCE) == 0
