"""Invariant and regression tests for the X260 CV-enclosure audit."""

from __future__ import annotations

import copy
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.suboff_accuracy import x260_x231_cv_enclosure_audit as audit  # noqa: E402

DOCS = REPO_ROOT / "docs" / "suboff_accuracy"
EVIDENCE = DOCS / "X260_x231_cv_enclosure_audit.json"
ORIGINAL = DOCS / "X260_original_arm.json"
CORRECTED = DOCS / "X260_corrected_arm.json"
TARGET = DOCS / "X260_x231_target_snapshot.json"


@pytest.fixture(scope="module")
def evidence() -> dict:
    return json.loads(EVIDENCE.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def target() -> dict:
    return json.loads(TARGET.read_text(encoding="utf-8"))


def test_schema_and_config(evidence):
    assert evidence["schema"] == audit.SCHEMA
    cfg = evidence["config"]
    assert cfg["L"] == 40
    assert cfg["Re"] == 1000.0
    assert cfg["u_in"] == 0.06
    assert cfg["eps"] == 0.5
    assert cfg["steps"] == 100
    assert cfg["warm"] == 20
    assert cfg["stationary"] is False


def test_target_snapshot_is_bound(target, evidence):
    assert target["source_commit"] == "6f812c74d"
    assert len(target["source_files"]) == 2
    for row in target["source_files"]:
        assert len(row["sha256"]) == 64
        assert row["bytes"] > 0
    assert evidence["target"]["source_files"] == target["source_files"]
    assert evidence["target"]["target_cv_bounds_match"] is True


def test_original_cv_fails_enclosure_on_every_axis(evidence):
    original = evidence["geometry"]["original"]
    assert original["band_cells"] == 17145
    assert original["outside_cells"] == 6416
    assert original["coverage_fraction"] == pytest.approx(10729 / 17145, rel=0, abs=1e-15)
    assert original["axis_outside_cells"] == {"z": 2404, "y": 2404, "x": 1768}
    assert original["margins_cells"] == {
        "z_low": -3, "z_high": -3, "y_low": -3, "y_high": -3,
        "x_low": -4, "x_high": -4,
    }
    assert original["encloses_all_band"] is False
    assert original["all_margins_at_least_four"] is False


def test_corrected_cv_encloses_band_with_four_cell_margin(evidence):
    corrected = evidence["geometry"]["corrected"]
    assert corrected["outside_cells"] == 0
    assert corrected["coverage_fraction"] == 1.0
    assert corrected["minimum_margin_cells"] == 4
    assert corrected["encloses_all_band"] is True
    assert corrected["all_margins_at_least_four"] is True
    assert corrected["bounds"] == {
        "z0": 28, "z1": 57, "y0": 28, "y1": 57, "x0": 48, "x1": 113,
    }


def test_fresh_original_arm_reproduces_x231_exactly(evidence):
    target = evidence["target"]
    assert target["reproduced_band_tail_abs_diff"] == 0.0
    assert target["reproduced_original_cv_tail_abs_diff"] == 0.0
    assert target["reproduced_original_tail_rel_abs_diff"] == 0.0
    assert evidence["summary"]["original_tail_rel_diff"] == target["target_tail_rel_diff"]


def test_histories_are_complete_and_finite(evidence):
    histories = evidence["histories"]
    assert histories["step"] == list(range(1, 101))
    for key in ("band_fx", "original_cv_fx", "corrected_cv_fx"):
        values = np.asarray(histories[key], dtype=float)
        assert values.shape == (100,)
        assert np.isfinite(values).all()


def test_summary_recomputes_from_raw_histories(evidence):
    assert audit._summary_errors(evidence) == []
    summary = evidence["summary"]
    assert summary["tail_samples"] == 20
    assert summary["cv_histories_differ"] is True
    assert summary["max_abs_original_corrected_delta"] > 0.0


def test_band_force_is_cv_independent(evidence):
    control = evidence["band_cv_independence_control"]
    assert control["original_cv_only"] == control["corrected_cv_only"]
    assert control["bitwise_equal"] is True


def test_scalar_observer_matches_production(evidence):
    scalar = evidence["scalar_check"]
    assert scalar["step"] == 21
    assert scalar["production_corrected_force"] == scalar["independent_scalar_force"]
    assert scalar["max_abs_residual"] == 0.0
    assert scalar["max_abs_residual"] <= 1e-10


def test_one_step_scalar_observer_recomputes():
    state = audit._new_state()
    _, _, corrected, scalar = audit._step(state, cv_arm="corrected", capture_scalar=True)
    assert corrected is not None
    assert scalar is not None
    assert scalar["max_abs_residual"] <= 1e-10
    assert scalar["production_corrected_force"] == scalar["independent_scalar_force"]


def test_validation_accepts_canonical_evidence(evidence):
    assert audit.validation_errors(evidence) == []


@pytest.mark.parametrize(
    "mutation",
    [
        lambda e: e["geometry"]["original"].__setitem__("encloses_all_band", True),
        lambda e: e["geometry"]["corrected"].__setitem__("minimum_margin_cells", 3),
        lambda e: e["scalar_check"].__setitem__("max_abs_residual", 1e-9),
        lambda e: e["band_cv_independence_control"].__setitem__("bitwise_equal", False),
        lambda e: e["summary"].__setitem__("cv_histories_differ", False),
        lambda e: e["histories"]["band_fx"].pop(),
    ],
)
def test_validation_rejects_material_mutations(evidence, mutation):
    broken = copy.deepcopy(evidence)
    mutation(broken)
    assert audit.validation_errors(broken)


def test_merge_rejects_mismatched_shared_band_histories():
    original = json.loads(ORIGINAL.read_text(encoding="utf-8"))
    corrected = json.loads(CORRECTED.read_text(encoding="utf-8"))
    broken = copy.deepcopy(corrected)
    broken["histories"]["band_fx"][0] += 1.0
    with pytest.raises(ValueError, match="band histories"):
        audit.merge_partials(original, broken)


def test_saved_check_recomputes_geometry_scalar_and_control(evidence):
    assert audit._check_saved(evidence) == []


def test_resources_are_local_and_transient(evidence):
    resources = evidence["resources"]
    assert resources["remote_jobs"] == 0
    assert resources["gpu_jobs"] == 0
    assert resources["node_hours"] == 0.0
    assert resources["solver_steps"] == 244
    assert evidence["config"]["sample_flow_through"] < 1.0
    assert evidence["config"]["stationary"] is False
