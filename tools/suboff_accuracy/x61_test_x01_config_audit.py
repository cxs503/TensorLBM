"""Tests for the X61 adversarial audit of X01 configuration handling."""

from __future__ import annotations

import copy
import json
import subprocess
import sys
from pathlib import Path

import pytest

from tensorlbm.suboff_cad import SuboffConfig
from tools.suboff_accuracy import x61_x01_config_audit as x61

REPO = Path(__file__).resolve().parents[2]
TOOL = Path(__file__).with_name("x61_x01_config_audit.py")
EVIDENCE = REPO / "docs/suboff_accuracy/X61_x01_config_audit.json"


@pytest.fixture(scope="module")
def audit():
    return x61.run_audit(REPO / "docs/suboff_accuracy/X01_geometry_fidelity.json")


def test_default_config_is_accepted() -> None:
    assert x61.config_issues(SuboffConfig()) == []
    x61.validate_x01_config(SuboffConfig())


@pytest.mark.parametrize(
    "config",
    [
        SuboffConfig(l_over_d_mult=1.2),
        SuboffConfig(nose_len_mult=1.2),
        SuboffConfig(stern_len_mult=1.2),
    ],
    ids=["l_over_d", "nose", "stern"],
)
def test_variant_configs_fail_closed(config: SuboffConfig) -> None:
    assert x61.config_issues(config)
    with pytest.raises(ValueError, match="mother hull"):
        x61.validate_x01_config(config)


def test_combined_variant_is_rejected() -> None:
    config = SuboffConfig(l_over_d_mult=1.1, nose_len_mult=1.1, stern_len_mult=1.1)
    issues = x61.config_issues(config)
    assert len(issues) == 3


def test_independent_default_volume_matches_x01(audit) -> None:
    row = audit["variant_rows"]["default"]
    assert row["volume_reference_rel_diff_pct"] == pytest.approx(0.0, abs=1.0e-6)
    assert row["volume_ratio_rel_diff_pct"] == pytest.approx(0.0, abs=1.0e-6)


def test_independent_default_area_matches_x01(audit) -> None:
    row = audit["variant_rows"]["default"]
    assert row["area_reference_rel_diff_pct"] == pytest.approx(0.0, abs=1.0e-5)
    assert row["area_proj_ratio_rel_diff_pct"] == pytest.approx(0.0, abs=1.0e-5)


def test_l_over_d_volume_mismatch_exceeds_30pct(audit) -> None:
    row = audit["variant_rows"]["l_over_d_1p2"]
    assert abs(row["volume_reference_rel_diff_pct"]) > 30.0
    assert abs(row["volume_ratio_rel_diff_pct"]) > 25.0


def test_nose_volume_mismatch_exceeds_1pct(audit) -> None:
    row = audit["variant_rows"]["nose_1p2"]
    assert abs(row["volume_reference_rel_diff_pct"]) > 1.0


def test_stern_volume_mismatch_exceeds_1pct(audit) -> None:
    row = audit["variant_rows"]["stern_1p2"]
    assert abs(row["volume_reference_rel_diff_pct"]) > 1.0


def test_l_over_d_area_mismatch_exceeds_15pct(audit) -> None:
    row = audit["variant_rows"]["l_over_d_1p2"]
    assert abs(row["area_reference_rel_diff_pct"]) > 15.0
    assert abs(row["area_proj_ratio_rel_diff_pct"]) > 14.0


def test_nose_area_mismatch_exceeds_1pct(audit) -> None:
    row = audit["variant_rows"]["nose_1p2"]
    assert abs(row["area_reference_rel_diff_pct"]) > 1.0


def test_stern_area_mismatch_exceeds_2pct(audit) -> None:
    row = audit["variant_rows"]["stern_1p2"]
    assert abs(row["area_reference_rel_diff_pct"]) > 2.0


def test_default_bfl_equivalence_bound(audit) -> None:
    assert audit["summary"]["max_default_bfl_rel_diff_pct"] <= 1.4
    assert audit["summary"]["default_rows_over_5pct"] == 0


def test_published_x01_values_are_reproduced(audit) -> None:
    assert audit["summary"]["max_published_reproduction_rel_diff"] <= 1.0e-12
    assert all(row["published_reproduction_rel_diff"] == 0.0 for row in audit["default_bfl_rows"])


def test_input_manifest_binds_audited_sources(audit) -> None:
    manifest = audit["inputs_sha256"]
    assert "docs/suboff_accuracy/X01_geometry_fidelity.json" in manifest
    assert "tools/suboff_accuracy/x01_geometry_fidelity.py" in manifest
    assert "src/tensorlbm/surface_area_weights.py" in manifest
    assert all(len(value) == 64 for value in manifest.values())


def test_all_audit_verdicts_pass(audit) -> None:
    assert all(audit["verdicts"].values())
    assert audit["verdicts"]["original_3_of_4_gt_5pct_hypothesis_falsified"] is True


def test_compare_evidence_ignores_only_timestamp(audit) -> None:
    saved = copy.deepcopy(audit)
    recomputed = copy.deepcopy(audit)
    saved["generated_utc"] = "2000-01-01T00:00:00+00:00"
    recomputed["generated_utc"] = "2001-01-01T00:00:00+00:00"
    assert x61.compare_evidence(saved, recomputed)["passed"] is True
    recomputed["summary"]["max_default_bfl_rel_diff_pct"] += 1.0
    assert x61.compare_evidence(saved, recomputed)["passed"] is False
    recomputed = copy.deepcopy(audit)
    recomputed["verdicts"]["published_x01_reproduced"] = False
    assert x61.compare_evidence(saved, recomputed)["passed"] is False


def test_independent_reference_rejects_bad_arguments() -> None:
    with pytest.raises(ValueError, match="length"):
        x61.independent_variant_reference(0.0, SuboffConfig())
    with pytest.raises(ValueError, match="samples"):
        x61.independent_variant_reference(40.0, SuboffConfig(), samples=100)


def test_cli_check_reproduces_saved_evidence() -> None:
    completed = subprocess.run(
        [sys.executable, str(TOOL), "--check", "--json", str(EVIDENCE)],
        cwd=REPO,
        text=True,
        capture_output=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    payload = json.loads(completed.stdout)
    assert payload["passed"] is True
    assert payload["same_keys"] is True
