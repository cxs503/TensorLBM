"""Tests for the X85 adversarial audit of the X61 configuration gate."""

from __future__ import annotations

import copy
import json
import subprocess
import sys
from pathlib import Path

import pytest

from tensorlbm.suboff_cad import SuboffConfig
from tools.suboff_accuracy import x85_x61_config_contract as x85

REPO = Path(__file__).resolve().parents[2]
TOOL = Path(__file__).with_name("x85_x61_config_contract.py")
EVIDENCE = REPO / "docs/suboff_accuracy/X85_x61_config_contract.json"


@pytest.fixture(scope="module")
def audit():
    return x85.run_audit()


def test_default_configuration_is_accepted() -> None:
    config = SuboffConfig()
    assert x85.strict_config_issues(config) == []
    x85.validate_x01_config_strict(config)


@pytest.mark.parametrize(
    "config",
    [
        SuboffConfig(l_over_d_mult=1.2),
        SuboffConfig(nose_len_mult=1.2),
        SuboffConfig(stern_len_mult=1.2),
    ],
    ids=["l_over_d", "nose", "stern"],
)
def test_hull_form_variants_are_rejected(config: SuboffConfig) -> None:
    assert x85.strict_config_issues(config)
    with pytest.raises(ValueError, match="mother-hull"):
        x85.validate_x01_config_strict(config)


def test_x61_saved_evidence_is_reproduced(audit) -> None:
    check = audit["x61_saved_evidence_check"]
    assert check["comparison"]["passed"] is True
    assert all(check["recomputed_verdicts"].values())


def test_x61_baseline_behavior_is_preserved(audit) -> None:
    baselines = audit["baselines"]
    assert baselines["default"]["x61_validate"]["outcome"] == "return"
    for name in ("l_over_d_1p2", "nose_1p2", "stern_1p2"):
        assert baselines[name]["x61_validate"]["outcome"] == "crash"
        assert baselines[name]["x61_validate"]["error_type"] == "ValueError"


@pytest.mark.parametrize("name", list(x85.MUTATIONS), ids=list(x85.MUTATIONS))
def test_every_predeclared_mutation_is_rejected_by_x85(audit, name: str) -> None:
    row = next(item for item in audit["mutations"] if item["name"] == name)
    assert row["x85_config_issues"]
    assert row["x85_validate"]["outcome"] == "crash"
    assert row["x85_validate"]["error_type"] == "ValueError"


@pytest.mark.parametrize("name", list(x85.MUTATIONS), ids=list(x85.MUTATIONS))
def test_x61_false_passes_every_predeclared_mutation(audit, name: str) -> None:
    row = next(item for item in audit["mutations"] if item["name"] == name)
    assert row["x61_validate"]["outcome"] == "return"


def test_summary_counts_are_exact(audit) -> None:
    summary = audit["summary"]
    assert summary["mutation_classes"] == 13
    assert summary["x61_false_passes"] == 13
    assert summary["x61_unexpected_crashes"] == 0
    assert summary["x85_rejections"] == 13
    assert summary["x85_accepts"] == 0
    assert summary["x85_unexpected_crashes"] == 0
    assert summary["x01_crashes"] + summary["x01_returns"] == 13


def test_zero_radius_signature(audit) -> None:
    row = next(item for item in audit["mutations"] if item["name"] == "zero_radius")
    assert row["x01_metrics"]["outcome"] == "crash"
    assert row["x01_metrics"]["error_type"] == "ZeroDivisionError"


def test_negative_radius_signature(audit) -> None:
    row = next(item for item in audit["mutations"] if item["name"] == "negative_radius")
    assert row["x01_metrics"]["outcome"] == "return"
    assert row["x01_metrics"]["value"]["area_proj_ratio"] < 0.0


@pytest.mark.parametrize(
    "name", ["nan_radius", "positive_inf_radius", "negative_inf_radius"]
)
def test_nonfinite_radius_crashes_x01(audit, name: str) -> None:
    row = next(item for item in audit["mutations"] if item["name"] == name)
    assert row["x01_metrics"]["outcome"] == "crash"
    assert row["x01_metrics"]["error_type"] in {"ValueError", "OverflowError"}


def test_string_radius_crashes_x01(audit) -> None:
    row = next(item for item in audit["mutations"] if item["name"] == "string_radius")
    assert row["x01_metrics"]["outcome"] == "crash"
    assert row["x01_metrics"]["error_type"] == "TypeError"


def test_missing_radius_is_a_total_rejection(audit) -> None:
    row = next(item for item in audit["mutations"] if item["name"] == "missing_radius")
    assert row["x61_validate"]["outcome"] == "return"
    assert row["x01_metrics"]["outcome"] == "crash"
    assert row["x01_metrics"]["error_type"] == "AttributeError"
    assert any("r_over_l is missing" in issue for issue in row["x85_config_issues"])


def test_all_verdicts_pass(audit) -> None:
    assert all(audit["verdicts"].values())


def test_input_manifest_binds_reviewed_sources(audit) -> None:
    manifest = audit["inputs_sha256"]
    assert "tools/suboff_accuracy/x85_x61_config_contract.py" in manifest
    assert "tools/suboff_accuracy/x61_x01_config_audit.py" in manifest
    assert "tools/suboff_accuracy/x01_geometry_fidelity.py" in manifest
    assert "src/tensorlbm/suboff_cad.py" in manifest
    assert all(len(value) == 64 for value in manifest.values())


def test_compare_evidence_ignores_only_timestamp(audit) -> None:
    saved = copy.deepcopy(audit)
    recomputed = copy.deepcopy(audit)
    saved["generated_utc"] = "2000-01-01T00:00:00+00:00"
    recomputed["generated_utc"] = "2001-01-01T00:00:00+00:00"
    assert x85.compare_evidence(saved, recomputed)["passed"] is True
    recomputed["summary"]["x61_false_passes"] += 1
    assert x85.compare_evidence(saved, recomputed)["passed"] is False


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
