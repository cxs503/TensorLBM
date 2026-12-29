"""Fast contract tests and evidence checks for the X110 mass-drift root cause."""

from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
for _path in (str(ROOT), str(ROOT / "src")):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from tools.suboff_accuracy import x110_nested_mass_root_cause as x110

EVIDENCE = ROOT / "docs/suboff_accuracy/X110_nested_mass_root_cause.json"
MARKDOWN = ROOT / "docs/suboff_accuracy/X110_nested_mass_root_cause.md"


@pytest.fixture(scope="module")
def evidence() -> dict:
    return json.loads(EVIDENCE.read_text(encoding="utf-8"))


def test_initial_field_is_deterministic_finite_and_positive() -> None:
    first = x110.initial_field(torch.float32)
    second = x110.initial_field(torch.float32)
    assert torch.equal(first, second)
    assert bool(torch.isfinite(first).all())
    assert float(first.min()) > 0.0


def test_initial_field_hash_is_stable() -> None:
    assert x110._tensor_sha256(x110.initial_field(torch.float32)) == x110._tensor_sha256(
        x110.initial_field(torch.float32)
    )


def test_nested_configs_enforce_tau_chain() -> None:
    configs = x110.nested_configs(4)
    assert len(configs) == 4
    for parent, child in zip(configs, configs[1:]):
        assert child.tau_coarse == pytest.approx(parent.tau_fine, rel=0.0, abs=1.0e-15)


@pytest.mark.parametrize("levels", [0, 5, -1])
def test_invalid_levels_are_rejected(levels: int) -> None:
    with pytest.raises(ValueError, match="levels"):
        x110.nested_configs(levels)


def test_invalid_mode_is_rejected() -> None:
    with pytest.raises(ValueError, match="unknown mode"):
        x110.run_amr_case(1, mode="not-a-mode", steps=1)


def test_restriction_rejects_odd_spatial_shape() -> None:
    with pytest.raises(ValueError, match="even"):
        x110.restrict_fp64_accumulation(torch.ones(27, 3, 4, 4))


def test_restriction_preserves_shape_dtype_and_mean() -> None:
    fine = torch.arange(27 * 4 * 4 * 4, dtype=torch.float32).reshape(27, 4, 4, 4)
    coarse = x110.restrict_fp64_accumulation(fine)
    assert coarse.shape == (27, 2, 2, 2)
    assert coarse.dtype == fine.dtype
    expected = fine.double().reshape(27, 2, 2, 2, 2, 2, 2).mean(dim=(2, 4, 6)).float()
    assert torch.equal(coarse, expected)


def test_short_periodic_float32_drift_exceeds_float64() -> None:
    torch.set_num_threads(1)
    fp32 = x110.run_periodic_control(dtype=torch.float32, steps=40)
    fp64 = x110.run_periodic_control(dtype=torch.float64, steps=40)
    assert fp32["mass_drift_rel"] > 100.0 * fp64["mass_drift_rel"]


@pytest.mark.parametrize("levels", [1, 2])
def test_short_stage_ledger_closes_exactly(levels: int) -> None:
    torch.set_num_threads(1)
    result = x110.run_amr_case(levels, mode="baseline", steps=3)
    assert abs(result["decomposition_residual"]) < 1.0e-12
    assert result["n_restriction_events"] == result["n_reflux_events"]


def test_short_collision_fp64_ablation_reduces_drift() -> None:
    torch.set_num_threads(1)
    baseline = x110.run_amr_case(1, mode="baseline", steps=40)
    ablated = x110.run_amr_case(1, mode="collision_fp64", steps=40)
    assert ablated["mass_drift_rel"] < 0.10 * baseline["mass_drift_rel"]


def test_short_reflux_fp64_ablation_matches_baseline() -> None:
    torch.set_num_threads(1)
    baseline = x110.run_amr_case(1, mode="baseline", steps=10)
    ablated = x110.run_amr_case(1, mode="reflux_fp64", steps=10)
    assert ablated["mass_drift_rel"] == pytest.approx(baseline["mass_drift_rel"], rel=1.0e-14)


def test_evidence_schema_and_settings(evidence: dict) -> None:
    assert evidence["schema"] == "suboff-x110-mass-root-cause/v1"
    assert evidence["settings"]["steps"] == 200
    assert evidence["settings"]["levels"] == [1, 2, 3, 4]
    assert evidence["settings"]["ratio"] == 2
    assert evidence["settings"]["reflux"] is True


def test_evidence_has_all_twenty_cases(evidence: dict) -> None:
    assert len(evidence["cases"]) == 20
    keys = {(case["levels"], case["mode"]) for case in evidence["cases"]}
    assert keys == {(level, mode) for level in (1, 2, 3, 4) for mode in (
        "baseline", "restrict_fp64", "collision_fp64", "collision_fused", "reflux_fp64"
    )}


def test_evidence_baseline_reproduces_x91_range(evidence: dict) -> None:
    baseline = [item["baseline_drift_rel"] for item in evidence["comparisons"]]
    assert min(baseline) >= 1.0e-6
    assert max(baseline) <= 1.6e-6


def test_evidence_periodic_control_explains_scale(evidence: dict) -> None:
    periodic = evidence["periodic_controls"]["float32"]["mass_drift_rel"]
    for item in evidence["comparisons"]:
        assert 0.70 <= periodic / item["baseline_drift_rel"] <= 1.30


def test_evidence_float64_periodic_control_is_two_orders_smaller(evidence: dict) -> None:
    controls = evidence["periodic_controls"]
    assert controls["float64"]["mass_drift_rel"] < 0.01 * controls["float32"]["mass_drift_rel"]


def test_evidence_collision_ablation_removes_at_least_95_percent(evidence: dict) -> None:
    for item in evidence["comparisons"]:
        assert item["collision_fp64_ratio"] < 0.05
        assert item["collision_fp64_reduction"] > 0.95


def test_evidence_fused_float32_collision_removes_at_least_95_percent(evidence: dict) -> None:
    for item in evidence["comparisons"]:
        assert item["collision_fused_ratio"] < 0.05
        assert item["collision_fused_reduction"] > 0.95
    assert evidence["periodic_controls"]["float32_fused"]["mass_drift_rel"] < 0.01 * evidence[
        "periodic_controls"
    ]["float32"]["mass_drift_rel"]


def test_evidence_falsifies_restriction_dominant_hypothesis(evidence: dict) -> None:
    for item in evidence["comparisons"]:
        assert item["restrict_fp64_reduction"] < 0.20


def test_evidence_reflux_precision_is_not_dominant(evidence: dict) -> None:
    for item in evidence["comparisons"]:
        assert item["reflux_fp64_relative_change"] < 0.10


def test_evidence_stage_decomposition_closes_for_every_case(evidence: dict) -> None:
    for case in evidence["cases"]:
        assert abs(case["decomposition_residual"]) < 1.0e-12


def test_evidence_coarse_collision_dominates_baseline_net_drift(evidence: dict) -> None:
    for case in evidence["cases"]:
        if case["mode"] == "baseline":
            assert case["coarse_collision_fraction_of_root_delta"] > 0.80
            assert abs(case["coarse_stream_fraction_of_root_delta"]) < 0.01


def test_evidence_periodic_streaming_is_mass_neutral(evidence: dict) -> None:
    for control in evidence["periodic_controls"].values():
        assert control["stream_mass_drift_rel"] < 1.0e-12
        assert control["collision_mass_drift_rel"] == pytest.approx(
            control["mass_drift_rel"], rel=1.0e-12, abs=1.0e-15
        )


def test_evidence_all_cases_are_finite_and_positive(evidence: dict) -> None:
    for case in evidence["cases"]:
        assert case["finite"] is True
        assert case["minimum_population"] > 0.0


def test_validate_report_accepts_archived_evidence(evidence: dict) -> None:
    assert x110.validate_report(evidence) == []


def test_validate_report_rejects_tampered_collision_ablation(evidence: dict) -> None:
    tampered = copy.deepcopy(evidence)
    tampered["comparisons"][0]["collision_fp64_ratio"] = 0.50
    assert "collision_ablation:1" in x110.validate_report(tampered)


def test_validate_report_rejects_tampered_restriction_claim(evidence: dict) -> None:
    tampered = copy.deepcopy(evidence)
    tampered["comparisons"][0]["restrict_fp64_reduction"] = 0.90
    assert "restriction_hypothesis_not_falsified:1" in x110.validate_report(tampered)


def test_validate_report_rejects_tampered_stage_residual(evidence: dict) -> None:
    tampered = copy.deepcopy(evidence)
    tampered["cases"][0]["decomposition_residual"] = 1.0
    assert any(item.startswith("decomposition:") for item in x110.validate_report(tampered))


def test_validate_report_rejects_missing_case(evidence: dict) -> None:
    tampered = copy.deepcopy(evidence)
    tampered["cases"].pop()
    assert any(item.startswith("missing:") for item in x110.validate_report(tampered))


def test_validate_report_rejects_duplicate_case(evidence: dict) -> None:
    tampered = copy.deepcopy(evidence)
    tampered["cases"].append(copy.deepcopy(tampered["cases"][0]))
    assert any(item.startswith("duplicate:") for item in x110.validate_report(tampered))


def test_validate_report_rejects_tampered_periodic_control(evidence: dict) -> None:
    tampered = copy.deepcopy(evidence)
    tampered["comparisons"][0]["periodic_fp32_to_baseline_ratio"] = 2.0
    assert "periodic_control:1" in x110.validate_report(tampered)


def test_validate_report_rejects_tampered_reflux_ablation(evidence: dict) -> None:
    tampered = copy.deepcopy(evidence)
    tampered["comparisons"][0]["reflux_fp64_relative_change"] = 0.50
    assert "reflux_ablation:1" in x110.validate_report(tampered)


def test_markdown_contains_key_numbers_and_falsification(evidence: dict) -> None:
    markdown = x110.render_markdown(evidence)
    assert "预注册限制主导假设被证伪" in markdown
    assert f"{evidence['periodic_controls']['float32']['mass_drift_rel']:.6e}" in markdown
    assert MARKDOWN.read_text(encoding="utf-8") == markdown


def test_cli_check_passes() -> None:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "src")
    completed = subprocess.run(
        [
            sys.executable,
            str(ROOT / "tools/suboff_accuracy/x110_nested_mass_root_cause.py"),
            "--check",
            "--output",
            str(EVIDENCE),
        ],
        cwd=ROOT,
        env=env,
        text=True,
        capture_output=True,
        timeout=60,
    )
    assert completed.returncode == 0, completed.stderr + completed.stdout
    assert json.loads(completed.stdout)["status"] == "PASS"
