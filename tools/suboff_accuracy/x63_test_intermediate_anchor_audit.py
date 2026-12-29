"""Tests for the X63 intermediate-anchor adversarial audit."""

from __future__ import annotations

import importlib.util
import json
import math
import shutil
import subprocess
import sys
from decimal import Decimal, localcontext
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
TOOL = ROOT / "tools/suboff_accuracy/x63_intermediate_anchor_audit.py"
CASE = Path("benchmarks/LBM-SUBOFF-BENCH/case.json")
RESULTS = Path("benchmarks/LBM-SUBOFF-BENCH/results.json")
SNAPSHOT = Path("docs/suboff_accuracy/X63_x10_prereg_snapshot.json")
EVIDENCE = ROOT / "docs/suboff_accuracy/X63_intermediate_anchor_audit.json"


def _load_module():
    spec = importlib.util.spec_from_file_location("x63_intermediate_anchor_audit", TOOL)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


x63 = _load_module()


@pytest.fixture(scope="module")
def audit():
    return x63.build_audit(ROOT)


@pytest.fixture()
def repo_copy(tmp_path):
    for rel in (CASE, RESULTS, SNAPSHOT):
        target = tmp_path / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / rel, target)
    return tmp_path


def _rewrite(path: Path, mutate) -> None:
    data = json.loads(path.read_text(encoding="utf-8"))
    mutate(data)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def test_baseline_has_six_bare_hull_rows(audit):
    assert audit["schema"] == x63.SCHEMA
    assert audit["scope"]["n_points"] == 6
    assert audit["scope"]["configuration"] == "AFF-1 / S0 bare hull"
    assert [row["speed_kn"] for row in audit["rows"]] == [5.92, 10.0, 11.84, 13.92, 16.0, 17.99]
    assert audit["scope"]["solver_steps"] == 0
    assert audit["scope"]["remote_jobs"] == 0


def test_all_v_re_ct_triples_reproduce_exactly(audit):
    assert audit["summary"]["all_reproduced"] is True
    assert audit["summary"]["max_reproduction_rel_error"] == 0.0
    assert audit["summary"]["max_p1_p2_rel_error"] == 0.0
    for row in audit["rows"]:
        assert max(row["reproduction_rel_error"].values()) <= x63.REPRO_TOL
        assert max(row["p1_p2_rel_error"].values()) <= x63.REPRO_TOL


def test_source_hashes_match_repository_files(audit):
    for key, rel in (("case", CASE), ("results", RESULTS), ("x10_prereg_snapshot", SNAPSHOT)):
        assert audit["sources"][key]["path"] == rel.as_posix()
        assert audit["sources"][key]["sha256"] == x63._sha256(ROOT / rel)


def test_all_experimental_ct_exceed_ittc_cf(audit):
    assert audit["summary"]["all_CT_gt_CF"] is True
    assert all(row["stored"]["CT"] > row["ITTC1957_CF"] for row in audit["rows"])


def test_pressure_share_is_not_monotonic_decreasing(audit):
    summary = audit["summary"]
    assert summary["pressure_share_monotonic_decreasing"] is False
    assert summary["pressure_share_monotonic_increasing"] is False
    values = summary["pressure_share_pct"]
    assert any(later > earlier for earlier, later in zip(values, values[1:]))
    assert any(later < earlier for earlier, later in zip(values, values[1:]))


def test_x10_re_estimates_are_far_from_frozen_values(audit):
    errors = audit["x10_re_estimate_abs_rel_error_pct"]
    assert errors["5.92"] > 70.0
    assert errors["17.99"] > 70.0
    assert audit["x10_re_estimates"]["5.92"] == 2.7e6
    assert audit["x10_re_estimates"]["17.99"] == pytest.approx(8.2e6)


def test_x10_prediction_adjudication_is_two_pass_four_fail(audit):
    statuses = {item["id"]: item["status"] for item in audit["predictions"]}
    assert statuses == {
        "X10-P1": "PASS",
        "X10-P2": "FAIL",
        "X10-P3": "PASS",
        "X10-P4": "FAIL",
        "X10-P5": "FAIL",
        "X10-P6": "FAIL",
    }
    assert audit["summary"]["x10_prediction_pass_count"] == 2
    assert audit["summary"]["x10_prediction_fail_count"] == 4


def test_high_speed_pressure_share_exceeds_predicted_band(audit):
    value = audit["rows"][-1]["CT_minus_CF_pct_of_CT"]
    assert value > 8.0
    prediction = next(item for item in audit["predictions"] if item["id"] == "X10-P4")
    assert prediction["status"] == "FAIL"
    assert prediction["evidence"]["value_pct"] == value


def test_ittc_cf_matches_high_precision_decimal(audit):
    row = audit["rows"][0]
    with localcontext() as ctx:
        ctx.prec = 60
        re_value = Decimal(str(row["stored"]["Re"]))
        denominator = re_value.log10() - Decimal(2)
        expected = Decimal("0.075") / (denominator * denominator)
    assert math.isclose(row["ITTC1957_CF"], float(expected), rel_tol=1.0e-14, abs_tol=0.0)


@pytest.mark.parametrize("value", [0.0, -1.0, float("nan"), float("inf")])
def test_ittc_cf_rejects_invalid_reynolds(value):
    with pytest.raises(x63.AuditError):
        x63.ittc1957_cf(value)


def test_missing_point_field_is_rejected(repo_copy):
    path = repo_copy / RESULTS

    def mutate(data):
        del data["reference_recomputation"]["paths"]["P1"]["points"]["5.92"]["CT"]

    _rewrite(path, mutate)
    with pytest.raises(x63.AuditError, match="missing CT"):
        x63.build_audit(repo_copy)


def test_nonfinite_point_field_is_rejected(repo_copy):
    path = repo_copy / RESULTS

    def mutate(data):
        data["reference_recomputation"]["paths"]["P1"]["points"]["5.92"]["CT"] = float("nan")

    _rewrite(path, mutate)
    with pytest.raises(x63.AuditError, match="must be finite"):
        x63.build_audit(repo_copy)


def test_aff8_configuration_is_rejected(repo_copy):
    def mutate_case(data):
        data["hull_configuration"]["code"] = "S8"
        data["hull_configuration"]["name"] = "full appendages"
        data["hull_configuration"]["experimental_configuration"] = "AFF-8 / configuration 8"

    _rewrite(repo_copy / CASE, mutate_case)
    with pytest.raises(x63.AuditError, match="not the S0 bare-hull"):
        x63.build_audit(repo_copy)


def test_p1_p2_speed_mismatch_is_rejected(repo_copy):
    def mutate(data):
        points = data["reference_recomputation"]["paths"]["P2"]["points"]
        points["18.00"] = points.pop("17.99")

    _rewrite(repo_copy / RESULTS, mutate)
    with pytest.raises(x63.AuditError, match="exactly the six"):
        x63.build_audit(repo_copy)


def test_tampered_stored_ct_is_flagged_as_not_reproduced(repo_copy):
    def mutate(data):
        point = data["reference_recomputation"]["paths"]["P1"]["points"]["5.92"]
        point["CT"] *= 1.01

    _rewrite(repo_copy / RESULTS, mutate)
    audit = x63.build_audit(repo_copy)
    assert audit["rows"][0]["reproduced"] is False
    assert audit["summary"]["all_reproduced"] is False
    assert audit["summary"]["max_reproduction_rel_error"] > 0.009


def test_check_rejects_tampered_evidence(audit, repo_copy):
    tampered = json.loads(json.dumps(audit))
    tampered["summary"]["x10_prediction_fail_count"] = 0
    problems = x63.check_evidence(tampered, repo_copy)
    assert problems
    assert any("summary" in problem for problem in problems)


def test_check_rejects_changed_snapshot(audit, repo_copy):
    def mutate(data):
        data["prereg"]["predicted_magnitude"] = "changed"

    _rewrite(repo_copy / SNAPSHOT, mutate)
    problems = x63.check_evidence(audit, repo_copy)
    assert problems
    assert any("rebuild failed" in problem or "sources" in problem or "predictions" in problem for problem in problems)


def test_render_is_deterministic_and_contains_key_numbers(audit):
    first = x63.render_md(audit)
    second = x63.render_md(audit)
    assert first == second
    assert "7.001241" in first
    assert "10.231398" in first
    assert "76.81859235745125" in first
    assert "No `<3%` physical-accuracy claim is made." in first


def test_cli_check_passes_for_committed_evidence():
    proc = subprocess.run(
        [sys.executable, str(TOOL), "--repo-root", str(ROOT), "--check", str(EVIDENCE)],
        text=True,
        capture_output=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert payload == {"status": "PASS", "problems": []}


def test_cli_fails_closed_for_missing_repository(tmp_path):
    proc = subprocess.run(
        [sys.executable, str(TOOL), "--repo-root", str(tmp_path)],
        text=True,
        capture_output=True,
        check=False,
    )
    assert proc.returncode == 2
    payload = json.loads(proc.stderr)
    assert payload["status"] == "FAIL"
    assert "missing evidence file" in payload["error"]
