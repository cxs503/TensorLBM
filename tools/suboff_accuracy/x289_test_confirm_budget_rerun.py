"""Tests for x289_confirm_budget_rerun.py (X289 verification-debt re-run).

Container-only, deterministic. No solver steps, no remote jobs.
Run: PYTHONPATH=$PWD/src python3 -m pytest tools/suboff_accuracy/x289_test_confirm_budget_rerun.py -q
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

_spec = importlib.util.spec_from_file_location(
    "x289_confirm_budget_rerun", REPO / "tools/suboff_accuracy/x289_confirm_budget_rerun.py"
)
x289 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(x289)


@pytest.fixture(scope="module")
def audit() -> dict:
    return x289.build_audit(REPO)


def test_key_numbers_reproduce(audit):
    assert audit["all_key_numbers_reproduce"] is True
    for name, check in audit["key_number_checks"].items():
        assert check["pass"] is True, name


def test_exactly_one_field_diff_is_source_hash(audit):
    diffs = audit["field_diffs_fresh_vs_committed"]
    assert audit["n_field_diffs"] == 1
    assert diffs[0]["path"] == "/evidence_rows[0]/current_source_sha256"
    assert diffs[0]["kind"] == "val_diff"


def test_source_hash_drift_recorded(audit):
    drift = audit["source_hash_drift"]
    assert drift["drifted_since_commit"] is True
    assert drift["committed_current_source_sha256"] != drift["current_source_sha256"]
    assert drift["source_hash_match"] is False


def test_zero_eligible_rows_and_null_cheapest(audit):
    assert audit["eligible_rows"] == []
    assert audit["validated_cheapest"] is None


def test_x37_source_missing(audit):
    x37 = audit["x37_provenance"]
    assert x37["exists_in_repo"] is False
    assert x37["reproducible_from_repo"] is False


def test_x119_tests_pass(audit):
    tests = audit["x119_tests"]
    assert tests["ran"] is True
    assert tests["rc"] == 0
    assert tests["passed"] == 50
    assert tests["failed"] in (None, 0)


def test_resource_account_zero(audit):
    res = audit["resource"]
    assert res["solver_steps"] == 0
    assert res["remote_jobs"] == 0
    assert res["gpu_jobs"] == 0
    assert res["node_hours"] == 0.0


def test_field_diff_detects_val_and_shape_diffs():
    # val_diff
    d = x289._field_diff({"a": 1.0}, {"a": 2.0})
    assert len(d) == 1 and d[0]["kind"] == "val_diff"
    # only_committed / only_fresh
    d = x289._field_diff({"a": 1}, {"a": 1, "b": 2})
    assert len(d) == 1 and d[0]["kind"] == "only_committed"
    d = x289._field_diff({"a": 1, "c": 3}, {"a": 1})
    assert len(d) == 1 and d[0]["kind"] == "only_fresh"
    # len_diff
    d = x289._field_diff([1, 2], [1])
    assert any(x["kind"] == "len_diff" for x in d)
    # nested path
    d = x289._field_diff({"x": {"y": 1}}, {"x": {"y": 2}}, path="root")
    assert d[0]["path"] == "root/x/y"


def test_rel_diff_zero_for_equal():
    assert x289._rel_diff(1.0, 1.0) == 0.0


def test_rel_diff_finite_for_zero_denominator():
    import math

    assert math.isfinite(x289._rel_diff(0.0, 1e-300))
    assert math.isfinite(x289._rel_diff(0.0, 0.0))


def test_sha256_missing_file_is_none(tmp_path):
    assert x289._sha256(tmp_path / "nope.json") is None


def test_sha256_known_value(tmp_path):
    p = tmp_path / "f.json"
    p.write_text("hello", encoding="utf-8")
    import hashlib

    assert x289._sha256(p) == hashlib.sha256(b"hello").hexdigest()


def test_check_mode_roundtrip(tmp_path):
    # Build the audit once, write it, then --check must pass.
    out = tmp_path / "x289.json"
    audit = x289.build_audit(REPO)
    text = json.dumps(audit, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    out.write_text(text, encoding="utf-8")
    rc = x289.main(["--repo", str(REPO), "--output", str(out), "--check"])
    assert rc == 0
    # Tamper -> --check must fail.
    out.write_text(text + "tampered\n", encoding="utf-8")
    rc = x289.main(["--repo", str(REPO), "--output", str(out), "--check"])
    assert rc == 1


def test_missing_x119_tool_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        x289._load_x119(tmp_path)
