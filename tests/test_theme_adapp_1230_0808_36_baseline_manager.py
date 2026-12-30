#!/usr/bin/env python3
"""Tests for T13 CI regression baseline manager.

Covers:
- Schema validation (jsonschema & fallback)
- BaselineStore CRUD
- compare_reports (compatibility, regression, ratio)
- CLI commands (add/get/list/delete/compare)
- Edge cases & invariants
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import theme_adapp_1230_0808_36_baseline_manager as mgr

# ---------------------------------------------------------------------------
# Helpers to build schema-compliant reports
# ---------------------------------------------------------------------------

def _make_timing():
    return {"median_ms": 1.0, "min_ms": 0.8, "max_ms": 1.2}

def _make_workload(wid, impl, coll, geo):
    return {
        "workload_id": wid,
        "implementation": impl,
        "collision": coll,
        "geometry": geo,
        "rate_key": "s_e",
        "cells": 64,
        "forward_ms": _make_timing(),
        "backward_ms": _make_timing(),
        "total_ms": _make_timing(),
        "forward_mlups": 100.0,
        "backward_mlups": 200.0,
        "total_mlups": 300.0,
        "backward_forward_ratio": 2.0,
        "samples_ms": {"forward": [0.9, 1.0, 1.1], "backward": [1.9, 2.0, 2.1], "total": [2.8, 3.0, 3.2]},
        "control": None,
    }

def _make_correctness(wid):
    return {
        "workload_id": wid,
        "reference_id": None,
        "rate_key": "s_e",
        "forward_relative_max_error": 1e-8,
        "forward_tolerance": 1e-12,
        "forward_pass": True,
        "negative_control_relative_difference": 1e-11,
        "negative_control_tolerance": 1e-10,
        "negative_control_pass": True,
        "directions": [
            {"direction": "tau", "ad": 0.5, "fd": 0.5000001, "relative_error": 2e-7, "step": 1e-6, "tolerance": 1e-6, "pass": True},
            {"direction": "rate", "ad": 0.6, "fd": 0.6000002, "relative_error": 3e-7, "step": 1e-6, "tolerance": 1e-6, "pass": True},
        ],
    }

def make_valid_report():
    wids = ["eager_mrt_periodic", "eager_mrt_soft", "eager_cumulant_periodic", "eager_cumulant_soft",
            "gemm_mrt_periodic", "gemm_mrt_soft", "gemm_cumulant_periodic", "gemm_cumulant_soft"]
    impls = ["eager", "eager", "eager", "eager", "gemm", "gemm", "gemm", "gemm"]
    colls = ["mrt", "mrt", "cumulant", "cumulant", "mrt", "mrt", "cumulant", "cumulant"]
    geos = ["periodic", "soft", "periodic", "soft", "periodic", "soft", "periodic", "soft"]
    return {
        "schema_version": "tensorlbm.adapp.t13.mrt_cumulant_micro.v1",
        "kind": "differentiable_d3q19_collision_micro",
        "created_utc": "2026-12-30T00:00:00+00:00",
        "git_sha": "a" * 40,
        "config": {
            "grid": 10, "repeats": 5, "warmup": 2, "seed": 42, "threads": 4,
            "dtype": "float64", "tau": 0.9,
            "rate_values": {"mrt": 1.19, "cumulant": 1.1},
            "fd_step": 1e-6, "fd_tolerance": 1e-6, "forward_tolerance": 1e-12,
            "negative_control_tolerance": 1e-10, "max_duration_s": 10.0, "max_regression_ratio": 1.35,
        },
        "environment": {"machine_class": "x86-64", "device": "cpu", "dtype": "float64", "torch": "2.0", "python": "3.11"},
        "summary": {
            "workload_count": 8, "gemm_workload_count": 4, "duration_s": 5.0,
            "duration_within_budget": True, "all_correctness_passed": True,
            "max_forward_relative_error": 1e-8, "max_directional_fd_relative_error": 3e-7,
            "min_negative_control_relative_difference": 1e-11, "all_gates_passed": True,
        },
        "workloads": [_make_workload(w, i, c, g) for w, i, c, g in zip(wids, impls, colls, geos)],
        "correctness": [_make_correctness(w) for w in wids],
        "regression": None,
    }

VALID_REPORT = make_valid_report()

# ---------------------------------------------------------------------------
# Schema validation tests
# ---------------------------------------------------------------------------

class TestSchemaValidation:
    @patch("theme_adapp_1230_0808_36_baseline_manager.jsonschema")
    def test_valid_report_passes_jsonschema(self, mock_js):
        mock_js.validate.side_effect = None
        mgr.validate_report(VALID_REPORT)
        mock_js.validate.assert_called_once()

    def test_valid_report_passes_basic(self):
        with patch.object(mgr, "HAS_JSONSCHEMA", False):
            mgr._basic_validate(VALID_REPORT)

    def test_missing_keys_raises(self):
        bad = copy.deepcopy(VALID_REPORT)
        bad.pop("workloads")
        with patch.object(mgr, "HAS_JSONSCHEMA", False):
            with pytest.raises(ValueError, match="missing"):
                mgr._basic_validate(bad)

    def test_extra_keys_raises(self):
        bad = copy.deepcopy(VALID_REPORT)
        bad["extra_field"] = "oops"
        with patch.object(mgr, "HAS_JSONSCHEMA", False):
            with pytest.raises(ValueError, match="extra"):
                mgr._basic_validate(bad)

    def test_wrong_schema_version_raises(self):
        bad = copy.deepcopy(VALID_REPORT)
        bad["schema_version"] = "wrong.v2"
        with patch.object(mgr, "HAS_JSONSCHEMA", False):
            with pytest.raises(ValueError, match="unexpected schema_version"):
                mgr._basic_validate(bad)

    def test_wrong_kind_raises(self):
        bad = copy.deepcopy(VALID_REPORT)
        bad["kind"] = "wrong_kind"
        with patch.object(mgr, "HAS_JSONSCHEMA", False):
            with pytest.raises(ValueError, match="unexpected kind"):
                mgr._basic_validate(bad)

    def test_invalid_git_sha_raises(self):
        bad = copy.deepcopy(VALID_REPORT)
        bad["git_sha"] = "short"
        with patch.object(mgr, "HAS_JSONSCHEMA", False):
            with pytest.raises(ValueError, match="git_sha must be"):
                mgr._basic_validate(bad)

    def test_null_git_sha_ok(self):
        bad = copy.deepcopy(VALID_REPORT)
        bad["git_sha"] = None
        with patch.object(mgr, "HAS_JSONSCHEMA", False):
            mgr._basic_validate(bad)

    def test_wrong_workloads_count_raises(self):
        bad = copy.deepcopy(VALID_REPORT)
        bad["workloads"] = []
        with patch.object(mgr, "HAS_JSONSCHEMA", False):
            with pytest.raises(ValueError, match="workloads must have exactly 8"):
                mgr._basic_validate(bad)

    def test_wrong_correctness_count_raises(self):
        bad = copy.deepcopy(VALID_REPORT)
        bad["correctness"] = []
        with patch.object(mgr, "HAS_JSONSCHEMA", False):
            with pytest.raises(ValueError, match="correctness must have exactly 8"):
                mgr._basic_validate(bad)

    def test_empty_created_utc_raises(self):
        bad = copy.deepcopy(VALID_REPORT)
        bad["created_utc"] = ""
        with patch.object(mgr, "HAS_JSONSCHEMA", False):
            with pytest.raises(ValueError, match="created_utc must be"):
                mgr._basic_validate(bad)

# ---------------------------------------------------------------------------
# BaselineStore tests
# ---------------------------------------------------------------------------

class TestBaselineStore:
    def test_create_empty_store(self, tmp_path):
        store = mgr.BaselineStore(tmp_path / "baselines.json")
        assert store.list_keys() == []

    def test_add_and_get(self, tmp_path):
        store = mgr.BaselineStore(tmp_path / "baselines.json")
        sha = store.add("test_key", VALID_REPORT, {"note": "v1"})
        assert isinstance(sha, str) and len(sha) == 64
        retrieved = store.get("test_key")
        assert retrieved is not None
        assert retrieved["schema_version"] == VALID_REPORT["schema_version"]

    def test_get_missing_key_returns_none(self, tmp_path):
        store = mgr.BaselineStore(tmp_path / "baselines.json")
        assert store.get("nonexistent") is None

    def test_list_keys(self, tmp_path):
        store = mgr.BaselineStore(tmp_path / "baselines.json")
        store.add("b_key", VALID_REPORT)
        store.add("a_key", VALID_REPORT)
        assert store.list_keys() == ["a_key", "b_key"]

    def test_delete(self, tmp_path):
        store = mgr.BaselineStore(tmp_path / "baselines.json")
        store.add("del_key", VALID_REPORT)
        assert store.delete("del_key") is True
        assert store.get("del_key") is None

    def test_delete_missing_returns_false(self, tmp_path):
        store = mgr.BaselineStore(tmp_path / "baselines.json")
        assert store.delete("nope") is False

    def test_persistence(self, tmp_path):
        path = tmp_path / "baselines.json"
        store1 = mgr.BaselineStore(path)
        store1.add("persist_key", VALID_REPORT)
        store2 = mgr.BaselineStore(path)
        assert store2.get("persist_key") is not None

    def test_invalid_report_raises_on_add(self, tmp_path):
        store = mgr.BaselineStore(tmp_path / "baselines.json")
        bad = copy.deepcopy(VALID_REPORT)
        bad["workloads"] = []
        with pytest.raises((ValueError, Exception)):  # jsonschema raises ValidationError
            store.add("bad_key", bad)

# ---------------------------------------------------------------------------
# compare_reports tests
# ---------------------------------------------------------------------------

class TestCompareReports:
    def test_compatible_no_regression(self):
        result = mgr.compare_reports(VALID_REPORT, VALID_REPORT, max_ratio=1.35)
        assert result["compatible"] is True
        assert result["passed"] is True
        assert result["reason"] is None
        for row in result["rows"]:
            assert row["ratio"] == 1.0
            assert row["passed"] is True

    def test_incompatible_config(self):
        bad = copy.deepcopy(VALID_REPORT)
        bad["config"] = {"Re": 200}
        result = mgr.compare_reports(bad, VALID_REPORT)
        assert result["compatible"] is False
        assert result["passed"] is False
        assert result["reason"] is not None

    def test_incompatible_environment(self):
        bad = copy.deepcopy(VALID_REPORT)
        bad["environment"] = {"machine_class": "arm64"}
        result = mgr.compare_reports(bad, VALID_REPORT)
        assert result["compatible"] is False

    def test_regression_detected(self):
        slow = copy.deepcopy(VALID_REPORT)
        for w in slow["workloads"]:
            for phase in ("forward", "backward", "total"):
                w[f"{phase}_ms"]["median_ms"] *= 2.0
        result = mgr.compare_reports(slow, VALID_REPORT, max_ratio=1.35)
        assert result["passed"] is False
        for row in result["rows"]:
            assert row["ratio"] == 2.0
            assert row["passed"] is False

    def test_within_tolerance_passes(self):
        slow = copy.deepcopy(VALID_REPORT)
        for w in slow["workloads"]:
            for phase in ("forward", "backward", "total"):
                w[f"{phase}_ms"]["median_ms"] *= 1.2
        result = mgr.compare_reports(slow, VALID_REPORT, max_ratio=1.35)
        assert result["passed"] is True

    def test_zero_baseline_ratio_inf(self):
        zero = copy.deepcopy(VALID_REPORT)
        zero["workloads"][0]["forward_ms"]["median_ms"] = 1e-9
        result = mgr.compare_reports(VALID_REPORT, zero)
        assert result["rows"][0]["ratio"] > 1e8
        assert result["rows"][0]["passed"] is False

    def test_rows_count(self):
        result = mgr.compare_reports(VALID_REPORT, VALID_REPORT)
        assert len(result["rows"]) == 24

# ---------------------------------------------------------------------------
# CLI tests
# ---------------------------------------------------------------------------

class TestCLI:
    def test_cmd_add(self, tmp_path, capsys):
        report_path = tmp_path / "report.json"
        report_path.write_text(json.dumps(VALID_REPORT))
        store_path = tmp_path / "store.json"
        args = argparse.Namespace(
            report=str(report_path), key="cli_test", store=store_path, metadata=None,
        )
        rc = mgr.cmd_add(args)
        assert rc == 0
        store = mgr.BaselineStore(store_path)
        assert store.get("cli_test") is not None

    def test_cmd_get_not_found(self, tmp_path, capsys):
        store_path = tmp_path / "store.json"
        args = argparse.Namespace(key="nope", store=store_path)
        rc = mgr.cmd_get(args)
        assert rc == 1

    def test_cmd_list(self, tmp_path, capsys):
        store_path = tmp_path / "store.json"
        mgr.BaselineStore(store_path).add("list_key", VALID_REPORT)
        args = argparse.Namespace(store=store_path)
        rc = mgr.cmd_list(args)
        assert rc == 0
        output = json.loads(capsys.readouterr().out)
        assert "list_key" in output["keys"]

    def test_cmd_delete(self, tmp_path, capsys):
        store_path = tmp_path / "store.json"
        mgr.BaselineStore(store_path).add("del_cli", VALID_REPORT)
        args = argparse.Namespace(key="del_cli", store=store_path)
        rc = mgr.cmd_delete(args)
        assert rc == 0
        assert mgr.BaselineStore(store_path).get("del_cli") is None

    def test_cmd_compare_regression(self, tmp_path, capsys):
        store_path = tmp_path / "store.json"
        mgr.BaselineStore(store_path).add("base", VALID_REPORT)
        slow = copy.deepcopy(VALID_REPORT)
        for w in slow["workloads"]:
            for phase in ("forward", "backward", "total"):
                w[f"{phase}_ms"]["median_ms"] *= 2.0
        cand_path = tmp_path / "cand.json"
        cand_path.write_text(json.dumps(slow))
        args = argparse.Namespace(
            report=str(cand_path), baseline="base", max_ratio=1.35, store=store_path,
        )
        rc = mgr.cmd_compare(args)
        assert rc == 1

    def test_cmd_compare_not_found_baseline(self, tmp_path, capsys):
        store_path = tmp_path / "store.json"
        cand_path = tmp_path / "cand.json"
        cand_path.write_text(json.dumps(VALID_REPORT))
        args = argparse.Namespace(
            report=str(cand_path), baseline="nope", max_ratio=1.35, store=store_path,
        )
        rc = mgr.cmd_compare(args)
        assert rc == 2

# ---------------------------------------------------------------------------
# Canonical hash tests
# ---------------------------------------------------------------------------

class TestCanonicalHash:
    def test_deterministic(self):
        h1 = mgr._canonical_sha256(VALID_REPORT)
        h2 = mgr._canonical_sha256(VALID_REPORT)
        assert h1 == h2

    def test_different_input_different_hash(self):
        h1 = mgr._canonical_sha256(VALID_REPORT)
        h2 = mgr._canonical_sha256({"a": 1})
        assert h1 != h2

    def test_sort_keys_matters(self):
        d1 = {"b": 2, "a": 1}
        d2 = {"a": 1, "b": 2}
        assert mgr._canonical_sha256(d1) == mgr._canonical_sha256(d2)
