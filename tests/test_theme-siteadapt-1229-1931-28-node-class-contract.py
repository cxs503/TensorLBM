"""Contract and mutation tests for the three-implementation node-class audit."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "theme_siteadapt_1229_1931_28_node_class_contract",
    ROOT / "tools/theme-siteadapt-1229-1931-28-node-class-contract.py",
)
assert SPEC is not None and SPEC.loader is not None
audit = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = audit
SPEC.loader.exec_module(audit)


@pytest.fixture(scope="module")
def tools():
    return audit.load_tools()


@pytest.mark.parametrize("name,text,expected", audit.fixed_cases())
def test_fixed_case_matches_predeclared_status(tools, name, text, expected):
    result = audit.audit_case(name, text, tools, expected=expected)
    assert result["status"] == expected
    assert result["expectation_met"] is True


def test_real_proc_meminfo_is_checked_end_to_end(tools):
    text = Path("/proc/meminfo").read_text(encoding="utf-8", errors="replace")
    result = audit.audit_case("real_proc_meminfo", text, tools, "PASS", inject=False)
    assert result["status"] == "PASS"
    assert result["canonical_class"] in {"fast", "slow", "other"}
    assert all(result["tools"][tool]["status"] == "PASS" for tool in audit.TOOL_ORDER)


def test_mutation_suite_rejects_every_case_without_crash(tools):
    results = audit.run_mutation_suite(tools)
    assert len(results) == 31
    assert all(item["rejected"] for item in results)
    assert all(not item["crashed"] for item in results)
    assert all(item["status"] != "PASS" for item in results)


@pytest.mark.parametrize(
    "text",
    [
        "",
        "MemFree: 1000 kB\n",
        "MemTotal: 0 kB\n",
        "MemTotal: -1 kB\n",
        "MemTotal: 1.5 kB\n",
        "MemTotal: +525000000 kB\n",
        "MemTotal: 525000000\n",
        "MemTotal: 525000000 KB\n",
        "MemTotal: 525000000 kB extra\n",
        "MemTotal: 525000000 kB\nMemTotal: 592000000 kB\n",
    ],
)
def test_strict_parser_rejects_invalid_meminfo(text):
    with pytest.raises(audit.ContractError):
        audit.parse_meminfo_strict(text)


@pytest.mark.parametrize(
    "text,expected",
    [
        ("MemTotal: 525000000 kB\n", 525_000_000),
        ("  MemTotal:\t592000000\tkB  \n", 592_000_000),
        ("MemTotal: 500000000 kB\r\n", 500_000_000),
    ],
)
def test_strict_parser_accepts_valid_meminfo(text, expected):
    assert audit.parse_meminfo_strict(text).value_kb == expected


@pytest.mark.parametrize(
    "total,expected",
    [
        (audit.SLOW_MIN_KB, "slow"),
        (audit.SLOW_MIN_KB - 1, "fast"),
        (audit.FAST_MIN_KB, "fast"),
        (audit.FAST_MIN_KB - 1, "other"),
    ],
)
def test_canonical_boundaries(total, expected):
    assert audit.canonical_class(total) == expected


def test_validate_record_handles_non_object_without_crash():
    verdict = audit.validate_record("siteadapt", ["not", "an", "object"], 525_000_000)
    assert verdict["status"] == "FAIL"
    assert "record must be a JSON object" in verdict["errors"]


def test_validate_record_rejects_bool_as_integer(tools):
    baseline = audit._baseline_records(tools)["siteadapt"]
    baseline["mem_total_kb"] = True
    verdict = audit.validate_record("siteadapt", baseline, 525_000_000)
    assert verdict["status"] == "FAIL"
    assert any("not bool/float/null" in item for item in verdict["errors"])


def test_validate_record_rejects_extra_key(tools):
    baseline = audit._baseline_records(tools)["t05"]
    baseline["unexpected"] = 1
    verdict = audit.validate_record("t05", baseline, 525_000_000)
    assert verdict["status"] == "FAIL"
    assert any("unexpected keys" in item for item in verdict["errors"])


def test_validate_record_rejects_nan(tools):
    baseline = audit._baseline_records(tools)["theme"]
    baseline["mem_total_gb"] = float("nan")
    verdict = audit.validate_record("theme", baseline, 525_000_000)
    assert verdict["status"] == "FAIL"
    assert any("finite number" in item for item in verdict["errors"])


def test_legacy_low_memory_record_is_not_pass(tools):
    result = audit.audit_case("low", audit._mem(256_000_000), tools)
    assert result["status"] == "DIVERGENT"
    assert result["tools"]["siteadapt"]["status"] == "DIVERGENT"
    assert result["tools"]["theme"]["status"] == "DIVERGENT"
    assert result["tools"]["t05"]["status"] == "PASS"
    assert result["tools"]["siteadapt"]["warnings"]
    assert result["tools"]["theme"]["warnings"]


def test_threshold_disagreement_is_reproduced(tools):
    result = audit.audit_case("mid", audit._mem(560_000_000), tools)
    assert result["status"] == "DIVERGENT"
    assert result["tools"]["siteadapt"]["record"]["node_class"] == "slow"
    assert result["tools"]["t05"]["record"]["node_class"] == "fast"
    assert result["tools"]["theme"]["record"]["node_class"] == "fast_batch"


def test_source_identity_hashes_real_files():
    identity = audit.source_identity()
    assert identity["commit"] is not None
    for tool, path in audit.SOURCE_PATHS.items():
        assert identity["files"][tool]["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()


def test_build_evidence_summary_is_machine_checkable():
    evidence = audit.build_evidence()
    summary = evidence["summary"]
    assert summary["cases_total"] == 24
    assert summary["case_status_counts"] == {
        "PASS": 8,
        "DIVERGENT": 6,
        "LOSSY": 0,
        "FAIL": 10,
    }
    assert summary["mutations_total"] == 31
    assert summary["mutations_rejected"] == 31
    assert summary["mutations_crashed"] == 0
    assert summary["all_expectations_met"] is True
    assert summary["all_mutations_rejected_without_crash"] is True
    json.dumps(evidence, allow_nan=False)


def test_markdown_report_contains_computed_counts():
    evidence = audit.build_evidence()
    text = audit.render_markdown(evidence)
    assert "6 divergent and 10 invalid fixed cases" in text
    assert "31/31" in text
    assert "crashes: 0" in text
    assert "Independent review is pending" in text
