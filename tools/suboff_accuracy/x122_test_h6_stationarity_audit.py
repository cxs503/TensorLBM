"""Tests for the X122 H6 statistical-convergence contract audit."""

from __future__ import annotations

import copy
import json
import math
import re
from pathlib import Path

import pytest

from tools.suboff_accuracy import h6_analysis
from tools.suboff_accuracy import x122_h6_stationarity_audit as x122

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def report() -> dict:
    return x122.build_report(ROOT)


def test_scope_has_no_solver_or_remote_work(report: dict) -> None:
    assert report["scope"] == {
        "target": "H6",
        "solver_steps": 0,
        "remote_jobs": 0,
        "gpu_jobs": 0,
        "node_hours": 0.0,
        "physical_C_T_accuracy_claim": False,
    }


def test_all_fifteen_h6_rows_are_reproduced(report: dict) -> None:
    assert report["h6_replay"]["json_row_count"] == 15
    assert len(report["h6_replay"]["rows"]) == 15
    assert report["summary"]["h6_rows_reproduced"] == 15


def test_h6_replay_is_exact_to_declared_tolerance(report: dict) -> None:
    assert report["h6_replay"]["max_abs_diff"] == 0.0
    assert report["h6_replay"]["max_rel_diff"] == 0.0
    assert report["summary"]["max_rel_diff"] <= 1.0e-12


def test_h6_markdown_omits_two_duplicate_keys(report: dict) -> None:
    assert report["h6_replay"]["markdown_table_row_count"] == 13
    groups = report["h6_replay"]["duplicate_groups"]
    flattened = {tuple(group["keys"]) for group in groups}
    assert ("ftt1_w20", "ftt2_w10") in flattened
    assert ("ftt1_w40", "ftt2_w20") in flattened


@pytest.mark.parametrize("run_id", ["S0-A1-G0", "S0-A1", "S0-A3", "S0-A5"])
def test_each_h6_ftt_is_exactly_half_protocol(report: dict, run_id: str) -> None:
    row = next(item for item in report["flow_through"] if item["run_id"] == run_id)
    assert row["ratio_h6_to_protocol"] == 0.5
    assert row["protocol_ftt_steps"] == 2.0 * row["h6_ftt_steps"]


def test_flow_through_totals_match_domain_definition(report: dict) -> None:
    expected = {
        "S0-A1-G0": (2.4, 1.2),
        "S0-A1": (1.8, 0.9),
        "S0-A3": (1.8, 0.9),
        "S0-A5": (1.8, 0.9),
    }
    for row in report["flow_through"]:
        h6_total, protocol_total = expected[row["run_id"]]
        assert row["h6_total_ftt"] == pytest.approx(h6_total, rel=0.0, abs=1.0e-15)
        assert row["protocol_total_ftt"] == pytest.approx(protocol_total, rel=0.0, abs=1.0e-15)


def test_all_real_protocol_ci95_are_unavailable(report: dict) -> None:
    assert len(report["protocol_replay"]) == 4
    assert all(row["ci95_pct"] is None for row in report["protocol_replay"])
    assert all(row["n_complete_ftt_blocks"] == 0 for row in report["protocol_replay"])
    assert report["summary"]["protocol_ci_null_count"] == 4


def test_h6_reports_finite_nonprotocol_ci_for_every_row(report: dict) -> None:
    assert report["summary"]["h6_finite_ci95_row_count"] == 15
    assert all(math.isfinite(row["archived_ci95_pct"]) for row in report["h6_replay"]["rows"])


def test_real_not_stationary_conclusion_is_preserved(report: dict) -> None:
    assert report["summary"]["real_not_stationary_conclusion_preserved"] is True
    assert all(not row["stationary"] for row in report["protocol_replay"])
    assert all(not row["archived_stationary"] for row in report["h6_replay"]["rows"])


def test_three_synthetic_false_passes_are_reproduced(report: dict) -> None:
    rows = report["synthetic_counterexamples"]
    assert len(rows) == 3
    assert all(row["false_pass"] for row in rows)
    assert report["summary"]["synthetic_false_pass_count"] == 3


@pytest.mark.parametrize(
    "name", ["constant_zero_warmup", "low_noise_zero_warmup", "periodic_zero_warmup"]
)
def test_each_synthetic_false_pass_has_protocol_reasons(report: dict, name: str) -> None:
    row = next(item for item in report["synthetic_counterexamples"] if item["name"] == name)
    assert row["h6_any_stationary"] is True
    assert row["h6_stationary_keys"] == ["ftt1_w10", "ftt1_w20", "ftt1_w40"]
    assert row["protocol_stationary"] is False
    assert "warmup_lt_2_ftt" in row["protocol_reasons"]
    assert "fewer_than_8_complete_ftt_blocks" in row["protocol_reasons"]


def test_protocol_positive_control_passes(report: dict) -> None:
    positive = report["positive_control"]
    assert positive["stationary"] is True
    assert positive["n_complete_ftt_blocks"] == 28
    assert positive["ci95_pct"] < 1.0
    assert positive["reasons"] == []


def test_protocol_full_window_trend_is_not_half_window() -> None:
    values = [1.0] * 8 + [1.0 + 0.01 * index for index in range(8)]
    full = x122._full_window_trend_pct(values)
    half = x122._full_window_trend_pct(values) / 2.0
    assert full == pytest.approx(2.0 * half, rel=1.0e-14)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"total_steps": True, "warmup_steps": 0, "domain_length_lu": 80.0, "lattice_speed": 0.06},
        {"total_steps": 0, "warmup_steps": 0, "domain_length_lu": 80.0, "lattice_speed": 0.06},
        {"total_steps": 4, "warmup_steps": -1, "domain_length_lu": 80.0, "lattice_speed": 0.06},
        {"total_steps": 4, "warmup_steps": 4, "domain_length_lu": 80.0, "lattice_speed": 0.06},
        {"total_steps": 4, "warmup_steps": 0, "domain_length_lu": True, "lattice_speed": 0.06},
        {"total_steps": 4, "warmup_steps": 0, "domain_length_lu": 80.0, "lattice_speed": True},
        {"total_steps": 4, "warmup_steps": 0, "domain_length_lu": 0.0, "lattice_speed": 0.06},
        {"total_steps": 4, "warmup_steps": 0, "domain_length_lu": 80.0, "lattice_speed": -0.06},
        {"total_steps": 4, "warmup_steps": 0, "domain_length_lu": math.nan, "lattice_speed": 0.06},
        {"total_steps": 4, "warmup_steps": 0, "domain_length_lu": 80.0, "lattice_speed": math.inf},
    ],
)
def test_protocol_rejects_invalid_controls(kwargs: dict) -> None:
    with pytest.raises(ValueError):
        x122.protocol_assess([1.0, 1.0, 1.0, 1.0], **kwargs)


@pytest.mark.parametrize(
    "values",
    [
        [1.0, True, 1.0, 1.0],
        [1.0, "1.0", 1.0, 1.0],
        [1.0, math.nan, 1.0, 1.0],
        [1.0, math.inf, 1.0, 1.0],
        [1.0, 1.0],
        [1.0, 1.0, 1.0, 1.0, 1.0],
    ],
)
def test_protocol_rejects_invalid_series(values: list) -> None:
    with pytest.raises(ValueError):
        x122.protocol_assess(
            values,
            total_steps=4,
            warmup_steps=0,
            domain_length_lu=80.0,
            lattice_speed=0.06,
        )


def test_h6_cleanroom_replay_matches_h6_implementation() -> None:
    run = x122._load_run(ROOT, ROOT / "benchmarks/LBM-SUBOFF-BENCH/solver_runs/S0-A1-G0.json")
    clean = x122.h6_analyze(
        run["values"],
        hull_length_lu=float(run["meta"]["hull_length_lu"]),
        lattice_speed=float(run["config"]["lattice_speed"]),
    )
    production = h6_analysis.analyze_ct_series(
        run["values"],
        len(run["values"]),
        float(run["meta"]["hull_length_lu"]),
        float(run["config"]["lattice_speed"]),
        float(run["meta"]["wsa_m2"]),
        float(run["meta"]["rho_kg_m3"]),
        float(run["meta"]["anchor_speed_mps"]),
    )
    assert set(clean) == set(production)
    for key in clean:
        assert clean[key]["mean_ct"] == pytest.approx(production[key]["mean_ct"], rel=0.0, abs=1.0e-15)
        assert clean[key]["ci95_pct"] == pytest.approx(production[key]["ci95_pct"], rel=0.0, abs=1.0e-12)
        assert clean[key]["stationary"] == production[key]["stationary"]


def test_numeric_h6_mutation_is_detected() -> None:
    expected = {
        "flow_through_time_mult": 1,
        "window_fraction": 0.2,
        "window_steps": 100,
        "n_blocks": 10,
        "mean_ct": 0.003142,
        "ci95_lo": 0.003,
        "ci95_hi": 0.0032,
        "ci95_pct": 6.0,
        "half_test": {
            "mean_half1": 0.003,
            "mean_half2": 0.0032,
            "abs_diff": 0.0002,
            "rel_diff_pct": 6.0,
            "trend_over_window": 0.0,
            "trend_pct": 0.0,
        },
        "stationary": False,
    }
    actual = copy.deepcopy(expected)
    actual["mean_ct"] += 1.0e-6
    result = x122.compare_h6_rows(expected, actual)
    assert result["max_rel_diff"] > 1.0e-4


def test_boolean_h6_mutation_is_detected() -> None:
    row = {
        "flow_through_time_mult": 1,
        "window_fraction": 0.2,
        "window_steps": 100,
        "n_blocks": 10,
        "mean_ct": 0.003142,
        "ci95_lo": 0.003,
        "ci95_hi": 0.0032,
        "ci95_pct": 6.0,
        "half_test": {
            "mean_half1": 0.003,
            "mean_half2": 0.0032,
            "abs_diff": 0.0002,
            "rel_diff_pct": 6.0,
            "trend_over_window": 0.0,
            "trend_pct": 0.0,
        },
        "stationary": False,
    }
    mutated = copy.deepcopy(row)
    mutated["stationary"] = True
    with pytest.raises(ValueError):
        x122.compare_h6_rows(row, mutated)


def test_h6_key_mutation_is_detected() -> None:
    row = {
        "flow_through_time_mult": 1,
        "window_fraction": 0.2,
        "window_steps": 100,
        "n_blocks": 10,
        "mean_ct": 0.003142,
        "ci95_lo": 0.003,
        "ci95_hi": 0.0032,
        "ci95_pct": 6.0,
        "half_test": {
            "mean_half1": 0.003,
            "mean_half2": 0.0032,
            "abs_diff": 0.0002,
            "rel_diff_pct": 6.0,
            "trend_over_window": 0.0,
            "trend_pct": 0.0,
        },
        "stationary": False,
    }
    with pytest.raises(ValueError):
        x122.compare_h6_rows({"ftt1_w20": row}, {"ftt1_w10": row})


def test_findings_are_severity_ranked_and_blocking(report: dict) -> None:
    findings = report["findings"]
    assert [row["id"] for row in findings] == [f"X122-F{index}" for index in range(1, 9)]
    assert sum(row["blocking"] for row in findings) == 3
    assert {row["severity"] for row in findings[:3]} == {"high"}
    assert report["summary"]["blocking_finding_count"] == 3


def test_report_code_protocol_inconsistencies_are_bound(report: dict) -> None:
    by_id = {row["id"]: row for row in report["findings"]}
    assert "10%" in by_id["X122-F4"]["impact"]
    assert ">=5 FTT" in by_id["X122-F5"]["impact"]
    assert "Nearly 100%" not in by_id["X122-F6"]["impact"]
    for finding in report["findings"]:
        assert finding["evidence"]
        for evidence in finding["evidence"]:
            assert evidence["path"] in {
                x122.H6_SCRIPT_REL,
                x122.H6_JSON_REL,
                x122.H6_MD_REL,
                x122.X49_REL,
                x122.X59_REL,
            }


def test_governance_finding_does_not_copy_absolute_path(report: dict) -> None:
    finding = next(row for row in report["findings"] if row["id"] == "X122-F8")
    assert finding["evidence"][0]["category"] == "absolute_workspace_path"
    assert "line" in finding["evidence"][0]
    assert "/root/" not in json.dumps(finding, ensure_ascii=False)


def test_inputs_are_hash_bound(report: dict) -> None:
    assert len(report["inputs"]) == 9
    for row in report["inputs"]:
        assert re.fullmatch(r"[0-9a-f]{64}", row["sha256"])
        assert not row["path"].startswith("/")


def test_report_has_no_absolute_paths_or_mission_identifiers(report: dict) -> None:
    encoded = json.dumps(report, ensure_ascii=False)
    assert "/root/" not in encoded
    assert str(ROOT) not in encoded
    assert re.search(r"(?<![A-Za-z0-9_])(?:m|cj)\d+(?![A-Za-z0-9_])", encoded) is None


def test_markdown_binds_key_numbers_and_limits(report: dict) -> None:
    text = x122.render_markdown(report)
    assert "15/15" in text
    assert "0.000e+00" in text
    assert "0.500" in text
    assert "unavailable" in text
    assert "No solver step" in text
    assert "待独立复核" in text
    assert "/root/" not in text


def test_build_outputs_are_deterministic(tmp_path: Path) -> None:
    json_path = tmp_path / "evidence.json"
    md_path = tmp_path / "evidence.md"
    first = x122.write_outputs(ROOT, json_path, md_path)
    first_json = json_path.read_bytes()
    first_md = md_path.read_bytes()
    second = x122.write_outputs(ROOT, json_path, md_path)
    assert first == second
    assert json_path.read_bytes() == first_json
    assert md_path.read_bytes() == first_md


def test_check_reproduces_real_evidence_and_fails_closed() -> None:
    assert x122.main(["--repo-root", str(ROOT), "--check"]) == 1


def test_check_rejects_evidence_mismatch(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    saved = json.loads((ROOT / x122.DEFAULT_JSON_REL).read_text(encoding="utf-8"))
    saved["summary"]["gate_pass"] = True
    json_path = tmp_path / "evidence.json"
    md_path = tmp_path / "evidence.md"
    json_path.write_text(json.dumps(saved), encoding="utf-8")
    md_path.write_text((ROOT / x122.DEFAULT_MD_REL).read_text(encoding="utf-8"), encoding="utf-8")
    assert x122.main(["--repo-root", str(ROOT), "--out", str(json_path), "--md", str(md_path), "--check"]) == 2
    payload = json.loads(capsys.readouterr().out)
    assert payload["reason"] == "evidence_mismatch"


def test_summary_supports_audit_hypothesis_but_not_h6_gate(report: dict) -> None:
    summary = report["summary"]
    assert summary["audit_hypothesis_supported"] is True
    assert summary["gate_pass"] is False
    assert summary["contract_finding_count"] == 8
