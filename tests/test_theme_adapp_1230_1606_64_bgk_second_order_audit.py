"""Regression tests for the independent BGK GEMM second-order evidence audit."""

from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
TOOL = ROOT / "tools" / "theme-adapp-1230-1606-64_bgk_second_order_audit.py"
ORIGINAL = ROOT / "examples" / "theme_adapp_1230_1529_46_bgk_gemm_second_order.py"
EVIDENCE = ROOT / "docs" / "theme-adapp-1230-1529-46" / "results.json"
REPORT = ROOT / "docs" / "theme-adapp-1230-1529-46" / "report.md"

SPEC = importlib.util.spec_from_file_location("bgk_second_order_audit", TOOL)
assert SPEC is not None and SPEC.loader is not None
audit = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(audit)


@pytest.fixture(scope="module")
def payload() -> dict:
    return audit.load_evidence(EVIDENCE)


@pytest.fixture(scope="module")
def validation(payload: dict) -> dict:
    return audit.validate_payload(payload)


def test_canonical_json_is_accepted_and_metrics_recompute_exactly(
    payload: dict, validation: dict
) -> None:
    assert validation["status"] == "ok"
    assert validation["max_abs_metric_diff"] == 0.0
    assert validation["summary"]["main_combinations"] == 6
    assert validation["summary"]["supplemental_passed"] == 2
    assert validation["summary"]["all_passed"] is True
    assert len(validation["main"]["rows"]) == 6
    assert len(validation["supplemental"]["rows"]) == 2


def test_provenance_is_bound_to_current_harness_and_sources(validation: dict) -> None:
    provenance = validation["provenance"]
    assert provenance["harness_sha256"] == audit._sha256(audit.ORIGINAL_HARNESS)
    assert provenance["device"] == "cpu"
    assert provenance["dtype"] == "float64"
    assert set(provenance["source_sha256"]) == set(audit.SOURCE_PATHS)
    for name, path in audit.SOURCE_PATHS.items():
        assert provenance["source_sha256"][name] == audit._sha256(path)


def test_original_harness_reproduces_the_canonical_record(payload: dict) -> None:
    original_spec = importlib.util.spec_from_file_location("original_bgk_second_order", ORIGINAL)
    assert original_spec is not None and original_spec.loader is not None
    original = importlib.util.module_from_spec(original_spec)
    original_spec.loader.exec_module(original)
    assert original.run_example() == payload


@pytest.mark.parametrize("name,description,mutator", audit.MUTATIONS, ids=[row[0] for row in audit.MUTATIONS])
def test_predeclared_mutation_bypasses_legacy_gate_but_not_strict_gate(
    payload: dict, name: str, description: str, mutator
) -> None:
    assert description
    mutated = copy.deepcopy(payload)
    mutator(mutated)
    assert audit.legacy_accept(mutated) is True
    with pytest.raises(audit.EvidenceError):
        audit.validate_payload(mutated)


@pytest.mark.parametrize("name,description,mutator", audit.CONTROLS, ids=[row[0] for row in audit.CONTROLS])
def test_legal_control_is_accepted(payload: dict, name: str, description: str, mutator) -> None:
    assert description
    mutated = copy.deepcopy(payload)
    mutator(mutated)
    assert audit.validate_payload(mutated)["status"] == "ok"


def test_mutation_catalogue_is_complete(payload: dict) -> None:
    report = audit.run_mutations(payload)
    assert report["total"] == 16
    assert report["legacy_accepted"] == 16
    assert report["strict_rejected"] == 16
    assert report["strict_accepted"] == 0


def test_control_catalogue_is_complete(payload: dict) -> None:
    report = audit.run_controls(payload)
    assert report["total"] == 4
    assert report["accepted"] == 4


def test_original_report_has_two_row_count_mismatches(payload: dict) -> None:
    report = audit.audit_report(REPORT.read_text(encoding="utf-8"), payload)
    assert report["reported_main_rows"] == 12
    assert report["expected_main_rows"] == 6
    assert report["reported_supplemental_rows"] == 4
    assert report["expected_supplemental_rows"] == 2
    assert sum(
        problem["kind"] in ("main_row_count", "supplemental_row_count")
        for problem in report["problems"]
    ) == 2
    assert report["ok"] is False


def test_original_report_duplicates_keys_with_conflicting_values(payload: dict) -> None:
    report = audit.audit_report(REPORT.read_text(encoding="utf-8"), payload)
    assert set(report["duplicate_main_keys"]) == {
        "periodic/split",
        "periodic/packed",
        "soft-band/split",
        "soft-band/packed",
        "boundaries/split",
        "boundaries/packed",
    }
    assert report["duplicate_supplemental_forms"] == {"split": 2, "packed": 2}
    assert report["value_mismatches"]


def _corrected_report(payload: dict) -> str:
    lines = [
        "| Scope | 形式 | 前向相对差 | 一阶梯度相对差 | HVP/eager 相对差 | HVP/FD 相对差 | split/packed HVP 相对差 | 判定 |",
        "|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for row in payload["rows"]:
        lines.append(
            f"| {row['scope']} | {row['form']} | {row['forward_relative_error']:.3e} | "
            f"{row['gradient_relative_error']:.3e} | {row['hvp_eager_relative_error']:.3e} | "
            f"{row['hvp_fd_relative_error']:.3e} | {row['form_hvp_relative_error']:.3e} | meets gate |"
        )
    lines.extend(
        [
            "",
            "| 形式 | band.full | HVP | FD Richardson | 相对差 | 判定 |",
            "|---|---:|---:|---:|---:|---|",
        ]
    )
    for row in payload["supplemental_full_band"]:
        lines.append(
            f"| {row['form']} | {row['band_full']} | {row['hvp']:.3e} | "
            f"{row['hvp_fd']:.3e} | {row['hvp_fd_relative_error']:.3e} | meets gate |"
        )
    return "\n".join(lines) + "\n"


def test_corrected_report_is_accepted_without_false_rejection(payload: dict) -> None:
    report = audit.audit_report(_corrected_report(payload), payload)
    assert report["ok"] is True
    assert report["problems"] == []
    assert report["value_mismatches"] == []


def test_strict_loader_rejects_duplicate_keys(tmp_path: Path) -> None:
    path = tmp_path / "duplicate.json"
    path.write_text('{"a": 1, "a": 2}', encoding="utf-8")
    with pytest.raises(audit.EvidenceError, match="duplicate JSON key"):
        audit.load_evidence(path)


@pytest.mark.parametrize("constant", ["NaN", "Infinity", "-Infinity"])
def test_strict_loader_rejects_nonfinite_json(tmp_path: Path, constant: str) -> None:
    path = tmp_path / "nonfinite.json"
    path.write_text('{"value": %s}' % constant, encoding="utf-8")
    with pytest.raises(audit.EvidenceError, match="non-finite JSON constant"):
        audit.load_evidence(path)


def test_strict_loader_rejects_non_object_top_level(tmp_path: Path) -> None:
    path = tmp_path / "list.json"
    path.write_text("[]", encoding="utf-8")
    with pytest.raises(audit.EvidenceError, match="top-level JSON value"):
        audit.load_evidence(path)


@pytest.mark.parametrize(
    "mutator",
    [
        lambda p: p.update({"extra": True}),
        lambda p: p["rows"].append(copy.deepcopy(p["rows"][0])),
        lambda p: p["rows"][0].update({"scope": "unknown"}),
        lambda p: p["rows"][0].update({"loss": True}),
        lambda p: p["thresholds"].update({"hvp_fd_relative_error": 1.0e-3}),
        lambda p: p["provenance"]["source_sha256"].update({"gemm_step.py": "0" * 64}),
    ],
    ids=[
        "extra-top-level-key",
        "duplicate-main-row",
        "unknown-scope",
        "boolean-as-number",
        "threshold-change",
        "source-hash-change",
    ],
)
def test_invalid_or_unbound_evidence_is_rejected(payload: dict, mutator) -> None:
    mutated = copy.deepcopy(payload)
    mutator(mutated)
    with pytest.raises(audit.EvidenceError):
        audit.validate_payload(mutated)


def test_cli_check_accepts_canonical_json(capsys) -> None:
    assert audit.main(["--check", str(EVIDENCE)]) == 0
    output = json.loads(capsys.readouterr().out)
    assert output["status"] == "ok"
    assert output["max_abs_metric_diff"] == 0.0


def test_cli_check_rejects_mutated_json(tmp_path: Path, payload: dict, capsys) -> None:
    mutated = copy.deepcopy(payload)
    mutated["rows"][0]["hvp"] += 1.0e-3
    path = tmp_path / "mutated.json"
    path.write_text(json.dumps(mutated), encoding="utf-8")
    assert audit.main(["--check", str(path)]) == 1
    output = json.loads(capsys.readouterr().out)
    assert output["status"] == "error"


def test_cli_audit_writes_complete_artifacts(tmp_path: Path, capsys) -> None:
    output = tmp_path / "audit"
    assert (
        audit.main(
            [
                "--audit",
                "--json",
                str(EVIDENCE),
                "--report",
                str(REPORT),
                "--output",
                str(output),
            ]
        )
        == 0
    )
    summary = json.loads(capsys.readouterr().out)
    assert summary["legacy_mutation_accepts"] == 16
    assert summary["strict_mutation_rejects"] == 16
    assert summary["legal_controls_accepted"] == 4
    assert summary["report_row_count_mismatches"] == 2
    assert {path.name for path in output.iterdir()} == {
        "README.md",
        "mutation_report.json",
        "report_audit.json",
        "results.json",
        "validation.json",
    }
    json.loads((output / "results.json").read_text(encoding="utf-8"))


def test_audit_record_is_strict_json_serializable(tmp_path: Path) -> None:
    result = audit.run_audit(EVIDENCE, REPORT)
    encoded = json.dumps(result, allow_nan=False, sort_keys=True)
    assert json.loads(encoded)["schema"] == audit.AUDIT_SCHEMA
