from __future__ import annotations

import importlib.util
import json
import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "x52_reference_isolation", ROOT / "tools/suboff_accuracy/x52_reference_isolation.py"
)
assert SPEC is not None and SPEC.loader is not None
x52 = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(x52)


def scan_obj(obj: object, path: str = "suboff_case.json") -> dict:
    return x52.scan_document(path, json.dumps(obj).encode("utf-8"))


def only_candidate(record: dict) -> dict:
    assert record["candidate_count"] == 1
    return record["candidates"][0]


@pytest.fixture(scope="module")
def actual_report() -> dict:
    return x52.build_report(ROOT, exclude_json=x52.DEFAULT_JSON_OUT)


@pytest.mark.parametrize(
    ("value", "label", "family"),
    [
        (0.003142, "AFF1_FROZEN", "AFF1"),
        (0.0031420662705313055, "AFF1_T14_P1", "AFF1"),
        (0.003667, "AFF8_FROZEN", "AFF8"),
        (0.0036669035696661055, "AFF8_S1_P1", "AFF8"),
        (0.0036653341099267284, "AFF8_T14_P1", "AFF8"),
    ],
)
def test_target_families(value: float, label: str, family: str) -> None:
    target = x52._target_for(value)
    assert target is not None
    assert target["label"] == label
    assert target["family"] == family


def test_near_miss_is_not_a_candidate() -> None:
    assert x52._target_for(0.0031422) is None
    assert scan_obj({"C_T": 0.0031422})["candidate_count"] == 0


def test_bool_and_string_are_not_numeric_candidates() -> None:
    record = scan_obj({"ct_reference": True, "note": "0.003667", "C_T": 0.003142})
    assert record["target_token_count"] == 1
    assert record["candidate_count"] == 1
    assert record["candidates"][0]["pointer"] == "/C_T"


def test_scientific_notation_is_enumerated() -> None:
    record = x52.scan_document(
        "suboff_case.json", b'{"CT":3.1420662705313055e-3}'
    )
    assert record["target_token_count"] == 1
    assert only_candidate(record)["target"] == "AFF1_T14_P1"


def test_pointer_escaping_and_nested_list() -> None:
    record = scan_obj({"a/b": [{"~key": 0.003142}]})
    candidate = only_candidate(record)
    assert candidate["pointer"] == "/a~1b/0/~0key"
    assert candidate["value"] == 0.003142


def test_aff1_declared_aff1_value_is_reference() -> None:
    candidate = only_candidate(scan_obj({"hull_type": "BARE_HULL", "C_T_ref": 0.003142}))
    assert candidate["classification"] == "AFF1_REFERENCE"
    assert candidate["declared_family"] == "AFF1"


def test_aff8_declared_aff8_value_is_reference() -> None:
    candidate = only_candidate(scan_obj({"hull_type": "FULL", "C_T_ref": 0.003667}))
    assert candidate["classification"] == "AFF8_REFERENCE"
    assert candidate["declared_family"] == "AFF8"


def test_aff1_declared_aff8_value_is_mismatch() -> None:
    candidate = only_candidate(scan_obj({"hull_type": "BARE_HULL", "C_T_ref": 0.003667}))
    assert candidate["classification"] == "CONFIGURATION_MISMATCH"
    assert candidate["value"] == 0.003667
    assert candidate["target_value"] == 0.003667


def test_aff8_declared_aff1_value_is_mismatch() -> None:
    candidate = only_candidate(scan_obj({"hull_type": "FULL", "C_T_ref": 0.003142}))
    assert candidate["classification"] == "CONFIGURATION_MISMATCH"


def test_run_id_s0_infers_aff1() -> None:
    candidate = only_candidate(scan_obj({"run_id": "S0-A1", "C_T_ref": 0.003667}))
    assert candidate["declared_family"] == "AFF1"
    assert candidate["classification"] == "CONFIGURATION_MISMATCH"


def test_numeric_config_declaration() -> None:
    candidate = only_candidate(scan_obj({"config": 8, "CT": 0.003667}))
    assert candidate["declared_family"] == "AFF8"
    assert candidate["classification"] == "AFF8_REFERENCE"


def test_unresolved_nearer_context_blocks_document_fallback() -> None:
    record = scan_obj(
        {
            "hull_configuration": "AFF-1",
            "rows": [{"anchor_id": "S1-P1", "C_T_anchor": 0.0036669035696661055}],
        }
    )
    candidate = only_candidate(record)
    assert candidate["declared_family"] is None
    assert candidate["declaration_source"] == "unresolved_object_context"
    assert candidate["classification"] == "AFF8_UNLABELED_REFERENCE"


def test_explicit_noncomparable_diagnostic_is_separate() -> None:
    candidate = only_candidate(
        scan_obj(
            {
                "hull_type": "with_sail",
                "comparable_to_main_anchor": False,
                "C_T_ref": 0.003142,
            }
        )
    )
    assert candidate["classification"] == "NONCOMPARABLE_DIAGNOSTIC_REFERENCE"


def test_unrelated_numeric_collision_is_not_reference() -> None:
    candidate = only_candidate(
        scan_obj({"u_plane": [[0.003142]]}, path="benchmarks/poiseuille/result.json")
    )
    assert candidate["classification"] == "NUMERIC_COLLISION"


def test_configuration_swap_mutation_changes_disposition() -> None:
    mismatch = only_candidate(scan_obj({"hull_type": "BARE_HULL", "C_T_ref": 0.003667}))
    repaired = only_candidate(scan_obj({"hull_type": "FULL", "C_T_ref": 0.003667}))
    assert mismatch["classification"] == "CONFIGURATION_MISMATCH"
    assert repaired["classification"] == "AFF8_REFERENCE"


def test_invalid_json_without_target_token_is_reported_but_not_missed() -> None:
    record = x52.scan_document("broken.json", b'{"value":')
    assert record["parse_error"] is not None
    assert record["target_token_count"] == 0
    assert record["missed_candidates"] == 0


def test_invalid_json_with_target_token_fails_closed() -> None:
    record = x52.scan_document("broken.json", b'{"ct_reference":0.003667,')
    assert record["parse_error"] is not None
    assert record["target_token_count"] == 1
    assert record["missed_candidates"] == 1


def test_duplicate_key_with_target_token_fails_closed() -> None:
    record = x52.scan_document(
        "duplicate.json", b'{"ct_reference":0.003667,"ct_reference":0.003142}'
    )
    assert record["parse_error"] is not None
    assert record["parse_error"]["type"] == "DuplicateKeyError"
    assert record["target_token_count"] == 2
    assert record["missed_candidates"] == 2


def test_scan_document_is_deterministic() -> None:
    data = b'{"hull_type":"BARE_HULL","C_T_ref":0.003667}'
    assert x52.scan_document("suboff.json", data) == x52.scan_document("suboff.json", data)


def test_runner_default_ast(tmp_path: Path) -> None:
    path = tmp_path / "runner.py"
    path.write_text(
        "class Config:\n"
        "    hull_type: str = 'FULL'\n"
        "    ct_reference: float = 0.003667\n",
        encoding="utf-8",
    )
    defaults = x52._runner_defaults(path, "Config")
    assert defaults["hull_type_default"] == "FULL"
    assert defaults["ct_reference_default"] == 0.003667
    assert defaults["default_reference_family"] == "AFF8"


def test_constructor_ast_detects_omission_and_override(tmp_path: Path) -> None:
    omitted = tmp_path / "omitted.py"
    omitted.write_text(
        "cfg = Config(hull_type=case['hull_type'])\n", encoding="utf-8"
    )
    assert x52._constructor_keywords(omitted, "Config")["ct_reference_present"] is False
    explicit = tmp_path / "explicit.py"
    explicit.write_text(
        "cfg = Config(hull_type=case['hull_type'], ct_reference=0.003142)\n",
        encoding="utf-8",
    )
    assert x52._constructor_keywords(explicit, "Config")["ct_reference_present"] is True


def test_actual_source_chain_is_relative_and_unsafe(actual_report: dict) -> None:
    source = actual_report["source_chain"]
    assert source["unsafe_bare_hull_override"] is True
    assert source["benchmark_constructor"]["ct_reference_present"] is False
    assert source["benchmark_constructor"]["path"] == "benchmarks/LBM-SUBOFF-BENCH/solver_run.py"
    assert not source["benchmark_constructor"]["path"].startswith("/")


def test_actual_four_current_benchmark_artifacts_mismatch(actual_report: dict) -> None:
    rows = [
        row
        for row in actual_report["mismatches"]
        if row["path"].startswith("benchmarks/LBM-SUBOFF-BENCH/solver_runs/")
        and row["pointer"] == "/result/ct_reference"
    ]
    assert len(rows) == 4
    assert {row["declared_family"] for row in rows} == {"AFF1"}
    assert {row["target_family"] for row in rows} == {"AFF8"}


def test_actual_anchor_conflict_is_detected(actual_report: dict) -> None:
    rows = [
        row
        for row in actual_report["mismatches"]
        if row["path"] == "benchmarks/anchors/dtrc-suboff-1989.json"
    ]
    assert len(rows) == 4
    assert all(row["declared_family"] == "AFF1" for row in rows)
    assert all(row["target_family"] == "AFF8" for row in rows)


def test_actual_candidate_coverage_is_complete(actual_report: dict) -> None:
    summary = actual_report["summary"]
    assert summary["candidate_count"] == summary["target_token_count"] == 316
    assert summary["missed_candidates"] == 0
    assert summary["unclassified_candidates"] == 0
    assert summary["parse_errors_with_target_tokens"] == 0
    assert summary["configuration_mismatch_count"] == 36


def test_actual_noncomparable_diagnostics_are_not_blocking(actual_report: dict) -> None:
    summary = actual_report["summary"]
    assert summary["classification_counts"]["NONCOMPARABLE_DIAGNOSTIC_REFERENCE"] == 6
    assert summary["configuration_mismatch_count"] == 36


def test_actual_unrelated_collision_is_classified(actual_report: dict) -> None:
    rows = [
        row
        for row in actual_report["candidates"]
        if row["path"] == "benchmarks/verified/poiseuille_3d_duct/duct_ar05/case_W128.json"
    ]
    assert rows
    assert {row["classification"] for row in rows} == {"NUMERIC_COLLISION"}


def test_actual_report_has_no_absolute_paths_or_identifiers(actual_report: dict) -> None:
    encoded = json.dumps(actual_report, ensure_ascii=False)
    assert str(ROOT) not in encoded
    assert re.search(r"(?<![A-Za-z0-9_])(?:m|cj)\d+(?![A-Za-z0-9_])", encoded) is None


def test_markdown_binds_key_numbers_and_limitations(actual_report: dict) -> None:
    text = x52.render_markdown(actual_report)
    assert "316" in text
    assert "36" in text
    assert "4/4" in text
    assert "No solver step" in text
    assert "independent review pending" in text


def _make_temp_repo(root: Path, *, explicit_reference: bool = False) -> None:
    (root / "src/tensorlbm").mkdir(parents=True)
    (root / "benchmarks/LBM-SUBOFF-BENCH/solver_runs").mkdir(parents=True)
    runner = (
        "from dataclasses import dataclass\n"
        "@dataclass\n"
        "class SuboffWallModelLesConfig:\n"
        "    hull_type: str = 'FULL'\n"
        "    ct_reference: float = 0.003667\n"
    )
    (root / "src/tensorlbm/suboff_wallmodel_les_runner.py").write_text(runner, encoding="utf-8")
    (root / "src/tensorlbm/suboff_amr_wallmodel_runner.py").write_text(
        runner.replace("SuboffWallModelLesConfig", "SuboffAMRWallModelConfig"), encoding="utf-8"
    )
    reference = ", ct_reference=0.003142" if explicit_reference else ""
    (root / "benchmarks/LBM-SUBOFF-BENCH/solver_run.py").write_text(
        "from src.tensorlbm.suboff_wallmodel_les_runner import SuboffWallModelLesConfig\n"
        "cfg = SuboffWallModelLesConfig(hull_type=case['hull_configuration']['solver_hull_type']"
        + reference
        + ")\n",
        encoding="utf-8",
    )
    (root / "benchmarks/LBM-SUBOFF-BENCH/case.json").write_text(
        json.dumps({"hull_configuration": {"solver_hull_type": "BARE_HULL"}}), encoding="utf-8"
    )
    (root / "benchmarks/LBM-SUBOFF-BENCH/solver_runs/S0-A1.json").write_text(
        json.dumps({"configuration": {"hull_type": "BARE_HULL"}, "result": {"ct_reference": 0.003667}}),
        encoding="utf-8",
    )
    subprocess.run(["git", "init", "-q"], cwd=root, check=True)
    subprocess.run(["git", "add", "."], cwd=root, check=True)


def test_cli_check_reproduces_and_fails_on_real_finding(tmp_path: Path, capsys) -> None:
    _make_temp_repo(tmp_path)
    assert x52.main(["--repo-root", str(tmp_path)]) == 0
    capsys.readouterr()
    assert x52.main(["--repo-root", str(tmp_path), "--check"]) == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["reproduced"] is True
    assert payload["gate_pass"] is False


def test_cli_check_passes_after_reference_isolation(tmp_path: Path, capsys) -> None:
    _make_temp_repo(tmp_path, explicit_reference=True)
    artifact = tmp_path / "benchmarks/LBM-SUBOFF-BENCH/solver_runs/S0-A1.json"
    artifact.write_text(
        json.dumps({"configuration": {"hull_type": "BARE_HULL"}, "result": {"ct_reference": 0.003142}}),
        encoding="utf-8",
    )
    assert x52.main(["--repo-root", str(tmp_path)]) == 0
    capsys.readouterr()
    assert x52.main(["--repo-root", str(tmp_path), "--check"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["reproduced"] is True
    assert payload["gate_pass"] is True
