"""Contract and mutation tests for the shape-optimisation evidence reconciliation."""

from __future__ import annotations

import copy
import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
TOOL = ROOT / "tools" / "theme_adapp_1230_2103_71_shape_opt_evidence_reconcile.py"
RESULT = ROOT / "docs" / "theme-adapp-1230-2103-71" / "results.json"
REPORT = ROOT / "docs" / "theme-adapp-1230-2103-71" / "REPORT.md"


def _load_tool():
    spec = importlib.util.spec_from_file_location("shape_opt_reconcile", TOOL)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _evidence() -> dict:
    return json.loads(RESULT.read_text(encoding="utf-8"))


def _copy_sources(tmp_path: Path) -> Path:
    module = _load_tool()
    root = tmp_path / "repo"
    for relative in module.SOURCE_PATHS:
        target = root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / relative, target)
    return root


def _mutate_json(root: Path, relative: str, mutation) -> None:
    path = root / relative
    payload = json.loads(path.read_text(encoding="utf-8"))
    mutation(payload)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _failed_ids(result: dict) -> list[str]:
    return [row["id"] for row in result["checks"] if row["pass"] is not True]


def _run_check(root: Path) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(TOOL), "--repo-root", str(root), "--check"],
        cwd=root,
        capture_output=True,
        text=True,
        timeout=30,
    )


def test_archived_result_passes_strict_validation() -> None:
    module = _load_tool()
    result = _evidence()
    assert module.validate_results(result, full=True, repo_root=ROOT) == []
    assert result["summary"] == {
        "source_files": 9,
        "missing_references": 6,
        "mapping_counts": {"superseded": 3, "partial": 1, "blocked": 1, "missing": 1},
        "completion_rows": 10,
        "stale_completion_rows": 3,
        "checks": 34,
        "passed": 34,
        "failed": 0,
        "max_relative_difference": 0.0,
        "remote_runs": 0,
        "all_checks_pass": True,
    }


def test_audit_recomputes_the_archived_result() -> None:
    module = _load_tool()
    assert module.audit_repo(ROOT) == _evidence()


def test_cli_check_reproduces_the_machine_readable_summary() -> None:
    completed = _run_check(ROOT)
    assert completed.returncode == 0, completed.stdout[-3000:] + completed.stderr[-3000:]
    assert json.loads(completed.stdout) == {"ok": True, "summary": _evidence()["summary"]}


def test_legacy_missing_reference_extraction_is_exact() -> None:
    module = _load_tool()
    document = (ROOT / module.LEGACY_DOC).read_text(encoding="utf-8")
    assert module.extract_missing_references(document) == list(module.EXPECTED_MISSING)


def test_legacy_completion_table_has_ten_rows() -> None:
    module = _load_tool()
    document = (ROOT / module.LEGACY_DOC).read_text(encoding="utf-8")
    rows = module.extract_completion_rows(document)
    assert len(rows) == 10
    assert rows[0]["item"].startswith("Gradient audit, L = 120, W = 20")
    assert rows[-1]["level"] == "not done"


def test_three_completion_rows_are_stale() -> None:
    result = _evidence()
    rows = result["findings"][0]["evidence"]["stale_completion_rows"]
    assert [row["item"] for row in rows] == [
        "Remote L = 120 optimisation loop",
        "Final evaluation (fast path from rest, repeats)",
        "Machine-time ledger (section 11)",
    ]
    assert all(row["legacy_level"] == "not done" and row["supported"] is True for row in rows)


def test_current_quantities_are_recomputed_from_primitives() -> None:
    current = _evidence()["current"]
    assert current["audit_windows"] == [20]
    assert current["legacy_current_w20_gradient_max_abs_diff"] == 0.0
    assert current["loop_iterations"] == 8
    assert current["loop_history_rows"] == 9
    assert current["loop_initial_J"] == pytest.approx(0.10296057909727097, rel=0.0, abs=1.0e-15)
    assert current["loop_final_J"] == pytest.approx(0.09202888607978821, rel=0.0, abs=1.0e-15)
    assert current["final_part_count"] == 4
    assert current["final_all_stable"] is True
    assert current["baseline_mean_cd"] == pytest.approx(0.30986770326711227, rel=0.0, abs=1.0e-15)
    assert current["optimized_mean_cd"] == pytest.approx(0.3089135294106741, rel=0.0, abs=1.0e-15)
    assert current["delta_cd"] == pytest.approx(0.0009541738564381452, rel=0.0, abs=1.0e-18)
    assert current["improvement_rel"] == pytest.approx(0.0030792943129527377, rel=0.0, abs=1.0e-18)
    assert current["repeat_spread_rel"] == 0.0


def test_force_history_reproduces_the_unsupported_drift_claim() -> None:
    current = _evidence()["current"]
    assert current["flowthrough_mean_1"] == pytest.approx(1.74043484307, rel=0.0, abs=1.0e-12)
    assert current["flowthrough_mean_2"] == pytest.approx(0.84606362918, rel=0.0, abs=1.0e-12)
    assert current["flowthrough_drift_rel"] == pytest.approx(0.5138780216054479, rel=0.0, abs=1.0e-15)
    assert current["second_half_drift_rel"] == pytest.approx(0.02836887930745485, rel=0.0, abs=1.0e-15)
    assert current["flowthrough_claim_supported"] is False


def test_mapping_statuses_preserve_non_results() -> None:
    mappings = {row["legacy"]: row for row in _evidence()["mappings"]}
    assert mappings["audit_fp32_W4_raw.json"]["status"] == "missing"
    assert mappings["grad_audit_L120.json"]["status"] == "partial"
    assert mappings["loop_L120_raw.json"]["status"] == "superseded"
    assert mappings["loop_L120.json"]["status"] == "superseded"
    assert mappings["final_L120.json"]["status"] == "superseded"
    assert mappings["audit_l240_raw.json"]["status"] == "blocked"


def test_validator_rejects_schema_drift() -> None:
    module = _load_tool()
    result = copy.deepcopy(_evidence())
    result["schema"] = "wrong-schema"
    assert "schema drift" in module.validate_results(result)


def test_validator_rejects_extra_top_level_key() -> None:
    module = _load_tool()
    result = copy.deepcopy(_evidence())
    result["unexpected"] = True
    assert any("top-level keys" in error for error in module.validate_results(result))


def test_validator_rejects_source_hash_drift() -> None:
    module = _load_tool()
    result = copy.deepcopy(_evidence())
    result["sources"][0]["sha256"] = "0" * 64
    errors = module.validate_results(result, full=True, repo_root=ROOT)
    assert any("source hash mismatch" in error for error in errors)


def test_validator_rejects_mapping_promotion() -> None:
    module = _load_tool()
    result = copy.deepcopy(_evidence())
    result["mappings"][0]["status"] = "superseded"
    assert any("mapping promotion" in error for error in module.validate_results(result))


def test_validator_rejects_candidate_hash_mismatch() -> None:
    module = _load_tool()
    result = copy.deepcopy(_evidence())
    result["mappings"][1]["candidate_sha256"] = "0" * 64
    assert any("mapped source hash mismatch" in error for error in module.validate_results(result))


def test_validator_rejects_nonfinite_metric() -> None:
    module = _load_tool()
    result = copy.deepcopy(_evidence())
    result["current"]["delta_cd"] = float("nan")
    assert "non-finite or non-numeric current metric: delta_cd" in module.validate_results(result)


def test_validator_rejects_boolean_as_number() -> None:
    module = _load_tool()
    result = copy.deepcopy(_evidence())
    result["current"]["delta_cd"] = True
    assert "non-finite or non-numeric current metric: delta_cd" in module.validate_results(result)


def test_validator_rejects_delta_sign_flip() -> None:
    module = _load_tool()
    result = copy.deepcopy(_evidence())
    result["current"]["delta_cd"] = -result["current"]["delta_cd"]
    assert any("L=120 delta must be positive" in error for error in module.validate_results(result))


def test_validator_rejects_improvement_recompute_drift() -> None:
    module = _load_tool()
    result = copy.deepcopy(_evidence())
    result["current"]["improvement_rel"] *= 2.0
    assert any("improvement does not recompute" in error for error in module.validate_results(result))


def test_validator_rejects_l240_completion_promotion() -> None:
    module = _load_tool()
    result = copy.deepcopy(_evidence())
    result["current"]["l240_status"] = "complete"
    assert "current metric drift: l240_status" in module.validate_results(result)


def test_validator_rejects_duplicate_check_identifiers() -> None:
    module = _load_tool()
    result = copy.deepcopy(_evidence())
    result["checks"].append(copy.deepcopy(result["checks"][0]))
    assert "duplicate check identifiers" in module.validate_results(result)


def test_validator_rejects_failed_check() -> None:
    module = _load_tool()
    result = copy.deepcopy(_evidence())
    result["checks"][0]["pass"] = False
    assert any("failed check" in error for error in module.validate_results(result))


def test_audit_detects_missing_candidate_file(tmp_path: Path) -> None:
    module = _load_tool()
    root = _copy_sources(tmp_path)
    (root / module.LOOP).unlink()
    result = module.audit_repo(root)
    assert "source.docs/evidence/ad_opt120/loop.json" in _failed_ids(result)
    assert result["mappings"][2]["status"] == "missing"
    assert module.validate_results(result, full=True, repo_root=root)


def test_audit_fails_closed_on_malformed_json(tmp_path: Path) -> None:
    module = _load_tool()
    root = _copy_sources(tmp_path)
    (root / module.EVAL120).write_text("{not-json\n", encoding="utf-8")
    result = module.audit_repo(root)
    assert "source.docs/evidence/ad_opt120/eval_L120.json" in _failed_ids(result)
    assert result["current"]["final_part_count"] is None
    assert module.validate_results(result, full=True, repo_root=root)


def test_audit_detects_delta_tampering(tmp_path: Path) -> None:
    module = _load_tool()
    root = _copy_sources(tmp_path)
    _mutate_json(root, module.EVAL120, lambda payload: payload.__setitem__("delta_cd", 0.0))
    result = module.audit_repo(root)
    assert "eval120.delta_cd" in _failed_ids(result)
    assert module.validate_results(result, full=True, repo_root=root)


def test_audit_detects_duplicate_final_parts(tmp_path: Path) -> None:
    module = _load_tool()
    root = _copy_sources(tmp_path)
    _mutate_json(root, module.EVAL120, lambda payload: payload["parts"].__setitem__(1, copy.deepcopy(payload["parts"][0])))
    result = module.audit_repo(root)
    assert "eval120.parts" in _failed_ids(result)
    assert module.validate_results(result, full=True, repo_root=root)


def test_cli_check_fails_on_tampered_evidence(tmp_path: Path) -> None:
    module = _load_tool()
    root = _copy_sources(tmp_path)
    _mutate_json(root, module.EVAL120, lambda payload: payload.__setitem__("improvement_rel", 0.5))
    completed = _run_check(root)
    assert completed.returncode == 1
    assert json.loads(completed.stdout)["ok"] is False


def test_legal_control_original_evidence(tmp_path: Path) -> None:
    module = _load_tool()
    root = _copy_sources(tmp_path)
    result = module.audit_repo(root)
    assert module.validate_results(result, full=True, repo_root=root) == []


def test_legal_control_equivalent_json_serialization(tmp_path: Path) -> None:
    module = _load_tool()
    root = _copy_sources(tmp_path)
    for relative in (module.AUDIT, module.LOOP, module.EVAL120, module.EVAL240, module.JOBS):
        path = root / relative
        payload = json.loads(path.read_text(encoding="utf-8"))
        path.write_text(json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n", encoding="utf-8")
    result = module.audit_repo(root)
    assert module.validate_results(result, full=True, repo_root=root) == []


def test_legal_control_noncritical_document_comment(tmp_path: Path) -> None:
    module = _load_tool()
    root = _copy_sources(tmp_path)
    path = root / module.LEGACY_DOC
    path.write_text(path.read_text(encoding="utf-8") + "\n<!-- reconciliation control -->\n", encoding="utf-8")
    result = module.audit_repo(root)
    assert module.validate_results(result, full=True, repo_root=root) == []


def test_legal_control_unrelated_file(tmp_path: Path) -> None:
    module = _load_tool()
    root = _copy_sources(tmp_path)
    (root / "unrelated.txt").write_text("control\n", encoding="utf-8")
    result = module.audit_repo(root)
    assert module.validate_results(result, full=True, repo_root=root) == []


def test_markdown_contains_required_judgments() -> None:
    module = _load_tool()
    text = module.render_markdown(_evidence())
    assert "34 / 34" in text
    assert "**<3%**" in text
    assert "not an experimental-reference error" in text
    assert "No figure is included" in text
    assert "pending independent review" in text
    assert "**request_changes**" in text


def test_report_artifact_matches_renderer() -> None:
    module = _load_tool()
    assert REPORT.read_text(encoding="utf-8") == module.render_markdown(_evidence())


def test_validator_rejects_scope_drift() -> None:
    module = _load_tool()
    result = copy.deepcopy(_evidence())
    result["scope"]["purpose"] = "engineering acceptance"
    assert "scope drift" in module.validate_results(result)


def test_validator_rejects_completion_status_drift() -> None:
    module = _load_tool()
    result = copy.deepcopy(_evidence())
    result["legacy"]["completion_rows"][4]["level"] = "measured"
    assert "completion row status drift" in module.validate_results(result)


def test_audit_requires_current_evidence_schema(tmp_path: Path) -> None:
    module = _load_tool()
    root = _copy_sources(tmp_path)
    _mutate_json(root, module.AUDIT, lambda payload: payload.pop("schema"))
    result = module.audit_repo(root)
    assert f"schema.{module.AUDIT}" in _failed_ids(result)
    assert module.validate_results(result, full=True, repo_root=root)
