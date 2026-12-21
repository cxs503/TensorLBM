from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LEDGER = ROOT / "docs/architecture/migrations/canonical-source-consumers-2026-12-21.json"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _callable_ast_sha256(path: Path) -> str:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    nodes = [
        ast.dump(node, include_attributes=False)
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
    ]
    return hashlib.sha256("\n".join(nodes).encode()).hexdigest()


def test_runner_fingerprints_and_canonical_roots() -> None:
    ledger = json.loads(LEDGER.read_text(encoding="utf-8"))
    for row in ledger["entries"]:
        path = ROOT / row["path"]
        source = path.read_text(encoding="utf-8")
        assert _sha256(path) == row["candidate_sha256"]
        assert len(path.read_bytes()) == row["candidate_bytes"]
        assert _callable_ast_sha256(path) == row["callable_ast_sha256"]
        assert row["old_source_path"] not in source
        assert path.resolve().parents[row["canonical_parent_depth"]] / "src" == ROOT / "src"
        ast.parse(source, filename=str(path))


def test_ci_runs_canonical_assertions_without_archived_working_directory() -> None:
    ledger = json.loads(LEDGER.read_text(encoding="utf-8"))
    for row in ledger["ci_consumers"]:
        path = ROOT / row["path"]
        text = path.read_text(encoding="utf-8")
        assert _sha256(path) == row["candidate_sha256"]
        assert len(path.read_bytes()) == row["candidate_bytes"]
        assert row["old_working_directory"] not in text
        assert "Run canonical cross-validation assertions" in text
        assert f"python -m pytest -q {row['test']}" in text


def test_canonical_xval_assertions_preserve_historical_test_logic() -> None:
    ledger = json.loads(LEDGER.read_text(encoding="utf-8"))
    old_path = ROOT / ledger["compatibility"]["historical_xval_test"]
    new_path = ROOT / ledger["compatibility"]["canonical_xval_test"]
    old = old_path.read_text(encoding="utf-8")
    new = new_path.read_text(encoding="utf-8")
    old_pointer = "xval/XVAL-LBM-NO-TESTS-NO-CI-NO-ASSERTS/README.md"
    new_pointer = (
        "benchmarks/cross_validation/xval_machine_assertion_gate/xval_history/"
        "XVAL-LBM-NO-TESTS-NO-CI-NO-ASSERTS/README.md"
    )
    assert old.count(old_pointer) == 2
    assert old.replace(old_pointer, new_pointer) == new


def test_source_authority_backlog_reduced_without_changing_archive() -> None:
    ledger = json.loads(LEDGER.read_text(encoding="utf-8"))
    policy = json.loads(
        (ROOT / "docs/architecture/source_authority_policy.json").read_text(encoding="utf-8")
    )
    assert len(policy["allowed_active_references"]) == 5
    assert policy["historical_tree_oid"] == ledger["source_authority"]["historical_tree_oid"]
    for path in ledger["source_authority"]["removed_consumers"]:
        assert path not in policy["allowed_active_references"]
    assert ledger["science"]["algorithm_changed"] is False
    assert ledger["science"]["scientific_replay"].startswith("not_run")


def test_concurrent_plic_test_repair_is_format_only() -> None:
    ledger = json.loads(LEDGER.read_text(encoding="utf-8"))
    repair = ledger["concurrent_main_revalidation"]["format_only_repair"]
    path = ROOT / repair["path"]
    assert _sha256(path) == repair["candidate_sha256"]
    assert len(path.read_bytes()) == repair["candidate_bytes"]
    assert repair["full_ast_unchanged"] is True
    assert repair["numerical_algorithm_changed"] is False
