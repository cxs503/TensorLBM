"""Governance gates for the canonical B14 Poiseuille regression location."""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LEDGER = ROOT / "docs/architecture/migrations/poiseuille-test-canonical-promotion-2026-12-21.json"


def _stable_ast(node):
    if isinstance(node, ast.AST):
        return node.__class__.__name__, tuple(
            (name, _stable_ast(getattr(node, name)))
            for name in node._fields
            if name not in {"type_comment", "type_ignores", "type_params"}
        )
    if isinstance(node, list):
        return tuple(_stable_ast(item) for item in node)
    return node


def _digest(path: Path) -> tuple[str, int]:
    data = path.read_bytes()
    return hashlib.sha256(data).hexdigest(), len(data)


def test_promoted_test_preserves_the_frozen_regression_ast() -> None:
    ledger = json.loads(LEDGER.read_text(encoding="utf-8"))
    source = ROOT / ledger["promotion"]["old_path"]
    candidate = ROOT / ledger["promotion"]["new_path"]
    assert source.exists(), "the frozen historical asset must not be deleted"
    assert candidate.exists()
    assert _digest(source) == (
        ledger["promotion"]["original_sha256"],
        ledger["promotion"]["original_bytes"],
    )
    assert _digest(candidate) == (
        ledger["promotion"]["candidate_sha256"],
        ledger["promotion"]["candidate_bytes"],
    )
    old_ast = repr(_stable_ast(ast.parse(source.read_text(encoding="utf-8"))))
    new_ast = repr(_stable_ast(ast.parse(candidate.read_text(encoding="utf-8"))))
    assert hashlib.sha256(old_ast.encode()).hexdigest() == ledger["promotion"]["ast_sha256"]
    assert old_ast == new_ast


def test_active_reproduction_commands_use_the_canonical_tree() -> None:
    ledger = json.loads(LEDGER.read_text(encoding="utf-8"))
    legacy_checkout = "Tensor" + "LBM"
    historical_root = "/".join(("development", "legacy", legacy_checkout))
    nested_source = "/".join((legacy_checkout, "src"))
    forbidden = (
        f"{historical_root}/src",
        f"{historical_root}/tests/test_poiseuille_2d_bodyforce.py",
        f"{legacy_checkout}/tests/test_poiseuille_2d_bodyforce.py",
        f"PYTHONPATH={nested_source}",
    )
    for row in ledger["updated_consumers"]:
        path = ROOT / row["path"]
        text = path.read_text(encoding="utf-8")
        assert _digest(path) == (row["candidate_sha256"], row["candidate_bytes"])
        assert not any(value in text for value in forbidden), row["path"]
    policy_path = ROOT / "docs/architecture/source_authority_policy.json"
    policy = json.loads(policy_path.read_text(encoding="utf-8"))
    policy_row = ledger["source_authority_policy"]
    assert _digest(policy_path) == (
        policy_row["candidate_sha256"],
        policy_row["candidate_bytes"],
    )
    assert (
        not {
            "benchmarks/verified/poiseuille_2d_bodyforce/make_doc.py",
            "benchmarks/verified/poiseuille_2d_bodyforce/make_report.py",
        }
        & policy["allowed_active_references"].keys()
    )


def test_updated_gates_and_concurrent_format_repairs_match_the_ledger() -> None:
    ledger = json.loads(LEDGER.read_text(encoding="utf-8"))
    for row in ledger["updated_gates"]:
        assert _digest(ROOT / row["path"]) == (
            row["candidate_sha256"],
            row["candidate_bytes"],
        )
    for row in ledger["concurrent_lint_repair"]["files"]:
        path = ROOT / row["path"]
        assert _digest(path) == (row["candidate_sha256"], row["candidate_bytes"])
        normalized = repr(_stable_ast(ast.parse(path.read_text(encoding="utf-8"))))
        assert hashlib.sha256(normalized.encode()).hexdigest() == row["ast_sha256"]
