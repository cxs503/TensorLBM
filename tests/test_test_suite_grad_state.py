"""Keep test collection from mutating PyTorch's process-wide grad state."""

from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCAN_ROOTS = (
    ROOT / "tests",
    ROOT / "benchmarks/m34458_mcmp_poiseuille_laplace_closure",
)


def _is_global_grad_toggle(statement: ast.stmt) -> bool:
    """Return whether a module-level statement calls ``set_grad_enabled``."""
    if not isinstance(statement, ast.Expr) or not isinstance(statement.value, ast.Call):
        return False
    function = statement.value.func
    return isinstance(function, ast.Attribute) and function.attr == "set_grad_enabled"


def test_modules_do_not_toggle_process_wide_grad_state_during_collection() -> None:
    """Autouse fixtures may disable grad locally; module imports must not."""
    offenders: list[str] = []
    for scan_root in SCAN_ROOTS:
        for path in sorted(scan_root.rglob("*.py")):
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for statement in tree.body:
                if _is_global_grad_toggle(statement):
                    offenders.append(f"{path.relative_to(ROOT)}:{statement.lineno}")

    assert offenders == [], (
        "test collection must preserve PyTorch's process-wide grad state; "
        f"use a fixture or context manager instead: {offenders}"
    )
