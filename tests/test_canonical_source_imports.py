"""Guard the active tree against the legacy namespace-package import path."""

from __future__ import annotations

import ast
import re
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ACTIVE_ROOTS = (
    "app",
    "benchmarks",
    "examples",
    "scripts",
    "src",
    "tests",
    "tools",
)
BANNED_PREFIX = ".".join(("src", "tensorlbm"))
BANNED_TEXT = re.compile(
    rf"^\\s*(?:from|import)\\s+{re.escape(BANNED_PREFIX)}(?:\\.|\\s|$)",
    re.MULTILINE,
)


def _python_files():
    for root_name in ACTIVE_ROOTS:
        root = ROOT / root_name
        if root.is_dir():
            yield from root.rglob("*.py")


def test_active_python_uses_the_canonical_tensorlbm_import() -> None:
    offenders: list[str] = []
    for path in _python_files():
        source = path.read_text(encoding="utf-8")
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", SyntaxWarning)
                tree = ast.parse(source, filename=str(path))
        except SyntaxError:
            match = BANNED_TEXT.search(source)
            if match:
                line = source.count("\n", 0, match.start()) + 1
                offenders.append(f"{path.relative_to(ROOT)}:{line}:{BANNED_PREFIX}")
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                module = node.module or ""
                if module == BANNED_PREFIX or module.startswith(f"{BANNED_PREFIX}."):
                    offenders.append(f"{path.relative_to(ROOT)}:{node.lineno}:{module}")
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == BANNED_PREFIX or alias.name.startswith(f"{BANNED_PREFIX}."):
                        offenders.append(f"{path.relative_to(ROOT)}:{node.lineno}:{alias.name}")

    assert not offenders, "non-canonical TensorLBM imports:\n" + "\n".join(offenders)
