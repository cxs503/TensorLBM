"""Execute the byte-preserved m33627 helper and defect check."""

from __future__ import annotations

import sys
import types
from pathlib import Path


def main() -> None:
    """Load the original helper blob, then execute its original check blob."""
    evidence = Path(__file__).resolve().parent
    solver_path = evidence / "original_solver.py.txt"
    test_path = evidence / "original_test_d2q9_equilibrium_m33627.py.txt"

    solver = types.ModuleType("solver")
    solver.__file__ = str(solver_path)
    exec(
        compile(solver_path.read_text(encoding="utf-8"), str(solver_path), "exec"),
        solver.__dict__,
    )
    sys.modules["solver"] = solver

    namespace = globals()
    namespace["__file__"] = str(test_path)
    exec(
        compile(test_path.read_text(encoding="utf-8"), str(test_path), "exec"),
        namespace,
    )


if __name__ == "__main__":
    main()
