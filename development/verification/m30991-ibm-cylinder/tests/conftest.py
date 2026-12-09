"""Pytest path setup for the m30991 IBM cylinder validation package.

Works both in the worktree (development/verification/m30991-ibm-cylinder/tests) and in the staged cluster job
directory (repo/tests), by locating the common ancestor that contains both
the ``ibm_cylinder`` package and the TensorLBM ``src`` tree.
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve()

root = None
for parent in HERE.parents:
    if (parent / "ibm_cylinder").is_dir() and (parent / "src").is_dir():
        root = parent
        break

if root is not None:
    sys.path.insert(0, str(root / "src"))
    sys.path.insert(0, str(root))
else:  # worktree layout: development/verification/m30991-ibm-cylinder/tests
    sys.path.insert(0, str(HERE.parents[4] / "src"))
    sys.path.insert(0, str(HERE.parents[1]))
