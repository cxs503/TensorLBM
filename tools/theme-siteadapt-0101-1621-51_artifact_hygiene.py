"""T15 artifact hygiene: protect the repo from GB-level solver artifacts.

Context (SUBOFF production workflow)
------------------------------------
The SUBOFF production cases (e.g. the L=240 / P=16 fast path) write
GB-level solver state: run directories, checkpoints and lattice-state
snapshots.  If any of these are accidentally committed the repository
bloats, pull requests break, and the evidence pusher drops files that
exceed its per-file limit.  This module is the first line of defence.

Design decision (why directory rules, not extension rules)
----------------------------------------------------------
The repository *intentionally* commits small reference / evidence files
with binary extensions (``.npz`` / ``.npy`` / ``.zip`` / ``.pt``) under
``benchmarks/`` and ``docs/``.  A blanket ``*.npz`` / ``*.npy`` ignore
rule would therefore shadow hundreds of legitimate tracked files.  The
rules below target the *directories* that hold GB-level solver output
(``solver_runs/``, ``checkpoints/``, ``snapshots/`` and friends); the
size-based :func:`scan_repo` is the second line of defence that flags any
oversized file that is *not* already under an ignored directory.

Deliverable contract (T15)
--------------------------
* :data:`GITIGNORE_SNIPPET` -- the merge-ready ``.gitignore`` fragment.
* :func:`is_ignored` -- pure predicate used by the test-suite.
* :func:`scan_repo` -- walks a tree and reports oversized, un-ignored files.

No site-specific identifiers are stored here; hardware / runner are
referred to generically only.
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Iterable

# ---------------------------------------------------------------------------
# Rules
# ---------------------------------------------------------------------------

#: Directory names (matched on *any* path component) that hold GB-level
#: solver output.  A path is ignored if any of its components equals one of
#: these names, which also ignores everything nested beneath it.
#:
#: Note: ``snapshot`` (singular) and ``snap`` are deliberately *not* included
#: because the repository tracks an audit workspace under a ``snapshot/``
#: directory (source / docs / tests); matching on the plural ``snapshots``
#: (the lattice-state snapshot output dir) avoids shadowing it.
DIR_PATTERNS: tuple[str, ...] = (
    "solver_runs",
    "checkpoints",
    "snapshots",
)

#: Merge-ready ``.gitignore`` fragment.  Deliberately directory-scoped: the
#: repository tracks small ``.npz`` / ``.npy`` / ``.zip`` / ``.pt`` reference
#: files, so extension-based rules are intentionally omitted (see module
#: docstring).  Append this block to the repository ``.gitignore``.
GITIGNORE_SNIPPET: str = """\
# --- T15 artifact hygiene: GB-level solver output & snapshot dirs ---------
# Directory-scoped on purpose: the repo tracks small .npz/.npy/.zip/.pt
# reference/evidence files, so we ignore the *output directories* (and
# everything beneath them) rather than blanket binary extensions.
solver_runs/
checkpoints/
snapshots/
"""


# ---------------------------------------------------------------------------
# Predicate
# ---------------------------------------------------------------------------

def is_ignored(rel_path: str | os.PathLike, dir_patterns: Iterable[str] = DIR_PATTERNS) -> bool:
    """Return ``True`` if *rel_path* falls under an ignored output directory.

    ``rel_path`` is interpreted as a POSIX path relative to the repository
    root.  A path is ignored when **any** of its path components equals one
    of *dir_patterns* (which also covers everything nested below it).
    """
    parts = PurePosixPath(os.fspath(rel_path)).parts
    pattern_set = set(dir_patterns)
    return any(part in pattern_set for part in parts)


# ---------------------------------------------------------------------------
# Size-based gap scan (second line of defence)
# ---------------------------------------------------------------------------

@dataclass
class ScanReport:
    """Result of :func:`scan_repo`."""

    root: str
    size_threshold_bytes: int
    files_scanned: int = 0
    ignored_files: int = 0
    gaps: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "root": self.root,
            "size_threshold_bytes": self.size_threshold_bytes,
            "files_scanned": self.files_scanned,
            "ignored_files": self.ignored_files,
            "gap_count": len(self.gaps),
            "gaps": self.gaps,
        }


def scan_repo(
    root: str | os.PathLike,
    size_threshold_bytes: int = 10 * 1024 * 1024,
    dir_patterns: Iterable[str] = DIR_PATTERNS,
    skip_dirs: Iterable[str] = (".git",),
) -> ScanReport:
    """Walk *root* and report oversized files that are **not** ignored.

    A *gap* is a regular file whose size is ``>= size_threshold_bytes`` and
    whose path is not under an ignored output directory.  Gaps are the
    candidates a maintainer must review (either move them under an ignored
    directory or add a targeted rule).  ``.git`` and other *skip_dirs* are
    never descended into.
    """
    root_path = Path(root)
    report = ScanReport(root=str(root_path), size_threshold_bytes=size_threshold_bytes)
    skip = set(skip_dirs)
    for dirpath, dirnames, filenames in os.walk(root_path):
        # Prune skipped directories in place.
        dirnames[:] = [d for d in dirnames if d not in skip]
        rel_dir = Path(dirpath).relative_to(root_path)
        for name in filenames:
            full = Path(dirpath) / name
            if not full.is_file():
                continue
            rel = (rel_dir / name).as_posix() if str(rel_dir) != "." else name
            report.files_scanned += 1
            if is_ignored(rel, dir_patterns):
                report.ignored_files += 1
                continue
            try:
                size = full.stat().st_size
            except OSError:
                continue
            if size >= size_threshold_bytes:
                report.gaps.append(
                    {
                        "path": rel,
                        "size_bytes": size,
                        "size_mb": round(size / (1024 * 1024), 3),
                    }
                )
    report.gaps.sort(key=lambda g: g["size_bytes"], reverse=True)
    return report


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    root = argv[0] if argv else "."
    threshold = 10 * 1024 * 1024
    if "--threshold-mb" in argv:
        i = argv.index("--threshold-mb")
        threshold = int(float(argv[i + 1]) * 1024 * 1024)
    report = scan_repo(root, size_threshold_bytes=threshold)
    print(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
