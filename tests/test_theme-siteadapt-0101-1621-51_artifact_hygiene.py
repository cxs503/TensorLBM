"""Tests for the T15 artifact-hygiene rules module.

Run (container CPU, no remote)::

    PYTHONPATH=$PWD/src python -m pytest \
        tests/test_theme-siteadapt-0101-1621-51_artifact_hygiene.py -v

The suite asserts the two T15 acceptance properties:

* every path under a GB-level output directory is ignored (100%);
* normal source files *and* the repository's intentionally-committed small
  ``.npz`` / ``.npy`` reference files are **not** ignored (0% false
  positives) -- this is what makes the rules directory-scoped rather than
  extension-scoped.
"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

import pytest

# Make the tools/ module importable regardless of CWD.
_TOOLS = Path(__file__).resolve().parent.parent / "tools"
if str(_TOOLS) not in sys.path:
    sys.path.insert(0, str(_TOOLS))


_mod = importlib.import_module("theme-siteadapt-0101-1621-51_artifact_hygiene")
is_ignored = _mod.is_ignored
scan_repo = _mod.scan_repo
DIR_PATTERNS = _mod.DIR_PATTERNS
GITIGNORE_SNIPPET = _mod.GITIGNORE_SNIPPET


# ---------------------------------------------------------------------------
# 1. GB-level output directories are ignored (100%)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "path",
    [
        "solver_runs/L240_P16/state.h5",
        "solver_runs/run_001/checkpoint_1000.npz",
        "benchmarks/some_case/checkpoints/step1000.npz",
        "benchmarks/some_case/checkpoints/deep/nested/state.npy",
        "snapshots/2026-01-01/f0.npy",
        "out/solver_runs/x.npy",  # matched on any component, not just root
    ],
)
def test_output_dirs_ignored(path: str) -> None:
    assert is_ignored(path) is True, f"expected ignored: {path}"


# ---------------------------------------------------------------------------
# 2. Normal source files are NOT ignored (0% false positives)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "path",
    [
        "src/tensorlbm/solver3d.py",
        "docs/hybrid_scale.md",
        "tests/test_foo.py",
        "tools/theme-siteadapt-0101-1621-51_artifact_hygiene.py",
        "benchmarks/some_case/out/fields.npz",  # small reference, tracked
        "benchmarks/some_case/artifacts/hero_fields.npz",
        "models/small_model.pt",  # small, tracked
        "data/config.json",
    ],
)
def test_source_files_not_ignored(path: str) -> None:
    assert is_ignored(path) is False, f"expected NOT ignored: {path}"


# ---------------------------------------------------------------------------
# 3. The repo's intentionally-committed small reference files are NOT ignored
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "path",
    [
        "benchmarks/LBM-POISSON-MMS-2D/fields.npz",
        "benchmarks/LBM-SQUARE-CYL-RE100-NORBERG-VERIFIED/series.npz",
        "benchmarks/LBM-MCMP-POISEUILLE-M5/hard_qw38/profiles.npz",
        "benchmarks/case_pool/taylor_green_3d/artifacts/field_primary.npz",
    ],
)
def test_committed_reference_files_not_ignored(path: str) -> None:
    # These are real tracked files in the repo; the directory-scoped rules
    # must not shadow them.
    assert is_ignored(path) is False, f"committed reference wrongly ignored: {path}"


# ---------------------------------------------------------------------------
# 3b. The tracked audit workspace under a ``snapshot/`` dir is NOT ignored
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "path",
    [
        "development/audit/m21594/snapshot/src/tensorlbm/verification/layered_poiseuille/analytic.py",
        "development/audit/m21594/snapshot/tests/test_two_component_sc_layered_poiseuille.py",
        "development/audit/m21594/snapshot/docs/XVAL-LBM-TWO-COMPONENT-SC-LAYERED-POISEUILLE-EDM.md",
    ],
)
def test_audit_workspace_snapshot_not_ignored(path: str) -> None:
    # ``snapshot`` (singular) is deliberately excluded from the rules so this
    # tracked audit workspace is not shadowed; only the plural ``snapshots``
    # (lattice-state output dir) is ignored.
    assert is_ignored(path) is False, f"audit workspace wrongly ignored: {path}"


# ---------------------------------------------------------------------------
# 4. Size-based gap detection (second line of defence)
# ---------------------------------------------------------------------------


def test_scan_repo_gap_detection(tmp_path: Path) -> None:
    # Large file under an ignored dir -> ignored, NOT a gap.
    (tmp_path / "solver_runs" / "r1").mkdir(parents=True)
    (tmp_path / "solver_runs" / "r1" / "state.h5").write_bytes(b"x" * 300)
    # Large file at the root -> a gap.
    (tmp_path / "rogue_big.h5").write_bytes(b"y" * 300)
    # Small file at the root -> neither.
    (tmp_path / "small.txt").write_bytes(b"z" * 10)
    # Large file under a normal (non-ignored) dir -> a gap.
    (tmp_path / "benchmarks" / "case").mkdir(parents=True)
    (tmp_path / "benchmarks" / "case" / "big.npz").write_bytes(b"w" * 300)

    report = scan_repo(tmp_path, size_threshold_bytes=100)
    gap_paths = {g["path"] for g in report.gaps}
    # Normalise to posix for cross-platform comparison.
    gap_paths = {Path(p).as_posix() for p in gap_paths}

    assert report.files_scanned == 4
    assert report.ignored_files == 1  # the solver_runs state
    # Exactly the two oversized, un-ignored files are gaps.
    assert gap_paths == {"rogue_big.h5", "benchmarks/case/big.npz"}
    # The ignored large file must not appear as a gap.
    assert not any("solver_runs" in p for p in gap_paths)


def test_scan_repo_threshold_boundary(tmp_path: Path) -> None:
    # A file exactly at the threshold is reported (>= semantics).
    (tmp_path / "edge.bin").write_bytes(b"a" * 50)
    report = scan_repo(tmp_path, size_threshold_bytes=50)
    assert len(report.gaps) == 1
    assert report.gaps[0]["path"] == "edge.bin"


# ---------------------------------------------------------------------------
# 5. Snippet / predicate consistency
# ---------------------------------------------------------------------------


def test_snippet_covers_all_dir_patterns() -> None:
    for d in DIR_PATTERNS:
        assert f"{d}/" in GITIGNORE_SNIPPET, f"snippet missing dir rule: {d}/"


def test_dir_patterns_are_nonempty_and_unique() -> None:
    assert len(DIR_PATTERNS) > 0
    assert len(set(DIR_PATTERNS)) == len(DIR_PATTERNS)
