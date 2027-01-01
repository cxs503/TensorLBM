"""T15 repo artifact hygiene: audit + .gitignore rules + regression gate.

Tests:
1. Exactly 2 tracked files exceed 5 MB (grandfathered, listed in audit.json).
2. ``git check-ignore`` hits all 12 pre-registered bad paths.
3. Audit script is reproducible (re-run matches audit.json).

Run from the repository root with ``PYTHONPATH=src``.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
AUDIT_SCRIPT = ROOT / "benchmarks" / "theme_siteadapt_1231_1633_31_audit.py"
AUDIT_JSON = ROOT / "docs" / "evidence" / "theme-siteadapt-1231-1633-31" / "audit.json"

# Pre-registered bad paths that should be ignored by .gitignore
BAD_PATHS = [
    "snapshots/test_field.json",
    "snapshots/field_D20.npz",
    "checkpoint/model.pt",
    "checkpoint/state_001.pkl",
    "data/fields.npz",
    "data/series.parquet",
    "viz/output.vtk",
    "viz/result.vtu",
    "viz/case.pvd",
    "video/sim.mp4",
    "video/animation.avi",
    "artifacts/field_dump.dat",
]

# Grandfathered oversized files (legitimately tracked)
GRANDFATHERED = {
    "models/suboff_v0.3.pt",
    "docs/assets/static-cut-cell-bgk/shear-64.json.gz",
}


def _run_git_check_ignore(paths: list[str]) -> dict[str, bool]:
    """Run ``git check-ignore`` on a list of paths and return hit results."""
    if not paths:
        return {}
    result = subprocess.run(
        ["git", "check-ignore"] + paths,
        capture_output=True,
        text=True,
        cwd=ROOT,
    )
    ignored = set()
    for line in result.stdout.strip().splitlines():
        if line:
            ignored.add(line.split()[-1])
    return {p: p in ignored for p in paths}


def _run_audit_script() -> dict:
    """Run the audit script and return the parsed report."""
    result = subprocess.run(
        [sys.executable, str(AUDIT_SCRIPT)],
        capture_output=True,
        text=True,
        cwd=ROOT,
        timeout=120,
    )
    assert result.returncode == 0, f"audit script failed: {result.stderr}"
    return json.loads(result.stdout)


# ── Test 1: Exactly 2 oversized tracked files (grandfathered) ────────────────


def test_exactly_two_oversized_files() -> None:
    """Audit must find exactly 2 tracked files >5 MB, both grandfathered."""
    report = _run_audit_script()
    assert report["oversized_count"] == 2, (
        f"Expected 2 oversized files, got {report['oversized_count']}"
    )
    paths = {f["path"] for f in report["oversized_files"]}
    assert paths == GRANDFATHERED, (
        f"Oversized files {paths} don't match grandfathered {GRANDFATHERED}"
    )
    assert report["grandfathered_count"] == 2, (
        "All oversized files should be grandfathered"
    )


# ── Test 2: git check-ignore hits all pre-registered bad paths ───────────────


def test_git_check_ignore_hits_all_bad_paths() -> None:
    """All 12 pre-registered bad paths must be ignored by .gitignore."""
    hits = _run_git_check_ignore(BAD_PATHS)
    failed = [p for p, hit in hits.items() if not hit]
    assert not failed, (
        f"{len(failed)} bad paths NOT ignored: {failed}\n"
        f"Full results: {json.dumps(hits, indent=2)}"
    )
    # Verify 12/12
    assert len(hits) == 12, f"Expected 12 paths, got {len(hits)}"
    assert all(hits.values()), "All 12 paths must be ignored"


# ── Test 3: Audit script is reproducible ─────────────────────────────────────


def test_audit_reproducible() -> None:
    """Re-running the audit script must match the saved audit.json."""
    # Read saved audit
    assert AUDIT_JSON.exists(), f"audit.json not found at {AUDIT_JSON}"
    saved = json.loads(AUDIT_JSON.read_text(encoding="utf-8"))

    # Re-run audit
    report = _run_audit_script()

    # Compare key fields (ignore artifact_files ordering)
    assert report["tracked_files"] == saved["tracked_files"], (
        f"tracked_files mismatch: {report['tracked_files']} vs {saved['tracked_files']}"
    )
    assert report["oversized_count"] == saved["oversized_count"], (
        f"oversized_count mismatch: {report['oversized_count']} vs {saved['oversized_count']}"
    )
    assert set(f["path"] for f in report["oversized_files"]) == set(
        f["path"] for f in saved["oversized_files"]
    ), "oversized file paths must match"
    assert report["grandfathered_count"] == saved["grandfathered_count"], (
        f"grandfathered_count mismatch"
    )


# ── Site gate self-check ─────────────────────────────────────────────────────


def test_site_gate_no_sensitive_info() -> None:
    """All new files must pass site_gate strict scan."""
    new_files = [
        str(AUDIT_SCRIPT),
        str(AUDIT_JSON),
    ]
    for filepath in new_files:
        path = Path(filepath)
        if path.exists():
            content = path.read_text(encoding="utf-8")
            # Import site_gate from the tp-agent package
            sys.path.insert(0, "/root/tp-agent")
            import site_gate as sg  # noqa: E402
            result = sg.scan_strict(content)
            assert result == [], (
                f"site_gate failed for {filepath}: {result}"
            )
