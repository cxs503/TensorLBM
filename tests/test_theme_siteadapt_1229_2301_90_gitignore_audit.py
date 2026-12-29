"""Regression tests for Git staging hygiene of heavy generated artifacts."""

from __future__ import annotations

import importlib.util
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).parents[1]
TOOL_PATH = ROOT / "tools" / "theme-siteadapt-1229-2301-90_gitignore_audit.py"
SPEC = importlib.util.spec_from_file_location("theme_gitignore_audit", TOOL_PATH)
assert SPEC is not None and SPEC.loader is not None
AUDIT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(AUDIT)


def _repo(tmp_path: Path, rules: str) -> Path:
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    (tmp_path / ".gitignore").write_text(rules, encoding="utf-8")
    return tmp_path


def _repository_rules() -> str:
    return (ROOT / ".gitignore").read_text(encoding="utf-8")


def test_repository_policy_covers_heavy_paths_and_preserves_sources() -> None:
    report = AUDIT.audit_repository(ROOT)

    assert report["all_pass"] is True
    assert report["counts"] == {
        "heavy_suffixes": 12,
        "heavy_paths": 24,
        "heavy_ignored": 24,
        "snapshot_dirs": 7,
        "snapshot_paths": 14,
        "snapshot_ignored": 14,
        "safe_paths": 12,
        "safe_ignored": 0,
    }
    assert report["tracked"]["heavy_sample"]


def test_removed_heavy_suffix_rule_is_detected(tmp_path: Path) -> None:
    rules = _repository_rules().replace("*.npz\n", "", 1)
    root = _repo(tmp_path, rules)

    report = AUDIT.audit_repository(root)

    assert report["all_pass"] is False
    assert report["counts"]["heavy_ignored"] == 22
    assert set(report["heavy"]["not_ignored"]) == {
        path for path in AUDIT.HEAVY_PATHS if path.endswith(".npz")
    }


def test_removed_snapshot_rule_is_detected(tmp_path: Path) -> None:
    rules = _repository_rules().replace("restart/\n", "", 1)
    root = _repo(tmp_path, rules)

    report = AUDIT.audit_repository(root)

    assert report["all_pass"] is False
    assert report["counts"]["snapshot_ignored"] == 12
    assert set(report["snapshots"]["not_ignored"]) == {
        path for path in AUDIT.SNAPSHOT_PATHS if "/restart/" in path
    }


def test_overbroad_source_rule_is_detected(tmp_path: Path) -> None:
    root = _repo(tmp_path, _repository_rules() + "\n*.py\n")

    report = AUDIT.audit_repository(root)

    assert report["all_pass"] is False
    assert report["counts"]["safe_ignored"] >= 4
    assert all(path.endswith(".py") for path in report["safe"]["ignored"])


def test_ignore_rule_does_not_untrack_existing_heavy_file(tmp_path: Path) -> None:
    root = _repo(tmp_path, "")
    relative = "benchmarks/generated/already_tracked.npz"
    path = root / relative
    path.parent.mkdir(parents=True)
    path.write_bytes(b"tracked before ignore rule\n")
    subprocess.run(["git", "-C", str(root), "add", "--", relative], check=True)
    (root / ".gitignore").write_text("*.npz\n", encoding="utf-8")

    tracked, _ = AUDIT.tracked_inventory(root)
    ignored = AUDIT.ignored_paths(root, [relative])

    assert relative in tracked
    assert relative in ignored


def test_cli_writes_deterministic_json_and_returns_zero(tmp_path: Path) -> None:
    output = tmp_path / "report.json"

    rc = AUDIT.main(["--root", str(ROOT), "--output", str(output)])
    first = output.read_bytes()
    rc_again = AUDIT.main(["--root", str(ROOT), "--output", str(output)])

    assert rc == 0
    assert rc_again == 0
    assert output.read_bytes() == first
    report = json.loads(first)
    assert report["schema_version"] == AUDIT.SCHEMA_VERSION
    assert report["task_key"] == AUDIT.TASK_KEY
    assert report["all_pass"] is True
