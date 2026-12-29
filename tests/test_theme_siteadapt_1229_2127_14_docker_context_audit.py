from __future__ import annotations

import copy
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

TOOL_PATH = (
    Path(__file__).parents[1] / "tools" / "theme-siteadapt-1229-2127-14_docker_context_audit.py"
)
SPEC = importlib.util.spec_from_file_location("docker_context_audit", TOOL_PATH)
assert SPEC is not None and SPEC.loader is not None
AUDIT = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = AUDIT
SPEC.loader.exec_module(AUDIT)


def _context(tmp_path: Path, dockerignore: str = "") -> Path:
    root = tmp_path / "context"
    root.mkdir()
    (root / ".dockerignore").write_text(dockerignore, encoding="utf-8")
    return root


def _write(root: Path, rel: str, data: bytes = b"x") -> Path:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def _included(report: dict) -> set[str]:
    return {item["path"] for item in report["files"] if item["included"]}


def _finding(report: dict, kind: str) -> dict:
    matches = [item for item in report["findings"] if item["kind"] == kind]
    assert len(matches) == 1
    return matches[0]


def test_clean_context_passes(tmp_path: Path) -> None:
    root = _context(tmp_path, "# empty\n")
    _write(root, "src/pkg/__init__.py", b"")
    _write(root, "README.md", b"clean\n")
    report = AUDIT.audit_context(root)
    assert report["all_pass"] is True
    assert report["counts"]["total_findings"] == 0
    assert AUDIT.validate_report(report) is True


def test_root_large_file_is_detected_at_boundary(tmp_path: Path) -> None:
    root = _context(tmp_path)
    _write(root, "assets/data.bin", b"x" * 16)
    report = AUDIT.audit_context(root, max_bytes=16)
    finding = _finding(report, "large_file")
    assert finding["size_bytes"] == 16
    assert finding["threshold_bytes"] == 16


def test_nested_large_file_is_detected(tmp_path: Path) -> None:
    root = _context(tmp_path)
    _write(root, "a/b/c/data.bin", b"x" * 17)
    report = AUDIT.audit_context(root, max_bytes=16)
    assert _finding(report, "large_file")["path"] == "a/b/c/data.bin"


def test_heavy_suffix_is_case_insensitive(tmp_path: Path) -> None:
    root = _context(tmp_path)
    _write(root, "models/weights.PT", b"x")
    report = AUDIT.audit_context(root)
    assert _finding(report, "heavy_binary")["suffix"] == ".pt"


def test_root_glob_does_not_match_nested_paths(tmp_path: Path) -> None:
    root = _context(tmp_path, "*.npz\n")
    _write(root, "root.npz")
    _write(root, "nested/child.npz")
    report = AUDIT.audit_context(root)
    assert "root.npz" not in _included(report)
    assert "nested/child.npz" in _included(report)
    assert _finding(report, "heavy_binary")["path"] == "nested/child.npz"


def test_double_star_glob_matches_root_and_nested_paths(tmp_path: Path) -> None:
    root = _context(tmp_path, "**/*.npz\n")
    _write(root, "root.npz")
    _write(root, "nested/child.npz")
    report = AUDIT.audit_context(root)
    assert report["all_pass"] is True
    assert "root.npz" not in _included(report)
    assert "nested/child.npz" not in _included(report)


def test_directory_pattern_excludes_descendants(tmp_path: Path) -> None:
    root = _context(tmp_path, "cache/\n")
    _write(root, "cache/a.bin")
    _write(root, "pkg/cache/b.bin")
    report = AUDIT.audit_context(root)
    assert "cache/a.bin" not in _included(report)
    assert "pkg/cache/b.bin" in _included(report)


def test_double_star_directory_pattern_excludes_nested_descendants(tmp_path: Path) -> None:
    root = _context(tmp_path, "**/cache/\n")
    _write(root, "cache/a.bin")
    _write(root, "pkg/cache/b.bin")
    report = AUDIT.audit_context(root)
    assert report["all_pass"] is True


def test_negation_reincludes_only_matching_scope(tmp_path: Path) -> None:
    root = _context(tmp_path, "**/*.npz\n!keep.npz\n")
    _write(root, "keep.npz")
    _write(root, "drop.npz")
    _write(root, "nested/keep.npz")
    report = AUDIT.audit_context(root)
    assert "keep.npz" in _included(report)
    assert "drop.npz" not in _included(report)
    assert "nested/keep.npz" not in _included(report)


def test_double_star_negation_reincludes_all_scopes(tmp_path: Path) -> None:
    root = _context(tmp_path, "**/*.npz\n!**/keep.npz\n")
    _write(root, "keep.npz")
    _write(root, "nested/keep.npz")
    _write(root, "nested/drop.npz")
    report = AUDIT.audit_context(root)
    assert "keep.npz" in _included(report)
    assert "nested/keep.npz" in _included(report)
    assert "nested/drop.npz" not in _included(report)


def test_last_matching_rule_wins(tmp_path: Path) -> None:
    root = _context(tmp_path, "**/*.npz\n!**/*.npz\n**/drop.npz\n")
    _write(root, "keep.npz")
    _write(root, "nested/drop.npz")
    report = AUDIT.audit_context(root)
    assert "keep.npz" in _included(report)
    assert "nested/drop.npz" not in _included(report)


def test_question_mark_and_character_class(tmp_path: Path) -> None:
    root = _context(tmp_path, "temp?\nfile[0-9].dat\n")
    _write(root, "temp1")
    _write(root, "temp12")
    _write(root, "file7.dat")
    _write(root, "filex.dat")
    report = AUDIT.audit_context(root)
    included = _included(report)
    assert "temp1" not in included
    assert "temp12" in included
    assert "file7.dat" not in included
    assert "filex.dat" in included


def test_comments_and_escaped_leading_characters(tmp_path: Path) -> None:
    root = _context(tmp_path, "# comment\n\\#hash\n\\!bang\n")
    _write(root, "#hash")
    _write(root, "!bang")
    _write(root, "ordinary")
    report = AUDIT.audit_context(root)
    included = _included(report)
    assert "#hash" not in included
    assert "!bang" not in included
    assert "ordinary" in included


@pytest.mark.parametrize("pattern", ["[", "!", "../escape", "foo/../../bar"])
def test_invalid_patterns_fail_closed(tmp_path: Path, pattern: str) -> None:
    root = _context(tmp_path, pattern + "\n")
    with pytest.raises(AUDIT.AuditError):
        AUDIT.audit_context(root)


def test_missing_dockerignore_fails_closed(tmp_path: Path) -> None:
    root = tmp_path / "context"
    root.mkdir()
    with pytest.raises(AUDIT.AuditError, match="dockerignore"):
        AUDIT.audit_context(root)


def test_control_files_are_always_included(tmp_path: Path) -> None:
    root = _context(tmp_path, ".dockerignore\nDockerfile\n")
    _write(root, "Dockerfile", b"FROM scratch\n")
    report = AUDIT.audit_context(root)
    included = _included(report)
    assert ".dockerignore" in included
    assert "Dockerfile" in included
    assert all(item["control"] for item in report["files"] if item["path"] in AUDIT.CONTROL_FILES)


def test_symlink_directory_is_not_followed(tmp_path: Path) -> None:
    root = _context(tmp_path)
    outside = tmp_path / "outside"
    _write(outside, "hidden.npz", b"x" * 100)
    (root / "linked").symlink_to(outside, target_is_directory=True)
    report = AUDIT.audit_context(root)
    paths = {item["path"] for item in report["files"]}
    assert paths == {".dockerignore", "linked"}
    linked = next(item for item in report["files"] if item["path"] == "linked")
    assert linked["kind"] == "symlink"
    assert linked["included"] is True


def test_symlink_file_uses_link_size_not_target_size(tmp_path: Path) -> None:
    root = _context(tmp_path)
    target = _write(tmp_path, "target.bin", b"x" * 1000)
    (root / "link.bin").symlink_to(target)
    report = AUDIT.audit_context(root, max_bytes=100)
    assert report["counts"]["large_files"] == 0
    linked = next(item for item in report["files"] if item["path"] == "link.bin")
    assert linked["size_bytes"] == len(str(target))


def test_snapshot_and_run_directories_are_detected(tmp_path: Path) -> None:
    root = _context(tmp_path)
    _write(root, "docs/snapshots/result.json", b"{}")
    _write(root, "runs/case/state.json", b"{}")
    report = AUDIT.audit_context(root)
    assert _finding(report, "snapshot_path")["path"] == "docs/snapshots/result.json"
    assert _finding(report, "run_artifact")["path"] == "runs/case/state.json"


def test_allowlists_are_exact_and_sorted(tmp_path: Path) -> None:
    root = _context(tmp_path)
    _write(root, "keep/data.bin", b"x" * 20)
    _write(root, "other/data.bin", b"x" * 20)
    report = AUDIT.audit_context(
        root,
        max_bytes=16,
        allow_large=["keep/data.bin"],
        allow_heavy=["keep/data.bin"],
    )
    assert all(item["path"] != "keep/data.bin" for item in report["findings"])
    assert {item["path"] for item in report["findings"]} == {"other/data.bin"}
    assert report["policy"]["allow_large"] == ["keep/data.bin"]


def test_unsafe_allowlist_is_rejected(tmp_path: Path) -> None:
    root = _context(tmp_path)
    with pytest.raises(AUDIT.AuditError):
        AUDIT.audit_context(root, allow_large=["../escape"])


@pytest.mark.parametrize("value", [True, False, 0, -1, 1.5])
def test_invalid_max_bytes_is_rejected(tmp_path: Path, value: object) -> None:
    root = _context(tmp_path)
    with pytest.raises(AUDIT.AuditError):
        AUDIT.audit_context(root, max_bytes=value)  # type: ignore[arg-type]


def test_report_is_deterministic(tmp_path: Path) -> None:
    root = _context(tmp_path, "**/*.npz\n")
    _write(root, "b.npz")
    _write(root, "a.txt")
    first = AUDIT.audit_context(root)
    second = AUDIT.audit_context(root)
    assert first == second


def test_report_validator_rejects_count_mutation(tmp_path: Path) -> None:
    root = _context(tmp_path)
    _write(root, "a.txt")
    report = AUDIT.audit_context(root)
    mutated = copy.deepcopy(report)
    mutated["counts"]["included_entries"] += 1
    with pytest.raises(AUDIT.AuditError):
        AUDIT.validate_report(mutated)


def test_report_validator_rejects_finding_size_mutation(tmp_path: Path) -> None:
    root = _context(tmp_path)
    _write(root, "a.bin", b"x" * 20)
    report = AUDIT.audit_context(root, max_bytes=16)
    mutated = copy.deepcopy(report)
    mutated["findings"][0]["size_bytes"] = 19
    with pytest.raises(AUDIT.AuditError):
        AUDIT.validate_report(mutated)


def test_report_validator_rejects_unsorted_files(tmp_path: Path) -> None:
    root = _context(tmp_path)
    _write(root, "b.txt")
    _write(root, "a.txt")
    report = AUDIT.audit_context(root)
    mutated = copy.deepcopy(report)
    mutated["files"].reverse()
    with pytest.raises(AUDIT.AuditError):
        AUDIT.validate_report(mutated)


def test_unicode_and_spaces_in_paths(tmp_path: Path) -> None:
    root = _context(tmp_path, "**/*.npz\n")
    _write(root, "data dir/温度场.npz")
    _write(root, "data dir/说明.txt")
    report = AUDIT.audit_context(root)
    assert report["all_pass"] is True
    assert "data dir/温度场.npz" not in _included(report)
    assert "data dir/说明.txt" in _included(report)


def test_cli_writes_json_and_markdown_and_returns_one(tmp_path: Path) -> None:
    root = _context(tmp_path)
    _write(root, "data.npz")
    json_path = tmp_path / "report.json"
    md_path = tmp_path / "report.md"
    completed = subprocess.run(
        [
            sys.executable,
            str(TOOL_PATH),
            "--root",
            str(root),
            "--json",
            str(json_path),
            "--markdown",
            str(md_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 1
    report = json.loads(json_path.read_text(encoding="utf-8"))
    assert AUDIT.validate_report(report) is True
    assert "Verdict: FAIL" in md_path.read_text(encoding="utf-8")


def test_cli_returns_zero_for_clean_context(tmp_path: Path) -> None:
    root = _context(tmp_path, "**/*.npz\n")
    _write(root, "data.npz")
    completed = subprocess.run(
        [sys.executable, str(TOOL_PATH), "--root", str(root)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0
    report = json.loads(completed.stdout)
    assert report["all_pass"] is True


def test_cli_returns_two_for_invalid_input(tmp_path: Path) -> None:
    root = tmp_path / "missing"
    completed = subprocess.run(
        [sys.executable, str(TOOL_PATH), "--root", str(root)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 2
    assert completed.stdout == ""
    assert "ERROR:" in completed.stderr


def test_exclude_paths_omit_files_and_subtrees(tmp_path: Path) -> None:
    root = _context(tmp_path)
    _write(root, "evidence/report.json", b"{}")
    _write(root, "evidence/nested/data.bin", b"x" * 100)
    _write(root, "src/keep.txt")
    report = AUDIT.audit_context(
        root,
        max_bytes=16,
        exclude_paths=["evidence"],
    )
    assert {item["path"] for item in report["files"]} == {".dockerignore", "src/keep.txt"}
    assert report["policy"]["exclude_paths"] == ["evidence"]
    assert report["all_pass"] is True


VERIFY_PATH = TOOL_PATH.with_name("theme-siteadapt-1229-2127-14_verify_context_evidence.py")
VERIFY_SPEC = importlib.util.spec_from_file_location("docker_context_verify", VERIFY_PATH)
assert VERIFY_SPEC is not None and VERIFY_SPEC.loader is not None
VERIFY = importlib.util.module_from_spec(VERIFY_SPEC)
sys.modules[VERIFY_SPEC.name] = VERIFY
VERIFY_SPEC.loader.exec_module(VERIFY)


def test_independent_git_oracle_matches_root_only_semantics(tmp_path: Path) -> None:
    root = _context(tmp_path, "*.npz\n")
    _write(root, "root.npz")
    _write(root, "nested/child.npz")
    report = AUDIT.audit_context(root)
    result = VERIFY.verify(root, report)
    assert result["pass"] is True
    assert result["mismatch_count"] == 0


def test_independent_git_oracle_detects_inventory_mutation(tmp_path: Path) -> None:
    root = _context(tmp_path, "**/*.npz\n")
    _write(root, "nested/child.npz")
    report = AUDIT.audit_context(root)
    mutated = copy.deepcopy(report)
    mutated["files"] = [item for item in mutated["files"] if item["path"] != "nested/child.npz"]
    result = VERIFY.verify(root, mutated)
    assert result["pass"] is False
    assert result["mismatch_count"] >= 1


def test_repository_dockerignore_covers_representative_heavy_paths(tmp_path: Path) -> None:
    rules = (Path(__file__).parents[1] / ".dockerignore").read_text(encoding="utf-8")
    root = _context(tmp_path, rules)
    heavy_paths = [
        "models/weights.pt",
        "data/root.npz",
        "nested/data/field.npy",
        "checkpoints/epoch.ckpt",
        "nested/snapshots/state.json",
        "runs/case/state.json",
        "nested/results_1/summary.json",
        "nested/artifacts/fields/state.h5",
        "archive/bundle.zip",
    ]
    for path in heavy_paths:
        _write(root, path)
    _write(root, "src/tensorlbm/__init__.py")
    _write(root, "pyproject.toml", b"[project]\n")
    report = AUDIT.audit_context(root)
    assert report["all_pass"] is True
    included = _included(report)
    assert all(path not in included for path in heavy_paths)
    assert "src/tensorlbm/__init__.py" in included
    assert "pyproject.toml" in included


def test_report_validator_rejects_omitted_finding_even_with_counts_adjusted(tmp_path: Path) -> None:
    root = _context(tmp_path)
    _write(root, "data.npz")
    report = AUDIT.audit_context(root)
    mutated = copy.deepcopy(report)
    mutated["findings"] = []
    mutated["counts"]["heavy_binaries"] = 0
    mutated["counts"]["total_findings"] = 0
    mutated["all_pass"] = True
    with pytest.raises(AUDIT.AuditError, match="policy-derived"):
        AUDIT.validate_report(mutated)


def test_report_validator_rejects_extra_finding_for_clean_file(tmp_path: Path) -> None:
    root = _context(tmp_path)
    _write(root, "clean.txt")
    report = AUDIT.audit_context(root)
    mutated = copy.deepcopy(report)
    mutated["findings"] = [
        {
            "kind": "large_file",
            "path": "clean.txt",
            "severity": "error",
            "reason": "injected",
            "size_bytes": 1,
            "threshold_bytes": 1,
        }
    ]
    mutated["counts"]["large_files"] = 1
    mutated["counts"]["total_findings"] = 1
    mutated["all_pass"] = False
    with pytest.raises(AUDIT.AuditError):
        AUDIT.validate_report(mutated)


def test_report_validator_rejects_file_under_excluded_path(tmp_path: Path) -> None:
    root = _context(tmp_path)
    _write(root, "evidence/report.json", b"{}")
    report = AUDIT.audit_context(root, exclude_paths=["evidence"])
    mutated = copy.deepcopy(report)
    mutated["files"].append(
        {
            "path": "evidence/report.json",
            "size_bytes": 2,
            "kind": "file",
            "control": False,
            "included": True,
        }
    )
    mutated["files"].sort(key=lambda item: item["path"])
    mutated["counts"]["total_entries"] += 1
    mutated["counts"]["included_entries"] += 1
    mutated["counts"]["included_bytes"] += 2
    with pytest.raises(AUDIT.AuditError, match="excluded path"):
        AUDIT.validate_report(mutated)


def test_alternate_rules_file_is_bound_by_hash(tmp_path: Path) -> None:
    root = _context(tmp_path, "**/*.npz\n")
    _write(root, "data.npz")
    alternate = tmp_path / "alternate.rules"
    alternate.write_text("", encoding="utf-8")
    report = AUDIT.audit_context(root, dockerignore_path=alternate)
    assert report["all_pass"] is False
    assert report["policy"]["dockerignore_sha256"] == AUDIT.hashlib.sha256(b"").hexdigest()
    assert AUDIT.validate_report(report) is True


def test_independent_oracle_accepts_alternate_rules(tmp_path: Path) -> None:
    root = _context(tmp_path, "**/*.npz\n")
    _write(root, "data.npz")
    alternate = tmp_path / "alternate.rules"
    alternate.write_text("", encoding="utf-8")
    report = AUDIT.audit_context(root, dockerignore_path=alternate)
    result = VERIFY.verify(root, report, dockerignore_path=alternate)
    assert result["pass"] is True
