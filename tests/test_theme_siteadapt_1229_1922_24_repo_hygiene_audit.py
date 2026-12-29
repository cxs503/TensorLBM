"""Tests for the tracked-file hygiene adversarial audit."""

from __future__ import annotations

import copy
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[1]
_TOOL = _REPO / "tools" / "theme_siteadapt_1229_1922_24_repo_hygiene_audit.py"
_SPEC = importlib.util.spec_from_file_location(
    "theme_siteadapt_1229_1922_24_repo_hygiene_audit", _TOOL
)
assert _SPEC is not None and _SPEC.loader is not None
AUDIT = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = AUDIT
_SPEC.loader.exec_module(AUDIT)


def _git(root: Path, *args: str, input_bytes: bytes | None = None) -> bytes:
    completed = subprocess.run(
        ["git", "-C", str(root), *args],
        input=input_bytes,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr.decode("utf-8", "replace")
    return completed.stdout


def _init_repo(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    _git(root, "init", "-q")
    return root


def _write(root: Path, relative: str, data: bytes = b"small") -> Path:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def _add_all(root: Path) -> None:
    _git(root, "add", "-A")


def _kinds(report: dict) -> set[str]:
    return {item["kind"] for item in report["findings"]}


def _finding(report: dict, kind: str) -> dict:
    return next(item for item in report["findings"] if item["kind"] == kind)


def _independent_counts(root: Path, max_bytes: int) -> dict[str, int]:
    """Recompute the core counts directly from Git, without audit helpers."""
    raw = _git(root, "ls-files", "-z", "--stage")
    entries = []
    for record in raw.split(b"\0"):
        if not record:
            continue
        metadata, path = record.split(b"\t", 1)
        mode, _sha, stage = metadata.decode("ascii").split()
        entries.append((mode, int(stage), path))
    ignore_input = b"\0".join(path for _mode, _stage, path in entries) + b"\0"
    ignored_raw = subprocess.run(
        ["git", "-C", str(root), "check-ignore", "-z", "--no-index", "--stdin"],
        input=ignore_input,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    assert ignored_raw.returncode in (0, 1)
    ignored = {item for item in ignored_raw.stdout.split(b"\0") if item}
    valid_paths = []
    large = 0
    symlinks = 0
    missing = 0
    gitlinks = 0
    unmerged = 0
    anomalies = 0
    for mode, stage, path_bytes in entries:
        try:
            path = path_bytes.decode("utf-8")
        except UnicodeDecodeError:
            anomalies += 1
            continue
        if path.startswith("/") or "\\" in path or any(ord(c) < 32 for c in path):
            anomalies += 1
            continue
        if any(part in {"", ".", ".."} for part in path.split("/")):
            anomalies += 1
            continue
        valid_paths.append(path)
        gitlinks += mode == "160000"
        unmerged += stage != 0
        target = root / path
        if not target.exists() and not target.is_symlink():
            missing += 1
            continue
        if target.is_symlink():
            symlinks += 1
            continue
        if target.stat().st_size >= max_bytes:
            large += 1
    valid_set = set(valid_paths)
    nested = set()
    for path in valid_paths:
        if path.endswith("/.gitmodules"):
            nested.add(path[: -len("/.gitmodules")])
        if path == "pyproject.toml" or not path.endswith("/pyproject.toml"):
            continue
        base = path[: -len("pyproject.toml")].rstrip("/")
        if any(p.startswith(base + "/src/") and p.endswith("/__init__.py") for p in valid_set):
            nested.add(base)
    snapshot_names = {"snapshot", "snapshots", "checkpoint", "checkpoints", "field_snapshots"}
    snapshots = sum(
        any(part.lower() in snapshot_names for part in path.split("/")[:-1])
        or path.lower().endswith(".field.pt")
        for path in valid_paths
    )
    return {
        "tracked_entries": len(entries),
        "unique_tracked_paths": len({path for _mode, _stage, path in entries}),
        "large_tracked": large,
        "tracked_ignored": len(ignored),
        "nested_checkouts": len(nested),
        "snapshot_paths": snapshots,
        "symlinks": symlinks,
        "missing_worktree_files": missing,
        "gitlinks": gitlinks,
        "unmerged_entries": unmerged,
        "path_anomalies": anomalies,
    }


def test_clean_repository_passes(tmp_path: Path) -> None:
    root = _init_repo(tmp_path / "clean")
    _write(root, "src/pkg/__init__.py")
    _write(root, "README.md", b"clean\n")
    _add_all(root)
    report = AUDIT.audit_repository(root)
    assert report["all_pass"] is True
    assert report["counts"]["total_findings"] == 0
    assert AUDIT.validate_report(report) is True


def test_large_tracked_file_is_detected(tmp_path: Path) -> None:
    root = _init_repo(tmp_path / "large")
    _write(root, "assets/data.bin", b"x" * 16)
    _add_all(root)
    report = AUDIT.audit_repository(root, max_bytes=8)
    assert _finding(report, "large_tracked")["size_bytes"] == 16
    assert report["counts"]["large_tracked"] == 1


def test_tracked_ignored_file_is_detected(tmp_path: Path) -> None:
    root = _init_repo(tmp_path / "ignored")
    _write(root, ".gitignore", b"*.pt\n")
    _write(root, "models/weights.pt", b"tracked despite ignore\n")
    _add_all(root)
    _git(root, "add", "-f", "models/weights.pt")
    report = AUDIT.audit_repository(root)
    assert _finding(report, "tracked_ignored")["path"] == "models/weights.pt"
    assert report["all_pass"] is False


def test_nested_checkout_signature_is_detected(tmp_path: Path) -> None:
    root = _init_repo(tmp_path / "nested")
    _write(root, "archive/pyproject.toml", b"[project]\n")
    _write(root, "archive/src/pkg/__init__.py")
    _add_all(root)
    report = AUDIT.audit_repository(root)
    assert _finding(report, "nested_checkout")["path"] == "archive"


def test_nested_gitmodules_is_detected(tmp_path: Path) -> None:
    root = _init_repo(tmp_path / "gitmodules")
    _write(root, "vendor/example/.gitmodules", b"[submodule]\n")
    _add_all(root)
    report = AUDIT.audit_repository(root)
    assert _finding(report, "nested_checkout")["path"] == "vendor/example"


def test_snapshot_directory_is_detected(tmp_path: Path) -> None:
    root = _init_repo(tmp_path / "snapshot")
    _write(root, "docs/snapshot/result.json", b"{}\n")
    _add_all(root)
    report = AUDIT.audit_repository(root)
    assert _finding(report, "snapshot_path")["path"] == "docs/snapshot/result.json"


def test_field_snapshot_filename_is_detected(tmp_path: Path) -> None:
    root = _init_repo(tmp_path / "field")
    _write(root, "runs/state.field.pt", b"field")
    _add_all(root)
    report = AUDIT.audit_repository(root)
    assert _finding(report, "snapshot_path")["path"] == "runs/state.field.pt"


def test_tracked_symlink_is_detected(tmp_path: Path) -> None:
    root = _init_repo(tmp_path / "symlink")
    _write(root, "target.txt", b"target")
    os.symlink("target.txt", root / "link.txt")
    _add_all(root)
    report = AUDIT.audit_repository(root)
    assert _finding(report, "symlink")["path"] == "link.txt"


def test_missing_tracked_worktree_file_is_detected(tmp_path: Path) -> None:
    root = _init_repo(tmp_path / "missing")
    path = _write(root, "gone.txt", b"gone")
    _add_all(root)
    path.unlink()
    report = AUDIT.audit_repository(root)
    assert _finding(report, "missing_worktree")["path"] == "gone.txt"


def test_gitlink_is_detected(tmp_path: Path) -> None:
    root = _init_repo(tmp_path / "gitlink")
    _write(root, "README.md", b"root\n")
    _add_all(root)
    _git(
        root,
        "-c",
        "user.name=Test",
        "-c",
        "user.email=test@example.invalid",
        "commit",
        "-qm",
        "init",
    )
    head = _git(root, "rev-parse", "HEAD").decode("ascii").strip()
    _git(root, "update-index", "--add", "--cacheinfo", f"160000,{head},submodule")
    report = AUDIT.audit_repository(root)
    assert _finding(report, "gitlink")["path"] == "submodule"


def test_unmerged_index_entry_is_detected(tmp_path: Path) -> None:
    root = _init_repo(tmp_path / "unmerged")
    path = _write(root, "conflict.txt", b"base\n")
    base = _git(root, "hash-object", "-w", str(path)).decode("ascii").strip()
    path.write_bytes(b"ours\n")
    ours = _git(root, "hash-object", "-w", str(path)).decode("ascii").strip()
    path.write_bytes(b"theirs\n")
    theirs = _git(root, "hash-object", "-w", str(path)).decode("ascii").strip()
    payload = "".join(
        f"100644 {sha} {stage}\tconflict.txt\n"
        for sha, stage in ((base, 1), (ours, 2), (theirs, 3))
    ).encode("ascii")
    _git(root, "update-index", "--index-info", input_bytes=payload)
    report = AUDIT.audit_repository(root)
    assert report["counts"]["unmerged_entries"] == 3
    assert {item["stage"] for item in report["findings"] if item["kind"] == "unmerged"} == {1, 2, 3}


def test_invalid_utf8_tracked_path_is_detected(tmp_path: Path) -> None:
    root = _init_repo(tmp_path / "invalid-utf8")
    raw_path = os.fsencode(root) + b"/bad-\xff.txt"
    with open(raw_path, "wb") as handle:
        handle.write(b"data")
    _add_all(root)
    report = AUDIT.audit_repository(root)
    finding = _finding(report, "path_anomaly")
    assert finding["path"].startswith("invalid-utf8:")
    assert bytes.fromhex(finding["raw_path_hex"]) == b"bad-\xff.txt"


def test_control_character_tracked_path_is_detected(tmp_path: Path) -> None:
    root = _init_repo(tmp_path / "control")
    _write(root, "bad\nname.txt", b"data")
    _add_all(root)
    report = AUDIT.audit_repository(root)
    finding = _finding(report, "path_anomaly")
    assert finding["path"].startswith("unsafe-path:")
    assert bytes.fromhex(finding["raw_path_hex"]).decode("utf-8") == "bad\nname.txt"


@pytest.mark.parametrize(
    "path",
    ["", "/absolute", "../escape", "a/../b", "a//b", "a/./b", "a\\b", "a\nb", "a\x7fb"],
)
def test_path_validator_rejects_unsafe_paths(path: str) -> None:
    assert AUDIT._safe_relative_path(path) is False
    with pytest.raises(AUDIT.AuditError):
        AUDIT._require_safe_path(path)


def test_path_validator_rejects_surrogate() -> None:
    assert AUDIT._safe_relative_path("bad\udcff") is False


def test_exact_allowlist_suppresses_only_the_named_finding(tmp_path: Path) -> None:
    root = _init_repo(tmp_path / "allow")
    _write(root, "assets/data.bin", b"x" * 16)
    _add_all(root)
    allowed = AUDIT.audit_repository(root, max_bytes=8, allow_large=["assets/data.bin"])
    assert allowed["all_pass"] is True
    denied = AUDIT.audit_repository(root, max_bytes=8, allow_large=["assets"])
    assert denied["counts"]["large_tracked"] == 1


@pytest.mark.parametrize("value", [0, -1, True, False, 1.5, "8", None])
def test_invalid_size_threshold_is_rejected(tmp_path: Path, value: object) -> None:
    root = _init_repo(tmp_path / "threshold")
    with pytest.raises(AUDIT.AuditError):
        AUDIT.audit_repository(root, max_bytes=value)  # type: ignore[arg-type]


def test_independent_git_recompute_matches_synthetic_audit(tmp_path: Path) -> None:
    root = _init_repo(tmp_path / "independent")
    _write(root, ".gitignore", b"*.pt\n")
    _write(root, "models/weights.pt", b"x" * 32)
    _write(root, "docs/snapshot/result.json", b"{}\n")
    _write(root, "archive/pyproject.toml", b"[project]\n")
    _write(root, "archive/src/pkg/__init__.py")
    _add_all(root)
    _git(root, "add", "-f", "models/weights.pt")
    report = AUDIT.audit_repository(root, max_bytes=8)
    expected = _independent_counts(root, 8)
    for key, value in expected.items():
        assert report["counts"][key] == value
    assert report["counts"]["total_findings"] == sum(
        report["counts"][key]
        for key in (
            "large_tracked",
            "tracked_ignored",
            "nested_checkouts",
            "snapshot_paths",
            "symlinks",
            "missing_worktree_files",
            "gitlinks",
            "unmerged_entries",
            "path_anomalies",
        )
    )


def test_real_repository_matches_independent_git_recompute() -> None:
    if not (_REPO / ".git").exists():
        pytest.skip("real repository check requires a Git worktree")
    report = AUDIT.audit_repository(_REPO)
    expected = _independent_counts(_REPO, AUDIT.DEFAULT_MAX_BYTES)
    for key, value in expected.items():
        assert report["counts"][key] == value


def _report_with_finding(tmp_path: Path) -> dict:
    root = _init_repo(tmp_path / "report")
    _write(root, "assets/data.bin", b"x" * 16)
    _add_all(root)
    return AUDIT.audit_repository(root, max_bytes=8)


def _mutate_report(report: dict, mutation: str) -> dict:
    changed = copy.deepcopy(report)
    if mutation == "schema_bool":
        changed["schema_version"] = True
    elif mutation == "repository_absolute":
        changed["repository"] = "/absolute"
    elif mutation == "max_bytes_zero":
        changed["policy"]["max_bytes"] = 0
    elif mutation == "count_bool":
        changed["counts"]["large_tracked"] = True
    elif mutation == "count_negative":
        changed["counts"]["large_tracked"] = -1
    elif mutation == "total_mismatch":
        changed["counts"]["total_findings"] += 1
    elif mutation == "all_pass_string":
        changed["all_pass"] = "false"
    elif mutation == "all_pass_inconsistent":
        changed["all_pass"] = True
    elif mutation == "unknown_kind":
        changed["findings"][0]["kind"] = "unknown"
    elif mutation == "path_traversal":
        changed["findings"][0]["path"] = "../escape"
    elif mutation == "duplicate_finding":
        changed["findings"].append(copy.deepcopy(changed["findings"][0]))
        changed["counts"]["large_tracked"] += 1
        changed["counts"]["total_findings"] += 1
    elif mutation == "size_bool":
        changed["findings"][0]["size_bytes"] = True
    elif mutation == "size_below_threshold":
        changed["findings"][0]["size_bytes"] = 1
    elif mutation == "extra_finding_key":
        changed["findings"][0]["unexpected"] = 1
    elif mutation == "missing_finding_key":
        del changed["findings"][0]["reason"]
    elif mutation == "extra_top_level_key":
        changed["unexpected"] = 1
    elif mutation == "unsorted_allowlist":
        changed["policy"]["allow_large"] = ["z", "a"]
    elif mutation == "raw_hex":
        finding = copy.deepcopy(changed["findings"][0])
        finding.update(
            kind="path_anomaly",
            path="invalid-utf8:00",
            reason="invalid",
            raw_path_hex="zz",
        )
        changed["findings"] = [finding]
        changed["counts"]["large_tracked"] = 0
        changed["counts"]["path_anomalies"] = 1
    else:
        raise AssertionError(mutation)
    return changed


@pytest.mark.parametrize(
    "mutation",
    [
        "schema_bool",
        "repository_absolute",
        "max_bytes_zero",
        "count_bool",
        "count_negative",
        "total_mismatch",
        "all_pass_string",
        "all_pass_inconsistent",
        "unknown_kind",
        "path_traversal",
        "duplicate_finding",
        "size_bool",
        "size_below_threshold",
        "extra_finding_key",
        "missing_finding_key",
        "extra_top_level_key",
        "unsorted_allowlist",
        "raw_hex",
    ],
)
def test_strict_report_validator_rejects_mutations(tmp_path: Path, mutation: str) -> None:
    report = _report_with_finding(tmp_path)
    changed = _mutate_report(report, mutation)
    with pytest.raises(AUDIT.AuditError):
        AUDIT.validate_report(changed)


def test_report_validator_accepts_independent_exact_copy(tmp_path: Path) -> None:
    report = _report_with_finding(tmp_path)
    assert AUDIT.validate_report(report, copy.deepcopy(report)) is True


def test_cli_writes_json_and_markdown_and_returns_finding_exit_code(tmp_path: Path) -> None:
    root = _init_repo(tmp_path / "cli")
    _write(root, "assets/data.bin", b"x" * 16)
    _add_all(root)
    out = tmp_path / "evidence.json"
    md_out = tmp_path / "evidence.md"
    completed = subprocess.run(
        [
            sys.executable,
            str(_TOOL),
            "--root",
            str(root),
            "--out",
            str(out),
            "--md-out",
            str(md_out),
            "--max-bytes",
            "8",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    assert completed.returncode == 1
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["counts"]["large_tracked"] == 1
    assert str(root) not in out.read_text(encoding="utf-8")
    assert str(root) not in md_out.read_text(encoding="utf-8")
    assert "Verdict: FAIL" in md_out.read_text(encoding="utf-8")


def test_cli_clean_repository_returns_zero(tmp_path: Path) -> None:
    root = _init_repo(tmp_path / "cli-clean")
    _write(root, "README.md", b"clean\n")
    _add_all(root)
    out = tmp_path / "evidence.json"
    completed = subprocess.run(
        [sys.executable, str(_TOOL), "--root", str(root), "--out", str(out)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    assert completed.returncode == 0
    assert json.loads(out.read_text(encoding="utf-8"))["all_pass"] is True


def test_cli_invalid_threshold_returns_contract_error(tmp_path: Path) -> None:
    root = _init_repo(tmp_path / "cli-invalid")
    completed = subprocess.run(
        [
            sys.executable,
            str(_TOOL),
            "--root",
            str(root),
            "--out",
            str(tmp_path / "evidence.json"),
            "--max-bytes",
            "0",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    assert completed.returncode == 2
    assert b"max_bytes" in completed.stderr
