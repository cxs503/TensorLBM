"""CI ratchet gate tests for the tracked-inventory hygiene policy (T15).

The ratchet binds the live ``git ls-files`` inventory to a frozen allowlist:
the repository may only shrink.  These tests run the ratchet against the real
repository (frozen policy must pass with zero findings) and against synthetic
repositories where each predeclared mutation must fail the gate.
"""

from __future__ import annotations

import copy
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
TOOL_PATH = ROOT / "tools" / "theme-siteadapt-1230-0947-98_repo_hygiene_ratchet.py"
POLICY_PATH = ROOT / "tools" / "theme-siteadapt-1230-0947-98_repo_hygiene_ratchet_policy.json"

SPEC = importlib.util.spec_from_file_location("theme_siteadapt_1230_0947_98_ratchet", TOOL_PATH)
assert SPEC is not None and SPEC.loader is not None
RATCHET = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = RATCHET
SPEC.loader.exec_module(RATCHET)


def _git(root: Path, *args: str) -> None:
    completed = subprocess.run(
        ["git", "-C", str(root), *args],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr.decode("utf-8", "replace")


def _init_repo(root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    _git(root, "init", "-q")
    _git(root, "config", "user.email", "ratchet@example.invalid")
    _git(root, "config", "user.name", "Ratchet Test")


def _write(root: Path, relative: str, data: bytes) -> Path:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def _commit(root: Path) -> None:
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "test state")


def _synthetic_policy(root: Path) -> dict:
    """Freeze the synthetic repo's current inventory into a policy."""

    return RATCHET.build_policy(root)


def _kinds(report: dict) -> set[str]:
    return {item["kind"] for item in report["findings"]}


# ── Live repository: frozen policy must pass with zero findings ─────────────


def test_live_repository_passes_frozen_policy() -> None:
    policy = RATCHET.load_policy(POLICY_PATH)
    report = RATCHET.audit_repository(ROOT, policy)

    assert report["all_pass"] is True
    assert report["counts"]["total_findings"] == 0
    assert report["counts"]["allowlist_entries"] == 556
    assert report["counts"]["heavy_tracked"] == 556
    assert RATCHET.validate_report(report)


def test_live_policy_document_is_well_formed() -> None:
    policy = RATCHET.load_policy(POLICY_PATH)
    assert policy["task_key"] == RATCHET.TASK_KEY
    assert policy["max_bytes"] == 20 * 1024 * 1024
    assert ".stl" in policy["heavy_suffixes"]
    assert ".pkl" in policy["heavy_suffixes"]
    assert ".pickle" in policy["heavy_suffixes"]
    assert ".pt" in policy["heavy_suffixes"]
    assert ".pth" in policy["heavy_suffixes"]
    assert "snapshots" in policy["snapshot_dir_names"]
    assert "checkpoints" in policy["snapshot_dir_names"]
    paths = [entry["path"] for entry in policy["allowlist"]]
    assert len(paths) == len(set(paths)) == 556
    assert "models/suboff_v0.3.pt" in paths


def test_live_gitignore_covers_new_suffix_gaps() -> None:
    """The three suffix gaps closed by this task must be ignored by Git."""

    probes = (
        "benchmarks/generated/heavy.stl",
        "docs/generated/heavy.pkl",
        "docs/generated/heavy.pickle",
    )
    payload = b"\0".join(p.encode("utf-8") for p in probes) + b"\0"
    result = subprocess.run(
        ["git", "-C", str(ROOT), "check-ignore", "--no-index", "--stdin", "-z"],
        input=payload,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    assert result.returncode in (0, 1), result.stderr.decode("utf-8", "replace")
    ignored = {item.decode("utf-8") for item in result.stdout.split(b"\0") if item}
    assert ignored == set(probes)


# ── Synthetic ratchet semantics: every mutation must fail the gate ──────────


def test_new_heavy_tracked_file_fails(tmp_path: Path) -> None:
    _init_repo(tmp_path)
    _write(tmp_path, "benchmarks/case/field.npz", b"legacy")
    _commit(tmp_path)
    policy = _synthetic_policy(tmp_path)
    assert RATCHET.audit_repository(tmp_path, policy)["all_pass"] is True

    _write(tmp_path, "benchmarks/case/field_dump.npz", b"new heavy artifact")
    _commit(tmp_path)
    report = RATCHET.audit_repository(tmp_path, policy)

    assert report["all_pass"] is False
    assert _kinds(report) == {"new_heavy_tracked"}
    assert report["findings"][0]["path"] == "benchmarks/case/field_dump.npz"
    assert RATCHET.validate_report(report)


def test_new_file_under_snapshot_dir_fails(tmp_path: Path) -> None:
    _init_repo(tmp_path)
    _write(tmp_path, "src/mod.py", b"x = 1\n")
    _commit(tmp_path)
    policy = _synthetic_policy(tmp_path)

    _write(tmp_path, "snapshots/state.json", b"{}")
    _commit(tmp_path)
    report = RATCHET.audit_repository(tmp_path, policy)

    assert report["all_pass"] is False
    assert _kinds(report) == {"new_heavy_tracked"}
    assert report["findings"][0]["path"] == "snapshots/state.json"


def test_size_drift_fails(tmp_path: Path) -> None:
    _init_repo(tmp_path)
    _write(tmp_path, "benchmarks/case/field.npz", b"0123456789")
    _commit(tmp_path)
    policy = _synthetic_policy(tmp_path)

    _write(tmp_path, "benchmarks/case/field.npz", b"0123456789EXTRA")
    _commit(tmp_path)
    report = RATCHET.audit_repository(tmp_path, policy)

    assert report["all_pass"] is False
    assert _kinds(report) == {"allowlist_drift"}
    finding = report["findings"][0]
    assert finding["expected_size_bytes"] == 10
    assert finding["actual_size_bytes"] == 15
    assert finding["expected_sha256"] != finding["actual_sha256"]


def test_hash_drift_same_size_fails(tmp_path: Path) -> None:
    _init_repo(tmp_path)
    _write(tmp_path, "benchmarks/case/field.npz", b"aaaaaaaaaa")
    _commit(tmp_path)
    policy = _synthetic_policy(tmp_path)

    _write(tmp_path, "benchmarks/case/field.npz", b"bbbbbbbbbb")
    _commit(tmp_path)
    report = RATCHET.audit_repository(tmp_path, policy)

    assert report["all_pass"] is False
    assert _kinds(report) == {"allowlist_drift"}
    finding = report["findings"][0]
    assert finding["expected_size_bytes"] == finding["actual_size_bytes"] == 10
    assert finding["expected_sha256"] != finding["actual_sha256"]


def test_stale_allowlist_entry_fails(tmp_path: Path) -> None:
    _init_repo(tmp_path)
    _write(tmp_path, "benchmarks/case/field.npz", b"legacy")
    _commit(tmp_path)
    policy = _synthetic_policy(tmp_path)

    _git(tmp_path, "rm", "-q", "benchmarks/case/field.npz")
    _commit(tmp_path)
    report = RATCHET.audit_repository(tmp_path, policy)

    assert report["all_pass"] is False
    assert _kinds(report) == {"allowlist_stale"}
    assert report["findings"][0]["path"] == "benchmarks/case/field.npz"


def test_oversize_non_heavy_suffix_fails(tmp_path: Path) -> None:
    _init_repo(tmp_path)
    _write(tmp_path, "src/mod.py", b"x = 1\n")
    _commit(tmp_path)
    policy = _synthetic_policy(tmp_path)
    policy["max_bytes"] = 1024

    _write(tmp_path, "docs/big.json", b"0" * 2048)
    _commit(tmp_path)
    report = RATCHET.audit_repository(tmp_path, policy)

    assert report["all_pass"] is False
    assert _kinds(report) == {"oversize_tracked"}
    finding = report["findings"][0]
    assert finding["path"] == "docs/big.json"
    assert finding["size_bytes"] == 2048
    assert finding["threshold_bytes"] == 1024


def test_legitimate_small_source_file_passes(tmp_path: Path) -> None:
    _init_repo(tmp_path)
    _write(tmp_path, "benchmarks/case/field.npz", b"legacy")
    _commit(tmp_path)
    policy = _synthetic_policy(tmp_path)

    _write(tmp_path, "src/new_module.py", b"y = 2\n")
    _commit(tmp_path)
    report = RATCHET.audit_repository(tmp_path, policy)

    assert report["all_pass"] is True
    assert report["counts"]["total_findings"] == 0


# ── Report validator: tamper detection ──────────────────────────────────────


def test_validator_rejects_count_tamper(tmp_path: Path) -> None:
    _init_repo(tmp_path)
    _write(tmp_path, "benchmarks/case/field.npz", b"legacy")
    _commit(tmp_path)
    policy = _synthetic_policy(tmp_path)
    report = RATCHET.audit_repository(tmp_path, policy)
    assert RATCHET.validate_report(report) is True

    tampered = copy.deepcopy(report)
    tampered["counts"]["total_findings"] = 5
    assert RATCHET.validate_report(tampered) is False


def test_validator_rejects_verdict_tamper(tmp_path: Path) -> None:
    _init_repo(tmp_path)
    _write(tmp_path, "benchmarks/case/field.npz", b"legacy")
    _commit(tmp_path)
    policy = _synthetic_policy(tmp_path)
    report = RATCHET.audit_repository(tmp_path, policy)

    tampered = copy.deepcopy(report)
    tampered["all_pass"] = not report["all_pass"]
    assert RATCHET.validate_report(tampered) is False


def test_validator_rejects_unknown_finding_kind(tmp_path: Path) -> None:
    _init_repo(tmp_path)
    _write(tmp_path, "benchmarks/case/field.npz", b"legacy")
    _commit(tmp_path)
    policy = _synthetic_policy(tmp_path)
    report = RATCHET.audit_repository(tmp_path, policy)

    tampered = copy.deepcopy(report)
    tampered["findings"].append(
        {"kind": "invented", "path": "x", "reason": "r"}
    )
    assert RATCHET.validate_report(tampered) is False


def test_validator_rejects_extra_finding_key(tmp_path: Path) -> None:
    _init_repo(tmp_path)
    _write(tmp_path, "benchmarks/case/field.npz", b"legacy")
    _commit(tmp_path)
    policy = _synthetic_policy(tmp_path)
    report = RATCHET.audit_repository(tmp_path, policy)

    tampered = copy.deepcopy(report)
    tampered["findings"].append(
        {"kind": "oversize_tracked", "path": "x", "reason": "r", "sneaky": 1}
    )
    assert RATCHET.validate_report(tampered) is False


def test_policy_loader_rejects_duplicate_allowlist_path(tmp_path: Path) -> None:
    _init_repo(tmp_path)
    _write(tmp_path, "benchmarks/case/field.npz", b"legacy")
    _commit(tmp_path)
    policy = _synthetic_policy(tmp_path)
    entry = copy.deepcopy(policy["allowlist"][0])
    policy["allowlist"].append(entry)
    (tmp_path / "policy.json").write_text(json.dumps(policy), encoding="utf-8")
    with pytest.raises(RATCHET.RatchetError):
        RATCHET.load_policy(tmp_path / "policy.json")


def test_policy_loader_rejects_bad_sha256(tmp_path: Path) -> None:
    _init_repo(tmp_path)
    _write(tmp_path, "benchmarks/case/field.npz", b"legacy")
    _commit(tmp_path)
    policy = _synthetic_policy(tmp_path)
    policy["allowlist"][0]["sha256"] = "0" * 63
    (tmp_path / "policy.json").write_text(json.dumps(policy), encoding="utf-8")
    with pytest.raises(RATCHET.RatchetError):
        RATCHET.load_policy(tmp_path / "policy.json")
