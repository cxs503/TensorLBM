"""Strict policy and coverage regressions for the tracked-artifact ratchet."""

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


def _load():
    spec = importlib.util.spec_from_file_location("theme_siteadapt_1230_1632_81_ratchet", TOOL_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


RATCHET = _load()


def _canonical() -> dict:
    return json.loads(POLICY_PATH.read_text(encoding="utf-8"))


def _write_policy(tmp_path: Path, policy: dict, name: str = "policy.json") -> Path:
    path = tmp_path / name
    path.write_text(json.dumps(policy), encoding="utf-8")
    return path


def _git(root: Path, *args: str) -> bytes:
    result = subprocess.run(
        ["git", "-C", str(root), *args],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    assert result.returncode == 0, result.stderr.decode("utf-8", "replace")
    return result.stdout


def _init_repo(root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    _git(root, "init", "-q")
    _git(root, "config", "user.email", "ratchet@example.invalid")
    _git(root, "config", "user.name", "Ratchet Test")
    (root / "src").mkdir()
    (root / "src" / "mod.py").write_text("x = 1\n", encoding="utf-8")
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "initial")


INVALID_MUTATIONS = (
    "extra_top_level",
    "wrong_task_key",
    "nonhex_sha256",
    "absolute_path",
    "parent_path",
    "backslash_path",
    "duplicate_suffix",
    "unsorted_allowlist",
    "raised_max_bytes",
    "removed_snapshot_name",
    "nonheavy_allowlist_path",
    "bool_schema_version",
    "duplicate_allowlist_path",
)


def _mutate(name: str, policy: dict) -> None:
    if name == "extra_top_level":
        policy["extra"] = 1
    elif name == "wrong_task_key":
        policy["task_key"] = "wrong"
    elif name == "nonhex_sha256":
        policy["allowlist"][0]["sha256"] = "g" * 64
    elif name == "absolute_path":
        policy["allowlist"][0]["path"] = "/tmp/field.npz"
    elif name == "parent_path":
        policy["allowlist"][0]["path"] = "../field.npz"
    elif name == "backslash_path":
        policy["allowlist"][0]["path"] = "benchmarks\\field.npz"
    elif name == "duplicate_suffix":
        policy["heavy_suffixes"].append(".npz")
    elif name == "unsorted_allowlist":
        policy["allowlist"].reverse()
    elif name == "raised_max_bytes":
        policy["max_bytes"] = RATCHET.DEFAULT_MAX_BYTES * 2
    elif name == "removed_snapshot_name":
        policy["snapshot_dir_names"].remove("snapshots")
    elif name == "nonheavy_allowlist_path":
        policy["allowlist"][0]["path"] = "src/mod.py"
    elif name == "bool_schema_version":
        policy["schema_version"] = True
    elif name == "duplicate_allowlist_path":
        policy["allowlist"].insert(1, copy.deepcopy(policy["allowlist"][0]))
    else:  # pragma: no cover - test table guard
        raise AssertionError(name)


@pytest.mark.parametrize("name", INVALID_MUTATIONS)
def test_loader_rejects_invalid_or_weakened_policy(tmp_path: Path, name: str) -> None:
    policy = _canonical()
    _mutate(name, policy)
    with pytest.raises(RATCHET.RatchetError):
        RATCHET.load_policy(_write_policy(tmp_path, policy))


def test_loader_rejects_duplicate_json_key(tmp_path: Path) -> None:
    raw = POLICY_PATH.read_text(encoding="utf-8")
    raw = raw.replace('"max_bytes": 20971520,', '"max_bytes": 1, "max_bytes": 20971520,', 1)
    path = tmp_path / "duplicate.json"
    path.write_text(raw, encoding="utf-8")
    with pytest.raises(RATCHET.RatchetError, match="duplicate JSON key"):
        RATCHET.load_policy(path)


def test_loader_rejects_nonfinite_json_constant(tmp_path: Path) -> None:
    policy = _canonical()
    policy["extra"] = float("nan")
    with pytest.raises(RATCHET.RatchetError, match="non-finite JSON constant"):
        RATCHET.load_policy(_write_policy(tmp_path, policy))


@pytest.mark.parametrize(
    "control",
    ("canonical", "compact", "stricter_cap", "empty_allowlist", "heavy_file", "snapshot_file"),
)
def test_loader_accepts_valid_controls(tmp_path: Path, control: str) -> None:
    policy = _canonical()
    if control == "compact":
        path = tmp_path / "compact.json"
        path.write_text(json.dumps(policy, separators=(",", ":")), encoding="utf-8")
    elif control == "stricter_cap":
        policy["max_bytes"] = 1024
        path = _write_policy(tmp_path, policy)
    elif control == "empty_allowlist":
        policy["allowlist"] = []
        path = _write_policy(tmp_path, policy)
    elif control in ("heavy_file", "snapshot_file"):
        policy["allowlist"] = [
            {
                "path": "benchmarks/case/field.npz"
                if control == "heavy_file"
                else "snapshots/state.json",
                "size_bytes": 3,
                "sha256": "a" * 64,
            }
        ]
        path = _write_policy(tmp_path, policy)
    else:
        path = POLICY_PATH
    assert RATCHET.load_policy(path) == policy


@pytest.mark.parametrize("suffix", (".ckpt", ".onnx", ".safetensors"))
def test_model_weight_suffixes_are_heavy(suffix: str) -> None:
    assert RATCHET.is_heavy_path("models/export" + suffix) is True
    assert RATCHET.is_heavy_path("models/export.NPZ") is True
    assert RATCHET.is_heavy_path("models/export.txt") is False


def test_new_model_weight_file_is_rejected(tmp_path: Path) -> None:
    _init_repo(tmp_path)
    policy = RATCHET.build_policy(tmp_path, max_bytes=1024)
    (tmp_path / "models").mkdir()
    (tmp_path / "models" / "export.onnx").write_bytes(b"model")
    _git(tmp_path, "add", "models/export.onnx")
    report = RATCHET.audit_repository(tmp_path, policy)
    assert report["all_pass"] is False
    assert {item["kind"] for item in report["findings"]} == {"new_heavy_tracked"}
    assert report["findings"][0]["path"] == "models/export.onnx"


def test_live_repository_remains_clean() -> None:
    policy = RATCHET.load_policy(POLICY_PATH)
    report = RATCHET.audit_repository(ROOT, policy)
    assert report["all_pass"] is True
    assert report["counts"]["total_findings"] == 0
    assert report["counts"]["allowlist_entries"] == 556
    assert RATCHET.validate_report(report)

def test_repository_governance_invokes_both_ratchets() -> None:
    script = (ROOT / "tools" / "check_repository_governance.sh").read_text(encoding="utf-8")
    assert "theme-siteadapt-1230-0947-98_repo_hygiene_ratchet.py" in script
    assert "theme-siteadapt-1230-0947-98_repo_hygiene_ratchet_policy.json" in script
    assert "theme-siteadapt-1230-1632-81_snapshot_ratchet.py" in script
    assert "theme-siteadapt-1230-1632-81_snapshot_policy.json" in script
