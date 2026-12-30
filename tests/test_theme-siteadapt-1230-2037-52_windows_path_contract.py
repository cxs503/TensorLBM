"""Regression tests for portable artifact path validation."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PROBE_PATH = ROOT / "tools" / "theme-siteadapt-1230-2037-52_windows_path_probe.py"
PACK_PATH = ROOT / "tools" / "theme-siteadapt-1229-1538-54_artifact_pack.py"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path.name}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


probe = _load("windows_path_probe_tests", PROBE_PATH)
auditor = probe._load_auditor()
ap = _load("windows_path_pack_tests", PACK_PATH)


@pytest.mark.parametrize(
    "case", probe.MUTATIONS, ids=[case["name"] for case in probe.MUTATIONS]
)
def test_strict_auditor_rejects_nonportable_path(tmp_path: Path, case: dict[str, str]) -> None:
    archive = tmp_path / f"{case['name']}.tar"
    probe._write_archive(archive, case["path"])

    with pytest.raises(auditor.ContractError) as excinfo:
        auditor.audit_archive(archive)

    assert excinfo.value.code == case["code"]


@pytest.mark.parametrize(
    "case", probe.CONTROLS, ids=[case["name"] for case in probe.CONTROLS]
)
def test_strict_auditor_accepts_legal_portable_path(
    tmp_path: Path, case: dict[str, str]
) -> None:
    archive = tmp_path / f"{case['name']}.tar"
    probe._write_archive(archive, case["path"])

    result = auditor.audit_archive(archive)

    assert result["status"] == "PASS"
    assert result["file_count"] == 1


@pytest.mark.parametrize(
    "case",
    (
        probe.MUTATIONS[0],
        probe.MUTATIONS[3],
        probe.MUTATIONS[13],
        probe.MUTATIONS[19],
    ),
    ids=lambda case: case["name"],
)
def test_strict_unpack_rejects_before_creating_destination(
    tmp_path: Path, case: dict[str, str]
) -> None:
    archive = tmp_path / f"{case['name']}.tar"
    probe._write_archive(archive, case["path"])
    dest = tmp_path / "dest"

    with pytest.raises(ap.StrictContractError) as excinfo:
        ap.unpack(str(archive), str(dest), strict=True)

    assert excinfo.value.code == case["code"]
    assert not dest.exists()


def test_legal_portable_paths_roundtrip_through_strict_unpack(tmp_path: Path) -> None:
    work = tmp_path / "work"
    for case in probe.CONTROLS:
        target = work / case["path"]
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(probe.PAYLOAD)
    archive = tmp_path / "legal.tar"
    dest = tmp_path / "dest"

    packed = ap.pack(str(work), str(archive))
    unpacked = ap.unpack(str(archive), str(dest), strict=True)

    assert unpacked["files"] == packed["files"] == len(probe.CONTROLS)
    for case in probe.CONTROLS:
        assert (dest / case["path"]).read_bytes() == probe.PAYLOAD


def test_probe_checker_accepts_fixed_evidence(tmp_path: Path, capsys) -> None:
    evidence = probe.run("after")
    path = tmp_path / "after.json"
    path.write_text(json.dumps(evidence), encoding="utf-8")

    assert probe.check(path) == 0
    assert json.loads(capsys.readouterr().out) == {"status": "PASS", "errors": []}


def test_probe_checker_rejects_before_label(tmp_path: Path, capsys) -> None:
    evidence = probe.run("before")
    path = tmp_path / "before.json"
    path.write_text(json.dumps(evidence), encoding="utf-8")

    assert probe.check(path) == 2
    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "FAIL"
    assert "label must be after" in result["errors"]


def test_probe_checker_rejects_summary_drift(tmp_path: Path, capsys) -> None:
    evidence = probe.run("after")
    evidence["summary"]["mutation_accepts"] = 1
    path = tmp_path / "drift.json"
    path.write_text(json.dumps(evidence), encoding="utf-8")

    assert probe.check(path) == 2
    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "FAIL"
    assert "summary does not match the fixed contract" in result["errors"]
