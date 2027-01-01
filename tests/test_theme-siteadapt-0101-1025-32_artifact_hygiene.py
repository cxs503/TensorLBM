"""Tests for tools/theme-siteadapt-0101-1025-32_artifact_hygiene.py (T09).

Covers: full pack, incremental pack (tar file count == changed count),
large-file skipping, unpack md5 verification, tamper detection,
empty-increment idempotency, removed-file bookkeeping, and the CLI.
All tests run on container CPU in seconds; no network, no torch.
"""

import importlib.util
import json
import subprocess
import sys
import tarfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
TOOL = REPO / "tools" / "theme-siteadapt-0101-1025-32_artifact_hygiene.py"


def _load():
    spec = importlib.util.spec_from_file_location("artifact_hygiene", TOOL)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


AH = _load()


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _tar_names(tar_path: str):
    with tarfile.open(tar_path, "r") as tar:
        return sorted(m.name for m in tar.getmembers() if m.isfile())


def test_pack_full_then_incremental(tmp_path):
    work = tmp_path / "work"
    _write(work / "a.txt", "alpha")
    _write(work / "b.txt", "beta")
    _write(work / "sub" / "c.txt", "gamma")

    man = str(tmp_path / "man.json")
    rep1 = AH.pack(
        str(work), man, str(tmp_path / "p1.tar"), str(tmp_path / "r1.json"), max_file_bytes=1 << 20
    )
    assert rep1["tar_file_count"] == 3
    assert rep1["packed"] == ["a.txt", "b.txt", "sub/c.txt"]
    assert rep1["unchanged_count"] == 0

    _write(work / "b.txt", "beta-CHANGED")
    rep2 = AH.pack(
        str(work), man, str(tmp_path / "p2.tar"), str(tmp_path / "r2.json"), max_file_bytes=1 << 20
    )
    assert rep2["tar_file_count"] == 1
    assert rep2["packed"] == ["b.txt"]
    assert rep2["unchanged_count"] == 2
    assert _tar_names(str(tmp_path / "p2.tar")) == ["b.txt"]


def test_skip_large_files(tmp_path):
    work = tmp_path / "work"
    _write(work / "small.txt", "x" * 10)
    _write(work / "big.bin", "y" * 500)

    man = str(tmp_path / "man.json")
    rep = AH.pack(
        str(work), man, str(tmp_path / "p.tar"), str(tmp_path / "r.json"), max_file_bytes=100
    )
    assert rep["skipped_large"] == ["big.bin"]
    assert rep["packed"] == ["small.txt"]
    assert _tar_names(str(tmp_path / "p.tar")) == ["small.txt"]
    # skipped file is tracked in the manifest by size+mtime, not md5
    man_data = json.loads(Path(man).read_text(encoding="utf-8"))
    assert "big.bin" in man_data["skipped"]
    assert man_data["skipped"]["big.bin"]["size"] == 500


def test_unpack_verifies_all_files(tmp_path):
    work = tmp_path / "work"
    _write(work / "a.txt", "alpha")
    _write(work / "sub" / "c.txt", "gamma")

    man = str(tmp_path / "man.json")
    AH.pack(
        str(work), man, str(tmp_path / "p.tar"), str(tmp_path / "r.json"), max_file_bytes=1 << 20
    )

    dest = tmp_path / "dest"
    res = AH.unpack(
        str(tmp_path / "p.tar"), str(tmp_path / "r.json"), str(dest), str(tmp_path / "dman.json")
    )
    assert res["ok"] is True
    assert res["mismatch"] == []
    assert res["verified"] == ["a.txt", "sub/c.txt"]
    assert (dest / "a.txt").read_text(encoding="utf-8") == "alpha"
    assert (dest / "sub" / "c.txt").read_text(encoding="utf-8") == "gamma"


def test_unpack_detects_tampered_md5(tmp_path):
    work = tmp_path / "work"
    _write(work / "a.txt", "alpha")
    _write(work / "b.txt", "beta")

    man = str(tmp_path / "man.json")
    AH.pack(
        str(work), man, str(tmp_path / "p.tar"), str(tmp_path / "r.json"), max_file_bytes=1 << 20
    )

    rep_path = Path(tmp_path / "r.json")
    rep = json.loads(rep_path.read_text(encoding="utf-8"))
    rep["packed_md5"]["a.txt"] = "0" * 32  # tamper
    rep_path.write_text(json.dumps(rep), encoding="utf-8")

    res = AH.unpack(
        str(tmp_path / "p.tar"), str(rep_path), str(tmp_path / "dest"), str(tmp_path / "dman.json")
    )
    assert res["ok"] is False
    assert res["mismatch"] == ["a.txt"]
    assert res["verified"] == ["b.txt"]


def test_empty_increment_is_idempotent(tmp_path):
    work = tmp_path / "work"
    _write(work / "a.txt", "alpha")

    man = str(tmp_path / "man.json")
    AH.pack(
        str(work), man, str(tmp_path / "p1.tar"), str(tmp_path / "r1.json"), max_file_bytes=1 << 20
    )
    rep2 = AH.pack(
        str(work), man, str(tmp_path / "p2.tar"), str(tmp_path / "r2.json"), max_file_bytes=1 << 20
    )
    assert rep2["tar_file_count"] == 0
    assert rep2["packed"] == []
    assert rep2["unchanged_count"] == 1
    # still a valid tar, just empty
    assert _tar_names(str(tmp_path / "p2.tar")) == []


def test_removed_files_tracked(tmp_path):
    work = tmp_path / "work"
    _write(work / "a.txt", "alpha")
    _write(work / "gone.txt", "temp")

    man = str(tmp_path / "man.json")
    AH.pack(
        str(work), man, str(tmp_path / "p1.tar"), str(tmp_path / "r1.json"), max_file_bytes=1 << 20
    )
    (work / "gone.txt").unlink()
    rep2 = AH.pack(
        str(work), man, str(tmp_path / "p2.tar"), str(tmp_path / "r2.json"), max_file_bytes=1 << 20
    )
    assert rep2["removed"] == ["gone.txt"]
    assert rep2["packed"] == []
    man_data = json.loads(Path(man).read_text(encoding="utf-8"))
    assert "gone.txt" not in man_data["files"]
    assert "a.txt" in man_data["files"]


def test_cli_roundtrip(tmp_path):
    work = tmp_path / "work"
    _write(work / "a.txt", "alpha")
    man = tmp_path / "man.json"
    p_tar = tmp_path / "p.tar"
    rep = tmp_path / "r.json"

    r1 = subprocess.run(
        [
            sys.executable,
            str(TOOL),
            "pack",
            "--work",
            str(work),
            "--manifest",
            str(man),
            "--out",
            str(p_tar),
            "--report",
            str(rep),
        ],
        capture_output=True,
        text=True,
    )
    assert r1.returncode == 0, r1.stderr
    out1 = json.loads(r1.stdout)
    assert out1["tar_file_count"] == 1

    dest = tmp_path / "dest"
    r2 = subprocess.run(
        [
            sys.executable,
            str(TOOL),
            "unpack",
            "--pack",
            str(p_tar),
            "--report",
            str(rep),
            "--dest",
            str(dest),
            "--manifest",
            str(tmp_path / "dman.json"),
        ],
        capture_output=True,
        text=True,
    )
    assert r2.returncode == 0, r2.stderr
    out2 = json.loads(r2.stdout)
    assert out2["ok"] is True
    assert (dest / "a.txt").read_text(encoding="utf-8") == "alpha"


def test_cli_unpack_tamper_exit_code(tmp_path):
    work = tmp_path / "work"
    _write(work / "a.txt", "alpha")
    man = tmp_path / "man.json"
    p_tar = tmp_path / "p.tar"
    rep_path = tmp_path / "r.json"

    subprocess.run(
        [
            sys.executable,
            str(TOOL),
            "pack",
            "--work",
            str(work),
            "--manifest",
            str(man),
            "--out",
            str(p_tar),
            "--report",
            str(rep_path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    rep = json.loads(rep_path.read_text(encoding="utf-8"))
    rep["packed_md5"]["a.txt"] = "f" * 32
    rep_path.write_text(json.dumps(rep), encoding="utf-8")

    r = subprocess.run(
        [
            sys.executable,
            str(TOOL),
            "unpack",
            "--pack",
            str(p_tar),
            "--report",
            str(rep_path),
            "--dest",
            str(tmp_path / "dest"),
            "--manifest",
            str(tmp_path / "dman.json"),
        ],
        capture_output=True,
        text=True,
    )
    assert r.returncode == 3
    assert json.loads(r.stdout)["ok"] is False
