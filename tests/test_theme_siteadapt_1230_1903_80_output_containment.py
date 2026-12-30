"""Output-containment regressions for the generic artifact pack helper."""

from __future__ import annotations

import hashlib
import importlib.util
import os
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[1]
_TOOL = _REPO / "tools" / "theme-siteadapt-1229-1538-54_artifact_pack.py"


def _load_tool():
    spec = importlib.util.spec_from_file_location("artifact_pack_output_contract", _TOOL)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module


ap = _load_tool()


def _write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def _snapshot(root: Path) -> dict[str, tuple]:
    result: dict[str, tuple] = {}
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dirnames.sort()
        for name in sorted(dirnames + filenames):
            path = Path(dirpath) / name
            rel = path.relative_to(root).as_posix()
            if path.is_symlink():
                result[rel] = ("symlink", os.readlink(path))
            elif path.is_dir():
                result[rel] = ("dir",)
            elif path.is_file():
                result[rel] = ("file", hashlib.sha256(path.read_bytes()).hexdigest())
            else:
                result[rel] = ("special",)
    return result


def _tree(root: Path) -> dict[str, bytes]:
    return {
        path.relative_to(root).as_posix(): path.read_bytes()
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def _dangerous_case(tmp_path: Path, case: str) -> tuple[Path, Path, Path | None]:
    work = tmp_path / "work"
    _write(work / "data.txt", b"original-result")
    _write(work / "sub" / "existing.bin", b"keep")
    archive = tmp_path / "out.tar"
    manifest: Path | None = None

    if case == "archive_inside":
        archive = work / "out.tar"
    elif case == "manifest_inside":
        manifest = work / "manifest.json"
    elif case == "archive_equals_source":
        archive = work / "data.txt"
    elif case == "manifest_equals_source":
        manifest = work / "data.txt"
    elif case == "archive_symlink_parent":
        os.symlink(work / "sub", tmp_path / "alias", target_is_directory=True)
        archive = tmp_path / "alias" / "out.tar"
    elif case == "manifest_symlink_parent":
        os.symlink(work / "sub", tmp_path / "alias", target_is_directory=True)
        manifest = tmp_path / "alias" / "manifest.json"
    elif case == "output_alias_collision":
        output_dir = tmp_path / "outputs"
        output_dir.mkdir()
        os.symlink(output_dir, tmp_path / "alias", target_is_directory=True)
        archive = output_dir / "bundle.tar"
        manifest = tmp_path / "alias" / "bundle.tar"
    else:  # pragma: no cover - test guard
        raise AssertionError(case)
    return work, archive, manifest


_DANGEROUS = [
    "archive_inside",
    "manifest_inside",
    "archive_equals_source",
    "manifest_equals_source",
    "archive_symlink_parent",
    "manifest_symlink_parent",
    "output_alias_collision",
]


@pytest.mark.parametrize("case", _DANGEROUS)
def test_dangerous_output_layout_is_rejected_without_source_changes(tmp_path, case):
    work, archive, manifest = _dangerous_case(tmp_path, case)
    before = _snapshot(work)

    with pytest.raises(ap.OutputPathError, match="outside the source tree|different paths"):
        ap.pack(
            str(work),
            str(archive),
            manifest_path=None if manifest is None else str(manifest),
        )

    assert _snapshot(work) == before


def test_output_contract_runs_before_source_collection(tmp_path, monkeypatch):
    work = tmp_path / "work"
    _write(work / "data.txt", b"original-result")

    def fail_collection(*args, **kwargs):
        pytest.fail("collect_files must not run for an invalid output layout")

    monkeypatch.setattr(ap, "collect_files", fail_collection)
    with pytest.raises(ap.OutputPathError):
        ap.pack(str(work), str(work / "out.tar"))


_CONTROLS = [
    ("tar_default", ".tar", False, False),
    ("gz_default", ".tar.gz", False, False),
    ("tar_custom", ".tar", True, False),
    ("gz_custom", ".tar.gz", True, False),
    ("tar_nested", ".tar", False, True),
    ("gz_nested_custom", ".tar.gz", True, True),
]


@pytest.mark.parametrize("name,suffix,custom_manifest,nested", _CONTROLS)
def test_external_outputs_roundtrip_without_source_changes(
    tmp_path, name, suffix, custom_manifest, nested
):
    work = tmp_path / "work"
    _write(work / "data.txt", b"alpha")
    _write(work / "sub" / "beta.bin", bytes(range(32)))
    before = _snapshot(work)

    output_dir = tmp_path / ("outputs/nested" if nested else "outputs")
    output_dir.mkdir(parents=True)
    archive = output_dir / f"{name}{suffix}"
    manifest = None
    if custom_manifest:
        manifest_dir = tmp_path / "manifests"
        manifest_dir.mkdir()
        manifest = manifest_dir / f"{name}.json"

    packed = ap.pack(
        str(work),
        str(archive),
        manifest_path=None if manifest is None else str(manifest),
    )
    assert _snapshot(work) == before

    dest = tmp_path / "dest"
    unpacked = ap.unpack(str(archive), str(dest))
    assert unpacked["files"] == packed["files"] == 2
    assert unpacked["manifest_sha256"] == packed["manifest_sha256"]
    assert _tree(dest) == _tree(work)


def test_sibling_directory_with_source_prefix_remains_allowed(tmp_path):
    work = tmp_path / "work"
    _write(work / "data.txt", b"alpha")
    archive = tmp_path / "work-other" / "out.tar"
    archive.parent.mkdir()

    packed = ap.pack(str(work), str(archive))

    assert packed["files"] == 1
    assert archive.is_file()


def test_repeated_external_pack_does_not_grow_or_change_source(tmp_path):
    work = tmp_path / "work"
    _write(work / "data.txt", b"alpha")
    before = _snapshot(work)
    archive = tmp_path / "out.tar"

    first = ap.pack(str(work), str(archive))
    first_bytes = archive.read_bytes()
    second = ap.pack(str(work), str(archive))

    assert second["files"] == first["files"] == 1
    assert second["manifest_sha256"] == first["manifest_sha256"]
    assert archive.read_bytes() == first_bytes
    assert _snapshot(work) == before


def test_cli_rejects_inside_output_without_traceback(tmp_path, capsys):
    work = tmp_path / "work"
    _write(work / "data.txt", b"alpha")
    before = _snapshot(work)

    rc = ap.main(["pack", str(work), str(work / "out.tar"), "--json"])

    assert rc == 2
    captured = capsys.readouterr()
    assert "OutputPathError" in captured.err
    assert "Traceback" not in captured.err
    assert _snapshot(work) == before
