"""Bounded, strict meminfo reads for the node-class evidence tools."""

from __future__ import annotations

import json
import os
import stat
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "tools"
sys.path.insert(0, str(TOOLS))

import siteadapt_node_class as subject  # noqa: E402
import theme_siteadapt_1229_1640_96_node_batch_classify as theme  # noqa: E402
import t05_node_batch_detect as t05  # noqa: E402

VALID_SLOW = b"MemTotal: 592000000 kB\n"
VALID_FAST = b"MemTotal: 525000000 kB\n"


def _write(path: Path, data: bytes) -> Path:
    path.write_bytes(data)
    return path


def _oversized(path: Path, size: int = 2 * 1024 * 1024) -> Path:
    prefix = VALID_SLOW
    return _write(path, prefix + b"x" * (size - len(prefix)))


def _strict_readers():
    return {
        "siteadapt": lambda path: subject.node_class_record(
            meminfo_path=str(path), include_affinity=False
        ),
        "t05": lambda path: t05.detect_node_batch_strict(meminfo_path=str(path)),
        "theme": lambda path: theme.node_batch_classify_strict(str(path)),
    }


def _cli(tool: str, path: Path) -> subprocess.CompletedProcess[str]:
    if tool == "siteadapt":
        args = ["--meminfo-file", str(path), "--json"]
        script = TOOLS / "siteadapt_node_class.py"
    elif tool == "t05":
        args = ["--strict", "--meminfo-file", str(path)]
        script = TOOLS / "t05_node_batch_detect.py"
    else:
        args = ["--strict", "--meminfo-file", str(path)]
        script = TOOLS / "theme_siteadapt_1229_1640_96_node_batch_classify.py"
    return subprocess.run(
        [sys.executable, str(script), *args],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )


def test_default_limit_is_one_mib() -> None:
    assert subject.MAX_MEMINFO_BYTES == 1024 * 1024


def test_reads_valid_meminfo(tmp_path: Path) -> None:
    path = _write(tmp_path / "meminfo", VALID_SLOW)
    assert subject.read_meminfo_strict(str(path)) == VALID_SLOW.decode()


def test_accepts_exact_byte_limit(tmp_path: Path) -> None:
    data = VALID_SLOW + b"x" * (subject.MAX_MEMINFO_BYTES - len(VALID_SLOW))
    path = _write(tmp_path / "exact", data)
    assert subject.read_meminfo_strict(str(path)) == data.decode()


def test_rejects_regular_file_over_limit_before_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = _oversized(tmp_path / "large")
    calls = 0

    def forbidden_read(fd: int, count: int) -> bytes:
        nonlocal calls
        calls += 1
        raise AssertionError("oversized regular file must not be read")

    monkeypatch.setattr(subject.os, "read", forbidden_read)
    with pytest.raises(ValueError, match="exceeds"):
        subject.read_meminfo_strict(str(path))
    assert calls == 0


def test_pseudo_file_over_limit_reads_only_limit_plus_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = _oversized(tmp_path / "pseudo")
    real_read = os.read
    observed = 0

    def counting_read(fd: int, count: int) -> bytes:
        nonlocal observed
        data = real_read(fd, count)
        observed += len(data)
        return data

    monkeypatch.setattr(
        subject.os,
        "fstat",
        lambda fd: SimpleNamespace(st_mode=stat.S_IFIFO, st_size=0),
    )
    monkeypatch.setattr(subject.os, "read", counting_read)
    with pytest.raises(ValueError, match="exceeds"):
        subject.read_meminfo_strict(str(path), max_bytes=1024)
    assert observed == 1025


def test_growing_file_is_rejected_after_bounded_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = _oversized(tmp_path / "growing")
    real_read = os.read
    observed = 0

    def counting_read(fd: int, count: int) -> bytes:
        nonlocal observed
        data = real_read(fd, count)
        observed += len(data)
        return data

    monkeypatch.setattr(
        subject.os,
        "fstat",
        lambda fd: SimpleNamespace(st_mode=stat.S_IFREG, st_size=len(VALID_SLOW)),
    )
    monkeypatch.setattr(subject.os, "read", counting_read)
    with pytest.raises(ValueError, match="exceeds"):
        subject.read_meminfo_strict(str(path), max_bytes=1024)
    assert observed == 1025


def test_rejects_invalid_utf8(tmp_path: Path) -> None:
    path = _write(tmp_path / "invalid", VALID_SLOW + b"\xff")
    with pytest.raises(ValueError, match="UTF-8"):
        subject.read_meminfo_strict(str(path))


def test_accepts_valid_multibyte_utf8(tmp_path: Path) -> None:
    text = "MemTotal: 592000000 kB\n# \u03bb\n"
    path = _write(tmp_path / "utf8", text.encode("utf-8"))
    assert subject.read_meminfo_strict(str(path)) == text


@pytest.mark.parametrize("value", [True, 1.0, "1024", None])
def test_rejects_non_integer_limit(value: object, tmp_path: Path) -> None:
    path = _write(tmp_path / "meminfo", VALID_SLOW)
    with pytest.raises(TypeError):
        subject.read_meminfo_strict(str(path), max_bytes=value)  # type: ignore[arg-type]


@pytest.mark.parametrize("value", [0, -1])
def test_rejects_non_positive_limit(value: int, tmp_path: Path) -> None:
    path = _write(tmp_path / "meminfo", VALID_SLOW)
    with pytest.raises(ValueError, match="positive"):
        subject.read_meminfo_strict(str(path), max_bytes=value)


def test_missing_file_fails_closed(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        subject.read_meminfo_strict(str(tmp_path / "missing"))


def test_directory_fails_closed(tmp_path: Path) -> None:
    with pytest.raises(OSError):
        subject.read_meminfo_strict(str(tmp_path))


def test_real_kernel_report_remains_readable() -> None:
    text = subject.read_meminfo_strict()
    assert "MemTotal:" in text
    assert subject.mem_total_kb(text) > 0


@pytest.mark.parametrize("name", ["siteadapt", "t05", "theme"])
def test_strict_entry_points_reject_oversized_file(name: str, tmp_path: Path) -> None:
    path = _oversized(tmp_path / "large")
    with pytest.raises(ValueError, match="exceeds"):
        _strict_readers()[name](path)


@pytest.mark.parametrize("name", ["siteadapt", "t05", "theme"])
def test_strict_entry_points_reject_invalid_utf8(name: str, tmp_path: Path) -> None:
    path = _write(tmp_path / "invalid", VALID_SLOW + b"\xff")
    with pytest.raises(ValueError, match="UTF-8"):
        _strict_readers()[name](path)


@pytest.mark.parametrize(
    ("name", "expected"),
    [("siteadapt", "slow"), ("t05", "slow"), ("theme", "slow_batch")],
)
def test_strict_entry_points_preserve_valid_labels(
    name: str, expected: str, tmp_path: Path
) -> None:
    path = _write(tmp_path / "valid", VALID_SLOW)
    assert _strict_readers()[name](path)["node_class"] == expected


@pytest.mark.parametrize("name", ["siteadapt", "t05", "theme"])
def test_strict_cli_rejects_oversized_file(name: str, tmp_path: Path) -> None:
    path = _oversized(tmp_path / "large")
    completed = _cli(name, path)
    assert completed.returncode == 2
    assert completed.stdout == ""
    assert completed.stderr.startswith("error:")
    assert "Traceback" not in completed.stderr


@pytest.mark.parametrize("name", ["siteadapt", "t05", "theme"])
def test_strict_cli_rejects_invalid_utf8(name: str, tmp_path: Path) -> None:
    path = _write(tmp_path / "invalid", VALID_SLOW + b"\xff")
    completed = _cli(name, path)
    assert completed.returncode == 2
    assert completed.stdout == ""
    assert completed.stderr.startswith("error:")
    assert "Traceback" not in completed.stderr


@pytest.mark.parametrize("name", ["siteadapt", "t05", "theme"])
def test_strict_cli_preserves_valid_json(name: str, tmp_path: Path) -> None:
    path = _write(tmp_path / "valid", VALID_FAST)
    completed = _cli(name, path)
    assert completed.returncode == 0, completed.stderr
    assert json.loads(completed.stdout)["node_class"] in {"fast", "fast_batch"}


def test_legacy_lenient_entry_points_remain_opt_in(tmp_path: Path) -> None:
    path = _oversized(tmp_path / "large")
    assert t05.detect_node_batch(meminfo_path=str(path))["node_class"] == "slow"
    assert theme.node_batch_classify(str(path))["node_class"] == "slow_batch"
