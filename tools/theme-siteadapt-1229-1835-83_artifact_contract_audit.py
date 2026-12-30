"""Independent, fail-closed contract audit for T09 artifact archives.

The auditor checks both the JSON manifest and the tar member set.  It is
intentionally independent of the pack/unpack implementation so that a shared
helper bug cannot make the audit agree with itself.  Member paths must be
canonical and portable across POSIX and Windows-style filesystems.

Usage:
    python tools/theme-siteadapt-1229-1835-83_artifact_contract_audit.py audit archive.tar
    python tools/theme-siteadapt-1229-1835-83_artifact_contract_audit.py audit archive.tar --manifest manifest.json
"""

from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import os
import re
import sys
import tarfile
import unicodedata
from typing import Any, Iterable

SCHEMA = 1
MANIFEST_NAME = "manifest.json"
DEFAULT_MAX_MANIFEST_BYTES = 16 * 1024 * 1024
_MD5_RE = re.compile(r"^[0-9a-f]{32}$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_TOP_KEYS = {
    "schema",
    "max_bytes",
    "files",
    "skipped",
    "total_bytes",
    "file_count",
    "manifest_sha256",
}
_FILE_KEYS = {"path", "size", "md5"}
_WINDOWS_FORBIDDEN_CHARS = frozenset('<>"|?*')
_WINDOWS_RESERVED_NAMES = frozenset(
    {"CON", "PRN", "AUX", "NUL", "CONIN$", "CONOUT$", "CLOCK$"}
)
_WINDOWS_RESERVED_DEVICE_RE = re.compile(r"^(?:COM|LPT)([1-9¹²³])$")
_SUPERSCRIPT_DIGITS = str.maketrans({"¹": "1", "²": "2", "³": "3"})


class ContractError(Exception):
    """A manifest or archive violates the schema-1 artifact contract."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _portable_key(path: str) -> str:
    return unicodedata.normalize("NFC", path).casefold()


def _is_windows_reserved_name(component: str) -> bool:
    basename = component.split(".", 1)[0].translate(_SUPERSCRIPT_DIGITS).upper()
    return basename in _WINDOWS_RESERVED_NAMES or bool(
        _WINDOWS_RESERVED_DEVICE_RE.fullmatch(basename)
    )


def _validate_path(path: Any, *, field: str) -> str:
    if not isinstance(path, str) or not path:
        raise ContractError("invalid_path", f"{field} must be a non-empty string")
    if "\x00" in path or "\\" in path:
        raise ContractError("invalid_path", f"{field} contains a forbidden character")
    if path.startswith("/") or (len(path) >= 2 and path[1] == ":"):
        raise ContractError("invalid_path", f"{field} must be relative")
    parts = path.split("/")
    if any(part in ("", ".", "..") for part in parts):
        raise ContractError("noncanonical_path", f"{field} is not canonical: {path!r}")
    if path != "/".join(parts):
        raise ContractError("noncanonical_path", f"{field} is not canonical: {path!r}")
    if _portable_key(path) == MANIFEST_NAME.casefold():
        raise ContractError("reserved_path", f"{field} uses the reserved manifest name")
    for component in parts:
        if any(ord(char) < 32 or ord(char) == 127 for char in component):
            raise ContractError(
                "control_character", f"{field} contains a control character"
            )
        if ":" in component:
            raise ContractError(
                "alternate_data_stream", f"{field} contains an alternate data stream"
            )
        if any(char in _WINDOWS_FORBIDDEN_CHARS for char in component):
            raise ContractError(
                "windows_forbidden_character",
                f"{field} contains a character forbidden by portable filesystems",
            )
        if component.endswith((" ", ".")):
            raise ContractError(
                "trailing_dot_or_space",
                f"{field} has a component with a trailing dot or space",
            )
        if _is_windows_reserved_name(component):
            raise ContractError(
                "windows_reserved_name", f"{field} uses a reserved device name"
            )
    return path


def _validate_md5(value: Any, *, field: str) -> str:
    if not isinstance(value, str) or not _MD5_RE.fullmatch(value):
        raise ContractError("invalid_md5", f"{field} must be a lowercase MD5 hex digest")
    return value


def _canonical_manifest_hash(manifest: dict[str, Any]) -> str:
    body = {key: value for key, value in manifest.items() if key != "manifest_sha256"}
    blob = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ContractError("duplicate_json_key", f"duplicate JSON key: {key!r}")
        result[key] = value
    return result


def _parse_json(raw: bytes, *, source: str) -> dict[str, Any]:
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ContractError("invalid_json", f"{source} is not UTF-8") from exc
    try:
        value = json.loads(text, object_pairs_hook=_reject_duplicate_keys)
    except ContractError:
        raise
    except (json.JSONDecodeError, ValueError) as exc:
        raise ContractError("invalid_json", f"{source} is not valid JSON") from exc
    if not isinstance(value, dict):
        raise ContractError("invalid_manifest", f"{source} must contain a JSON object")
    return value


def _read_capped(path: str | os.PathLike[str], limit: int) -> bytes:
    try:
        with open(path, "rb") as handle:
            raw = handle.read(limit + 1)
    except OSError as exc:
        raise ContractError("read_error", f"cannot read input: {type(exc).__name__}") from exc
    if len(raw) > limit:
        raise ContractError("manifest_too_large", "manifest exceeds the allowed size")
    return raw


def validate_manifest(manifest: dict[str, Any]) -> dict[str, Any]:
    """Validate a schema-1 manifest and return an indexed summary."""

    if "manifest_sha256" not in manifest:
        raise ContractError("missing_manifest_hash", "manifest_sha256 is required")
    if set(manifest) != _TOP_KEYS:
        raise ContractError(
            "manifest_keys",
            "manifest must contain exactly the schema-1 top-level keys",
        )
    if manifest["schema"] != SCHEMA or not _is_int(manifest["schema"]):
        raise ContractError("unsupported_schema", "only integer schema 1 is supported")
    max_bytes = manifest["max_bytes"]
    if not _is_int(max_bytes) or max_bytes <= 0:
        raise ContractError("invalid_max_bytes", "max_bytes must be a positive integer")
    files = manifest["files"]
    skipped = manifest["skipped"]
    if not isinstance(files, list) or not isinstance(skipped, list):
        raise ContractError("invalid_lists", "files and skipped must be lists")

    files_by_path: dict[str, dict[str, Any]] = {}
    portable_paths: dict[str, str] = {}
    total_bytes = 0
    for index, entry in enumerate(files):
        field = f"files[{index}]"
        if not isinstance(entry, dict) or set(entry) != _FILE_KEYS:
            raise ContractError("invalid_file_entry", f"{field} has invalid keys")
        path = _validate_path(entry["path"], field=f"{field}.path")
        key = _portable_key(path)
        if key in portable_paths:
            raise ContractError(
                "duplicate_path",
                f"{field} duplicates another path on a case-insensitive filesystem",
            )
        size = entry["size"]
        if not _is_int(size) or size < 0:
            raise ContractError("invalid_size", f"{field}.size must be a non-negative integer")
        if size > max_bytes:
            raise ContractError("size_limit", f"{field}.size exceeds max_bytes")
        digest = _validate_md5(entry["md5"], field=f"{field}.md5")
        portable_paths[key] = path
        files_by_path[path] = {"path": path, "size": size, "md5": digest}
        total_bytes += size

    skipped_paths: dict[str, str] = {}
    for index, entry in enumerate(skipped):
        field = f"skipped[{index}]"
        if not isinstance(entry, dict):
            raise ContractError("invalid_skipped_entry", f"{field} must be an object")
        reason = entry.get("reason")
        if reason in ("symlink", "special_file"):
            expected_keys = {"path", "reason"}
        elif reason == "too_large":
            expected_keys = {"path", "size", "reason", "limit"}
        else:
            raise ContractError("invalid_skip_reason", f"{field}.reason is not supported")
        if set(entry) != expected_keys:
            raise ContractError("invalid_skipped_entry", f"{field} has invalid keys")
        path = _validate_path(entry["path"], field=f"{field}.path")
        key = _portable_key(path)
        if key in portable_paths or key in skipped_paths:
            raise ContractError("duplicate_path", f"{field} duplicates another path")
        if reason == "too_large":
            size = entry["size"]
            limit = entry["limit"]
            if not _is_int(size) or size <= 0:
                raise ContractError("invalid_size", f"{field}.size must be positive")
            if not _is_int(limit) or limit != max_bytes or size <= limit:
                raise ContractError(
                    "invalid_skip_limit",
                    f"{field} must record size > limit == max_bytes",
                )
        skipped_paths[key] = path

    all_paths = set(files_by_path) | set(skipped_paths.values())
    for path in sorted(all_paths):
        parts = path.split("/")
        for end in range(1, len(parts)):
            parent = "/".join(parts[:end])
            if parent in all_paths:
                raise ContractError(
                    "path_prefix_conflict",
                    f"path {path!r} has a file or skipped entry as its parent",
                )

    file_count = manifest["file_count"]
    declared_total = manifest["total_bytes"]
    if not _is_int(file_count) or file_count != len(files):
        raise ContractError("file_count_mismatch", "file_count does not match files")
    if not _is_int(declared_total) or declared_total != total_bytes:
        raise ContractError("total_bytes_mismatch", "total_bytes does not match file sizes")

    declared_hash = manifest["manifest_sha256"]
    if not isinstance(declared_hash, str) or not _SHA256_RE.fullmatch(declared_hash):
        raise ContractError("invalid_manifest_hash", "manifest_sha256 must be SHA-256 hex")
    actual_hash = _canonical_manifest_hash(manifest)
    if not hmac.compare_digest(declared_hash, actual_hash):
        raise ContractError("manifest_hash_mismatch", "manifest_sha256 does not match its body")

    return {
        "files": files_by_path,
        "file_count": len(files),
        "total_bytes": total_bytes,
        "max_bytes": max_bytes,
        "manifest_sha256": declared_hash,
    }


def _open_archive(path: str) -> tarfile.TarFile:
    try:
        return tarfile.open(path, mode="r:*")
    except (OSError, tarfile.TarError) as exc:
        raise ContractError("invalid_archive", f"cannot open archive: {type(exc).__name__}") from exc


def _audit_open_archive(
    archive: tarfile.TarFile,
    manifest_path: str | os.PathLike[str] | None,
    max_manifest_bytes: int,
) -> dict[str, Any]:
    members = archive.getmembers()
    manifest_members = [member for member in members if member.name == MANIFEST_NAME]
    if len(manifest_members) != 1:
        raise ContractError(
            "manifest_member_count",
            "archive must contain exactly one manifest.json member",
        )
    manifest_member = manifest_members[0]
    if not manifest_member.isfile():
        raise ContractError("non_regular_manifest", "manifest.json must be a regular file")
    if manifest_member.size > max_manifest_bytes:
        raise ContractError("manifest_too_large", "embedded manifest exceeds the allowed size")
    manifest_handle = archive.extractfile(manifest_member)
    if manifest_handle is None:
        raise ContractError("manifest_read_error", "cannot read embedded manifest")
    embedded_raw = manifest_handle.read(max_manifest_bytes + 1)
    if len(embedded_raw) > max_manifest_bytes:
        raise ContractError("manifest_too_large", "embedded manifest exceeds the allowed size")
    embedded = _parse_json(embedded_raw, source="embedded manifest")
    summary = validate_manifest(embedded)

    if manifest_path is not None:
        external_raw = _read_capped(manifest_path, max_manifest_bytes)
        external = _parse_json(external_raw, source="external manifest")
        validate_manifest(external)
        if external != embedded:
            raise ContractError(
                "external_manifest_mismatch",
                "external manifest differs from the embedded manifest",
            )

    expected = summary["files"]
    seen: dict[str, tarfile.TarInfo] = {}
    for member in members:
        if member.name == MANIFEST_NAME:
            if member is not manifest_member:
                raise ContractError("duplicate_member", "duplicate manifest member")
            continue
        name = _validate_path(member.name, field="archive member name")
        if name in seen:
            raise ContractError("duplicate_member", f"duplicate archive member: {name}")
        if name not in expected:
            raise ContractError("unexpected_member", f"unexpected archive member: {name}")
        if not member.isfile():
            raise ContractError("non_regular_member", f"non-regular archive member: {name}")
        if member.size != expected[name]["size"]:
            raise ContractError("member_size_mismatch", f"size mismatch for {name}")
        seen[name] = member

    missing = sorted(set(expected) - set(seen))
    if missing:
        raise ContractError("missing_member", f"archive is missing {len(missing)} file(s)")

    actual_total = 0
    for name in sorted(expected):
        member = seen[name]
        handle = archive.extractfile(member)
        if handle is None:
            raise ContractError("member_read_error", f"cannot read archive member: {name}")
        digest = hashlib.md5()
        size = 0
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            size += len(chunk)
            digest.update(chunk)
        if size != expected[name]["size"]:
            raise ContractError("member_size_mismatch", f"size mismatch for {name}")
        if digest.hexdigest() != expected[name]["md5"]:
            raise ContractError("content_md5_mismatch", f"MD5 mismatch for {name}")
        actual_total += size
    if actual_total != summary["total_bytes"]:
        raise ContractError("total_bytes_mismatch", "archive bytes do not match total_bytes")

    return {
        "status": "PASS",
        "schema": SCHEMA,
        "file_count": summary["file_count"],
        "total_bytes": summary["total_bytes"],
        "member_count": len(members),
        "manifest_sha256": summary["manifest_sha256"],
    }


def audit_archive_fileobj(
    archive_file,
    manifest_path: str | os.PathLike[str] | None = None,
    *,
    max_manifest_bytes: int = DEFAULT_MAX_MANIFEST_BYTES,
) -> dict[str, Any]:
    """Audit an already-open seekable archive without taking ownership of it."""

    if not _is_int(max_manifest_bytes) or max_manifest_bytes <= 0:
        raise ValueError("max_manifest_bytes must be a positive integer")
    try:
        archive_file.seek(0)
        archive = tarfile.open(fileobj=archive_file, mode="r:*")
    except (OSError, tarfile.TarError) as exc:
        raise ContractError("invalid_archive", f"cannot open archive: {type(exc).__name__}") from exc
    with archive:
        return _audit_open_archive(archive, manifest_path, max_manifest_bytes)


def audit_archive(
    archive_path: str | os.PathLike[str],
    manifest_path: str | os.PathLike[str] | None = None,
    *,
    max_manifest_bytes: int = DEFAULT_MAX_MANIFEST_BYTES,
) -> dict[str, Any]:
    """Audit an archive without extracting it.

    A PASS means that the embedded manifest is self-consistent, the optional
    external manifest is identical, and the tar contains exactly one regular
    copy of every declared file with matching size and MD5.
    """

    if not _is_int(max_manifest_bytes) or max_manifest_bytes <= 0:
        raise ValueError("max_manifest_bytes must be a positive integer")
    try:
        handle = open(archive_path, "rb")
    except OSError as exc:
        raise ContractError("invalid_archive", f"cannot open archive: {type(exc).__name__}") from exc
    with handle:
        return audit_archive_fileobj(
            handle,
            manifest_path,
            max_manifest_bytes=max_manifest_bytes,
        )


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    audit = sub.add_parser("audit")
    audit.add_argument("archive")
    audit.add_argument("--manifest", default=None)
    audit.add_argument("--max-manifest-bytes", type=int, default=DEFAULT_MAX_MANIFEST_BYTES)
    args = parser.parse_args(list(argv) if argv is not None else None)

    try:
        result = audit_archive(
            args.archive,
            args.manifest,
            max_manifest_bytes=args.max_manifest_bytes,
        )
    except ContractError as exc:
        print(
            json.dumps(
                {"status": "FAIL", "error": {"code": exc.code, "message": exc.message}},
                sort_keys=True,
            )
        )
        return 2
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
