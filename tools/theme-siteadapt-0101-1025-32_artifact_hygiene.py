#!/usr/bin/env python3
"""Incremental artifact pack/unpack for remote job work directories.

Purpose (job artifact hygiene): long production runs write checkpoints and
result files into a ``work/`` directory on the compute node.  Shipping the
whole directory back on every fetch wastes bandwidth and storage and risks
pulling GB-scale intermediates into the repository.  This tool transfers
only the *increment* (new or changed files, by md5) and verifies integrity
on the receiving side.

Commands
--------
pack
    Scan ``--work``, compare against the previous ``--manifest`` (json),
    write a tar containing only new/changed files, write the updated
    manifest (full state) and a report json (file list, md5, skipped
    large files, removed files, tar size).  Files larger than
    ``--max-file-bytes`` are never md5-hashed or packed; they are tracked
    by (size, mtime) so that a change is still recorded in the report.

unpack
    Extract ``--pack`` into ``--dest``, verify the md5 of every file
    against the pack report, and merge the verified state into the
    destination manifest.  Exits 3 if any file mismatches.

The manifest and report are plain json so they can be inspected, diffed
and committed as evidence.  No site-specific paths or hardware names are
assumed; the tool is generic over any work directory.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import tarfile

MANIFEST_VERSION = 1
DEFAULT_MAX_FILE_BYTES = 1 << 30  # 1 GiB


def md5_file(path: str, chunk: int = 1 << 20) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def load_manifest(path: str) -> dict:
    if path and os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            man = json.load(f)
        man.setdefault("files", {})
        man.setdefault("skipped", {})
        return man
    return {"version": MANIFEST_VERSION, "files": {}, "skipped": {}}


def save_manifest(path: str, manifest: dict) -> None:
    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=1, sort_keys=True)
        f.write("\n")


def scan_work(work: str, max_file_bytes: int):
    """Walk *work*; return (files, skipped) keyed by '/'-relative path.

    files:   rel -> {"md5": hex, "size": int}
    skipped: rel -> {"size": int, "mtime": float}   (size > max_file_bytes)
    """
    files: dict = {}
    skipped: dict = {}
    for root, dirs, names in os.walk(work):
        dirs.sort()
        for name in sorted(names):
            full = os.path.join(root, name)
            rel = os.path.relpath(full, work).replace(os.sep, "/")
            st = os.stat(full)
            if st.st_size > max_file_bytes:
                skipped[rel] = {"size": st.st_size, "mtime": st.st_mtime}
            else:
                files[rel] = {"md5": md5_file(full), "size": st.st_size}
    return files, skipped


def pack(work: str, manifest_path: str, out_tar: str, report_path: str,
         max_file_bytes: int = DEFAULT_MAX_FILE_BYTES) -> dict:
    old = load_manifest(manifest_path)
    old_files = old.get("files", {})
    old_skipped = old.get("skipped", {})

    files, skipped = scan_work(work, max_file_bytes)

    packed = [
        rel for rel in sorted(files)
        if rel not in old_files or old_files[rel].get("md5") != files[rel]["md5"]
    ]
    removed = sorted(set(old_files) - set(files))
    skipped_changed = sorted(
        rel for rel in skipped
        if rel not in old_skipped or old_skipped[rel] != skipped[rel]
    )

    parent = os.path.dirname(os.path.abspath(out_tar))
    os.makedirs(parent, exist_ok=True)
    with tarfile.open(out_tar, "w") as tar:
        for rel in packed:
            tar.add(os.path.join(work, rel), arcname=rel, recursive=False)

    manifest = {"version": MANIFEST_VERSION, "files": files, "skipped": skipped}
    save_manifest(manifest_path, manifest)

    report = {
        "work": os.path.abspath(work),
        "packed": packed,
        "packed_md5": {rel: files[rel]["md5"] for rel in packed},
        "packed_size": {rel: files[rel]["size"] for rel in packed},
        "skipped_large": sorted(skipped),
        "skipped_changed": skipped_changed,
        "removed": removed,
        "unchanged_count": len(files) - len(packed),
        "total_files": len(files),
        "tar_file_count": len(packed),
        "tar_bytes": os.path.getsize(out_tar),
    }
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=1, sort_keys=True)
        f.write("\n")
    return report


def _safe_extract(tar: tarfile.TarFile, member: tarfile.TarInfo, dest: str) -> None:
    name = member.name
    if os.path.isabs(name) or ".." in name.split("/"):
        raise ValueError(f"unsafe path in tar: {name}")
    try:
        tar.extract(member, dest, filter="data")
    except TypeError:  # older python without the filter argument
        tar.extract(member, dest)


def unpack(pack_tar: str, report_path: str, dest: str, manifest_path: str) -> dict:
    with open(report_path, "r", encoding="utf-8") as f:
        report = json.load(f)
    expected = report.get("packed_md5", {})
    sizes = report.get("packed_size", {})

    os.makedirs(dest, exist_ok=True)
    verified: list = []
    mismatch: list = []
    with tarfile.open(pack_tar, "r") as tar:
        for member in tar.getmembers():
            if not member.isfile():
                continue
            _safe_extract(tar, member, dest)
            rel = member.name
            actual = md5_file(os.path.join(dest, rel))
            if rel in expected and actual == expected[rel]:
                verified.append(rel)
            else:
                mismatch.append(rel)

    man = load_manifest(manifest_path)
    for rel, md5 in expected.items():
        man["files"][rel] = {"md5": md5, "size": sizes.get(rel, 0)}
    for rel in report.get("removed", []):
        man["files"].pop(rel, None)
    save_manifest(manifest_path, man)

    result = {
        "verified": sorted(verified),
        "mismatch": sorted(mismatch),
        "ok": (not mismatch) and len(verified) == len(expected),
    }
    return result


def main(argv=None) -> int:
    p = argparse.ArgumentParser(
        description="Incremental artifact pack/unpack for job work directories.")
    sub = p.add_subparsers(dest="cmd", required=True)

    pp = sub.add_parser("pack", help="tar only new/changed files vs previous manifest")
    pp.add_argument("--work", required=True)
    pp.add_argument("--manifest", required=True)
    pp.add_argument("--out", required=True)
    pp.add_argument("--report", required=True)
    pp.add_argument("--max-file-bytes", type=int, default=DEFAULT_MAX_FILE_BYTES)

    pu = sub.add_parser("unpack", help="extract + md5-verify + merge manifest")
    pu.add_argument("--pack", required=True)
    pu.add_argument("--report", required=True)
    pu.add_argument("--dest", required=True)
    pu.add_argument("--manifest", required=True)

    a = p.parse_args(argv)
    if a.cmd == "pack":
        rep = pack(a.work, a.manifest, a.out, a.report, a.max_file_bytes)
        print(json.dumps({
            "tar_file_count": rep["tar_file_count"],
            "tar_bytes": rep["tar_bytes"],
            "skipped_large": rep["skipped_large"],
            "removed": rep["removed"],
        }, sort_keys=True))
        return 0
    res = unpack(a.pack, a.report, a.dest, a.manifest)
    print(json.dumps(res, sort_keys=True))
    return 0 if res["ok"] else 3


if __name__ == "__main__":
    raise SystemExit(main())
