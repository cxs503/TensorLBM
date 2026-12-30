#!/usr/bin/env python3
"""Reproduce and guard the strict artifact path contract.

The probe builds real tar archives with one declared payload and asks the
schema-1 auditor to accept or reject each path.  It does not extract files.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import io
import json
import tarfile
import tempfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
AUDITOR = ROOT / "tools" / "theme-siteadapt-1229-1835-83_artifact_contract_audit.py"

MUTATIONS: tuple[dict[str, str], ...] = (
    {"name": "ads_file", "path": "report.txt:stream", "code": "alternate_data_stream"},
    {"name": "ads_nested", "path": "dir/report.txt:stream", "code": "alternate_data_stream"},
    {"name": "ads_directory", "path": "dir:stream/file.txt", "code": "alternate_data_stream"},
    {"name": "reserved_con", "path": "CON", "code": "windows_reserved_name"},
    {"name": "reserved_con_ext", "path": "con.txt", "code": "windows_reserved_name"},
    {"name": "reserved_nul", "path": "NUL", "code": "windows_reserved_name"},
    {"name": "reserved_com1", "path": "COM1", "code": "windows_reserved_name"},
    {"name": "reserved_lpt9_ext", "path": "LPT9.log", "code": "windows_reserved_name"},
    {"name": "reserved_com_superscript", "path": "COM¹.txt", "code": "windows_reserved_name"},
    {"name": "reserved_conin", "path": "CONIN$", "code": "windows_reserved_name"},
    {"name": "reserved_conout", "path": "CONOUT$", "code": "windows_reserved_name"},
    {"name": "trailing_dot", "path": "report.", "code": "trailing_dot_or_space"},
    {"name": "trailing_space", "path": "report ", "code": "trailing_dot_or_space"},
    {"name": "parent_alias_space", "path": ".. /escape.txt", "code": "trailing_dot_or_space"},
    {"name": "parent_alias_dot", "path": ".../escape.txt", "code": "trailing_dot_or_space"},
    {"name": "nested_trailing_dot", "path": "dir./file.txt", "code": "trailing_dot_or_space"},
    {"name": "nested_trailing_space", "path": "dir /file.txt", "code": "trailing_dot_or_space"},
    {"name": "forbidden_star", "path": "report*.txt", "code": "windows_forbidden_character"},
    {"name": "forbidden_question", "path": "report?.txt", "code": "windows_forbidden_character"},
    {"name": "control_character", "path": "report\x01.txt", "code": "control_character"},
)

CONTROLS: tuple[dict[str, str], ...] = (
    {"name": "plain", "path": "report.txt"},
    {"name": "nested", "path": "dir/report.txt"},
    {"name": "unicode", "path": "unicode/船舶.txt"},
    {"name": "internal_spaces", "path": "spaces are allowed/internal file.txt"},
    {"name": "internal_dots", "path": "dots.allowed/file..name.txt"},
    {"name": "reserved_prefix_only", "path": "CONSOLE.txt"},
    {"name": "com10_is_not_reserved", "path": "com10.txt"},
    {"name": "reserved_prefix_directory", "path": "dir/CONSOLE/file.txt"},
)

PAYLOAD = b"artifact-path-contract-payload\n"


def _load_auditor():
    spec = importlib.util.spec_from_file_location("artifact_path_contract_auditor", AUDITOR)
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load artifact contract auditor")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _manifest_bytes(path: str) -> bytes:
    manifest = {
        "schema": 1,
        "max_bytes": 4096,
        "files": [
            {
                "path": path,
                "size": len(PAYLOAD),
                "md5": hashlib.md5(PAYLOAD).hexdigest(),
            }
        ],
        "skipped": [],
        "total_bytes": len(PAYLOAD),
        "file_count": 1,
    }
    body = {key: value for key, value in manifest.items() if key != "manifest_sha256"}
    blob = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    manifest["manifest_sha256"] = hashlib.sha256(blob.encode("utf-8")).hexdigest()
    return (json.dumps(manifest, sort_keys=True, indent=2, ensure_ascii=True) + "\n").encode("utf-8")


def _write_archive(path: Path, member_path: str) -> None:
    with tarfile.open(path, mode="w") as handle:
        for name, data in ((member_path, PAYLOAD), ("manifest.json", _manifest_bytes(member_path))):
            info = tarfile.TarInfo(name)
            info.size = len(data)
            info.mtime = 0
            handle.addfile(info, io.BytesIO(data))


def _probe(auditor, root: Path, case: dict[str, str], *, mutation: bool) -> dict[str, Any]:
    archive = root / f"{case['name']}.tar"
    _write_archive(archive, case["path"])
    result: dict[str, Any] = {
        "name": case["name"],
        "path": case["path"],
        "accepted": False,
        "error_code": None,
    }
    if mutation:
        result["expected_code"] = case["code"]
    try:
        auditor.audit_archive(archive)
    except auditor.ContractError as exc:
        result["error_code"] = exc.code
    else:
        result["accepted"] = True
    return result


def run(label: str) -> dict[str, Any]:
    auditor = _load_auditor()
    with tempfile.TemporaryDirectory(prefix="artifact-path-contract-") as tmp:
        root = Path(tmp)
        mutations = [_probe(auditor, root, case, mutation=True) for case in MUTATIONS]
        controls = [_probe(auditor, root, case, mutation=False) for case in CONTROLS]
    return {
        "label": label,
        "tool": AUDITOR.relative_to(ROOT).as_posix(),
        "tool_sha256": hashlib.sha256(AUDITOR.read_bytes()).hexdigest(),
        "summary": {
            "mutation_count": len(mutations),
            "mutation_accepts": sum(item["accepted"] for item in mutations),
            "mutation_rejects": sum(not item["accepted"] for item in mutations),
            "expected_code_matches": sum(
                not item["accepted"] and item["error_code"] == item["expected_code"]
                for item in mutations
            ),
            "control_count": len(controls),
            "control_accepts": sum(item["accepted"] for item in controls),
            "control_rejects": sum(not item["accepted"] for item in controls),
        },
        "mutations": mutations,
        "controls": controls,
    }


def check(path: Path) -> int:
    evidence = json.loads(path.read_text(encoding="utf-8"))
    errors: list[str] = []
    if evidence.get("label") != "after":
        errors.append("label must be after")
    current_hash = hashlib.sha256(AUDITOR.read_bytes()).hexdigest()
    if evidence.get("tool_sha256") != current_hash:
        errors.append("tool hash mismatch")
    summary = evidence.get("summary", {})
    expected_summary = {
        "mutation_count": len(MUTATIONS),
        "mutation_accepts": 0,
        "mutation_rejects": len(MUTATIONS),
        "expected_code_matches": len(MUTATIONS),
        "control_count": len(CONTROLS),
        "control_accepts": len(CONTROLS),
        "control_rejects": 0,
    }
    if summary != expected_summary:
        errors.append("summary does not match the fixed contract")
    mutations = evidence.get("mutations", [])
    controls = evidence.get("controls", [])
    if len(mutations) != len(MUTATIONS) or len(controls) != len(CONTROLS):
        errors.append("case count mismatch")
    for expected, actual in zip(MUTATIONS, mutations):
        if actual.get("name") != expected["name"] or actual.get("path") != expected["path"]:
            errors.append(f"mutation identity mismatch: {expected['name']}")
        if actual.get("accepted") is not False or actual.get("error_code") != expected["code"]:
            errors.append(f"mutation not rejected as declared: {expected['name']}")
    for expected, actual in zip(CONTROLS, controls):
        if actual.get("name") != expected["name"] or actual.get("path") != expected["path"]:
            errors.append(f"control identity mismatch: {expected['name']}")
        if actual.get("accepted") is not True or actual.get("error_code") is not None:
            errors.append(f"legal control rejected: {expected['name']}")
    result = {"status": "FAIL" if errors else "PASS", "errors": errors}
    print(json.dumps(result, sort_keys=True))
    return 2 if errors else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label", choices=("before", "after"), default="after")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--check", type=Path)
    args = parser.parse_args(argv)
    if args.check is not None:
        return check(args.check)
    evidence = run(args.label)
    text = json.dumps(evidence, sort_keys=True, indent=2, ensure_ascii=True) + "\n"
    if args.out is not None:
        args.out.write_text(text, encoding="utf-8")
    print(json.dumps(evidence["summary"], sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
