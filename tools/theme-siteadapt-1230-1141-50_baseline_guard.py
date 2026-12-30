#!/usr/bin/env python3
"""Reproduce and guard delta-baseline manifest validation for artifact packs.

Every case starts from a real archive produced by the production packer.  The
mutations change only the baseline JSON that ``pack --baseline`` consumes; no
archive bytes or solver results are substituted.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
from typing import Any

TASK_KEY = "theme-siteadapt-1230-1141-50"
_TOOL = Path(__file__).with_name("theme-siteadapt-1229-1538-54_artifact_pack.py")
_AUDITOR = Path(__file__).with_name("theme-siteadapt-1229-1835-83_artifact_contract_audit.py")

_MUTATIONS = (
    ("missing_hash", "missing_manifest_hash"),
    ("stale_hash", "manifest_hash_mismatch"),
    ("file_count_mismatch", "file_count_mismatch"),
    ("total_bytes_mismatch", "total_bytes_mismatch"),
    ("invalid_md5", "invalid_md5"),
    ("duplicate_path", "duplicate_path"),
    ("case_collision", "duplicate_path"),
    ("noncanonical_path", "noncanonical_path"),
    ("parent_traversal", "noncanonical_path"),
    ("reserved_path", "reserved_path"),
    ("prefix_conflict", "path_prefix_conflict"),
    ("extra_top_key", "manifest_keys"),
)


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path.name}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _md5(data: bytes) -> str:
    return hashlib.md5(data).hexdigest()


def _write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def _manifest_bytes(manifest: dict[str, Any]) -> bytes:
    return (json.dumps(manifest, sort_keys=True, indent=2, ensure_ascii=True) + "\n").encode()


def _rehash(auditor, manifest: dict[str, Any]) -> None:
    manifest["manifest_sha256"] = auditor._canonical_manifest_hash(manifest)


def _refresh_counts(manifest: dict[str, Any]) -> None:
    manifest["file_count"] = len(manifest["files"])
    manifest["total_bytes"] = sum(entry["size"] for entry in manifest["files"])


def _mutate(name: str, baseline: dict[str, Any], auditor) -> dict[str, Any]:
    manifest = copy.deepcopy(baseline)
    if name == "missing_hash":
        manifest.pop("manifest_sha256")
        return manifest
    if name == "stale_hash":
        manifest["manifest_sha256"] = "0" * 64
        return manifest
    if name == "file_count_mismatch":
        manifest["file_count"] += 1
    elif name == "total_bytes_mismatch":
        manifest["total_bytes"] += 1
    elif name == "invalid_md5":
        manifest["files"][0]["md5"] = "not-an-md5"
    elif name == "duplicate_path":
        manifest["files"].append(copy.deepcopy(manifest["files"][0]))
        _refresh_counts(manifest)
    elif name == "case_collision":
        entry = copy.deepcopy(manifest["files"][0])
        entry["path"] = entry["path"].swapcase()
        manifest["files"].append(entry)
        _refresh_counts(manifest)
    elif name == "noncanonical_path":
        manifest["files"][0]["path"] = "./" + manifest["files"][0]["path"]
    elif name == "parent_traversal":
        manifest["files"][0]["path"] = "../" + manifest["files"][0]["path"]
    elif name == "reserved_path":
        manifest["files"][0]["path"] = "manifest.json"
    elif name == "prefix_conflict":
        parent = next(entry for entry in manifest["files"] if entry["path"] == "same.txt")
        manifest["files"].append(
            {"path": "same.txt/child.bin", "size": 1, "md5": _md5(b"x")}
        )
        _refresh_counts(manifest)
        assert parent["path"] == "same.txt"
    elif name == "extra_top_key":
        manifest["unexpected"] = True
    else:  # pragma: no cover - test guard
        raise AssertionError(name)
    _rehash(auditor, manifest)
    return manifest


def _make_case(root: Path, ap, auditor):
    work = root / "work"
    _write(work / "changed.txt", b"old-change")
    _write(work / "same.txt", b"same")
    _write(work / "sub" / "keep.bin", bytes(range(32)))
    baseline_archive = root / "baseline.tar"
    packed = ap.pack(str(work), str(baseline_archive))
    baseline = json.loads(Path(packed["manifest"]).read_text(encoding="utf-8"))

    _write(work / "changed.txt", b"new-change")
    _write(work / "new.txt", b"new-file")
    return work, baseline


def _read_baseline_outcome(ap, path: Path) -> dict[str, Any]:
    try:
        value = ap._read_baseline(str(path))
    except Exception as exc:  # evidence records the production failure type
        return {
            "accepted": False,
            "error_type": type(exc).__name__,
            "error_code": getattr(exc, "code", None),
            "message": str(exc),
            "entry_count": None,
        }
    return {
        "accepted": True,
        "error_type": None,
        "error_code": None,
        "message": "",
        "entry_count": len(value),
    }


def _stale_hash_drop_case(root: Path, work: Path, baseline: dict[str, Any], ap) -> dict[str, Any]:
    manifest = copy.deepcopy(baseline)
    entry = next(item for item in manifest["files"] if item["path"] == "changed.txt")
    entry["md5"] = _md5(b"new-change")
    entry["size"] = len(b"new-change")
    _refresh_counts(manifest)
    # Deliberately retain the old manifest_sha256: the legacy reader ignores it.
    path = root / "stale-hash-drop.json"
    path.write_bytes(_manifest_bytes(manifest))
    result: dict[str, Any] = {
        "baseline_path": path.name,
        "current_changed_md5": _md5(b"new-change"),
        "baseline_changed_md5": entry["md5"],
    }
    try:
        mapping = ap._read_baseline(str(path))
        archive = root / "stale-hash-drop.tar"
        summary = ap.pack(str(work), str(archive), baseline=mapping)
        delta = json.loads(Path(summary["manifest"]).read_text(encoding="utf-8"))
        names = [item["path"] for item in delta["files"]]
        result.update(
            {
                "pack_accepted": True,
                "delta_files": names,
                "changed_file_omitted": "changed.txt" not in names,
                "error_type": None,
                "error_code": None,
            }
        )
    except Exception as exc:
        result.update(
            {
                "pack_accepted": False,
                "delta_files": [],
                "changed_file_omitted": False,
                "error_type": type(exc).__name__,
                "error_code": getattr(exc, "code", None),
            }
        )
    return result


def _clean_control(root: Path, work: Path, baseline: dict[str, Any], ap) -> dict[str, Any]:
    path = root / "clean-baseline.json"
    path.write_bytes(_manifest_bytes(baseline))
    mapping = ap._read_baseline(str(path))
    archive = root / "clean-delta.tar"
    summary = ap.pack(str(work), str(archive), baseline=mapping)
    delta = json.loads(Path(summary["manifest"]).read_text(encoding="utf-8"))
    return {
        "baseline_accepted": True,
        "delta_files": [item["path"] for item in delta["files"]],
        "unchanged": summary["unchanged"],
        "changed_file_present": "changed.txt" in {item["path"] for item in delta["files"]},
        "new_file_present": "new.txt" in {item["path"] for item in delta["files"]},
    }


def run(label: str) -> dict[str, Any]:
    ap = _load("baseline_guard_pack", _TOOL)
    auditor = _load("baseline_guard_auditor", _AUDITOR)
    with tempfile.TemporaryDirectory(prefix="artifact-baseline-guard-") as tmp:
        root = Path(tmp)
        work, baseline = _make_case(root, ap, auditor)
        rows = []
        for name, expected_code in _MUTATIONS:
            mutated = _mutate(name, baseline, auditor)
            path = root / f"{name}.json"
            path.write_bytes(_manifest_bytes(mutated))
            outcome = _read_baseline_outcome(ap, path)
            rows.append(
                {
                    "mutation": name,
                    "expected_code": expected_code,
                    **outcome,
                }
            )
        stale_drop = _stale_hash_drop_case(root, work, baseline, ap)
        clean = _clean_control(root, work, baseline, ap)
    return {
        "schema": 1,
        "task_key": TASK_KEY,
        "label": label,
        "production_tool": _TOOL.name,
        "production_tool_sha256": hashlib.sha256(_TOOL.read_bytes()).hexdigest(),
        "mutations": rows,
        "stale_hash_drop": stale_drop,
        "clean_control": clean,
        "summary": {
            "mutation_cases": len(rows),
            "accepted": sum(row["accepted"] for row in rows),
            "rejected": sum(not row["accepted"] for row in rows),
            "expected_codes_matched": sum(
                (not row["accepted"]) and row["error_code"] == row["expected_code"]
                for row in rows
            ),
            "clean_control_accepted": clean["baseline_accepted"],
            "clean_delta_complete": clean["changed_file_present"] and clean["new_file_present"],
            "stale_hash_drop_reproduced": stale_drop["changed_file_omitted"],
        },
    }


def check(path: Path) -> int:
    data = json.loads(path.read_text(encoding="utf-8"))
    errors: list[str] = []
    summary = data.get("summary", {})
    if data.get("label") != "after":
        errors.append("label must be after")
    if data.get("task_key") != TASK_KEY:
        errors.append("task_key mismatch")
    expected_tool_hash = hashlib.sha256(_TOOL.read_bytes()).hexdigest()
    if data.get("production_tool_sha256") != expected_tool_hash:
        errors.append("production tool hash mismatch")
    if summary.get("mutation_cases") != 12:
        errors.append("mutation case count must be 12")
    if summary.get("accepted") != 0:
        errors.append("malformed baselines were accepted")
    if summary.get("rejected") != 12:
        errors.append("not all malformed baselines were rejected")
    if summary.get("expected_codes_matched") != 12:
        errors.append("not all rejection codes matched the predeclared contract")
    if summary.get("clean_control_accepted") is not True:
        errors.append("clean baseline control was not accepted")
    if summary.get("clean_delta_complete") is not True:
        errors.append("clean delta omitted an expected changed file")
    if summary.get("stale_hash_drop_reproduced") is not False:
        errors.append("stale-hash baseline still dropped a changed file")
    for row in data.get("mutations", []):
        if row.get("accepted"):
            errors.append(f"mutation accepted: {row.get('mutation')}")
        elif row.get("error_type") != "BaselineManifestError":
            errors.append(f"unexpected error type: {row.get('mutation')}")
        elif row.get("error_code") != row.get("expected_code"):
            errors.append(f"unexpected error code: {row.get('mutation')}")
    result = {
        "status": "PASS" if not errors else "FAIL",
        "errors": errors,
        "summary": summary,
    }
    print(json.dumps(result, sort_keys=True))
    return 0 if not errors else 2


def _markdown(data: dict[str, Any]) -> str:
    summary = data["summary"]
    lines = [
        "# Delta baseline manifest guard evidence",
        "",
        f"Label: `{data['label']}`",
        "",
        "| mutation | accepted | error type | code |",
        "|---|---:|---|---|",
    ]
    for row in data["mutations"]:
        lines.append(
            f"| {row['mutation']} | {'yes' if row['accepted'] else 'no'} | "
            f"{row['error_type'] or 'none'} | {row['error_code'] or 'none'} |"
        )
    lines.extend(
        [
            "",
            f"Accepted malformed baselines: {summary['accepted']}/{summary['mutation_cases']}.",
            f"Rejected with expected codes: {summary['expected_codes_matched']}/{summary['mutation_cases']}.",
            f"Clean delta complete: {summary['clean_delta_complete']}.",
            f"Stale-hash changed-file drop reproduced: {summary['stale_hash_drop_reproduced']}.",
            "",
        ]
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label", choices=("before", "after"), default="after")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--check", type=Path)
    args = parser.parse_args(argv)
    if args.check is not None:
        return check(args.check)
    if args.out is None:
        parser.error("--out is required unless --check is used")
    data = run(args.label)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    args.out.with_suffix(".md").write_text(_markdown(data), encoding="utf-8")
    print(json.dumps(data["summary"], sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
