"""Reproduce the T09 artifact-contract audit and write JSON/Markdown evidence.

Run from the repository root:
    python3 benchmarks/theme-siteadapt-1229-1835-83_artifact_contract_cases.py
"""

from __future__ import annotations

import copy
import importlib.util
import io
import json
import tarfile
import tempfile
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
_PACK_TOOL = _REPO / "tools" / "theme-siteadapt-1229-1538-54_artifact_pack.py"
_AUDIT_TOOL = _REPO / "tools" / "theme-siteadapt-1229-1835-83_artifact_contract_audit.py"
_OUT_JSON = _REPO / "docs" / "theme-siteadapt-1229-1835-83_artifact_contract_evidence.json"
_OUT_MD = _REPO / "docs" / "theme-siteadapt-1229-1835-83_artifact_contract_audit.md"
_TASK_KEY = "theme-siteadapt-1229-1835-83"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module


ap = _load("artifact_pack_evidence", _PACK_TOOL)
audit = _load("artifact_audit_evidence", _AUDIT_TOOL)


def _write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def _manifest_bytes(manifest: dict) -> bytes:
    return (json.dumps(manifest, sort_keys=True, indent=2, ensure_ascii=True) + "\n").encode()


def _read_members(archive: Path) -> list[tuple[str, bytes]]:
    with tarfile.open(archive, "r:*") as handle:
        return [(member.name, handle.extractfile(member).read()) for member in handle.getmembers()]


def _write_members(archive: Path, members: list[tuple[str, bytes]]) -> None:
    with tarfile.open(archive, "w") as handle:
        for name, data in members:
            info = tarfile.TarInfo(name)
            info.size = len(data)
            info.mtime = 0
            handle.addfile(info, io.BytesIO(data))


def _replace_manifest(members: list[tuple[str, bytes]], manifest: dict) -> list[tuple[str, bytes]]:
    raw = _manifest_bytes(manifest)
    return [(name, raw if name == "manifest.json" else data) for name, data in members]


def _rehash(manifest: dict) -> None:
    manifest["manifest_sha256"] = audit._canonical_manifest_hash(manifest)


def _valid_case(root: Path, kind: str) -> dict:
    work = root / f"work-{kind}"
    archive = root / f"{kind}.tar"
    if kind == "empty":
        work.mkdir()
        summary = ap.pack(str(work), str(archive))
    elif kind == "nested":
        _write(work / "a.txt", b"alpha")
        _write(work / "sub" / "b.bin", bytes(range(256)))
        _write(work / "sub" / "empty.dat", b"")
        summary = ap.pack(str(work), str(archive))
    elif kind == "unicode":
        _write(work / "空间" / "β.txt", "naïve".encode("utf-8"))
        summary = ap.pack(str(work), str(archive))
    elif kind == "large_skip":
        _write(work / "small.txt", b"123")
        _write(work / "large.bin", b"x" * 64)
        summary = ap.pack(str(work), str(archive), max_bytes=16)
    elif kind == "delta":
        _write(work / "same.txt", b"same")
        _write(work / "changed.txt", b"old")
        first = ap.pack(str(work), str(root / "first.tar"))
        baseline = ap._read_baseline(first["manifest"])
        _write(work / "changed.txt", b"new")
        _write(work / "added.txt", b"added")
        summary = ap.pack(str(work), str(archive), baseline=baseline)
    else:  # pragma: no cover - defensive guard
        raise AssertionError(kind)
    result = audit.audit_archive(archive)
    return {
        "case": kind,
        "status": result["status"],
        "file_count": result["file_count"],
        "total_bytes": result["total_bytes"],
        "pack_skipped": summary["skipped"],
        "manifest_sha256": result["manifest_sha256"],
    }


def _base_case(root: Path):
    work = root / "work-base"
    _write(work / "a.txt", b"alpha")
    _write(work / "sub" / "b.txt", b"beta")
    archive = root / "base.tar"
    summary = ap.pack(str(work), str(archive))
    manifest = json.loads(Path(summary["manifest"]).read_text())
    return manifest, _read_members(archive)


def _mutate(name: str, base_manifest: dict, base_members: list[tuple[str, bytes]]):
    manifest = copy.deepcopy(base_manifest)
    members = list(base_members)
    if name == "missing_hash":
        manifest.pop("manifest_sha256")
    elif name == "bad_counts":
        manifest["file_count"] = 99
        manifest["total_bytes"] = 999
        _rehash(manifest)
    elif name == "bad_size":
        manifest["files"][0]["size"] += 1
        manifest["total_bytes"] = sum(entry["size"] for entry in manifest["files"])
        _rehash(manifest)
    elif name == "duplicate_entry":
        manifest["files"].append(copy.deepcopy(manifest["files"][0]))
        manifest["file_count"] = len(manifest["files"])
        manifest["total_bytes"] = sum(entry["size"] for entry in manifest["files"])
        _rehash(manifest)
    elif name == "extra_member":
        members.append(("extra.txt", b"extra"))
    elif name == "duplicate_member":
        members.append(("a.txt", b"alpha"))
    elif name == "noncanonical_path":
        manifest["files"][0]["path"] = "./a.txt"
        _rehash(manifest)
        members = [
            ("./a.txt" if member_name == "a.txt" else member_name, data)
            for member_name, data in members
        ]
    elif name == "bad_max_bytes":
        manifest["max_bytes"] = -1
        _rehash(manifest)
    elif name == "bad_skipped":
        manifest["skipped"] = [{"path": "x", "reason": "bogus"}]
        _rehash(manifest)
    else:  # pragma: no cover - defensive guard
        raise AssertionError(name)
    return _replace_manifest(members, manifest), manifest


def _markdown(evidence: dict) -> str:
    valid = evidence["valid_cases"]
    mutations = evidence["mutations"]
    lines = [
        f"# {_TASK_KEY} — artifact contract audit",
        "",
        "## Contract and method",
        "",
        "The schema-1 artifact contract requires a self-hashing manifest, canonical unique paths, "
        "consistent counts and sizes, and exactly one regular tar member per declared file. "
        "The audit is independent of the pack/unpack implementation and never extracts content.",
        "",
        "Five real pack outputs were audited: empty, nested, Unicode, large-file skip, and delta. "
        "Nine predeclared semantic mutations were then applied to a real two-file archive. "
        "For each mutation, the existing unpack path was executed first and the independent auditor second.",
        "",
        "## Results",
        "",
        "| Valid case | Files | Bytes | Skipped by pack | Audit |",
        "|---|---:|---:|---:|---|",
    ]
    for row in valid:
        lines.append(
            f"| {row['case']} | {row['file_count']} | {row['total_bytes']} | "
            f"{row['pack_skipped']} | {row['status']} |"
        )
    lines.extend(
        [
            "",
            "| Mutation | Existing unpack | Independent audit | Rejection code |",
            "|---|---|---|---|",
        ]
    )
    for row in mutations:
        lines.append(
            f"| {row['name']} | {row['legacy_unpack']} | {row['auditor']} | "
            f"`{row['error_code']}` |"
        )
    summary = evidence["summary"]
    lines.extend(
        [
            "",
            "## Error judgment",
            "",
            f"Valid cases: {summary['valid_passed']}/{summary['valid_total']} PASS. "
            f"Predeclared mutations accepted by the existing unpack path: "
            f"{summary['legacy_accepted']}/{summary['mutation_total']}. "
            f"Mutations rejected by the independent auditor: "
            f"{summary['auditor_rejected']}/{summary['mutation_total']}.",
            "",
            "The 9/9 acceptance result falsifies the claim that the current unpack path enforces "
            "the full manifest/archive semantic contract. The new auditor rejects all nine while "
            "accepting all five valid pack outputs. No physical reference value exists for this "
            "filesystem-contract task, so a percentage-error comparison is not applicable; the "
            "decision is the exact 9/9 and 5/5 contract counts above.",
            "",
            "## Limitations",
            "",
            "The audit is intentionally strict for archives produced by the schema-1 packer. "
            "It does not extract files, test concurrent filesystem races, or replace the existing "
            "destination-symlink tests. MD5 is retained for compatibility with the pack format; "
            "the manifest body is authenticated by SHA-256.",
            "",
            "No figure is included because this task validates archive structure rather than a physical field.",
            "",
            "## Reproduction",
            "",
            "```text",
            "python3 benchmarks/theme-siteadapt-1229-1835-83_artifact_contract_cases.py",
            "python3 -m pytest -q tests/test_theme_siteadapt_1229_1835_83_artifact_contract_audit.py",
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> int:
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        valid = [_valid_case(root, kind) for kind in ("empty", "nested", "unicode", "large_skip", "delta")]
        base_manifest, base_members = _base_case(root)
        mutations = []
        for name in (
            "missing_hash",
            "bad_counts",
            "bad_size",
            "duplicate_entry",
            "extra_member",
            "duplicate_member",
            "noncanonical_path",
            "bad_max_bytes",
            "bad_skipped",
        ):
            members, manifest = _mutate(name, base_manifest, base_members)
            archive = root / f"mutation-{name}.tar"
            external = root / f"mutation-{name}.json"
            _write_members(archive, members)
            external.write_bytes(_manifest_bytes(manifest))
            try:
                ap.unpack(str(archive), str(root / f"legacy-{name}"), manifest_path=str(external))
                legacy = "ACCEPT"
            except Exception as exc:  # evidence records the observed outcome
                legacy = f"REJECT:{type(exc).__name__}"
            try:
                audit.audit_archive(archive, external)
                auditor = "ACCEPT"
                error_code = ""
            except audit.ContractError as exc:
                auditor = "REJECT"
                error_code = exc.code
            mutations.append(
                {
                    "name": name,
                    "legacy_unpack": legacy,
                    "auditor": auditor,
                    "error_code": error_code,
                }
            )

        summary = {
            "valid_total": len(valid),
            "valid_passed": sum(row["status"] == "PASS" for row in valid),
            "mutation_total": len(mutations),
            "legacy_accepted": sum(row["legacy_unpack"] == "ACCEPT" for row in mutations),
            "auditor_rejected": sum(row["auditor"] == "REJECT" for row in mutations),
        }
        evidence = {
            "task_key": _TASK_KEY,
            "contract": "schema-1 artifact manifest/archive semantic consistency",
            "valid_cases": valid,
            "mutations": mutations,
            "summary": summary,
            "commands": [
                "python3 benchmarks/theme-siteadapt-1229-1835-83_artifact_contract_cases.py",
                "python3 -m pytest -q tests/test_theme_siteadapt_1229_1835_83_artifact_contract_audit.py",
            ],
        }

    _OUT_JSON.write_text(json.dumps(evidence, sort_keys=True, indent=2, ensure_ascii=False) + "\n")
    _OUT_MD.write_text(_markdown(evidence))
    print(json.dumps(summary, sort_keys=True))
    expected = {
        "valid_total": 5,
        "valid_passed": 5,
        "mutation_total": 9,
        "legacy_accepted": 9,
        "auditor_rejected": 9,
    }
    return 0 if summary == expected else 1


if __name__ == "__main__":
    raise SystemExit(main())
