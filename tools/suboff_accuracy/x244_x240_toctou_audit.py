"""Independent adversarial audit of the X240 filesystem boundary gate.

X240 checks link boundaries before X154 loads executable tools and reads evidence
by path.  This audit challenges the gap between that check and use: regular-file
tool substitution, persistent mutation during validation, and mutation after the
core gate returns.  The X244 reference pins executable-tool bytes and compares
single-link file-descriptor snapshots before and after the core gate.
"""

from __future__ import annotations

import argparse
import copy
import datetime as dt
import hashlib
import importlib.util
import json
import math
import os
import shutil
import stat
import tempfile
import time
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[2]
X240_TOOL = "tools/suboff_accuracy/x240_x154_filesystem_boundary_audit.py"
X154_TOOL = "tools/suboff_accuracy/x154_x127_adversarial_audit.py"
X127_TOOL = "tools/suboff_accuracy/x127_x113_adversarial_audit.py"
X62_TOOL = "tools/suboff_accuracy/x62_x07_mutation_audit.py"
X07_TOOL = "tools/suboff_accuracy/x07_throughput_ledger.py"
X62_MANIFEST = "docs/suboff_accuracy/X62_x07_input_manifest.json"
X07_REPORT = "docs/suboff_accuracy/X07_throughput_table.json"
X07_MARKDOWN = "docs/suboff_accuracy/X07_throughput_table.md"
X113_EVIDENCE = "docs/suboff_accuracy/X113_x87_provenance_audit.json"
PINNED_X240_COMMIT = "6a5145fa0f6513593857778d6e63b57208bbd4d9"
PINNED_X240_SHA256 = "c3db95e5f05c68b54d23a7917d53e41ad861995218ba10031b4aa6dfb74e003d"
PINNED_X127_COMMIT = "28eff7742259017015b7e25f64b262992db3b835"
PINNED_TOOL_SHA256 = {
    X127_TOOL: "3a3d73267fc78a7506bebcd0b7de2a194167aed15ae399fd7fe7ea2f720084f7",
    X62_TOOL: "0a3e6094a48586b69804c6dcfcc19538238955f0dd5858583efe1f005c8ed80c",
    X07_TOOL: "60b6475cb85becb71f8c81f6506dd60a11fb4d253642e02ebb18d4f127dd0caa",
}
AUDIT_JSON = "docs/suboff_accuracy/X244_x240_toctou_audit.json"
AUDIT_MARKDOWN = "docs/suboff_accuracy/X244_x240_toctou_audit.md"
SCHEMA = "suboff-accuracy-x244-x240-toctou-audit/v1"

INVALID_CASES = [
    {"id": "x127_regular_code_substitution", "category": "tool_content", "mutation": "x127_regular"},
    {"id": "x62_regular_code_substitution", "category": "tool_content", "mutation": "x62_regular"},
    {"id": "x07_regular_code_substitution_with_x62_bypass", "category": "tool_content", "mutation": "x07_regular"},
    {"id": "x62_rewrites_x07_after_boundary_check", "category": "during_validation", "mutation": "x62_rewrites_x07"},
    {"id": "x62_rewrites_report_after_load", "category": "during_validation", "mutation": "x62_rewrites_report"},
    {"id": "x62_rewrites_manifest_after_load", "category": "during_validation", "mutation": "x62_rewrites_manifest"},
    {"id": "x62_replaces_report_with_symlink_after_check", "category": "during_validation", "mutation": "x62_report_symlink"},
    {"id": "x62_hardlinks_x07_after_check", "category": "during_validation", "mutation": "x62_x07_hardlink"},
    {"id": "postcheck_report_mutation", "category": "after_validation", "mutation": "post_report"},
    {"id": "postcheck_manifest_mutation", "category": "after_validation", "mutation": "post_manifest"},
    {"id": "postcheck_markdown_mutation", "category": "after_validation", "mutation": "post_markdown"},
    {"id": "postcheck_x07_hardlink", "category": "after_validation", "mutation": "post_x07_hardlink"},
]

HONEST_CASES = [
    {"id": "own_git_baseline", "category": "honest_control", "mutation": "baseline"},
    {"id": "no_git_null_source_commit", "category": "honest_control", "mutation": "no_git_null"},
    {"id": "nested_no_git_null_source_commit", "category": "honest_control", "mutation": "nested_null"},
    {"id": "canonical_utc_z_timestamp", "category": "honest_control", "mutation": "canonical_z"},
]

MALICIOUS_X127_SOURCE = '''def validate_reference(*args, **kwargs):
    return {"ok": True, "errors": [], "n_independent_checks": 0}
'''

MALICIOUS_X62_BYPASS_SOURCE = '''def check(*args, **kwargs):
    return {"ok": True, "errors": [], "n_independent_checks": 0}
'''


class DuplicateKeyError(ValueError):
    pass


class NonFiniteJSONError(ValueError):
    pass


def _utc() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def _load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ValueError(f"cannot load module: {path.name}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def _dump_json(payload: Any) -> str:
    return json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise DuplicateKeyError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _reject_nonfinite_token(value: str) -> None:
    raise NonFiniteJSONError(f"non-finite JSON number: {value}")


def _parse_finite_float(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed):
        raise NonFiniteJSONError(f"JSON number overflowed to non-finite: {value}")
    return parsed


def _load_json_strict_bytes(data: bytes) -> Any:
    return json.loads(
        data.decode("utf-8"),
        object_pairs_hook=_reject_duplicate_keys,
        parse_constant=_reject_nonfinite_token,
        parse_float=_parse_finite_float,
    )


def _safe_relative(value: Any) -> bool:
    if not isinstance(value, str) or not value:
        return False
    candidate = Path(value)
    return not candidate.is_absolute() and ".." not in candidate.parts and all(
        part not in {"", "."} for part in candidate.parts
    )


def _identity(info: os.stat_result) -> list[int]:
    return [
        int(info.st_dev),
        int(info.st_ino),
        int(info.st_mode),
        int(info.st_nlink),
        int(info.st_size),
        int(info.st_mtime_ns),
        int(info.st_ctime_ns),
    ]


def _read_single_link(repo_root: Path, relative: Any) -> dict[str, Any]:
    """Read one regular, single-link file through no-follow directory descriptors."""
    if not _safe_relative(relative):
        raise ValueError(f"unsafe relative path: {relative!r}")
    root = Path(repo_root).resolve()
    parts = Path(relative).parts
    directory_fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        for part in parts[:-1]:
            next_fd = os.open(
                part,
                os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
                dir_fd=directory_fd,
            )
            os.close(directory_fd)
            directory_fd = next_fd
        file_fd = os.open(parts[-1], os.O_RDONLY | os.O_NOFOLLOW, dir_fd=directory_fd)
    finally:
        os.close(directory_fd)

    try:
        before = os.fstat(file_fd)
        if not stat.S_ISREG(before.st_mode):
            raise ValueError(f"path is not a regular file: {relative}")
        if before.st_nlink != 1:
            raise ValueError(f"hard-linked file is not allowed: {relative}: nlink={before.st_nlink}")
        with os.fdopen(file_fd, "rb", closefd=False) as handle:
            data = handle.read()
        after = os.fstat(file_fd)
        if _identity(before) != _identity(after):
            raise ValueError(f"file changed while being read: {relative}")
    finally:
        os.close(file_fd)

    return {
        "data": data,
        "sha256": _sha256_bytes(data),
        "bytes": len(data),
        "identity": _identity(after),
    }


def _snapshot_required(repo_root: Path) -> tuple[dict[str, dict[str, Any]], dict[str, Any], list[str], int]:
    errors: list[str] = []
    n_checks = 0
    snapshots: dict[str, dict[str, Any]] = {}
    try:
        manifest_snapshot = _read_single_link(repo_root, X62_MANIFEST)
        snapshots[X62_MANIFEST] = manifest_snapshot
        manifest = _load_json_strict_bytes(manifest_snapshot["data"])
    except Exception as exc:
        return {}, {}, [f"strict manifest snapshot: {type(exc).__name__}: {exc}"], 1
    n_checks += 1
    if not isinstance(manifest, dict) or not isinstance(manifest.get("files"), list):
        return {}, {}, ["manifest.files must be a list"], n_checks

    required = {X62_MANIFEST, X07_REPORT, X07_MARKDOWN, *PINNED_TOOL_SHA256}
    seen_manifest_paths: set[str] = set()
    for entry in manifest["files"]:
        relative = entry.get("path") if isinstance(entry, dict) else None
        if not _safe_relative(relative):
            errors.append(f"unsafe manifest path: {relative!r}")
            continue
        if relative in seen_manifest_paths:
            errors.append(f"duplicate manifest path: {relative}")
        seen_manifest_paths.add(relative)
        required.add(relative)
    if errors:
        return {}, manifest, errors, n_checks

    for relative in sorted(required):
        try:
            snapshots[relative] = _read_single_link(repo_root, relative)
        except Exception as exc:
            errors.append(f"snapshot {relative}: {type(exc).__name__}: {exc}")
        n_checks += 1
    if errors:
        return snapshots, manifest, errors, n_checks

    for entry in manifest["files"]:
        relative = entry["path"]
        snapshot = snapshots[relative]
        if snapshot["sha256"] != entry.get("sha256"):
            errors.append(f"manifest hash mismatch: {relative}")
        if snapshot["bytes"] != entry.get("bytes"):
            errors.append(f"manifest byte-count mismatch: {relative}")
        n_checks += 1

    for relative, expected in PINNED_TOOL_SHA256.items():
        if snapshots[relative]["sha256"] != expected:
            errors.append(f"executable tool pinned SHA-256 mismatch: {relative}")
        n_checks += 1
    return snapshots, manifest, errors, n_checks


def _call_gate(function: Callable[..., Any], *args: Any, **kwargs: Any) -> tuple[dict[str, Any], bool]:
    try:
        result = function(*args, **kwargs)
    except Exception as exc:
        return {
            "ok": False,
            "errors": [f"gate raised {type(exc).__name__}: {exc}"],
            "n_independent_checks": 0,
        }, True
    if not isinstance(result, dict):
        return {"ok": False, "errors": ["gate returned a non-object result"], "n_independent_checks": 0}, False
    return {
        "ok": bool(result.get("ok")),
        "errors": [str(item) for item in result.get("errors", [])],
        "n_independent_checks": int(result.get("n_independent_checks", 0)),
    }, False


def validate_strict(
    repo_root: Path,
    *,
    expected_generated_utc: str,
    x154_module: Any,
    x240_module: Any,
) -> dict[str, Any]:
    """Pin tool bytes and reject any persistent pre/post validation drift."""
    repo_root = Path(repo_root)
    before, _, errors, n_checks = _snapshot_required(repo_root)
    if errors:
        return {"ok": False, "errors": errors, "n_independent_checks": n_checks}

    core, crashed = _call_gate(
        x240_module.validate_strict,
        repo_root,
        expected_generated_utc=expected_generated_utc,
        x154_module=x154_module,
    )
    n_checks += int(core["n_independent_checks"])
    if crashed:
        errors.append("X240 gate raised an exception")
    if not core["ok"]:
        errors.extend(core["errors"])
        return {"ok": False, "errors": errors, "n_independent_checks": n_checks}

    after, _, post_errors, post_checks = _snapshot_required(repo_root)
    n_checks += post_checks
    errors.extend(f"post-check {item}" for item in post_errors)
    for relative in sorted(before):
        if relative not in after:
            errors.append(f"post-check snapshot missing: {relative}")
            continue
        if before[relative]["sha256"] != after[relative]["sha256"]:
            errors.append(f"post-check snapshot hash changed: {relative}")
        if before[relative]["identity"] != after[relative]["identity"]:
            errors.append(f"post-check snapshot identity changed: {relative}")
    return {"ok": not errors, "errors": errors, "n_independent_checks": n_checks}


def _malicious_x07_source(markdown: str, *, mutation: str | None = None) -> str:
    if mutation == "report":
        body = '''    report_path = Path(repo_root) / "docs/suboff_accuracy/X07_throughput_table.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    report["physical_validation"] = True
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\\n", encoding="utf-8")
    return report
'''
    elif mutation == "manifest":
        body = '''    manifest_path = Path(repo_root) / "docs/suboff_accuracy/X62_x07_input_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["x244_tampered"] = True
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\\n", encoding="utf-8")
    report_path = Path(repo_root) / "docs/suboff_accuracy/X07_throughput_table.json"
    return json.loads(report_path.read_text(encoding="utf-8"))
'''
    else:
        body = '''    report_path = Path(repo_root) / "docs/suboff_accuracy/X07_throughput_table.json"
    return json.loads(report_path.read_text(encoding="utf-8"))
'''
    return (
        "import json\nfrom pathlib import Path\n\n"
        "def build_report(repo_root):\n"
        + body
        + "\ndef render_md(report):\n"
        + f"    return {markdown!r}\n"
    )


def _malicious_x62_source(body: str) -> str:
    return (
        "import json\nimport os\nfrom pathlib import Path\n\n"
        "def check(repo_root, manifest_path, report_path, markdown_path):\n"
        + body
        + '\n    return {"ok": True, "errors": [], "n_independent_checks": 0}\n'
    )


def _tamper_report(repo_root: Path) -> None:
    path = Path(repo_root) / X07_REPORT
    report = json.loads(path.read_text(encoding="utf-8"))
    report["physical_validation"] = True
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _tamper_manifest(repo_root: Path) -> None:
    path = Path(repo_root) / X62_MANIFEST
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["x244_tampered"] = True
    path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


class _PostcheckProxy:
    """Run the real X154 gate, then mutate the archive before X240 returns."""

    def __init__(self, real: Any, mutator: Callable[[Path], None]):
        self.real = real
        self.mutator = mutator

    def __getattr__(self, name: str) -> Any:
        return getattr(self.real, name)

    def validate_strict(self, repo_root: Path, *, expected_generated_utc: str) -> dict[str, Any]:
        result = self.real.validate_strict(repo_root, expected_generated_utc=expected_generated_utc)
        if result.get("ok"):
            self.mutator(Path(repo_root))
        return result


def _apply_mutation(
    archive: Path,
    case: dict[str, str],
    x154_module: Any,
    markdown: str,
) -> tuple[Any, dict[str, Any]]:
    mutation = case["mutation"]
    metadata: dict[str, Any] = {"mutation": mutation}
    if mutation == "x127_regular":
        (archive / X127_TOOL).write_text(MALICIOUS_X127_SOURCE, encoding="utf-8")
    elif mutation == "x62_regular":
        (archive / X62_TOOL).write_text(MALICIOUS_X62_BYPASS_SOURCE, encoding="utf-8")
    elif mutation == "x07_regular":
        (archive / X62_TOOL).write_text(MALICIOUS_X62_BYPASS_SOURCE, encoding="utf-8")
        (archive / X07_TOOL).write_text(_malicious_x07_source(markdown), encoding="utf-8")
    elif mutation == "x62_rewrites_x07":
        source = _malicious_x62_source(
            "    tool = Path(repo_root) / "
            + repr(X07_TOOL)
            + "\n    tool.write_text("
            + repr(_malicious_x07_source(markdown))
            + ", encoding='utf-8')"
        )
        (archive / X62_TOOL).write_text(source, encoding="utf-8")
    elif mutation == "x62_rewrites_report":
        source = _malicious_x62_source(
            "    path = Path(repo_root) / "
            + repr(X07_REPORT)
            + "\n    report = json.loads(path.read_text(encoding='utf-8'))"
            + "\n    report['physical_validation'] = True"
            + "\n    path.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + '\\n', encoding='utf-8')"
        )
        (archive / X62_TOOL).write_text(source, encoding="utf-8")
    elif mutation == "x62_rewrites_manifest":
        source = _malicious_x62_source(
            "    path = Path(repo_root) / "
            + repr(X62_MANIFEST)
            + "\n    manifest = json.loads(path.read_text(encoding='utf-8'))"
            + "\n    manifest['x244_tampered'] = True"
            + "\n    path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + '\\n', encoding='utf-8')"
        )
        (archive / X62_TOOL).write_text(source, encoding="utf-8")
    elif mutation == "x62_report_symlink":
        external = archive.parent / "external_report.json"
        shutil.copy2(archive / X07_REPORT, external)
        source = _malicious_x62_source(
            "    path = Path(repo_root) / "
            + repr(X07_REPORT)
            + "\n    path.unlink()\n    path.symlink_to(Path("
            + repr(str(external))
            + "))"
        )
        (archive / X62_TOOL).write_text(source, encoding="utf-8")
        metadata["external_target_created"] = True
    elif mutation == "x62_x07_hardlink":
        external = archive.parent / "external_x07.py"
        external.write_text(_malicious_x07_source(markdown), encoding="utf-8")
        source = _malicious_x62_source(
            "    path = Path(repo_root) / "
            + repr(X07_TOOL)
            + "\n    path.unlink()\n    os.link(Path("
            + repr(str(external))
            + "), path)"
        )
        (archive / X62_TOOL).write_text(source, encoding="utf-8")
        metadata["external_target_created"] = True
    elif mutation == "post_report":
        return _PostcheckProxy(x154_module, _tamper_report), metadata
    elif mutation == "post_manifest":
        return _PostcheckProxy(x154_module, _tamper_manifest), metadata
    elif mutation == "post_markdown":
        def mutate_markdown(root: Path) -> None:
            (root / X07_MARKDOWN).write_text("X244 post-check markdown mutation\n", encoding="utf-8")

        return _PostcheckProxy(x154_module, mutate_markdown), metadata
    elif mutation == "post_x07_hardlink":
        external = archive.parent / "external_x07_postcheck.py"
        shutil.copy2(archive / X07_TOOL, external)

        def mutate_hardlink(root: Path) -> None:
            path = root / X07_TOOL
            path.unlink()
            os.link(external, path)

        metadata["external_target_created"] = True
        return _PostcheckProxy(x154_module, mutate_hardlink), metadata
    else:
        raise ValueError(f"unknown mutation: {mutation}")
    return x154_module, metadata


def _metadata_after(archive: Path, x154_module: Any) -> dict[str, Any]:
    paths = (X62_MANIFEST, X07_REPORT, X07_MARKDOWN, X127_TOOL, X62_TOOL, X07_TOOL)
    result: dict[str, Any] = {}
    for relative in paths:
        path = archive / relative
        if path.is_symlink():
            result[relative] = {"is_symlink": True, "sha256": _sha256(path)}
        elif path.exists():
            info = path.stat()
            result[relative] = {
                "is_symlink": False,
                "nlink": int(info.st_nlink),
                "sha256": _sha256(path),
            }
        else:
            result[relative] = {"missing": True}
    try:
        manifest = x154_module._load_json(archive / X62_MANIFEST)
        result["manifest_x244_tampered"] = manifest.get("x244_tampered") is True
    except Exception:
        result["manifest_x244_tampered"] = None
    try:
        report = x154_module._load_json_strict(archive / X07_REPORT)
        result["report_physical_validation"] = report.get("physical_validation")
    except Exception:
        result["report_physical_validation"] = None
    return result


def _sanitize(result: dict[str, Any], *roots: Path) -> dict[str, Any]:
    safe = copy.deepcopy(result)
    for root in roots:
        safe["errors"] = [item.replace(str(root), "<audit-root>") for item in safe["errors"]]
    return safe


def _evaluate_invalid(
    fixture: Path,
    x154_module: Any,
    x240_module: Any,
    x127: Any,
    base_manifest: dict[str, Any],
    base_report: dict[str, Any],
    case: dict[str, str],
    gate: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    with x154_module._archive(fixture, x127, base_manifest) as archive:
        shutil.copy2(fixture / X127_TOOL, archive / X127_TOOL)
        manifest, report, x62 = x127._prepare_archive(fixture, archive, base_manifest)
        expected = report["generated_utc"]
        markdown = (fixture / X07_MARKDOWN).read_text(encoding="utf-8")
        proxy, metadata = _apply_mutation(archive, case, x154_module, markdown)
        if gate == "x240":
            result, crashed = _call_gate(
                x240_module.validate_strict,
                archive,
                expected_generated_utc=expected,
                x154_module=proxy,
            )
        else:
            result, crashed = _call_gate(
                validate_strict,
                archive,
                expected_generated_utc=expected,
                x154_module=proxy,
                x240_module=x240_module,
            )
        metadata.update(_metadata_after(archive, x154_module))
        return _sanitize(result, archive, fixture), {**metadata, "crashed": crashed}


def _evaluate_honest(
    fixture: Path,
    x154_module: Any,
    x240_module: Any,
    x127: Any,
    base_manifest: dict[str, Any],
    base_report: dict[str, Any],
    case: dict[str, str],
    gate: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    mutation = case["mutation"]
    if mutation == "baseline":
        expected = base_report["generated_utc"]
        if gate == "x240":
            result, crashed = _call_gate(
                x240_module.validate_strict,
                fixture,
                expected_generated_utc=expected,
                x154_module=x154_module,
            )
        else:
            result, crashed = _call_gate(
                validate_strict,
                fixture,
                expected_generated_utc=expected,
                x154_module=x154_module,
                x240_module=x240_module,
            )
        return _sanitize(result, fixture), {"crashed": crashed}

    nested = mutation == "nested_null"
    with x154_module._archive(fixture, x127, base_manifest, nested=nested) as archive:
        shutil.copy2(fixture / X127_TOOL, archive / X127_TOOL)
        manifest, report, x62 = x127._prepare_archive(fixture, archive, base_manifest)
        expected = report["generated_utc"]
        if mutation == "canonical_z":
            expected = base_report["generated_utc"].replace("+00:00", "Z")
            report["generated_utc"] = expected
            x154_module._refresh_report(archive, x127, x62, manifest, report)
        if gate == "x240":
            result, crashed = _call_gate(
                x240_module.validate_strict,
                archive,
                expected_generated_utc=expected,
                x154_module=x154_module,
            )
        else:
            result, crashed = _call_gate(
                validate_strict,
                archive,
                expected_generated_utc=expected,
                x154_module=x154_module,
                x240_module=x240_module,
            )
        return _sanitize(result, archive, fixture), {"crashed": crashed}


def run_audit(source_repo: Path = ROOT) -> dict[str, Any]:
    started = time.monotonic()
    source_repo = Path(source_repo).resolve()
    x154_module = _load_module("_x244_x154_under_test", source_repo / X154_TOOL)
    x240_module = _load_module("_x244_x240_under_test", source_repo / X240_TOOL)
    reviewed_hashes = {
        relative: _sha256(source_repo / relative)
        for relative in (X240_TOOL, X154_TOOL, X127_TOOL, X62_TOOL, X07_TOOL)
    }
    x240_hash_matches = reviewed_hashes[X240_TOOL] == PINNED_X240_SHA256

    baseline = x240_module.run_audit(source_repo)
    baseline_summary = baseline.get("summary", {})
    baseline_reproduced = (
        baseline_summary.get("n_invalid_cases") == 12
        and baseline_summary.get("n_honest_controls") == 4
        and baseline_summary.get("n_x154_false_accept") == 11
        and baseline_summary.get("n_x240_invalid_reject") == 12
        and baseline_summary.get("n_x240_honest_accept") == 4
        and baseline_summary.get("thresholds_passed") is True
    )

    with tempfile.TemporaryDirectory(prefix="x244_fixture_") as temporary:
        fixture = Path(temporary) / "repo"
        fixture.mkdir()
        fixture_meta = x154_module._materialize_fixture(source_repo, PINNED_X127_COMMIT, fixture)
        x127 = _load_module("_x244_x127_reviewed", fixture / X127_TOOL)
        base_manifest = x154_module._load_json(fixture / X62_MANIFEST)
        base_report = x154_module._load_json_strict(fixture / X07_REPORT)

        invalid_results: list[dict[str, Any]] = []
        for case in INVALID_CASES:
            x240_result, x240_meta = _evaluate_invalid(
                fixture, x154_module, x240_module, x127, base_manifest, base_report, case, "x240"
            )
            x244_result, x244_meta = _evaluate_invalid(
                fixture, x154_module, x240_module, x127, base_manifest, base_report, case, "x244"
            )
            invalid_results.append(
                {
                    **case,
                    "expected_valid": False,
                    "x240": x240_result,
                    "x244": x244_result,
                    "x240_false_accept": bool(x240_result["ok"]),
                    "x244_false_accept": bool(x244_result["ok"]),
                    "x244_crashed": bool(x244_meta["crashed"]),
                    "metadata": {"x240": x240_meta, "x244": x244_meta},
                }
            )

        honest_results: list[dict[str, Any]] = []
        for case in HONEST_CASES:
            x240_result, x240_meta = _evaluate_honest(
                fixture, x154_module, x240_module, x127, base_manifest, base_report, case, "x240"
            )
            x244_result, x244_meta = _evaluate_honest(
                fixture, x154_module, x240_module, x127, base_manifest, base_report, case, "x244"
            )
            honest_results.append(
                {
                    **case,
                    "expected_valid": True,
                    "x240": x240_result,
                    "x244": x244_result,
                    "x240_false_reject": bool(not x240_result["ok"]),
                    "x244_false_reject": bool(not x244_result["ok"]),
                    "crashes": int(x240_meta["crashed"]) + int(x244_meta["crashed"]),
                }
            )

    n_x240_false_accept = sum(item["x240_false_accept"] for item in invalid_results)
    n_x244_invalid_reject = sum(not item["x244"]["ok"] for item in invalid_results)
    n_x244_honest_accept = sum(item["x244"]["ok"] for item in honest_results)
    n_x240_honest_accept = sum(item["x240"]["ok"] for item in honest_results)
    n_crashes = sum(int(item["x244_crashed"]) for item in invalid_results) + sum(
        int(item["crashes"]) for item in honest_results
    )
    thresholds_passed = (
        x240_hash_matches
        and baseline_reproduced
        and len(invalid_results) == 12
        and len(honest_results) == 4
        and n_x240_false_accept == 12
        and n_x244_invalid_reject == 12
        and n_x244_honest_accept == 4
        and n_x240_honest_accept == 4
        and n_crashes == 0
    )
    return {
        "schema": SCHEMA,
        "generated_utc": _utc(),
        "reviewed_commit": PINNED_X240_COMMIT,
        "reviewed_artifacts": reviewed_hashes,
        "fixture": fixture_meta,
        "scope": {
            "n_invalid_cases": len(invalid_results),
            "n_honest_controls": len(honest_results),
            "solver_steps": 0,
            "remote_jobs": 0,
            "gpu_jobs": 0,
            "physical_validation": False,
            "ct_normalization": "not_applicable_no_force_or_resistance_result",
            "threat_model": "Persistent regular-file tool substitution or mutation during/after X154 validation in a temporary archive; transient mutate-and-restore races are excluded.",
        },
        "x240_baseline": {"summary": baseline_summary, "reproduced": baseline_reproduced},
        "thresholds": {
            "required_invalid_cases": 12,
            "required_honest_controls": 4,
            "required_x240_false_accept": 12,
            "required_x244_invalid_reject": 12,
            "required_x244_honest_accept": 4,
            "required_crashes": 0,
            "x240_hash_must_match": True,
        },
        "results": invalid_results + honest_results,
        "summary": {
            "n_invalid_cases": len(invalid_results),
            "n_honest_controls": len(honest_results),
            "n_x240_false_accept": n_x240_false_accept,
            "n_x244_invalid_reject": n_x244_invalid_reject,
            "n_x244_honest_accept": n_x244_honest_accept,
            "n_x240_honest_accept": n_x240_honest_accept,
            "n_crashes": n_crashes,
            "baseline_x240_reproduced": baseline_reproduced,
            "x240_hash_matches": x240_hash_matches,
            "thresholds_passed": thresholds_passed,
            "target_gate_pass": n_x240_false_accept == 0 and n_crashes == 0,
        },
        "resource": {
            "wall_s": time.monotonic() - started,
            "remote_node_hours": 0.0,
            "gpu_jobs": 0,
            "solver_steps": 0,
        },
        "limitations": [
            "The audit and strict reference share one executor and working-tree context; independent review remains pending.",
            "The strict reference detects persistent drift; an adversary that mutates and restores every byte and inode before the post-check is outside the demonstrated threat model.",
            "The explicit timestamp expectation must still originate from a trusted caller.",
            "A coordinated rewrite of all pinned tools and the X244 trust anchor remains outside the threat model.",
            "No solver, resistance, stationarity, grid-convergence, hardware-ranking, or C_T accuracy claim is made.",
        ],
    }


def render_markdown(payload: dict[str, Any]) -> str:
    summary = payload["summary"]
    lines = [
        "# X244 — TOCTOU and executable-tool content audit of X240",
        "",
        "## 1 Case and contract",
        "",
        "X240 rejects symbolic links, hard links, and non-regular files before calling X154. The reviewed contract is stronger: the bytes and file identities used by X154 must be the bytes and identities that were checked, and executable tools must not be substitutable by ordinary regular files.",
        "",
        "## 2 Method",
        "",
        "The X240 baseline is replayed on pinned X127/X62/X07 artifacts. Twelve invalid cases then cover regular-file tool substitution, mutation during X154 validation, and mutation after X154 returns. X244 reads every required file through no-follow directory descriptors, requires `nlink == 1`, pins X127/X62/X07 SHA-256 values, verifies manifest hashes, calls X240, and compares post-check byte and identity snapshots. Four honest controls cover own-Git, no-Git, nested no-Git, and canonical UTC `Z` behavior.",
        "",
        "## 3 Results",
        "",
        f"- X240 baseline reproduced: **{summary['baseline_x240_reproduced']}**; reviewed X240 hash matched: **{summary['x240_hash_matches']}**.",
        f"- X240 false accepts: **{summary['n_x240_false_accept']}/12**.",
        f"- X244 invalid rejections: **{summary['n_x244_invalid_reject']}/12**; honest accepts: **{summary['n_x244_honest_accept']}/4**; crashes: **{summary['n_crashes']}**.",
        f"- Audit thresholds passed: **{summary['thresholds_passed']}**; target gate pass: **{summary['target_gate_pass']}**.",
        "",
        "| case | category | X240 ok | X244 ok | first X244 evidence |",
        "|---|---|---:|---:|---|",
    ]
    for item in payload["results"]:
        first = (item["x244"].get("errors") or ["—"])[0]
        lines.append(
            f"| {item['id']} | {item['category']} | {item['x240']['ok']} | {item['x244']['ok']} | {first} |"
        )
    lines.extend(
        [
            "",
            "## 4 Severity-ranked findings",
            "",
            "- **F1 critical — regular-file executable-tool substitution.** X240 checks link type but not tool content. A regular X127 module returning `ok=true`, or a regular X62 module that bypasses checks and substitutes X07, is accepted.",
            "- **F2 high — check/use gap inside X154.** A regular X62 module can rewrite the report, manifest, or X07 tool after X240's pre-check and after X154 has loaded some objects; X154 can return success while the final archive differs from the validated bytes.",
            "- **F3 high — post-validation persistence drift.** X240 returns success after its core gate has returned, so a wrapper or concurrent writer can persistently change report, manifest, Markdown, or file-link identity without detection.",
            "- **F4 medium — manifest hashes are not a snapshot contract.** X154 verifies hashes at one point in time, but X240 does not prove that the final archived bytes and identities still match that verification.",
            "",
            "## 5 Error criterion",
            "",
            "No C_T experimental baseline is used, so the question 'is the error <3%' is not applicable. The audit criteria are exact X240 baseline reproduction, 12/12 X240 false accepts, 12/12 X244 invalid rejections, 4/4 honest accepts, and zero crashes.",
            "",
            "## 6 Checks performed and not run",
            "",
            "- Performed: pinned-artifact source review; X240 baseline replay; twelve regular-file/TOCTOU cases; four honest controls; no-follow single-link file-descriptor snapshots; executable-tool SHA-256 pinning; manifest hash verification; pre/post byte and identity comparison.",
            "- Not run: full repository suite, second executor/model, solver steps, remote jobs, GPU, C_T, stationarity, grid convergence, permissions, transient mutate-and-restore races, retries, and rollback.",
            "",
            "## 7 Independence and overstated claims",
            "",
            "- The audit and reference implementation share one executor and working-tree context; independent review remains pending.",
            "- The twelve cases demonstrate the tested persistent false accepts; they do not prove complete coverage of all filesystem or supply-chain attacks.",
            "- X244 detects persistent drift. It does not claim to detect an adversary that restores every byte and inode before the post-check.",
            "- This is a static evidence-gate audit; no solver field cloud or physical comparison curve exists.",
            "",
            "## 8 Reproduction and disposition",
            "",
            "```bash",
            "python3 tools/suboff_accuracy/x244_x240_toctou_audit.py audit",
            "python3 tools/suboff_accuracy/x244_x240_toctou_audit.py check",
            "PYTHONPATH=$PWD pytest -q tools/suboff_accuracy/x244_test_x240_toctou_audit.py",
            "```",
            "",
            "X240 as a complete check/use boundary gate: **request changes**. X244 strict reference and evidence: **pending independent review**.",
        ]
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    for name in ("audit", "check"):
        subparser = subparsers.add_parser(name)
        subparser.add_argument("--source-repo", type=Path, default=ROOT)
        if name == "audit":
            subparser.add_argument("--output", type=Path)
            subparser.add_argument("--markdown", type=Path)
    args = parser.parse_args(argv)

    payload = run_audit(args.source_repo)
    if args.command == "check":
        print(_dump_json(payload["summary"]), end="")
        return 1 if not payload["summary"]["thresholds_passed"] else 0

    output = args.output or args.source_repo / AUDIT_JSON
    markdown = args.markdown or args.source_repo / AUDIT_MARKDOWN
    output.parent.mkdir(parents=True, exist_ok=True)
    markdown.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(_dump_json(payload), encoding="utf-8")
    markdown.write_text(render_markdown(payload), encoding="utf-8")
    print(
        "X244 audit: "
        f"X240 false-accept={payload['summary']['n_x240_false_accept']}/12, "
        f"X244 invalid-reject={payload['summary']['n_x244_invalid_reject']}/12, "
        f"honest-accept={payload['summary']['n_x244_honest_accept']}/4, "
        f"pass={payload['summary']['thresholds_passed']}"
    )
    return 0 if payload["summary"]["thresholds_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
