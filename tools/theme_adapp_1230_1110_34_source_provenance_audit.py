"""Adversarial source-provenance audit for the SUBOFF sensitivity evidence gate.

The audit materialises the real T09 evidence payload in isolated synthetic git
repositories.  It changes only source/archive filesystem semantics; no solver
field is mocked and no numerical result is recomputed here.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT / "src", ROOT):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from tools import theme_adapp_1230_0722_12_sensitivity_audit as legacy  # noqa: E402
from tools import theme_adapp_1230_0834_53_sensitivity_gate as gate  # noqa: E402

SCHEMA = "tensorlbm.adapp.source-provenance-audit.v1"
DEFAULT_EVIDENCE = ROOT / "docs/theme-adapp-1230-0722-12/theme_adapp_1230_0722_12_results.json"
MUTATIONS = (
    "source_symlink_escape",
    "source_symlink_internal",
    "source_symlink_chain",
    "regular_commit_worktree_symlink_escape",
    "regular_commit_worktree_symlink_internal",
    "source_commit_unbound",
    "source_hash_mismatch",
    "source_missing_worktree",
    "archive_symlink_escape",
    "archive_duplicate_keys",
    "archive_numeric_string",
    "archive_path_traversal",
)
CONTROLS = (
    "canonical_regular",
    "executable_source",
    "archive_internal_symlink",
    "source_hardlink_internal",
)
VULNERABLE_NAMES = frozenset(MUTATIONS[:5])


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def _git(repo: Path, *args: str) -> bytes:
    completed = subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        check=False,
    )
    if completed.returncode != 0:
        raise RuntimeError(f"git {args[0]} failed with rc={completed.returncode}")
    return completed.stdout


def _commit(repo: Path, message: str) -> str:
    _git(repo, "add", ".")
    _git(
        repo,
        "-c",
        "user.name=Audit",
        "-c",
        "user.email=audit@example.invalid",
        "commit",
        "-qm",
        message,
    )
    return _git(repo, "rev-parse", "HEAD").decode("ascii").strip()


def _git_mode(repo: Path, commit: str, relative_path: str) -> str | None:
    completed = subprocess.run(
        ["git", "-C", str(repo), "ls-tree", "-z", commit, "--", relative_path],
        capture_output=True,
        check=False,
    )
    if completed.returncode != 0 or not completed.stdout:
        return None
    entry = completed.stdout.split(b"\0", 1)[0]
    try:
        return entry.split(b" ", 1)[0].decode("ascii")
    except (IndexError, UnicodeDecodeError):
        return None


def _symlink_components(relative_path: str, root: Path) -> list[str]:
    current = root
    found: list[str] = []
    parts = Path(relative_path).parts
    for index, part in enumerate(parts):
        current = current / part
        if current.is_symlink():
            found.append(str(Path(*parts[: index + 1])))
    return found


def _copy_file(root: Path, relative_path: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(root / relative_path, destination)


def _archive_payload(evidence: dict[str, Any]) -> dict[str, Any]:
    return json.loads(json.dumps(evidence["archive"]["ad_grads"]))


def _write_archive_variant(
    repo: Path,
    evidence: dict[str, Any],
    variant: str,
    outside: Path,
) -> None:
    archive_rel = evidence["archive"]["path"]
    archive = repo / archive_rel
    if variant == "archive_internal_symlink":
        real = archive.with_name(archive.name + ".real")
        archive.rename(real)
        archive.symlink_to(real.name)
        return
    if variant == "archive_symlink_escape":
        target = os.path.relpath(outside, archive.parent)
        archive.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(archive, outside)
        archive.unlink()
        archive.symlink_to(target)
        return
    if variant == "archive_duplicate_keys":
        values = _archive_payload(evidence)
        first = json.dumps(values, separators=(",", ":"))
        archive.write_text('{"ad_grads":' + first + ',"ad_grads":' + first + "}\n", encoding="utf-8")
    elif variant == "archive_numeric_string":
        payload = json.loads(archive.read_text(encoding="utf-8"))
        payload["ad_grads"]["r_over_l"] = str(payload["ad_grads"]["r_over_l"])
        archive.write_text(json.dumps(payload), encoding="utf-8")
    elif variant == "archive_path_traversal":
        outside.write_bytes(archive.read_bytes())
        evidence["archive"]["path"] = os.path.relpath(outside, repo)
    else:
        raise ValueError(variant)
    evidence["archive"]["sha256"] = _sha256_file(
        outside if variant == "archive_path_traversal" else archive
    )


def _build_repo(
    base: Path,
    source_evidence: dict[str, Any],
    variant: str,
) -> tuple[Path, str, dict[str, Any]]:
    repo = base / "repo"
    repo.mkdir(parents=True)
    evidence = copy.deepcopy(source_evidence)
    source_rel = legacy.SOURCE_FILES[0]
    source = repo / source_rel
    outside = base / "outside-source.bin"

    for relative_path in legacy.SOURCE_FILES:
        _copy_file(ROOT, relative_path, repo / relative_path)
    _copy_file(ROOT, evidence["archive"]["path"], repo / evidence["archive"]["path"])

    if variant == "executable_source":
        source.chmod(0o755)
    elif variant == "source_symlink_escape":
        target = os.path.relpath(outside, source.parent)
        outside.write_bytes(target.encode("utf-8"))
        source.unlink()
        source.symlink_to(target)
    elif variant == "source_symlink_internal":
        target = source.parent / "alias-source.txt"
        target.write_bytes(b"alias-source.txt")
        source.unlink()
        source.symlink_to(target.name)
    elif variant == "source_symlink_chain":
        outside.write_bytes(b"link1")
        link1 = source.parent / "link1"
        link1.symlink_to(os.path.relpath(outside, link1.parent))
        source.unlink()
        source.symlink_to("link1")

    _git(repo, "init", "-q")
    commit = _commit(repo, "source snapshot")
    evidence["source_commit"] = commit
    evidence["source_files"] = {
        relative_path: _sha256_file(repo / relative_path)
        for relative_path in legacy.SOURCE_FILES
    }

    if variant == "regular_commit_worktree_symlink_escape":
        original = source.read_bytes()
        outside.write_bytes(original)
        source.unlink()
        source.symlink_to(os.path.relpath(outside, source.parent))
    elif variant == "regular_commit_worktree_symlink_internal":
        original = source.read_bytes()
        alias = source.parent / "alias-source.txt"
        alias.write_bytes(original)
        source.unlink()
        source.symlink_to(alias.name)
    elif variant == "source_hardlink_internal":
        original = source.read_bytes()
        alias = source.parent / "hardlink-source.txt"
        alias.write_bytes(original)
        source.unlink()
        os.link(alias, source)
    elif variant == "source_commit_unbound":
        evidence["source_commit"] = "0" * 40
    elif variant == "source_hash_mismatch":
        evidence["source_files"][source_rel] = "0" * 64
    elif variant == "source_missing_worktree":
        source.unlink()
    elif variant in {
        "archive_symlink_escape",
        "archive_duplicate_keys",
        "archive_numeric_string",
        "archive_path_traversal",
        "archive_internal_symlink",
    }:
        _write_archive_variant(repo, evidence, variant, outside)

    return repo, commit, evidence


def _evaluate_variant(
    source_evidence: dict[str, Any], variant: str
) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="source-provenance-") as temporary:
        repo, commit, evidence = _build_repo(Path(temporary), source_evidence, variant)
        failures = gate.strict_acceptance_failures(evidence, root=repo)
        source_rel = legacy.SOURCE_FILES[0]
        return {
            "name": variant,
            "accepts": not failures,
            "failure_count": len(failures),
            "first_failures": failures[:4],
            "source_git_mode": _git_mode(repo, commit, source_rel),
            "source_symlink_components": _symlink_components(source_rel, repo),
        }


def run_audit(evidence_path: Path = DEFAULT_EVIDENCE) -> dict[str, Any]:
    evidence = json.loads(evidence_path.read_text(encoding="utf-8"))
    mutation_rows = [_evaluate_variant(evidence, name) for name in MUTATIONS]
    control_rows = [_evaluate_variant(evidence, name) for name in CONTROLS]
    mutation_accept_count = sum(row["accepts"] for row in mutation_rows)
    mutation_reject_count = len(mutation_rows) - mutation_accept_count
    control_accept_count = sum(row["accepts"] for row in control_rows)
    return {
        "schema": SCHEMA,
        "created_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "gate_source_sha256": _sha256_file(Path(gate.__file__)),
        "input_evidence_sha256": _sha256_file(evidence_path),
        "contract": {
            "mutation_count": len(MUTATIONS),
            "control_count": len(CONTROLS),
            "vulnerable_min_false_accepts": 4,
            "fixed_required_rejects": len(MUTATIONS),
            "fixed_required_control_accepts": len(CONTROLS),
        },
        "mutation_count": len(mutation_rows),
        "mutation_accept_count": mutation_accept_count,
        "mutation_reject_count": mutation_reject_count,
        "control_count": len(control_rows),
        "control_accept_count": control_accept_count,
        "vulnerable_false_accept_names": [
            row["name"] for row in mutation_rows if row["accepts"]
        ],
        "mutations": mutation_rows,
        "controls": control_rows,
        "limitations": [
            "The audit changes filesystem and git metadata semantics only; it does not rerun the solver.",
            "It cannot detect coherent fabrication of every raw numerical value.",
            "It does not establish SUBOFF engineering accuracy or replace independent verification.",
        ],
    }


def fixed_contract_failures(result: Any) -> list[str]:
    if not isinstance(result, dict):
        return ["root: expected an object"]
    failures: list[str] = []
    if result.get("schema") != SCHEMA:
        failures.append("schema: unsupported value")
    if result.get("mutation_count") != len(MUTATIONS):
        failures.append("mutation_count: incorrect")
    if result.get("mutation_reject_count") != len(MUTATIONS):
        failures.append("mutation_reject_count: incorrect")
    if result.get("control_count") != len(CONTROLS):
        failures.append("control_count: incorrect")
    if result.get("control_accept_count") != len(CONTROLS):
        failures.append("control_accept_count: incorrect")
    mutations = result.get("mutations")
    if not isinstance(mutations, list) or [row.get("name") for row in mutations if isinstance(row, dict)] != list(MUTATIONS):
        failures.append("mutations: names or order differ from the predeclared contract")
    else:
        mutation_accepts = sum(row.get("accepts") is True for row in mutations)
        if result.get("mutation_accept_count") != mutation_accepts:
            failures.append("mutation_accept_count: does not match mutation rows")
        if result.get("mutation_reject_count") != len(mutations) - mutation_accepts:
            failures.append("mutation_reject_count: does not match mutation rows")
        if any(row.get("accepts") is not False for row in mutations):
            failures.append("mutations: at least one predeclared mutation is accepted")
        expected_false_accepts = [
            row.get("name") for row in mutations if row.get("accepts") is True
        ]
        if result.get("vulnerable_false_accept_names") != expected_false_accepts:
            failures.append("vulnerable_false_accept_names: does not match mutation rows")
    controls = result.get("controls")
    if not isinstance(controls, list) or [row.get("name") for row in controls if isinstance(row, dict)] != list(CONTROLS):
        failures.append("controls: names or order differ from the predeclared contract")
    else:
        control_accepts = sum(row.get("accepts") is True for row in controls)
        if result.get("control_accept_count") != control_accepts:
            failures.append("control_accept_count: does not match control rows")
        if any(row.get("accepts") is not True for row in controls):
            failures.append("controls: at least one legal control is rejected")
    return failures


def render_markdown(result: dict[str, Any]) -> str:
    lines = [
        "# Source-provenance adversarial audit",
        "",
        f"- mutations: {result['mutation_count']}",
        f"- mutation accepts: {result['mutation_accept_count']}",
        f"- mutation rejects: {result['mutation_reject_count']}",
        f"- legal-control accepts: {result['control_accept_count']}/{result['control_count']}",
        "",
        "| mutation | accepts | failures | git mode | symlink components | first failure |",
        "|---|---:|---:|---:|---|---|",
    ]
    for row in result["mutations"]:
        first = (row["first_failures"] or [""])[0].replace("|", "\\|")
        lines.append(
            f"| {row['name']} | {row['accepts']} | {row['failure_count']} | "
            f"{row['source_git_mode']} | {row['source_symlink_components']} | {first} |"
        )
    lines.extend(
        [
            "",
            "| legal control | accepts | failures |",
            "|---|---:|---:|",
        ]
    )
    for row in result["controls"]:
        lines.append(f"| {row['name']} | {row['accepts']} | {row['failure_count']} |")
    lines.extend(
        [
            "",
            "The five source-symlink mutations are the predeclared vulnerability class. "
            "The remaining mutations are rejection controls for adjacent provenance failures.",
            "",
            "This audit protects evidence provenance only. It does not rerun the solver, detect coherent "
            "fabrication of every raw value, or establish engineering accuracy.",
            "",
        ]
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--evidence", type=Path, default=DEFAULT_EVIDENCE)
    parser.add_argument("--expect", choices=("vulnerable", "fixed"))
    parser.add_argument("--check", type=Path, help="check a fixed-contract audit result")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--markdown", type=Path)
    args = parser.parse_args(argv)
    if args.check is not None:
        result = json.loads(args.check.read_text(encoding="utf-8"))
        failures = fixed_contract_failures(result)
        print(json.dumps({"ok": not failures, "failures": failures}, indent=2))
        return 0 if not failures else 1
    if args.expect is None:
        parser.error("choose --expect or --check")
    result = run_audit(args.evidence)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    if args.markdown is not None:
        args.markdown.parent.mkdir(parents=True, exist_ok=True)
        args.markdown.write_text(render_markdown(result), encoding="utf-8")
    summary = {
        "mutation_accept_count": result["mutation_accept_count"],
        "mutation_reject_count": result["mutation_reject_count"],
        "control_accept_count": result["control_accept_count"],
        "vulnerable_false_accept_names": result["vulnerable_false_accept_names"],
    }
    print(json.dumps(summary, indent=2))
    if args.expect == "vulnerable":
        return (
            0
            if result["mutation_accept_count"] >= 4
            and result["control_accept_count"] == len(CONTROLS)
            else 1
        )
    return 0 if not fixed_contract_failures(result) else 1


if __name__ == "__main__":
    raise SystemExit(main())
