"""Reproduce and verify strict-policy coverage for the tracked-artifact ratchet."""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import subprocess
import sys
import tempfile
import types
from pathlib import Path
from typing import Any, Callable

TASK_KEY = "theme-siteadapt-1230-1632-81"
SCHEMA_VERSION = 1
DEFAULT_BEFORE_REF = "72a5b55f0c66b0f77a47685d3d2dd6a6207a2405"
LEGACY_REL = "tools/theme-siteadapt-1230-0947-98_repo_hygiene_ratchet.py"
LEGACY_POLICY_REL = "tools/theme-siteadapt-1230-0947-98_repo_hygiene_ratchet_policy.json"
SNAPSHOT_REL = "tools/theme-siteadapt-1230-1632-81_snapshot_ratchet.py"
SNAPSHOT_POLICY_REL = "tools/theme-siteadapt-1230-1632-81_snapshot_policy.json"
GOVERNANCE_REL = "tools/check_repository_governance.sh"


def _git(root: Path, *args: str) -> bytes:
    result = subprocess.run(
        ["git", "-C", str(root), *args],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(result.stderr.decode("utf-8", "replace").strip())
    return result.stdout


def _load_from_source(source: bytes, name: str) -> types.ModuleType:
    module = types.ModuleType(name)
    module.__file__ = f"<{name}>"
    sys.modules[name] = module
    exec(compile(source, module.__file__, "exec"), module.__dict__)
    return module


def load_before(root: Path, ref: str) -> tuple[types.ModuleType, str]:
    source = _git(root, "show", f"{ref}:{LEGACY_REL}")
    return _load_from_source(source, "theme_siteadapt_1230_1632_81_before"), hashlib.sha256(source).hexdigest()


def load_after(root: Path) -> tuple[types.ModuleType, str]:
    source = (root / LEGACY_REL).read_bytes()
    return _load_from_source(source, "theme_siteadapt_1230_1632_81_after"), hashlib.sha256(source).hexdigest()


def load_snapshot(root: Path) -> tuple[types.ModuleType, str]:
    path = root / SNAPSHOT_REL
    source = path.read_bytes()
    spec = importlib.util.spec_from_file_location("theme_siteadapt_1230_1632_81_snapshot", path)
    if spec is None or spec.loader is None:  # pragma: no cover - installation guard
        raise RuntimeError("cannot load snapshot ratchet")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module, hashlib.sha256(source).hexdigest()


def _write(root: Path, relative: str, data: bytes) -> None:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def _init_repo(root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    _git(root, "init", "-q")
    _git(root, "config", "user.email", "ratchet@example.invalid")
    _git(root, "config", "user.name", "Policy Audit")
    _write(root, "src/mod.py", b"x = 1\n")
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "initial")


def _canonical_policy(root: Path) -> dict[str, Any]:
    return json.loads((root / LEGACY_POLICY_REL).read_text(encoding="utf-8"))


def _mutate_policy(name: str, policy: dict[str, Any]) -> dict[str, Any]:
    policy = copy.deepcopy(policy)
    if name == "extra_top_level":
        policy["extra"] = 1
    elif name == "wrong_task_key":
        policy["task_key"] = "wrong"
    elif name == "nonhex_sha256":
        policy["allowlist"][0]["sha256"] = "g" * 64
    elif name == "absolute_path":
        policy["allowlist"][0]["path"] = "/tmp/field.npz"
    elif name == "parent_path":
        policy["allowlist"][0]["path"] = "../field.npz"
    elif name == "backslash_path":
        policy["allowlist"][0]["path"] = "benchmarks\\field.npz"
    elif name == "duplicate_suffix":
        policy["heavy_suffixes"].append(".npz")
    elif name == "unsorted_allowlist":
        policy["allowlist"].reverse()
    elif name == "raised_max_bytes":
        policy["max_bytes"] = 20 * 1024 * 1024 * 2
    elif name == "removed_snapshot_name":
        policy["snapshot_dir_names"].remove("snapshots")
    elif name == "nonheavy_allowlist_path":
        policy["allowlist"][0]["path"] = "src/mod.py"
    elif name == "bool_schema_version":
        policy["schema_version"] = True
    elif name == "duplicate_allowlist_path":
        policy["allowlist"].insert(1, copy.deepcopy(policy["allowlist"][0]))
    else:  # pragma: no cover - table guard
        raise AssertionError(name)
    return policy


INVALID_CASES = (
    "extra_top_level",
    "wrong_task_key",
    "nonhex_sha256",
    "absolute_path",
    "parent_path",
    "backslash_path",
    "duplicate_suffix",
    "unsorted_allowlist",
    "raised_max_bytes",
    "removed_snapshot_name",
    "nonheavy_allowlist_path",
    "bool_schema_version",
    "duplicate_allowlist_path",
    "duplicate_json_key",
    "nonfinite_json_constant",
)

CONTROL_CASES = (
    "canonical",
    "compact",
    "stricter_cap",
    "empty_allowlist",
    "heavy_file",
    "snapshot_file",
)


def _policy_text(root: Path, name: str) -> str:
    canonical = _canonical_policy(root)
    if name == "duplicate_json_key":
        raw = json.dumps(canonical, indent=2, sort_keys=True)
        return raw.replace('"max_bytes": 20971520,', '"max_bytes": 1, "max_bytes": 20971520,', 1)
    if name == "nonfinite_json_constant":
        canonical["extra"] = float("nan")
        return json.dumps(canonical)
    if name in INVALID_CASES and name not in ("duplicate_json_key", "nonfinite_json_constant"):
        return json.dumps(_mutate_policy(name, canonical), indent=2, sort_keys=True)
    if name == "compact":
        return json.dumps(canonical, separators=(",", ":"))
    if name == "stricter_cap":
        canonical["max_bytes"] = 1024
    elif name == "empty_allowlist":
        canonical["allowlist"] = []
    elif name in ("heavy_file", "snapshot_file"):
        canonical["allowlist"] = [
            {
                "path": "benchmarks/case/field.npz" if name == "heavy_file" else "snapshots/state.json",
                "size_bytes": 3,
                "sha256": "a" * 64,
            }
        ]
    return json.dumps(canonical, indent=2, sort_keys=True)


def _load_result(module: types.ModuleType, path: Path) -> dict[str, Any]:
    try:
        module.load_policy(path)
        return {"accepted": True}
    except Exception as exc:
        return {"accepted": False, "error_type": type(exc).__name__, "error_message": str(exc)}


def _audit_result(module: types.ModuleType, root: Path, policy: dict[str, Any]) -> dict[str, Any]:
    try:
        report = module.audit_repository(root, policy)
        return {
            "all_pass": report["all_pass"],
            "counts": report["counts"],
            "findings": report["findings"],
        }
    except Exception as exc:
        return {
            "all_pass": False,
            "counts": {},
            "findings": [],
            "error_type": type(exc).__name__,
            "error_message": str(exc),
        }


def run(root: Path, before_ref: str = DEFAULT_BEFORE_REF) -> dict[str, Any]:
    before, before_hash = load_before(root, before_ref)
    after, after_hash = load_after(root)
    snapshot, snapshot_hash = load_snapshot(root)
    invalid_rows: list[dict[str, Any]] = []
    control_rows: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix="strict-policy-audit-") as temporary:
        base = Path(temporary)
        for name in INVALID_CASES:
            path = base / f"invalid-{name}.json"
            path.write_text(_policy_text(root, name), encoding="utf-8")
            before_result = _load_result(before, path)
            after_result = _load_result(after, path)
            invalid_rows.append(
                {
                    "name": name,
                    "before": before_result,
                    "after": after_result,
                    "before_false_accept": before_result["accepted"] is True,
                    "after_expected": after_result["accepted"] is False,
                }
            )
        for name in CONTROL_CASES:
            path = base / f"control-{name}.json"
            path.write_text(_policy_text(root, name), encoding="utf-8")
            before_result = _load_result(before, path)
            after_result = _load_result(after, path)
            control_rows.append(
                {
                    "name": name,
                    "before": before_result,
                    "after": after_result,
                    "after_expected": after_result["accepted"] is True,
                }
            )

        coverage_rows: list[dict[str, Any]] = []
        for suffix in (".ckpt", ".onnx", ".safetensors"):
            case = base / ("coverage" + suffix.replace(".", "-"))
            _init_repo(case)
            policy = before.build_policy(case, max_bytes=1024)
            _write(case, "models/export" + suffix, b"model")
            _git(case, "add", "models/export" + suffix)
            before_result = _audit_result(before, case, policy)
            after_result = _audit_result(after, case, policy)
            coverage_rows.append(
                {
                    "name": "model" + suffix,
                    "before": before_result,
                    "after": after_result,
                    "before_false_accept": before_result["all_pass"] is True,
                    "after_expected": (
                        after_result["all_pass"] is False
                        and "new_heavy_tracked"
                        in {finding["kind"] for finding in after_result["findings"]}
                    ),
                }
            )

        case = base / "coverage-singular-snapshot"
        _init_repo(case)
        legacy_policy = before.build_policy(case, max_bytes=1024)
        snapshot_policy = snapshot.build_policy(case, max_bytes=1024)
        _write(case, "snapshot/state.json", b"{}")
        _git(case, "add", "snapshot/state.json")
        before_result = _audit_result(before, case, legacy_policy)
        after_result = _audit_result(snapshot, case, snapshot_policy)
        coverage_rows.append(
            {
                "name": "singular-snapshot",
                "before": before_result,
                "after": after_result,
                "before_false_accept": before_result["all_pass"] is True,
                "after_expected": (
                    after_result["all_pass"] is False
                    and "snapshot_inventory_drift"
                    in {finding["kind"] for finding in after_result["findings"]}
                ),
            }
        )

    legacy_live = _audit_result(after, root, after.load_policy(root / LEGACY_POLICY_REL))
    snapshot_live = _audit_result(snapshot, root, snapshot.load_policy(root / SNAPSHOT_POLICY_REL))
    governance = (root / GOVERNANCE_REL).read_text(encoding="utf-8")
    ci_wired = all(
        token in governance
        for token in (
            "theme-siteadapt-1230-0947-98_repo_hygiene_ratchet.py",
            "theme-siteadapt-1230-0947-98_repo_hygiene_ratchet_policy.json",
            "theme-siteadapt-1230-1632-81_snapshot_ratchet.py",
            "theme-siteadapt-1230-1632-81_snapshot_policy.json",
        )
    )
    summary = {
        "invalid_cases": len(invalid_rows),
        "before_false_accepts": sum(row["before_false_accept"] for row in invalid_rows),
        "after_rejections": sum(row["after_expected"] for row in invalid_rows),
        "controls": len(control_rows),
        "after_control_accepts": sum(row["after_expected"] for row in control_rows),
        "coverage_probes": len(coverage_rows),
        "before_coverage_false_accepts": sum(row["before_false_accept"] for row in coverage_rows),
        "after_coverage_detections": sum(row["after_expected"] for row in coverage_rows),
        "legacy_live_findings": legacy_live["counts"].get("total_findings"),
        "snapshot_live_findings": snapshot_live["counts"].get("total_findings"),
        "ci_wired": ci_wired,
    }
    all_expectations = (
        summary["before_false_accepts"] >= 8
        and summary["after_rejections"] == len(INVALID_CASES)
        and summary["after_control_accepts"] == len(CONTROL_CASES)
        and summary["after_coverage_detections"] == len(coverage_rows)
        and summary["legacy_live_findings"] == 0
        and summary["snapshot_live_findings"] == 0
        and ci_wired
    )
    return {
        "schema_version": SCHEMA_VERSION,
        "task_key": TASK_KEY,
        "before_ref": before_ref,
        "before_tool": LEGACY_REL,
        "before_tool_sha256": before_hash,
        "after_tool": LEGACY_REL,
        "after_tool_sha256": after_hash,
        "snapshot_tool": SNAPSHOT_REL,
        "snapshot_tool_sha256": snapshot_hash,
        "invalid_cases": invalid_rows,
        "controls": control_rows,
        "coverage_probes": coverage_rows,
        "live": {"legacy": legacy_live, "singular_snapshot": snapshot_live},
        "summary": summary,
        "all_expectations": all_expectations,
    }


def check(path: Path, root: Path, before_ref: str = DEFAULT_BEFORE_REF) -> list[str]:
    evidence = json.loads(path.read_text(encoding="utf-8"))
    errors: list[str] = []
    if evidence.get("schema_version") != SCHEMA_VERSION:
        errors.append("schema_version mismatch")
    if evidence.get("task_key") != TASK_KEY:
        errors.append("task_key mismatch")
    if evidence.get("before_ref") != before_ref:
        errors.append("before_ref mismatch")
    _, before_hash = load_before(root, before_ref)
    _, after_hash = load_after(root)
    _, snapshot_hash = load_snapshot(root)
    if evidence.get("before_tool_sha256") != before_hash:
        errors.append("before tool hash mismatch")
    if evidence.get("after_tool_sha256") != after_hash:
        errors.append("after tool hash mismatch")
    if evidence.get("snapshot_tool_sha256") != snapshot_hash:
        errors.append("snapshot tool hash mismatch")
    try:
        rerun = run(root, before_ref)
    except Exception as exc:
        return errors + [f"rerun failed: {type(exc).__name__}: {exc}"]
    if evidence != rerun:
        errors.append("evidence does not match a fresh rerun")
    if rerun.get("all_expectations") is not True:
        errors.append("one or more predeclared expectations failed")
    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--before-ref", default=DEFAULT_BEFORE_REF)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--verdict", type=Path)
    parser.add_argument("--check", type=Path)
    args = parser.parse_args(argv)
    root = args.root.resolve()
    if args.check is not None:
        errors = check(args.check, root, args.before_ref)
        if errors:
            for error in errors:
                print(error, file=sys.stderr)
            return 1
        print("strict policy evidence: PASS")
        return 0
    evidence = run(root, args.before_ref)
    text = json.dumps(evidence, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    else:
        print(text, end="")
    verdict = {
        "schema_version": SCHEMA_VERSION,
        "task_key": TASK_KEY,
        "status": "PASS" if evidence["all_expectations"] else "FAIL",
        "summary": evidence["summary"],
        "independent_review": "pending",
    }
    if args.verdict is not None:
        args.verdict.parent.mkdir(parents=True, exist_ok=True)
        args.verdict.write_text(json.dumps(verdict, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(evidence["summary"], sort_keys=True))
    return 0 if evidence["all_expectations"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
