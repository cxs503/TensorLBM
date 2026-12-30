#!/usr/bin/env python3
"""Predeclared adversarial audit for the strict T14 receipt gate."""

from __future__ import annotations

import argparse
import copy
import datetime as dt
import hashlib
import importlib.util
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

SCHEMA = "siteadapt-t14-strict-receipt-audit/1"
TASK_KEY = "theme-siteadapt-1230-2130-92"
ROOT = Path(__file__).resolve().parents[1]
BASE_TOOL = ROOT / "tools" / "theme-siteadapt-1229-1820-70_retest_gate.py"
GATE_TOOL = ROOT / "tools" / "theme-siteadapt-1230-2130-92_t14_receipt_gate.py"
RECEIPT = ROOT / "docs/evidence/theme-siteadapt-1229-1820-70/lbm_smoke/receipt.json"
RECEIPT_DIR = RECEIPT.parent


def _load(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path.name}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


BASE = _load("t14_receipt_audit_base", BASE_TOOL)
GATE = _load("t14_receipt_audit_gate", GATE_TOOL)


def _sha256(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _float_rc(receipt: dict[str, Any], root: Path) -> None:
    receipt["rc"] = 0.0


def _float_affinity(receipt: dict[str, Any], root: Path) -> None:
    receipt["affinity_cpus"] = float(receipt["affinity_cpus"])


def _float_mem_total(receipt: dict[str, Any], root: Path) -> None:
    receipt["mem_total_kb"] = float(receipt["mem_total_kb"])


def _naive_utc(receipt: dict[str, Any], root: Path) -> None:
    for field in ("started_utc", "finished_utc"):
        receipt[field] = str(receipt[field]).removesuffix("Z")


def _non_utc_offset(receipt: dict[str, Any], root: Path) -> None:
    for field in ("started_utc", "finished_utc"):
        parsed = dt.datetime.fromisoformat(str(receipt[field]).replace("Z", "+00:00"))
        shifted = parsed + dt.timedelta(hours=1)
        receipt[field] = shifted.isoformat(timespec="milliseconds").replace("+00:00", "+01:00")


def _float_stream_bytes(receipt: dict[str, Any], root: Path) -> None:
    receipt["stdout"]["bytes"] = float(receipt["stdout"]["bytes"])


def _extra_root_key(receipt: dict[str, Any], root: Path) -> None:
    receipt["unexpected_receipt_field"] = "ignored-by-base"


def _extra_stream_key(receipt: dict[str, Any], root: Path) -> None:
    receipt["stdout"]["unexpected_stream_field"] = "ignored-by-base"


def _mem_gb_mismatch(receipt: dict[str, Any], root: Path) -> None:
    receipt["mem_total_gb_decimal"] = float(receipt["mem_total_gb_decimal"]) + 1.0


def _symlink_stdout(receipt: dict[str, Any], root: Path) -> None:
    source = root / "stdout.txt"
    target = root / "outside_stdout.txt"
    shutil.copyfile(source, target)
    source.unlink()
    source.symlink_to(target)


def _hardlink_stdout(receipt: dict[str, Any], root: Path) -> None:
    source = root / "stdout.txt"
    os.link(source, root / "outside_stdout.txt")


def _shared_stream_file(receipt: dict[str, Any], root: Path) -> None:
    receipt["stderr"] = copy.deepcopy(receipt["stdout"])


MUTATIONS: list[dict[str, Any]] = [
    {"name": "float_rc", "severity": "HIGH", "expected_code": "rc_type", "apply": _float_rc},
    {"name": "float_affinity", "severity": "HIGH", "expected_code": "affinity_cpus_type", "apply": _float_affinity},
    {"name": "float_mem_total", "severity": "HIGH", "expected_code": "mem_total_kb_type", "apply": _float_mem_total},
    {"name": "naive_utc", "severity": "HIGH", "expected_code": "non_utc_timestamp", "apply": _naive_utc},
    {"name": "non_utc_offset", "severity": "HIGH", "expected_code": "non_utc_timestamp", "apply": _non_utc_offset},
    {"name": "float_stream_bytes", "severity": "MEDIUM", "expected_code": "stream_bytes_type", "apply": _float_stream_bytes},
    {"name": "extra_root_key", "severity": "MEDIUM", "expected_code": "unknown_root_field", "apply": _extra_root_key},
    {"name": "extra_stream_key", "severity": "MEDIUM", "expected_code": "unknown_stream_field", "apply": _extra_stream_key},
    {"name": "mem_gb_mismatch", "severity": "HIGH", "expected_code": "mem_total_gb_mismatch", "apply": _mem_gb_mismatch},
    {"name": "symlink_stdout", "severity": "HIGH", "expected_code": "stream_symlink", "apply": _symlink_stdout},
    {"name": "hardlink_stdout", "severity": "HIGH", "expected_code": "stream_hardlinked", "apply": _hardlink_stdout},
    {"name": "shared_stream_file", "severity": "MEDIUM", "expected_code": "stream_files_not_distinct", "apply": _shared_stream_file},
]


def _canonical_receipt() -> dict[str, Any]:
    return json.loads(RECEIPT.read_text(encoding="utf-8"))


def _copy_receipt(root: Path) -> dict[str, Any]:
    receipt = _canonical_receipt()
    for name in ("stdout.txt", "stderr.txt"):
        shutil.copyfile(RECEIPT_DIR / name, root / name)
    return receipt


def _outcome(module: Any, receipt: dict[str, Any], receipt_dir: Path | None) -> dict[str, Any]:
    try:
        result = module.validate_receipt(receipt, receipt_dir)
    except Exception as exc:  # noqa: BLE001 - a crash is an audit outcome, never a pass
        return {
            "outcome": "crash",
            "passed": False,
            "error_codes": [],
            "exception_type": type(exc).__name__,
        }
    errors = sorted(
        {
            finding["code"]
            for finding in result.get("findings", [])
            if finding.get("severity") == "ERROR"
        }
    )
    return {
        "outcome": "accepted" if result.get("passed", False) else "rejected",
        "passed": bool(result.get("passed", False)),
        "error_codes": errors,
    }


def _run_case(spec: dict[str, Any]) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="t14_receipt_audit_") as temporary:
        root = Path(temporary)
        receipt = _copy_receipt(root)
        spec["apply"](receipt, root)
        return {
            "name": spec["name"],
            "severity": spec["severity"],
            "expected_code": spec["expected_code"],
            "baseline": _outcome(BASE, receipt, root),
            "current": _outcome(GATE, receipt, root),
        }


def _controls() -> list[dict[str, Any]]:
    controls: list[dict[str, Any]] = []
    canonical = _canonical_receipt()
    controls.append({"name": "historical_receipt", **_outcome(GATE, canonical, RECEIPT_DIR)})

    with tempfile.TemporaryDirectory(prefix="t14_receipt_controls_") as temporary:
        root = Path(temporary)
        generated, rc = BASE.run_command(
            [sys.executable, "-c", "print('strict-receipt-control')"],
            root / "generated",
        )
        controls.append(
            {
                "name": "fresh_generated_receipt",
                "rc": rc,
                **_outcome(GATE, generated, root / "generated"),
            }
        )

        plus_zero = copy.deepcopy(canonical)
        for field in ("started_utc", "finished_utc"):
            plus_zero[field] = str(plus_zero[field]).replace("Z", "+00:00")
        controls.append({"name": "explicit_plus_zero_utc", **_outcome(GATE, plus_zero, RECEIPT_DIR)})

        controls.append({"name": "metadata_only", **_outcome(GATE, canonical, None)})

        legacy_cleanup = copy.deepcopy(canonical)
        legacy_cleanup["descendant_cleanup"] = {
            "subreaper_enabled": False,
            "remaining_new_children": None,
        }
        controls.append({"name": "disabled_subreaper_control", **_outcome(GATE, legacy_cleanup, RECEIPT_DIR)})

        empty = _copy_receipt(root)
        empty_hash = _sha256(b"")
        for stream, filename in (("stdout", "stdout.txt"), ("stderr", "stderr.txt")):
            (root / filename).write_bytes(b"")
            empty[stream] = {"file": filename, "bytes": 0, "sha256": empty_hash}
        controls.append({"name": "empty_stream_control", **_outcome(GATE, empty, root)})
    return controls


def run_audit() -> dict[str, Any]:
    canonical = _canonical_receipt()
    canonical_result = _outcome(GATE, canonical, RECEIPT_DIR)
    mutations = [_run_case(spec) for spec in MUTATIONS]
    controls = _controls()
    baseline_false_passes = sum(row["baseline"]["passed"] for row in mutations)
    current_rejected = sum(not row["current"]["passed"] for row in mutations)
    current_crashed = sum(row["current"]["outcome"] == "crash" for row in mutations)
    canonical_passed = int(canonical_result["passed"])
    controls_passed = sum(control["passed"] for control in controls)
    expected_codes_present = sum(spec["expected_code"] in row["current"]["error_codes"] for spec, row in zip(MUTATIONS, mutations))
    ok = (
        baseline_false_passes == len(MUTATIONS)
        and current_rejected == len(MUTATIONS)
        and current_crashed == 0
        and canonical_passed == 1
        and controls_passed == len(controls) == 6
        and expected_codes_present == len(MUTATIONS)
    )
    return {
        "schema": SCHEMA,
        "task_key": TASK_KEY,
        "decision": "replace the permissive receipt check with the strict receipt gate",
        "hypothesis": "the base receipt gate accepts all 12 predeclared type/UTC/schema/stream-boundary mutations",
        "thresholds": {
            "baseline_false_passes": 12,
            "strict_rejections": 12,
            "strict_crashes": 0,
            "historical_controls": 1,
            "legal_controls": 6,
            "expected_codes_present": 12,
        },
        "baseline_tool_sha256": _sha256(BASE_TOOL.read_bytes()),
        "strict_tool_sha256": _sha256(GATE_TOOL.read_bytes()),
        "canonical_receipt_sha256": _sha256(RECEIPT.read_bytes()),
        "canonical": canonical_result,
        "n_mutations": len(MUTATIONS),
        "baseline_false_passes": baseline_false_passes,
        "current_rejected": current_rejected,
        "current_crashed": current_crashed,
        "expected_codes_present": expected_codes_present,
        "canonical_passed": canonical_passed,
        "n_canonical": 1,
        "controls": controls,
        "controls_passed": controls_passed,
        "n_controls": len(controls),
        "mutations": mutations,
        "ok": ok,
        "independent_review": "pending",
    }


def _write_md(path: Path, report: dict[str, Any]) -> None:
    lines = [
        "# T14 strict receipt adversarial audit",
        "",
        f"- Baseline false passes: {report['baseline_false_passes']}/{report['n_mutations']}",
        f"- Strict rejections: {report['current_rejected']}/{report['n_mutations']}",
        f"- Strict crashes: {report['current_crashed']}",
        f"- Expected codes present: {report['expected_codes_present']}/{report['n_mutations']}",
        f"- Historical receipt accepted: {report['canonical_passed']}/{report['n_canonical']}",
        f"- Legal controls accepted: {report['controls_passed']}/{report['n_controls']}",
        "",
        "| mutation | severity | baseline | strict | expected code present |",
        "|---|---|---|---|---|",
    ]
    for spec, row in zip(MUTATIONS, report["mutations"]):
        lines.append(
            f"| {row['name']} | {row['severity']} | {row['baseline']['outcome']} | "
            f"{row['current']['outcome']} | {spec['expected_code'] in row['current']['error_codes']} |"
        )
    lines.extend(
        [
            "",
            "The baseline is the existing T14 receipt validator.  The strict gate is the new "
            "single-link no-follow receipt validator.  Crashes are counted separately and never as passes.",
            "",
            "Disposition: request changes to the permissive receipt path; independent review remains pending.",
            "",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    parser.add_argument("--md", required=True)
    args = parser.parse_args(argv)
    report = run_audit()
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + ".tmp")
    temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(output)
    _write_md(Path(args.md), report)
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
