#!/usr/bin/env python3
"""Audit strict JSON evidence parsing against the pre-fix T14 tools.

The baseline modules are loaded from an exact Git ref; current modules are loaded
from the working tree. Duplicate keys and non-finite constants must be rejected,
malformed inputs must produce a failure report instead of crashing, and canonical
controls must remain accepted.
"""

from __future__ import annotations

import argparse
import contextlib
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import subprocess
import tempfile
import types
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
RETEST_REL = Path("tools/theme-siteadapt-1229-1820-70_retest_gate.py")
LEDGER_REL = Path("tools/theme-siteadapt-1230-0416-37_three_col_ledger.py")
METRICS_REL = Path("docs/evidence/hyb_scale_fastbatch/full_metrics.json")
RECEIPT_REL = Path("docs/evidence/theme-siteadapt-1229-1820-70/lbm_smoke/receipt.json")
DEFAULT_BASELINE_REF = "ea45115d9"


def _git(*args: str) -> str:
    return subprocess.run(
        ["git", *args],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _load_source(source: str, rel: Path, name: str) -> types.ModuleType:
    module = types.ModuleType(name)
    module.__file__ = str(ROOT / rel)
    exec(compile(source, str(ROOT / rel), "exec"), module.__dict__)
    return module


def _load_baseline(ref: str, rel: Path, name: str) -> types.ModuleType:
    return _load_source(_git("show", f"{ref}:{rel.as_posix()}"), rel, name)


def _load_current(rel: Path, name: str) -> types.ModuleType:
    return _load_source((ROOT / rel).read_text(encoding="utf-8"), rel, name)


def _duplicate_key(text: str, key: str) -> str:
    needle = f'"{key}":'
    position = text.index(needle) + len(needle)
    return text[:position] + f' null, "{key}":' + text[position:]


def _with_extra_constant(text: str, constant: str) -> str:
    return text.replace("{", '{\n  "extra": ' + constant + ",", 1)


def _truncate(text: str) -> str:
    return text.rstrip()[:-1]


def _ledger_record() -> dict[str, Any]:
    return {
        "schema": "tensorlbm.three-col-ledger/v1",
        "task_key": "theme-siteadapt-1230-0416-37",
        "requested_cores": 4,
        "waited_s": 0.0,
        "wall_s": 100.0,
        "useful_s": 50.0,
        "useful_core_s": 200.0,
        "utilization": 0.5,
        "effective_efficiency": 0.5,
        "waste": 0.5,
        "calibration_s": None,
        "useful_steps_equiv": None,
    }


def _cases() -> list[dict[str, Any]]:
    metrics = (ROOT / METRICS_REL).read_text(encoding="utf-8")
    receipt = (ROOT / RECEIPT_REL).read_text(encoding="utf-8")
    ledger = json.dumps(_ledger_record(), indent=2) + "\n"
    return [
        {"name": "metrics_duplicate_job", "category": "duplicate", "target": "metrics", "text": _duplicate_key(metrics, "job"), "baseline": "accepted", "current": "rejected"},
        {"name": "metrics_duplicate_nested_cores", "category": "duplicate", "target": "metrics", "text": _duplicate_key(metrics, "cores_per_domain"), "baseline": "accepted", "current": "rejected"},
        {"name": "receipt_duplicate_schema", "category": "duplicate", "target": "receipt", "text": _duplicate_key(receipt, "schema_version"), "baseline": "accepted", "current": "rejected"},
        {"name": "receipt_duplicate_argv", "category": "duplicate", "target": "receipt", "text": _duplicate_key(receipt, "argv"), "baseline": "accepted", "current": "rejected"},
        {"name": "ledger_duplicate_requested_cores", "category": "duplicate", "target": "ledger", "text": _duplicate_key(ledger, "requested_cores"), "baseline": "accepted", "current": "rejected"},
        {"name": "ledger_duplicate_wall_s", "category": "duplicate", "target": "ledger", "text": _duplicate_key(ledger, "wall_s"), "baseline": "accepted", "current": "rejected"},
        {"name": "metrics_nan_extra", "category": "nonfinite", "target": "metrics", "text": _with_extra_constant(metrics, "NaN"), "baseline": "accepted", "current": "rejected"},
        {"name": "receipt_infinity_extra", "category": "nonfinite", "target": "receipt", "text": _with_extra_constant(receipt, "Infinity"), "baseline": "accepted", "current": "rejected"},
        {"name": "ledger_negative_infinity_extra", "category": "nonfinite", "target": "ledger", "text": _with_extra_constant(ledger, "-Infinity"), "baseline": "accepted", "current": "rejected"},
        {"name": "metrics_truncated", "category": "malformed", "target": "metrics", "text": _truncate(metrics), "baseline": "crash", "current": "rejected"},
        {"name": "receipt_truncated", "category": "malformed", "target": "receipt", "text": _truncate(receipt), "baseline": "crash", "current": "rejected"},
        {"name": "ledger_truncated", "category": "malformed", "target": "ledger", "text": _truncate(ledger), "baseline": "crash", "current": "rejected"},
        {"name": "metrics_invalid_utf8", "category": "malformed", "target": "metrics", "bytes": b'{"extra": "\xff"}', "baseline": "crash", "current": "rejected"},
        {"name": "canonical_metrics", "category": "canonical", "target": "metrics", "text": metrics, "baseline": "accepted", "current": "accepted"},
        {"name": "canonical_receipt", "category": "canonical", "target": "receipt", "text": receipt, "baseline": "accepted", "current": "accepted"},
        {"name": "canonical_ledger", "category": "canonical", "target": "ledger", "text": ledger, "baseline": "accepted", "current": "accepted"},
        {"name": "canonical_mutation_audit", "category": "canonical", "target": "audit", "text": metrics, "baseline": "accepted", "current": "accepted"},
    ]


def _capture(call: Callable[[], int]) -> dict[str, Any]:
    stdout = io.StringIO()
    stderr = io.StringIO()
    with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
        try:
            rc = call()
        except (Exception, SystemExit) as exc:  # noqa: BLE001 - crash is an audit outcome
            return {
                "outcome": "crash",
                "rc": None,
                "exception": f"{type(exc).__name__}: {exc}",
                "stdout": stdout.getvalue(),
                "stderr": stderr.getvalue(),
            }
    return {
        "outcome": "returned",
        "rc": int(rc),
        "stdout": stdout.getvalue(),
        "stderr": stderr.getvalue(),
    }


def _write_case(path: Path, case: dict[str, Any]) -> None:
    if "bytes" in case:
        path.write_bytes(case["bytes"])
    else:
        path.write_text(case["text"], encoding="utf-8")


def _run_retest(module: types.ModuleType, case: dict[str, Any], work: Path) -> dict[str, Any]:
    case_path = work / f"{case['name']}.json"
    out_path = work / f"{case['name']}.report.json"
    md_path = work / f"{case['name']}.report.md"
    _write_case(case_path, case)
    if case["target"] == "receipt":
        for stream_name in ("stdout.txt", "stderr.txt"):
            (work / stream_name).write_bytes((ROOT / RECEIPT_REL.parent / stream_name).read_bytes())
    if case["target"] == "audit":
        argv = ["audit-mutations", "--metrics", str(case_path), "--out", str(out_path), "--md", str(md_path)]
    else:
        argv = ["check", f"--{case['target']}", str(case_path), "--out", str(out_path), "--md", str(md_path)]
    result = _capture(lambda: module.main(argv))
    result["report_written"] = out_path.exists()
    if out_path.exists():
        report = json.loads(out_path.read_text(encoding="utf-8"))
        result["report_passed"] = bool(report.get("passed", report.get("all_detected", False)))
        result["report_error_codes"] = sorted(
            {
                finding["code"]
                for finding in report.get("findings", [])
                if finding.get("severity") == "ERROR"
            }
        )
        result["parse_error"] = report.get("parse_error")
    return result


def _run_ledger(module: types.ModuleType, case: dict[str, Any], work: Path) -> dict[str, Any]:
    case_path = work / f"{case['name']}.json"
    _write_case(case_path, case)
    result = _capture(lambda: module._main(["--check", str(case_path)]))
    try:
        payload = json.loads(result["stdout"].strip().splitlines()[-1])
    except (IndexError, json.JSONDecodeError):
        payload = None
    result["payload"] = payload
    return result


def _classify(result: dict[str, Any], target: str) -> str:
    if result["outcome"] == "crash":
        return "crash"
    rc = result["rc"]
    if target == "ledger":
        payload = result.get("payload")
        if rc == 0 and isinstance(payload, dict) and payload.get("ok") is True:
            return "accepted"
        if rc == 1 and isinstance(payload, dict) and payload.get("ok") is False:
            return "rejected"
        return "other"
    if rc == 0 and result.get("report_passed") is True:
        return "accepted"
    if rc == 1 and result.get("report_written") is True:
        return "rejected"
    return "other"


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def _render_md(report: dict[str, Any]) -> str:
    lines = [
        "# T14 strict JSON evidence audit",
        "",
        f"- Baseline ref: `{report['baseline_ref']}`",
        f"- Current commit: `{report['current_commit']}`",
        f"- Baseline duplicate/non-finite accepted: {report['baseline_ambiguous_accepted']}/{report['n_ambiguous']}",
        f"- Baseline malformed crashed: {report['baseline_malformed_crashed']}/{report['n_malformed']}",
        f"- Current ambiguous/malformed rejected: {report['current_rejected']}/{report['n_reject_cases']}",
        f"- Canonical controls accepted: {report['canonical_accepted']}/{report['n_canonical']}",
        f"- Audit ok: `{report['ok']}`",
        "",
        "| case | category | baseline | current | expected current |",
        "|---|---|---|---|---|",
    ]
    for row in report["cases"]:
        lines.append(
            f"| {row['name']} | {row['category']} | {row['baseline_outcome']} | "
            f"{row['current_outcome']} | {row['expected_current']} |"
        )
    lines.extend(
        [
            "",
            "Baseline modules are executed from the exact Git ref; current modules are executed "
            "from the working tree. A crash is never counted as a pass. Canonical controls are "
            "the archived metrics, archived receipt, a canonical ledger record, and the existing "
            "mutation audit.",
            "",
            "Independence limitation: this is an executor-side adversarial audit, not an "
            "independent-model engineering acceptance. No remote compute was used.",
            "",
            "Disposition: pending independent review.",
        ]
    )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-ref", default=DEFAULT_BASELINE_REF)
    parser.add_argument("--out", required=True)
    parser.add_argument("--md", required=True)
    args = parser.parse_args(argv)

    baseline_retest = _load_baseline(args.baseline_ref, RETEST_REL, "t14_json_baseline_retest")
    baseline_ledger = _load_baseline(args.baseline_ref, LEDGER_REL, "t14_json_baseline_ledger")
    current_retest = _load_current(RETEST_REL, "t14_json_current_retest")
    current_ledger = _load_current(LEDGER_REL, "t14_json_current_ledger")

    rows: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        for case in _cases():
            if case["target"] == "ledger":
                baseline_result = _run_ledger(baseline_ledger, case, work)
                current_result = _run_ledger(current_ledger, case, work)
            else:
                baseline_result = _run_retest(baseline_retest, case, work)
                current_result = _run_retest(current_retest, case, work)
            rows.append(
                {
                    "name": case["name"],
                    "category": case["category"],
                    "target": case["target"],
                    "expected_baseline": case["baseline"],
                    "baseline_outcome": _classify(baseline_result, case["target"]),
                    "baseline_rc": baseline_result["rc"],
                    "baseline_exception": baseline_result.get("exception"),
                    "expected_current": case["current"],
                    "current_outcome": _classify(current_result, case["target"]),
                    "current_rc": current_result["rc"],
                    "current_report_written": current_result.get("report_written"),
                    "current_error_codes": current_result.get("report_error_codes", []),
                    "current_parse_error": current_result.get("parse_error"),
                    "current_payload": current_result.get("payload"),
                }
            )

    ambiguous = [row for row in rows if row["category"] in {"duplicate", "nonfinite"}]
    malformed = [row for row in rows if row["category"] == "malformed"]
    reject_cases = ambiguous + malformed
    canonical = [row for row in rows if row["category"] == "canonical"]
    baseline_ambiguous_accepted = sum(row["baseline_outcome"] == "accepted" for row in ambiguous)
    baseline_malformed_crashed = sum(row["baseline_outcome"] == "crash" for row in malformed)
    current_rejected = sum(row["current_outcome"] == "rejected" for row in reject_cases)
    canonical_accepted = sum(row["current_outcome"] == "accepted" for row in canonical)
    expectations_ok = all(
        row["baseline_outcome"] == row["expected_baseline"] and row["current_outcome"] == row["expected_current"]
        for row in rows
    )
    report = {
        "schema": "siteadapt-strict-json-audit/1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "baseline_ref": args.baseline_ref,
        "current_commit": _git("rev-parse", "--short=12", "HEAD"),
        "baseline_source_sha256": {
            RETEST_REL.as_posix(): hashlib.sha256(_git("show", f"{args.baseline_ref}:{RETEST_REL.as_posix()}").encode()).hexdigest(),
            LEDGER_REL.as_posix(): hashlib.sha256(_git("show", f"{args.baseline_ref}:{LEDGER_REL.as_posix()}").encode()).hexdigest(),
        },
        "current_source_sha256": {
            RETEST_REL.as_posix(): hashlib.sha256((ROOT / RETEST_REL).read_bytes()).hexdigest(),
            LEDGER_REL.as_posix(): hashlib.sha256((ROOT / LEDGER_REL).read_bytes()).hexdigest(),
        },
        "n_ambiguous": len(ambiguous),
        "n_malformed": len(malformed),
        "n_reject_cases": len(reject_cases),
        "n_canonical": len(canonical),
        "baseline_ambiguous_accepted": baseline_ambiguous_accepted,
        "baseline_malformed_crashed": baseline_malformed_crashed,
        "current_rejected": current_rejected,
        "canonical_accepted": canonical_accepted,
        "expectations_ok": expectations_ok,
        "ok": expectations_ok and current_rejected == len(reject_cases) and canonical_accepted == len(canonical),
        "remote_jobs": 0,
        "cases": rows,
    }
    _atomic_write(Path(args.out), json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    _atomic_write(Path(args.md), _render_md(report))
    print(json.dumps({
        "ok": report["ok"],
        "baseline_ambiguous_accepted": baseline_ambiguous_accepted,
        "baseline_malformed_crashed": baseline_malformed_crashed,
        "current_rejected": current_rejected,
        "canonical_accepted": canonical_accepted,
        "out": args.out,
    }, sort_keys=True))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
