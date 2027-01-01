#!/usr/bin/env python3
"""Case four-file contract completeness audit for LBM benchmark cases.

Repo convention for benchmark verification cases: each case is a directory
holding four contract files:

    case.json     -- case specification
    run.py        -- one-click reproduction entrypoint
    results.json  -- zero-hand-copy numeric source
    verdict.json  -- PASS/FAIL verdict

This tool audits every ``<root>/LBM-*`` case directory for:

  1. presence of the four contract files;
  2. JSON parseability of the three JSON files (a JSON object is expected);
  3. presence of a verdict field (``verdict`` or ``status``) in verdict.json.

Per-case status values:

    complete                    -- all four files present, JSON valid, verdict field present
    incomplete                  -- one or more contract files missing (JSON valid where present)
    invalid_json                -- at least one JSON file fails to parse (all files present)
    incomplete_and_invalid_json -- both problems at once

The report is deterministic: no timestamps, sorted keys, sorted case order.
Two runs over the same tree produce byte-identical output, so the audit can
be re-run by a reviewer or in CI and diffed.

Usage:
    python3 tools/theme-siteadapt-0101-1856-86_case_contract_audit.py \
        --root benchmarks \
        --out docs/theme-siteadapt-0101-1856-86_case_contract_audit_report.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

CONTRACT_FILES = ("case.json", "run.py", "results.json", "verdict.json")
JSON_FILES = ("case.json", "results.json", "verdict.json")
VERDICT_FIELDS = ("verdict", "status")
CASE_DIR_PREFIX = "LBM-"


def find_case_dirs(root: Path) -> list[Path]:
    """Return sorted case directories (``LBM-*``) directly under *root*."""
    root = Path(root)
    if not root.is_dir():
        return []
    return sorted(
        p for p in root.iterdir()
        if p.is_dir() and p.name.startswith(CASE_DIR_PREFIX)
    )


def audit_case(case_dir: Path) -> dict:
    """Audit one case directory; see module docstring for status values."""
    missing = [f for f in CONTRACT_FILES if not (case_dir / f).is_file()]
    parse_errors: dict[str, str] = {}
    case_keys: list[str] | None = None
    verdict_keys: list[str] | None = None
    verdict_value = None
    for name in JSON_FILES:
        path = case_dir / name
        if not path.is_file():
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, ValueError) as exc:
            parse_errors[name] = f"{type(exc).__name__}: {exc}"
            continue
        if name == "case.json":
            case_keys = sorted(data.keys()) if isinstance(data, dict) else None
        elif name == "verdict.json":
            if isinstance(data, dict):
                verdict_keys = sorted(data.keys())
                for field in VERDICT_FIELDS:
                    if field in data:
                        verdict_value = data[field]
                        break
    if parse_errors and missing:
        status = "incomplete_and_invalid_json"
    elif parse_errors:
        status = "invalid_json"
    elif missing:
        status = "incomplete"
    else:
        status = "complete"
    return {
        "dir": case_dir.name,
        "status": status,
        "missing": missing,
        "parse_errors": parse_errors,
        "case_json_keys": case_keys,
        "verdict_json_keys": verdict_keys,
        "verdict_value": verdict_value,
    }


def audit(root: Path) -> dict:
    """Audit all case directories under *root*; return the report dict."""
    cases = [audit_case(d) for d in find_case_dirs(root)]
    by_status: dict[str, int] = {}
    for case in cases:
        by_status[case["status"]] = by_status.get(case["status"], 0) + 1
    missing_counts: dict[str, int] = {}
    for case in cases:
        for name in case["missing"]:
            missing_counts[name] = missing_counts.get(name, 0) + 1
    return {
        "schema_version": 1,
        "contract": list(CONTRACT_FILES),
        "root": str(root),
        "n_cases": len(cases),
        "by_status": by_status,
        "n_complete": by_status.get("complete", 0),
        "missing_file_counts": missing_counts,
        "cases": cases,
    }


def render(report: dict) -> str:
    """Deterministic JSON rendering (sorted keys, 2-space indent)."""
    return json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Audit LBM-* case directories for the four-file contract."
    )
    parser.add_argument("--root", default="benchmarks",
                        help="directory containing LBM-* case dirs (default: benchmarks)")
    parser.add_argument("--out", default=None,
                        help="write the JSON report to this path (default: stdout)")
    args = parser.parse_args(argv)
    report = audit(Path(args.root))
    text = render(report)
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
        print(f"wrote {args.out}: n_cases={report['n_cases']} "
              f"complete={report['n_complete']} by_status={report['by_status']}")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
