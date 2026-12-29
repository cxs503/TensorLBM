#!/usr/bin/env python3
"""Reproduce and verify the T14 node-selection spelling contract.

The audit loads the pre-fix validator from an exact Git ref and the current
validator from the working tree.  It executes only harmless local commands.
"""

from __future__ import annotations

import argparse
import copy
import datetime as dt
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
TOOL_REL = Path("tools/theme-siteadapt-1229-1820-70_retest_gate.py")
SCHEMA = "siteadapt-t14-node-selection-audit/1"
DEFAULT_BASELINE_REF = "96b42b4a91aa17816f74a4679eca1ceb405c1629"

VARIANTS = (
    "--node=x",
    "--nodes=x",
    "--nodelist=x",
    "--host=x",
    "--hostname=x",
    "--partition=x",
    "--exclude=x",
    "-Nx",
    "-N=x",
    "--nn=x",
    "--rpn=x",
)

POSITIVE_CONTROLS = (
    ("node_count_prefix", ("--node-count", "2")),
    ("nodes_per_domain_prefix", ("--nodes-per-domain", "1")),
    ("hostile_prefix", ("--hostile",)),
    ("partition_size_prefix", ("--partition-size", "4")),
    ("exclude_ratio_prefix", ("--exclude-ratio", "0.1")),
    ("double_dash_ordinary", ("--", "--ordinary", "value")),
    ("lowercase_short_n", ("-n", "2")),
    ("underscore_node_count", ("--node_count", "2")),
)

HISTORICAL = (
    Path("docs/evidence/hyb_scale_fastbatch/full_metrics.json"),
    Path("docs/evidence/hyb_scale_fastbatch/medium_metrics.json"),
    Path("docs/evidence/hyb_scale_fastbatch/over_metrics.json"),
    Path("docs/evidence/hyb_scale_fastbatch/small_metrics.json"),
)


def _git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=ROOT, check=True, capture_output=True, text=True
    ).stdout.strip()


def _sha256(data: bytes) -> str:
    import hashlib

    return hashlib.sha256(data).hexdigest()


def _load_current() -> Any:
    path = ROOT / TOOL_REL
    spec = importlib.util.spec_from_file_location("t14_node_selection_current", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load current T14 validator")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _load_baseline(ref: str) -> Any:
    source = _git("show", f"{ref}:{TOOL_REL.as_posix()}")
    module = type(sys)("t14_node_selection_baseline")
    module.__file__ = str(ROOT / TOOL_REL)
    exec(compile(source, str(ROOT / TOOL_REL), "exec"), module.__dict__)
    return module


def _safe_argv(extra: tuple[str, ...] = ()) -> list[str]:
    return [sys.executable, "-c", "print('ok')", *extra]


def _run_outcome(module: Any, argv: list[str], out_dir: Path) -> dict[str, Any]:
    try:
        receipt, rc = module.run_command(argv, out_dir)
    except Exception as exc:  # noqa: BLE001 - rejection is an audit outcome
        return {
            "launched": False,
            "rejected": True,
            "exception_type": type(exc).__name__,
            "receipt_exists": (out_dir / "receipt.json").exists(),
        }
    checked = module.validate_receipt(receipt, out_dir)
    return {
        "launched": True,
        "rejected": False,
        "rc": rc,
        "receipt_passed": bool(checked.get("passed")),
        "finding_codes": sorted(
            {f["code"] for f in checked.get("findings", []) if f.get("severity") == "ERROR"}
        ),
    }


def _forged_receipt_outcome(
    module: Any, template: dict[str, Any], receipt_dir: Path, variant: str
) -> dict[str, Any]:
    receipt = copy.deepcopy(template)
    receipt["argv"] = _safe_argv((variant,))
    receipt["command_sha256"] = module._command_hash(receipt["argv"])
    checked = module.validate_receipt(receipt, receipt_dir)
    return {
        "passed": bool(checked.get("passed")),
        "finding_codes": sorted(
            {f["code"] for f in checked.get("findings", []) if f.get("severity") == "ERROR"}
        ),
    }


def _atomic_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def _write_md(path: Path, report: dict[str, Any]) -> None:
    lines = [
        "# T14 node-selection spelling audit",
        "",
        f"- Baseline ref: `{report['baseline_ref']}`",
        f"- Baseline commit: `{report['baseline_commit']}`",
        f"- Current commit: `{report['current_commit']}`",
        f"- Baseline tool sha256: `{report['baseline_tool_sha256']}`",
        f"- Current tool sha256: `{report['current_tool_sha256']}`",
        f"- Baseline launched: {report['baseline_launched']}/{report['n_variants']}",
        f"- Baseline receipts accepted: {report['baseline_receipts_accepted']}/{report['n_variants']}",
        f"- Current rejected before launch: {report['current_rejected_before_launch']}/{report['n_variants']}",
        f"- Current forged receipts rejected: {report['current_forged_receipts_rejected']}/{report['n_variants']}",
        f"- Positive controls passed: {report['positive_controls_passed']}/{report['n_positive_controls']}",
        f"- Historical metrics passed: {report['historical_metrics_passed']}/{report['n_historical']}",
        f"- Fixed contract: {report['fixed_contract']}",
        "",
        "## Node-selection variants",
        "",
        "| variant | baseline launched | baseline receipt | current launched | current forged receipt |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in report["variants"]:
        lines.append(
            f"| `{row['variant']}` | {row['baseline_run']['launched']} | "
            f"{row['baseline_run'].get('receipt_passed')} | {row['current_run']['launched']} | "
            f"{row['current_forged_receipt']['passed']} |"
        )
    lines.extend(
        [
            "",
            "## Positive controls",
            "",
            "| control | launched | receipt passed |",
            "|---|---:|---:|",
        ]
    )
    for row in report["positive_controls"]:
        lines.append(
            f"| `{row['name']}` | {row['run']['launched']} | "
            f"{row['run'].get('receipt_passed')} |"
        )
    lines.extend(
        [
            "",
            "## Historical metrics",
            "",
            "| source | passed | counted rounds |",
            "|---|---:|---:|",
        ]
    )
    for row in report["historical_metrics"]:
        lines.append(
            f"| `{row['source']}` | {row['passed']} | {row['n_counted_rounds']} |"
        )
    lines.extend(
        [
            "",
            "A rejection before launch is a pass for the fixed contract.  A crash is never "
            "counted as a pass.  The audit uses harmless commands and does not submit or pin work.",
            "",
            "Disposition: pending independent review.",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_audit(baseline_ref: str = DEFAULT_BASELINE_REF) -> dict[str, Any]:
    baseline = _load_baseline(baseline_ref)
    current = _load_current()
    baseline_source = _git("show", f"{baseline_ref}:{TOOL_REL.as_posix()}")
    current_source = (ROOT / TOOL_REL).read_text(encoding="utf-8")

    with tempfile.TemporaryDirectory(prefix="t14_node_selection_") as tmp:
        root = Path(tmp)
        safe_dir = root / "safe"
        safe_receipt, safe_rc = current.run_command(_safe_argv(), safe_dir)
        if safe_rc != 0:
            raise RuntimeError("safe control command failed")

        variants = []
        for index, variant in enumerate(VARIANTS):
            baseline_run = _run_outcome(
                baseline, _safe_argv((variant,)), root / f"baseline_{index}"
            )
            current_run = _run_outcome(
                current, _safe_argv((variant,)), root / f"current_{index}"
            )
            variants.append(
                {
                    "variant": variant,
                    "baseline_run": baseline_run,
                    "baseline_forged_receipt": _forged_receipt_outcome(
                        baseline, safe_receipt, safe_dir, variant
                    ),
                    "current_run": current_run,
                    "current_forged_receipt": _forged_receipt_outcome(
                        current, safe_receipt, safe_dir, variant
                    ),
                }
            )

        positive_controls = []
        for index, (name, extra) in enumerate(POSITIVE_CONTROLS):
            positive_controls.append(
                {
                    "name": name,
                    "argv_tail": list(extra),
                    "run": _run_outcome(
                        current, _safe_argv(extra), root / f"positive_{index}"
                    ),
                }
            )

    historical_metrics = []
    for rel in HISTORICAL:
        path = ROOT / rel
        data = json.loads(path.read_text(encoding="utf-8"))
        checked = current.validate_metrics(data, rel.as_posix())
        historical_metrics.append(
            {
                "source": rel.as_posix(),
                "sha256": _sha256(path.read_bytes()),
                "passed": bool(checked.get("passed")),
                "n_counted_rounds": checked.get("n_counted_rounds"),
                "finding_codes": sorted(
                    {
                        f["code"]
                        for f in checked.get("findings", [])
                        if f.get("severity") == "ERROR"
                    }
                ),
            }
        )

    baseline_launched = sum(row["baseline_run"]["launched"] for row in variants)
    baseline_receipts_accepted = sum(
        row["baseline_forged_receipt"]["passed"] for row in variants
    )
    current_rejected = sum(
        row["current_run"]["rejected"] and not row["current_run"]["launched"]
        for row in variants
    )
    current_forged_rejected = sum(
        not row["current_forged_receipt"]["passed"] for row in variants
    )
    positive_passed = sum(
        row["run"]["launched"] and row["run"].get("receipt_passed") is True
        for row in positive_controls
    )
    historical_passed = sum(row["passed"] for row in historical_metrics)
    current_crashes = sum(
        row["current_run"].get("exception_type") not in (None, "ValueError")
        for row in variants
    )

    fixed_contract = (
        baseline_launched == len(VARIANTS)
        and baseline_receipts_accepted == len(VARIANTS)
        and current_rejected == len(VARIANTS)
        and current_forged_rejected == len(VARIANTS)
        and current_crashes == 0
        and positive_passed == len(POSITIVE_CONTROLS)
        and historical_passed == len(HISTORICAL)
    )
    return {
        "schema": SCHEMA,
        "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "baseline_ref": baseline_ref,
        "baseline_commit": _git("rev-parse", baseline_ref),
        "current_commit": _git("rev-parse", "HEAD"),
        "baseline_tool_sha256": _sha256(baseline_source.encode("utf-8")),
        "current_tool_sha256": _sha256(current_source.encode("utf-8")),
        "n_variants": len(VARIANTS),
        "baseline_launched": baseline_launched,
        "baseline_receipts_accepted": baseline_receipts_accepted,
        "current_rejected_before_launch": current_rejected,
        "current_forged_receipts_rejected": current_forged_rejected,
        "current_crashes": current_crashes,
        "n_positive_controls": len(POSITIVE_CONTROLS),
        "positive_controls_passed": positive_passed,
        "n_historical": len(HISTORICAL),
        "historical_metrics_passed": historical_passed,
        "fixed_contract": fixed_contract,
        "variants": variants,
        "positive_controls": positive_controls,
        "historical_metrics": historical_metrics,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--baseline-ref", default=DEFAULT_BASELINE_REF)
    parser.add_argument("--out", required=True)
    parser.add_argument("--md", required=True)
    args = parser.parse_args(argv)
    report = run_audit(args.baseline_ref)
    _atomic_json(Path(args.out), report)
    _write_md(Path(args.md), report)
    print(
        json.dumps(
            {
                "out": args.out,
                "baseline_launched": report["baseline_launched"],
                "current_rejected": report["current_rejected_before_launch"],
                "current_forged_receipts_rejected": report[
                    "current_forged_receipts_rejected"
                ],
                "positive_controls_passed": report["positive_controls_passed"],
                "historical_metrics_passed": report["historical_metrics_passed"],
                "fixed_contract": report["fixed_contract"],
            },
            sort_keys=True,
        )
    )
    return 0 if report["fixed_contract"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
