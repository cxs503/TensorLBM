#!/usr/bin/env python3
"""Adversarial audit for the T14 cross-round reproducibility contract.

The audit loads the pre-fix validator from an exact Git ref and the current
validator from the working tree.  It checks four real historical metrics files,
then applies six predeclared reproducibility mutations.  A crash is never
counted as a rejection or a pass.
"""

from __future__ import annotations

import argparse
import copy
import datetime as dt
import hashlib
import importlib.util
import json
import subprocess
import types
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
TOOL_REL = Path("tools/theme-siteadapt-1229-1820-70_retest_gate.py")
TOOL_PATH = ROOT / TOOL_REL
DEFAULT_BASELINE_REF = "d3f68523c"
SCHEMA = "siteadapt-t14-repro-semantic-audit/1"
HISTORICAL = [
    ROOT / "docs/evidence/hyb_scale_fastbatch/full_metrics.json",
    ROOT / "docs/evidence/hyb_scale_fastbatch/medium_metrics.json",
    ROOT / "docs/evidence/hyb_scale_fastbatch/over_metrics.json",
    ROOT / "docs/evidence/hyb_scale_fastbatch/small_metrics.json",
]

Mutation = Callable[[dict[str, Any]], None]


def _set_repro(data: dict[str, Any], n: int, rel: float) -> None:
    data["reproducibility_across_rounds"] = {
        "n_items_compared": n,
        "max_rel_diff_fx_last": rel,
    }


def _multi_round_zero(data: dict[str, Any]) -> None:
    _set_repro(data, 0, 0.0)


def _multi_round_zero_nonzero_diff(data: dict[str, Any]) -> None:
    _set_repro(data, 0, 1e-9)


def _single_round_nonzero(data: dict[str, Any]) -> None:
    _set_repro(data, 1, 0.0)


def _single_round_nonzero_at_threshold(data: dict[str, Any]) -> None:
    _set_repro(data, 1, 1e-8)


def _full_count_above_items(data: dict[str, Any]) -> None:
    _set_repro(data, 317, 0.0)


def _small_count_above_items(data: dict[str, Any]) -> None:
    _set_repro(data, 80, 0.0)


MUTATIONS: list[dict[str, Any]] = [
    {
        "name": "multi_round_zero_comparisons",
        "source": "full_metrics.json",
        "severity": "HIGH",
        "apply": _multi_round_zero,
        "expected_code": "reproducibility_no_comparisons",
    },
    {
        "name": "multi_round_zero_nonzero_diff",
        "source": "full_metrics.json",
        "severity": "HIGH",
        "apply": _multi_round_zero_nonzero_diff,
        "expected_code": "reproducibility_diff_without_comparisons",
    },
    {
        "name": "single_round_nonzero_comparisons",
        "source": "over_metrics.json",
        "severity": "HIGH",
        "apply": _single_round_nonzero,
        "expected_code": "single_round_reproducibility",
    },
    {
        "name": "single_round_nonzero_at_threshold",
        "source": "over_metrics.json",
        "severity": "HIGH",
        "apply": _single_round_nonzero_at_threshold,
        "expected_code": "single_round_reproducibility",
    },
    {
        "name": "full_count_above_items",
        "source": "full_metrics.json",
        "severity": "MEDIUM",
        "apply": _full_count_above_items,
        "expected_code": "reproducibility_count_exceeds_items",
    },
    {
        "name": "small_count_above_items",
        "source": "small_metrics.json",
        "severity": "MEDIUM",
        "apply": _small_count_above_items,
        "expected_code": "reproducibility_count_exceeds_items",
    },
]


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _git(*args: str) -> str:
    proc = subprocess.run(
        ["git", *args], cwd=ROOT, check=True, capture_output=True, text=True
    )
    return proc.stdout.strip()


def _load_current() -> types.ModuleType:
    spec = importlib.util.spec_from_file_location("t14_repro_current", TOOL_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load current T14 validator")
    module = types.ModuleType(spec.name)
    module.__file__ = str(TOOL_PATH)
    spec.loader.exec_module(module)
    return module


def _load_baseline(ref: str) -> types.ModuleType:
    source = _git("show", f"{ref}:{TOOL_REL.as_posix()}")
    module = types.ModuleType("t14_repro_baseline")
    module.__file__ = str(TOOL_PATH)
    exec(compile(source, str(TOOL_PATH), "exec"), module.__dict__)
    return module


def _outcome(module: types.ModuleType, data: dict[str, Any], source: str) -> dict[str, Any]:
    try:
        result = module.validate_metrics(data, source)
    except Exception as exc:  # noqa: BLE001 - a crash is an audit outcome
        return {
            "outcome": "crash",
            "passed": False,
            "error_codes": [],
            "exception_type": type(exc).__name__,
        }
    errors = sorted(
        {f["code"] for f in result.get("findings", []) if f.get("severity") == "ERROR"}
    )
    return {
        "outcome": "rejected" if not result.get("passed", False) else "accepted",
        "passed": bool(result.get("passed", False)),
        "error_codes": errors,
    }


def _source_name(path: Path) -> str:
    try:
        return path.relative_to(ROOT).as_posix()
    except ValueError:
        return path.name


def _atomic_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def _write_md(path: Path, report: dict[str, Any]) -> None:
    lines = [
        "# T14 reproducibility semantic adversarial audit",
        "",
        f"- Schema: `{report['schema']}`",
        f"- Baseline ref: `{report['baseline_ref']}`",
        f"- Current commit: `{report['current_commit']}`",
        f"- Current validator SHA-256: `{report['current_tool_sha256']}`",
        f"- Historical evidence: {report['current_history_passed']}/{report['n_history']} pass",
        f"- Baseline false passes: {report['baseline_false_passes']}/{report['n_mutations']}",
        f"- Current rejected: {report['current_rejected']}/{report['n_mutations']}",
        f"- Current crashes: {report['current_crashed']}",
        f"- Fixed contract: {report['fixed_contract']}",
        "",
        "## Severity-ranked findings",
        "",
        "| severity | mutation | source | baseline | current | expected code present |",
        "|---|---|---|---|---|---|",
    ]
    for row in report["mutations"]:
        lines.append(
            f"| {row['severity']} | {row['name']} | `{row['source']}` | "
            f"{row['baseline']['outcome']} | {row['current']['outcome']} | "
            f"{row['expected_code_present']} |"
        )
    lines.extend(
        [
            "",
            "## Scope and limitations",
            "",
            "- The baseline is loaded from the exact Git ref; the current validator is loaded "
            "from the working tree and bound by SHA-256.",
            "- The four historical metrics files are real repository evidence; no synthetic "
            "result values are used as passing baselines.",
            "- The six mutations are predeclared and applied to deep copies. A crash is counted "
            "as not rejected, never as a pass.",
            "- This audit checks the reproducibility evidence contract only. It does not "
            "re-run the remote workload or independently recompute drag histories.",
            "- Disposition: pending independent review.",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_audit(
    baseline_ref: str = DEFAULT_BASELINE_REF,
    metrics: list[Path] | None = None,
) -> dict[str, Any]:
    baseline = _load_baseline(baseline_ref)
    current = _load_current()
    history_paths = list(metrics or HISTORICAL)
    history = []
    for path in history_paths:
        raw = path.read_bytes()
        data = json.loads(raw)
        source = _source_name(path)
        history.append(
            {
                "source": source,
                "sha256": _sha256(raw),
                "baseline": _outcome(baseline, data, source),
                "current": _outcome(current, data, source),
            }
        )

    by_name = {path.name: path for path in history_paths}
    mutations = []
    for spec in MUTATIONS:
        path = by_name[spec["source"]]
        raw = path.read_bytes()
        data = json.loads(raw)
        mutated = copy.deepcopy(data)
        spec["apply"](mutated)
        source = _source_name(path)
        current_outcome = _outcome(current, mutated, source)
        mutations.append(
            {
                "name": spec["name"],
                "severity": spec["severity"],
                "source": source,
                "source_sha256": _sha256(raw),
                "expected_code": spec["expected_code"],
                "expected_code_present": spec["expected_code"] in current_outcome["error_codes"],
                "baseline": _outcome(baseline, mutated, source),
                "current": current_outcome,
            }
        )

    baseline_history_passed = sum(
        row["baseline"]["outcome"] == "accepted" for row in history
    )
    current_history_passed = sum(
        row["current"]["outcome"] == "accepted" for row in history
    )
    baseline_false_passes = sum(
        row["baseline"]["outcome"] == "accepted" for row in mutations
    )
    current_rejected = sum(row["current"]["outcome"] == "rejected" for row in mutations)
    current_crashed = sum(row["current"]["outcome"] == "crash" for row in mutations)
    fixed_contract = (
        baseline_history_passed == len(history)
        and current_history_passed == len(history)
        and current_rejected == len(mutations)
        and current_crashed == 0
        and all(row["expected_code_present"] for row in mutations)
    )
    return {
        "schema": SCHEMA,
        "generated_utc": dt.datetime.now(dt.timezone.utc)
        .isoformat(timespec="milliseconds")
        .replace("+00:00", "Z"),
        "baseline_ref": baseline_ref,
        "current_commit": _git("rev-parse", "HEAD"),
        "current_tool_sha256": _sha256(TOOL_PATH.read_bytes()),
        "n_history": len(history),
        "n_mutations": len(mutations),
        "baseline_history_passed": baseline_history_passed,
        "current_history_passed": current_history_passed,
        "baseline_false_passes": baseline_false_passes,
        "current_rejected": current_rejected,
        "current_crashed": current_crashed,
        "fixed_contract": fixed_contract,
        "history": history,
        "mutations": mutations,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--baseline-ref", default=DEFAULT_BASELINE_REF)
    parser.add_argument("--out", required=True)
    parser.add_argument("--md", required=True)
    args = parser.parse_args(argv)
    report = run_audit(args.baseline_ref)
    out = Path(args.out)
    md = Path(args.md)
    _atomic_json(out, report)
    _write_md(md, report)
    print(
        json.dumps(
            {
                "out": str(out),
                "md": str(md),
                "baseline_false_passes": report["baseline_false_passes"],
                "current_rejected": report["current_rejected"],
                "n_mutations": report["n_mutations"],
                "fixed_contract": report["fixed_contract"],
            },
            sort_keys=True,
        )
    )
    return 0 if report["fixed_contract"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
