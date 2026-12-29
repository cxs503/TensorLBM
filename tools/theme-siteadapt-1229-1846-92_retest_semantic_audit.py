#!/usr/bin/env python3
"""Adversarial semantic audit for the T14 non-pinned retest evidence gate.

The audit loads the pre-fix validator from a Git ref and the current validator
from the working tree, applies the same predeclared mutations to a real metrics
file, and writes a machine-checkable comparison.  It never fabricates result
data: every probe is a deep copy of an existing evidence file.
"""

from __future__ import annotations

import argparse
import copy
import datetime as dt
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import types
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
TOOL_REL = Path("tools/theme-siteadapt-1229-1820-70_retest_gate.py")
TOOL_PATH = ROOT / TOOL_REL
DEFAULT_METRICS = [
    ROOT / "docs/evidence/hyb_scale_fastbatch/full_metrics.json",
    ROOT / "docs/evidence/hyb_scale_fastbatch/medium_metrics.json",
    ROOT / "docs/evidence/hyb_scale_fastbatch/over_metrics.json",
    ROOT / "docs/evidence/hyb_scale_fastbatch/small_metrics.json",
]
SCHEMA = "siteadapt-t14-semantic-audit/1"
Mutation = Callable[[dict[str, Any]], None]


def _pop(data: dict[str, Any], key: str) -> None:
    data.pop(key)


def _missing_rounds(data: dict[str, Any]) -> None:
    _pop(data, "rounds")


def _rounds_not_list(data: dict[str, Any]) -> None:
    data["rounds"] = {}


def _missing_reproducibility(data: dict[str, Any]) -> None:
    _pop(data, "reproducibility_across_rounds")


def _reproducibility_not_object(data: dict[str, Any]) -> None:
    data["reproducibility_across_rounds"] = []


def _reproducibility_missing_metric(data: dict[str, Any]) -> None:
    data["reproducibility_across_rounds"].pop("max_rel_diff_fx_last")


def _fractional_counts(data: dict[str, Any]) -> None:
    rec = data["counted_rounds"][0]
    value = float(rec["n_items"]) + 0.5
    for key in ("n_items", "n_done", "n_ok"):
        rec[key] = value


def _fractional_n_ok(data: dict[str, Any]) -> None:
    rec = data["counted_rounds"][0]
    rec["n_ok"] = float(rec["n_items"]) - 0.5


def _fractional_round_count(data: dict[str, Any]) -> None:
    data["ledger_counted"]["n_rounds_counted"] = float(len(data["counted_rounds"])) + 0.5


def _fractional_cores(data: dict[str, Any]) -> None:
    data["node"]["cores_per_domain"] = float(data["node"]["cores_per_domain"]) + 0.5


def _fractional_slots(data: dict[str, Any]) -> None:
    data["node"]["slots_per_domain"] = float(data["node"]["slots_per_domain"]) + 0.5


def _fractional_threads(data: dict[str, Any]) -> None:
    data["node"]["threads_per_item"] = float(data["node"]["threads_per_item"]) + 0.5


def _unhashable_round_id(data: dict[str, Any]) -> None:
    data["rounds"][0]["round"] = []


def _counted_round_mismatch(data: dict[str, Any]) -> None:
    rec = data["counted_rounds"][0]
    rec["n_ok"] = max(0, int(rec["n_items"]) - 1)


def _negative_idle(data: dict[str, Any]) -> None:
    data["counted_rounds"][0]["waste_components_domain_s"]["idle"] = -1.0


def _aggregate_fractional_n(data: dict[str, Any]) -> None:
    agg = data["ledger_counted"]["utilisation"]
    agg["n"] = float(agg["n"]) + 0.5


def _duplicate_round_id(data: dict[str, Any]) -> None:
    data["rounds"][1]["round"] = data["rounds"][0]["round"]


MUTATIONS: list[tuple[str, Mutation]] = [
    ("missing_rounds", _missing_rounds),
    ("rounds_not_list", _rounds_not_list),
    ("missing_reproducibility", _missing_reproducibility),
    ("reproducibility_not_object", _reproducibility_not_object),
    ("reproducibility_missing_metric", _reproducibility_missing_metric),
    ("fractional_counts", _fractional_counts),
    ("fractional_n_ok", _fractional_n_ok),
    ("fractional_round_count", _fractional_round_count),
    ("fractional_cores", _fractional_cores),
    ("fractional_slots", _fractional_slots),
    ("fractional_threads", _fractional_threads),
    ("unhashable_round_id", _unhashable_round_id),
    ("counted_round_mismatch", _counted_round_mismatch),
    ("negative_idle", _negative_idle),
    ("aggregate_fractional_n", _aggregate_fractional_n),
    ("duplicate_round_id", _duplicate_round_id),
]


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _git(*args: str) -> str:
    proc = subprocess.run(
        ["git", *args], cwd=ROOT, check=True, capture_output=True, text=True
    )
    return proc.stdout


def _load_current() -> types.ModuleType:
    spec = importlib.util.spec_from_file_location("t14_current_semantic_audit", TOOL_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load current T14 validator")
    module = types.ModuleType(spec.name)
    module.__file__ = str(TOOL_PATH)
    spec.loader.exec_module(module)
    return module


def _load_baseline(ref: str) -> types.ModuleType:
    source = _git("show", f"{ref}:{TOOL_REL.as_posix()}")
    module = types.ModuleType("t14_baseline_semantic_audit")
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


def _atomic_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def _write_md(path: Path, report: dict[str, Any]) -> None:
    lines = [
        "# T14 retest gate semantic adversarial audit",
        "",
        f"- Baseline ref: `{report['baseline_ref']}`",
        f"- Current commit: `{report['current_commit']}`",
        f"- Baseline history: {report['baseline_history_passed']}/{report['n_history']}",
        f"- Current history: {report['current_history_passed']}/{report['n_history']}",
        f"- Baseline accepted or crashed: {report['baseline_not_rejected']}/{report['n_mutations']}",
        f"- Current rejected: {report['current_rejected']}/{report['n_mutations']}",
        f"- Current crashes: {report['current_crashed']}",
        f"- Fixed contract: {report['fixed_contract']}",
        "",
        "| mutation | baseline | current | current error codes |",
        "|---|---|---|---|",
    ]
    for row in report["mutations"]:
        lines.append(
            f"| {row['name']} | {row['baseline']['outcome']} | "
            f"{row['current']['outcome']} | {', '.join(row['current']['error_codes'])} |"
        )
    lines.extend(
        [
            "",
            "The baseline is loaded from the exact Git ref; the current validator is loaded "
            "from the working tree. A crash is counted as not rejected, never as a pass.",
            "",
            "Disposition: pending independent review.",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_audit(baseline_ref: str, metrics: list[Path]) -> dict[str, Any]:
    baseline = _load_baseline(baseline_ref)
    current = _load_current()
    history = []
    for path in metrics:
        raw = path.read_bytes()
        data = json.loads(raw)
        source = path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else path.name
        history.append(
            {
                "source": source,
                "sha256": _sha256(raw),
                "baseline": _outcome(baseline, data, source),
                "current": _outcome(current, data, source),
            }
        )

    source_path = metrics[0]
    source_data = json.loads(source_path.read_text(encoding="utf-8"))
    source_name = (
        source_path.relative_to(ROOT).as_posix()
        if source_path.is_relative_to(ROOT)
        else source_path.name
    )
    mutations = []
    for name, mutate in MUTATIONS:
        mutated = copy.deepcopy(source_data)
        mutate(mutated)
        mutations.append(
            {
                "name": name,
                "baseline": _outcome(baseline, mutated, source_name),
                "current": _outcome(current, mutated, source_name),
            }
        )

    baseline_history_passed = sum(
        row["baseline"]["outcome"] == "accepted" for row in history
    )
    current_history_passed = sum(
        row["current"]["outcome"] == "accepted" for row in history
    )
    baseline_not_rejected = sum(
        row["baseline"]["outcome"] != "rejected" for row in mutations
    )
    current_rejected = sum(row["current"]["outcome"] == "rejected" for row in mutations)
    current_crashed = sum(row["current"]["outcome"] == "crash" for row in mutations)
    fixed = (
        baseline_history_passed == len(history)
        and current_history_passed == len(history)
        and baseline_not_rejected >= 8
        and current_rejected == len(MUTATIONS)
        and current_crashed == 0
    )
    return {
        "schema": SCHEMA,
        "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "baseline_ref": baseline_ref,
        "baseline_commit": _git("rev-parse", baseline_ref).strip(),
        "current_commit": _git("rev-parse", "HEAD").strip(),
        "current_tool_sha256": _sha256(TOOL_PATH.read_bytes()),
        "n_history": len(history),
        "n_mutations": len(MUTATIONS),
        "baseline_history_passed": baseline_history_passed,
        "current_history_passed": current_history_passed,
        "baseline_not_rejected": baseline_not_rejected,
        "current_rejected": current_rejected,
        "current_crashed": current_crashed,
        "fixed_contract": fixed,
        "history": history,
        "mutations": mutations,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--baseline-ref", required=True, help="Git ref containing the pre-fix validator")
    parser.add_argument("--metrics", action="append", default=[])
    parser.add_argument("--out", required=True)
    parser.add_argument("--md", required=True)
    args = parser.parse_args(argv)
    metrics = [Path(p) for p in args.metrics] if args.metrics else DEFAULT_METRICS
    report = run_audit(args.baseline_ref, metrics)
    _atomic_json(Path(args.out), report)
    _write_md(Path(args.md), report)
    print(
        json.dumps(
            {
                "out": args.out,
                "baseline_not_rejected": report["baseline_not_rejected"],
                "current_rejected": report["current_rejected"],
                "current_crashed": report["current_crashed"],
                "fixed_contract": report["fixed_contract"],
            },
            sort_keys=True,
        )
    )
    return 0 if report["fixed_contract"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
