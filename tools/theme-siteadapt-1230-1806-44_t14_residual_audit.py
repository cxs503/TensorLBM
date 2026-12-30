"""One-click residual adversarial audit for the T14 evidence gate."""

from __future__ import annotations

import argparse
import copy
import datetime as dt
import hashlib
import importlib.util
import json
import subprocess
import sys
import types
from pathlib import Path
from typing import Any, Callable

SCHEMA = "siteadapt-t14-residual-audit/1"
TASK_KEY = "theme-siteadapt-1230-1806-44"
ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BASELINE_REF = "54f53b9c2367e33ffbb484c454bcc42dc54a628e"
BASE_REL = Path("tools/theme-siteadapt-1229-1820-70_retest_gate.py")
STRICT_REL = Path("tools/theme-siteadapt-1230-1806-44_t14_residual_gate.py")
HISTORICAL = [
    ROOT / "docs/evidence/hyb_scale_fastbatch/full_metrics.json",
    ROOT / "docs/evidence/hyb_scale_fastbatch/medium_metrics.json",
    ROOT / "docs/evidence/hyb_scale_fastbatch/over_metrics.json",
    ROOT / "docs/evidence/hyb_scale_fastbatch/small_metrics.json",
]


def _load_path(path: Path, name: str) -> types.ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path}")
    module = types.ModuleType(spec.name)
    module.__file__ = str(path)
    spec.loader.exec_module(module)
    return module


def _load_baseline(ref: str) -> types.ModuleType:
    source = subprocess.run(
        ["git", "show", f"{ref}:{BASE_REL.as_posix()}"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    module = types.ModuleType("t14_residual_baseline")
    module.__file__ = str(BASE_REL)
    exec(compile(source, str(BASE_REL), "exec"), module.__dict__)
    return module


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _outcome(module: types.ModuleType, data: dict[str, Any], source: str) -> dict[str, Any]:
    try:
        result = module.validate_metrics(data, source)
    except Exception as exc:  # noqa: BLE001 - a crash is an audit outcome
        return {"outcome": "crash", "passed": False, "error_codes": [], "exception_type": type(exc).__name__}
    errors = sorted({f["code"] for f in result.get("findings", []) if f.get("severity") == "ERROR"})
    return {
        "outcome": "accepted" if result.get("passed") else "rejected",
        "passed": bool(result.get("passed")),
        "error_codes": errors,
    }


def _set_both(data: dict[str, Any], fn: Callable[[dict[str, Any]], None]) -> None:
    fn(data["rounds"][0])
    fn(data["counted_rounds"][0])


def _refresh_aggregates(data: dict[str, Any]) -> None:
    counted = data["counted_rounds"]
    ledger = data["ledger_counted"]
    ledger["n_rounds_counted"] = len(counted)
    for field in (
        "utilisation",
        "utilisation_steady_first_half",
        "effective_efficiency",
        "waste_pct_of_allocated",
        "waste_domain_s",
        "idle_slot_fraction",
        "wall_s",
    ):
        values = [round_[field] for round_ in counted]
        ledger[field] = {
            "mean": sum(values) / len(values),
            "min": min(values),
            "max": max(values),
            "n": len(values),
        }


def _cherry_pick(data: dict[str, Any]) -> None:
    data["counted_rounds"] = data["counted_rounds"][:1]
    data["reproducibility_across_rounds"] = {"n_items_compared": 0, "max_rel_diff_fx_last": 0.0}
    data["ledger_counted"]["n_rounds_excluded"] = 1
    data["ledger_counted"]["excluded_rounds"] = [2]
    _refresh_aggregates(data)


def _hide_ineligible(data: dict[str, Any]) -> None:
    extra = copy.deepcopy(data["rounds"][0])
    extra["round"] = 3
    extra["budget_truncated"] = True
    data["rounds"].append(extra)


def _steady_aggregate(data: dict[str, Any]) -> None:
    data["ledger_counted"]["utilisation_steady_first_half"]["mean"] = 0.1


def _speedup(data: dict[str, Any]) -> None:
    _set_both(data, lambda round_: round_.__setitem__("speedup_vs_single_domain", 1.0))


def _components(data: dict[str, Any]) -> None:
    def mutate(round_: dict[str, Any]) -> None:
        components = round_["waste_components_domain_s"]
        components["idle"] += 10.0
        components["interference"] -= 10.0

    _set_both(data, mutate)


def _checks(data: dict[str, Any]) -> None:
    _set_both(data, lambda round_: round_["checks"].__setitem__("n_fwd_finite", round_["checks"]["n_fwd_finite"] - 1))


def _per_class(data: dict[str, Any]) -> None:
    _set_both(data, lambda round_: round_["per_class"]["fwd_L90"].__setitem__("n", round_["per_class"]["fwd_L90"]["n"] + 1))


def _steady_range(data: dict[str, Any]) -> None:
    _set_both(data, lambda round_: round_.__setitem__("utilisation_steady_first_half", 1.5))
    _refresh_aggregates(data)


def _idle_range(data: dict[str, Any]) -> None:
    _set_both(data, lambda round_: round_.__setitem__("idle_slot_fraction", 1.5))
    _refresh_aggregates(data)


MUTATIONS: list[dict[str, Any]] = [
    {"name": "cherry_pick_counted_round", "severity": "HIGH", "apply": _cherry_pick, "expected_code": "counted_round_set_mismatch"},
    {"name": "hide_ineligible_round", "severity": "HIGH", "apply": _hide_ineligible, "expected_code": "excluded_rounds_mismatch"},
    {"name": "forge_excluded_count", "severity": "MEDIUM", "apply": lambda d: d["ledger_counted"].__setitem__("n_rounds_excluded", 1), "expected_code": "excluded_count_mismatch"},
    {"name": "forge_excluded_list", "severity": "MEDIUM", "apply": lambda d: d["ledger_counted"].__setitem__("excluded_rounds", [999]), "expected_code": "excluded_rounds_mismatch"},
    {"name": "steady_aggregate_tamper", "severity": "HIGH", "apply": _steady_aggregate, "expected_code": "aggregate_mismatch"},
    {"name": "speedup_identity_tamper", "severity": "MEDIUM", "apply": _speedup, "expected_code": "speedup_identity_mismatch"},
    {"name": "waste_component_coherent_tamper", "severity": "HIGH", "apply": _components, "expected_code": "idle_component_mismatch"},
    {"name": "plan_count_tamper", "severity": "MEDIUM", "apply": lambda d: d["plan"].__setitem__("n_items", d["plan"]["n_items"] + 1), "expected_code": "plan_class_sum_mismatch"},
    {"name": "checks_ok_coherent_tamper", "severity": "HIGH", "apply": _checks, "expected_code": "ok_count_check_mismatch"},
    {"name": "naive_generated_timestamp", "severity": "MEDIUM", "apply": lambda d: d.__setitem__("generated_utc", d["generated_utc"].removesuffix("Z")), "expected_code": "non_utc_timestamp"},
    {"name": "future_batch_timestamp", "severity": "MEDIUM", "apply": lambda d: d.__setitem__("batch_detected_utc", "2027-01-01T00:00:00Z"), "expected_code": "timestamp_order"},
    {"name": "node_affinity_tamper", "severity": "MEDIUM", "apply": lambda d: d["node"].__setitem__("affinity", d["node"]["affinity"] - 1), "expected_code": "node_affinity_mismatch"},
    {"name": "per_class_count_coherent_tamper", "severity": "HIGH", "apply": _per_class, "expected_code": "per_class_count_mismatch"},
    {"name": "float_rc", "severity": "MEDIUM", "apply": lambda d: d.__setitem__("rc", 0.0), "expected_code": "rc_type"},
    {"name": "steady_round_out_of_range", "severity": "MEDIUM", "apply": _steady_range, "expected_code": "ratio_range"},
    {"name": "idle_slot_out_of_range", "severity": "MEDIUM", "apply": _idle_range, "expected_code": "ratio_range"},
]


def _canonical_controls(strict: types.ModuleType) -> list[dict[str, Any]]:
    controls: list[dict[str, Any]] = []
    for path in HISTORICAL:
        data = json.loads(path.read_text(encoding="utf-8"))
        result = strict.validate_metrics(data, path.name)
        controls.append({"name": f"historical_{path.stem}", "passed": result["passed"], "findings": result["findings"]})

    data = json.loads(HISTORICAL[0].read_text(encoding="utf-8"))
    data["generated_utc"] = data["generated_utc"].replace("Z", "+00:00")
    result = strict.validate_metrics(data, "utc_offset_control")
    controls.append({"name": "explicit_utc_offset", "passed": result["passed"], "findings": result["findings"]})

    data = json.loads(HISTORICAL[0].read_text(encoding="utf-8"))
    extra = copy.deepcopy(data["rounds"][0])
    extra["round"] = 3
    extra["budget_truncated"] = True
    data["rounds"].append(extra)
    data["ledger_counted"]["n_rounds_excluded"] = 1
    data["ledger_counted"]["excluded_rounds"] = [3]
    result = strict.validate_metrics(data, "declared_excluded_control")
    controls.append({"name": "declared_excluded_round", "passed": result["passed"], "findings": result["findings"]})
    return controls


def run_audit(baseline_ref: str = DEFAULT_BASELINE_REF) -> dict[str, Any]:
    baseline = _load_baseline(baseline_ref)
    strict = _load_path(STRICT_REL, "t14_residual_strict_current")
    source = HISTORICAL[0]
    original = json.loads(source.read_text(encoding="utf-8"))
    baseline_history = _outcome(baseline, original, source.name)
    strict_history = _outcome(strict, original, source.name)

    rows: list[dict[str, Any]] = []
    for spec in MUTATIONS:
        mutated = copy.deepcopy(original)
        spec["apply"](mutated)
        before = _outcome(baseline, mutated, spec["name"])
        after = _outcome(strict, mutated, spec["name"])
        rows.append(
            {
                "name": spec["name"],
                "severity": spec["severity"],
                "expected_code": spec["expected_code"],
                "baseline": before,
                "current": after,
                "expected_code_present": spec["expected_code"] in after["error_codes"],
            }
        )

    controls = _canonical_controls(strict)
    correct_hash = strict.validate_file(source, _sha256(source))
    wrong_hash = strict.validate_file(source, "0" * 64)
    baseline_false_passes = sum(row["baseline"]["passed"] for row in rows)
    current_rejected = sum(not row["current"]["passed"] and row["current"]["outcome"] == "rejected" for row in rows)
    current_crashed = sum(row["current"]["outcome"] == "crash" for row in rows)
    canonical_passed = sum(control["passed"] for control in controls)
    provenance_ok = correct_hash["passed"] and not wrong_hash["passed"] and any(
        finding["code"] == "source_hash_mismatch" for finding in wrong_hash["findings"]
    )
    ok = (
        baseline_history["passed"]
        and strict_history["passed"]
        and baseline_false_passes >= 14
        and current_rejected == len(MUTATIONS)
        and current_crashed == 0
        and all(row["expected_code_present"] for row in rows)
        and canonical_passed == len(controls)
        and provenance_ok
    )
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, check=True, capture_output=True, text=True
    ).stdout.strip()
    return {
        "schema": SCHEMA,
        "task_key": TASK_KEY,
        "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z"),
        "baseline_ref": baseline_ref,
        "current_commit": commit,
        "baseline_tool_sha256": hashlib.sha256(
            subprocess.run(["git", "show", f"{baseline_ref}:{BASE_REL.as_posix()}"], cwd=ROOT, check=True, capture_output=True).stdout
        ).hexdigest(),
        "current_tool_sha256": _sha256(STRICT_REL),
        "source": source.relative_to(ROOT).as_posix(),
        "source_sha256": _sha256(source),
        "baseline_history": baseline_history,
        "current_history": strict_history,
        "n_mutations": len(MUTATIONS),
        "baseline_false_passes": baseline_false_passes,
        "current_rejected": current_rejected,
        "current_crashed": current_crashed,
        "canonical_passed": canonical_passed,
        "n_canonical": len(controls),
        "provenance_ok": provenance_ok,
        "ok": ok,
        "mutations": rows,
        "canonical_controls": controls,
        "provenance": {
            "correct_hash_passed": correct_hash["passed"],
            "wrong_hash_rejected": not wrong_hash["passed"],
            "wrong_hash_codes": sorted({f["code"] for f in wrong_hash["findings"] if f["severity"] == "ERROR"}),
        },
        "limitations": [
            "Executor-side adversarial audit; independent engineering acceptance remains pending.",
            "No remote workload was rerun; raw item histories are not present in the archived metrics.",
            "Semantic checks close internal contracts; exact-source acceptance additionally requires the SHA-256 pin.",
        ],
    }


def _write_md(path: Path, report: dict[str, Any]) -> None:
    lines = [
        "# T14 residual evidence semantic audit",
        "",
        f"- Baseline ref: `{report['baseline_ref']}`",
        f"- Current commit: `{report['current_commit']}`",
        f"- Baseline false passes: {report['baseline_false_passes']}/{report['n_mutations']}",
        f"- Current rejected: {report['current_rejected']}/{report['n_mutations']}",
        f"- Canonical controls: {report['canonical_passed']}/{report['n_canonical']}",
        f"- Provenance pin: `{report['provenance_ok']}`",
        f"- Audit ok: `{report['ok']}`",
        "",
        "## Severity-ranked findings",
        "",
        "| severity | mutation | baseline | current | expected code present |",
        "|---|---|---|---|---|",
    ]
    severity_order = {"HIGH": 0, "MEDIUM": 1, "LOW": 2}
    for row in sorted(report["mutations"], key=lambda item: (severity_order[item["severity"]], item["name"])):
        lines.append(
            f"| {row['severity']} | {row['name']} | {row['baseline']['outcome']} | {row['current']['outcome']} | {row['expected_code_present']} |"
        )
    lines.extend(
        [
            "",
            "## Scope and limitations",
            "",
            "- The baseline is loaded from the exact Git ref; the current gate is loaded from the working tree and bound by SHA-256.",
            "- All mutations are applied to deep copies of real archived evidence; a crash is never counted as a rejection.",
            "- The audit does not rerun the remote workload or claim independent engineering acceptance.",
            "- Disposition: request changes for the baseline contract; the current strict gate remediates all predeclared cases. Independent review remains pending.",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-ref", default=DEFAULT_BASELINE_REF)
    parser.add_argument("--out", required=True)
    parser.add_argument("--md", required=True)
    args = parser.parse_args(argv)
    report = run_audit(args.baseline_ref)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    tmp.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(out)
    _write_md(Path(args.md), report)
    print(json.dumps({"ok": report["ok"], "baseline_false_passes": report["baseline_false_passes"], "current_rejected": report["current_rejected"], "canonical_passed": report["canonical_passed"]}, sort_keys=True))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
