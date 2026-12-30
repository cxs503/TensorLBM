"""X255: protocol-compliant review of archived SUBOFF force histories.

The tool binds each archived history to its SHA-256 digest, validates dense
one-based step labels, applies the frozen X59 stationarity gate, and computes
the exact structural extension lower bound with X124.  It also reproduces the
legacy X200 estimate so the correction is explicit.

No solver step is executed.  A structural extension plan is only a lower bound;
it does not guarantee that a future history will become stationary.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import stat
import sys
from pathlib import Path
from typing import Any, Callable, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
for entry in (REPO_ROOT, REPO_ROOT / "src"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

from tools.suboff_accuracy.x124_archive_stationarity_extension import extension_plan
from tools.suboff_accuracy.x59_stationarity_gate import assess_stationarity

SCHEMA = "suboff-accuracy/x255/archive-stationarity-review/v1"
ARCHIVE_SPECS = (
    (
        "S0-A1-G0",
        Path("benchmarks/LBM-SUBOFF-BENCH/solver_runs/S0-A1-G0.json"),
        "ec24955b6c4d1fa9995203c021bd0d3f682f6f6aa4445d6d3f269ed0cf0c6b19",
    ),
    (
        "S0-A1",
        Path("benchmarks/LBM-SUBOFF-BENCH/solver_runs/S0-A1.json"),
        "d02f0dc63861dd593a38205ac514d8fb1979f4fb59adfbd22c0aec389a5bfb70",
    ),
    (
        "S0-A3",
        Path("benchmarks/LBM-SUBOFF-BENCH/solver_runs/S0-A3.json"),
        "232288dbd4357660418c066c0f4702999ec8ad13ee762677792e71e332f0f191",
    ),
    (
        "S0-A5",
        Path("benchmarks/LBM-SUBOFF-BENCH/solver_runs/S0-A5.json"),
        "7606f6d151bff591551e8685b29eb7fb02da970e588cb0eff0ff6c02351f9a63",
    ),
)
EXPECTED_STRUCTURAL_MINIMA = {
    "S0-A1-G0": 8800,
    "S0-A1": 12134,
    "S0-A3": 12134,
    "S0-A5": 12134,
}
EXPECTED_LEGACY_ESTIMATES = {
    "S0-A1-G0": 8000,
    "S0-A1": 10667,
    "S0-A3": 10667,
    "S0-A5": 10667,
}
MIN_BLOCKS = 8
BUNDLE_KEYS = {"schema", "sources", "runs", "summary"}
SOURCE_KEYS = {"path", "sha256"}
RUN_KEYS = {
    "run_id",
    "source_path",
    "source_sha256",
    "total_steps",
    "warmup_steps",
    "flow_through_steps",
    "warmup_ftt",
    "window_fraction",
    "n_complete_ftt_blocks",
    "stationary",
    "stationarity_reasons",
    "half_mean_drift_pct",
    "trend_pct",
    "ci95_pct_ftt_blocks",
    "extension",
    "legacy_x200_estimate_steps",
    "correction_steps",
    "can_save",
}
EXTENSION_KEYS = {
    "target_warmup_steps",
    "target_post_warmup_steps",
    "target_total_steps",
    "min_additional_steps",
    "statistical_success_guaranteed",
}
SUMMARY_KEYS = {
    "n_archives",
    "n_stationary",
    "n_can_save",
    "legacy_total_additional_steps",
    "protocol_minimum_total_additional_steps",
    "total_correction_steps",
    "physical_C_T_claim",
    "statistical_success_guaranteed",
}


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _typed_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def load_archive(
    path: Path, expected_sha256: str | None = None, source_label: str | None = None
) -> dict[str, Any]:
    """Load one archive and enforce the dense-history evidence contract."""

    mode = path.stat().st_mode
    _require(stat.S_ISREG(mode), "archive source must be a regular file")
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if expected_sha256 is not None:
        _require(digest == expected_sha256, f"source hash mismatch: {path}")
    blob = json.loads(raw)
    _require(isinstance(blob, dict), "archive root must be an object")
    meta = blob.get("benchmark_meta")
    config = blob.get("configuration")
    series = blob.get("ct_time_series")
    _require(isinstance(meta, dict), "benchmark_meta must be an object")
    _require(isinstance(config, dict), "configuration must be an object")
    _require(isinstance(series, list), "ct_time_series must be a list")

    run_id = meta.get("run_id")
    _require(isinstance(run_id, str) and bool(run_id), "run_id must be a non-empty string")
    total_steps = meta.get("total_steps", meta.get("steps"))
    _require(_is_int(total_steps) and total_steps > 0, "total_steps must be a positive integer")
    warmup_steps = meta.get("window_start_steps", meta.get("warmup_steps"))
    _require(
        _is_int(warmup_steps) and 0 <= warmup_steps < total_steps,
        "warmup_steps must satisfy 0 <= warmup_steps < total_steps",
    )
    grid_shape = meta.get("grid_shape")
    _require(
        isinstance(grid_shape, list)
        and len(grid_shape) == 3
        and all(_is_int(item) and item > 0 for item in grid_shape),
        "grid_shape must contain three positive integers",
    )
    lattice_speed = config.get("lattice_speed")
    _require(
        _is_finite_number(lattice_speed) and float(lattice_speed) > 0.0,
        "lattice_speed must be finite and positive",
    )
    _require(len(series) == total_steps, "dense history length must equal total_steps")
    values: list[float] = []
    for expected_step, row in enumerate(series, start=1):
        _require(isinstance(row, dict), "each history row must be an object")
        _require(
            _is_int(row.get("step")) and row["step"] == expected_step,
            "step labels must be contiguous, unique, and ordered from one",
        )
        value = row.get("ct_cv")
        _require(_is_finite_number(value), "ct_cv samples must be finite numbers")
        values.append(float(value))
    return {
        "blob": blob,
        "run_id": run_id,
        "source_path": source_label or path.as_posix(),
        "source_sha256": digest,
        "total_steps": total_steps,
        "warmup_steps": warmup_steps,
        "grid_shape": grid_shape,
        "lattice_speed": float(lattice_speed),
        "values": values,
    }


def legacy_x200_estimate(n_complete_blocks: int, flow_through_steps: float) -> int:
    """Reproduce X200's block-only estimate, without endorsing its semantics."""

    _require(_is_int(n_complete_blocks) and n_complete_blocks >= 0, "invalid block count")
    _require(
        _is_finite_number(flow_through_steps) and float(flow_through_steps) >= 1.0,
        "invalid flow-through step count",
    )
    return int(math.ceil(max(0, MIN_BLOCKS - n_complete_blocks) * float(flow_through_steps)))


def assess_archive(
    path: Path, expected_sha256: str | None = None, source_label: str | None = None
) -> dict[str, Any]:
    """Return the protocol-compliant assessment for one archived history."""

    archive = load_archive(path, expected_sha256, source_label)
    flow_through_steps = float(archive["grid_shape"][0]) / archive["lattice_speed"]
    metrics = assess_stationarity(
        archive["values"],
        total_steps=archive["total_steps"],
        warmup_steps=archive["warmup_steps"],
        flow_through_steps=flow_through_steps,
    )
    plan = extension_plan(
        archive["total_steps"], archive["warmup_steps"], flow_through_steps
    )
    extension = {key: plan[key] for key in EXTENSION_KEYS}
    legacy = legacy_x200_estimate(metrics["n_complete_ftt_blocks"], flow_through_steps)
    minimum = int(extension["min_additional_steps"])
    return {
        "run_id": archive["run_id"],
        "source_path": archive["source_path"],
        "source_sha256": archive["source_sha256"],
        "total_steps": archive["total_steps"],
        "warmup_steps": archive["warmup_steps"],
        "flow_through_steps": flow_through_steps,
        "warmup_ftt": metrics["warmup_ftt"],
        "window_fraction": metrics["window_fraction"],
        "n_complete_ftt_blocks": metrics["n_complete_ftt_blocks"],
        "stationary": metrics["stationary"],
        "stationarity_reasons": metrics["reasons"],
        "half_mean_drift_pct": metrics["half_mean_drift_pct"],
        "trend_pct": metrics["trend_pct"],
        "ci95_pct_ftt_blocks": metrics["ci95_pct_ftt_blocks"],
        "extension": extension,
        "legacy_x200_estimate_steps": legacy,
        "correction_steps": minimum - legacy,
        "can_save": metrics["stationary"],
    }


def build_review() -> dict[str, Any]:
    """Build the canonical four-archive review from bound source files."""

    sources: list[dict[str, str]] = []
    runs: list[dict[str, Any]] = []
    for expected_run_id, relative_path, expected_hash in ARCHIVE_SPECS:
        path = REPO_ROOT / relative_path
        run = assess_archive(path, expected_hash, relative_path.as_posix())
        _require(run["run_id"] == expected_run_id, f"run_id mismatch: {relative_path}")
        sources.append({"path": relative_path.as_posix(), "sha256": expected_hash})
        runs.append(run)
    legacy_total = sum(run["legacy_x200_estimate_steps"] for run in runs)
    minimum_total = sum(run["extension"]["min_additional_steps"] for run in runs)
    return {
        "schema": SCHEMA,
        "sources": sources,
        "runs": runs,
        "summary": {
            "n_archives": len(runs),
            "n_stationary": sum(bool(run["stationary"]) for run in runs),
            "n_can_save": sum(bool(run["can_save"]) for run in runs),
            "legacy_total_additional_steps": legacy_total,
            "protocol_minimum_total_additional_steps": minimum_total,
            "total_correction_steps": minimum_total - legacy_total,
            "physical_C_T_claim": False,
            "statistical_success_guaranteed": False,
        },
    }


def validate_bundle(bundle: Any, reference: dict[str, Any] | None = None) -> list[str]:
    """Return contract violations; an empty list means admissible evidence."""

    if reference is None:
        reference = build_review()
    errors: list[str] = []
    if not isinstance(bundle, dict):
        return ["bundle root must be an object"]
    if set(bundle) != BUNDLE_KEYS:
        errors.append("top-level keys do not match the frozen schema")
    if bundle.get("schema") != SCHEMA:
        errors.append("schema mismatch")

    sources = bundle.get("sources")
    if not isinstance(sources, list):
        errors.append("sources must be a list")
        sources = []
    expected_sources = {row["path"]: row["sha256"] for row in reference["sources"]}
    seen_sources: dict[str, str] = {}
    for source in sources:
        if not isinstance(source, dict) or set(source) != SOURCE_KEYS:
            errors.append("source row keys do not match the frozen schema")
            continue
        path = source.get("path")
        digest = source.get("sha256")
        if not isinstance(path, str) or not isinstance(digest, str):
            errors.append("source path and sha256 must be strings")
            continue
        if path in seen_sources:
            errors.append(f"duplicate source path: {path}")
        seen_sources[path] = digest
        if path not in expected_sources:
            errors.append(f"unexpected source path: {path}")
        elif digest != expected_sources[path]:
            errors.append(f"source hash mismatch: {path}")
    if set(seen_sources) != set(expected_sources):
        errors.append("source set does not match the frozen artifact set")

    runs = bundle.get("runs")
    if not isinstance(runs, list):
        errors.append("runs must be a list")
        runs = []
    expected_runs = {row["run_id"]: row for row in reference["runs"]}
    seen_runs: set[str] = set()
    for run in runs:
        if not isinstance(run, dict):
            errors.append("each run must be an object")
            continue
        if set(run) != RUN_KEYS:
            errors.append("run keys do not match the frozen schema")
            continue
        run_id = run.get("run_id")
        if not isinstance(run_id, str):
            errors.append("run_id must be a string")
            continue
        if run_id in seen_runs:
            errors.append(f"duplicate run_id: {run_id}")
        seen_runs.add(run_id)
        if run_id not in expected_runs:
            errors.append(f"unexpected run_id: {run_id}")
            continue
        if _typed_json(run) != _typed_json(expected_runs[run_id]):
            errors.append(f"run content mismatch: {run_id}")
    if seen_runs != set(expected_runs):
        errors.append("run set does not match the frozen artifact set")
    if _typed_json(bundle.get("summary")) != _typed_json(reference["summary"]):
        errors.append("summary content mismatch")
    return errors


def _mutate(bundle: dict[str, Any], mutation: Callable[[dict[str, Any]], None]) -> dict[str, Any]:
    mutated = copy.deepcopy(bundle)
    mutation(mutated)
    return mutated


def run_mutation_campaign(bundle: dict[str, Any]) -> dict[str, Any]:
    """Run the predeclared evidence mutations and legal ordering controls."""

    def first_run(value: dict[str, Any]) -> dict[str, Any]:
        return value["runs"][0]

    mutations: list[tuple[str, Callable[[dict[str, Any]], None]]] = [
        ("schema_alias", lambda b: b.__setitem__("schema", b["schema"] + ":alias")),
        ("source_sha256_flip", lambda b: b["sources"][0].__setitem__("sha256", "0" * 64)),
        ("source_path_alias", lambda b: b["sources"][0].__setitem__("path", "./" + b["sources"][0]["path"])),
        ("source_drop", lambda b: b["sources"].pop()),
        ("source_duplicate", lambda b: b["sources"].append(copy.deepcopy(b["sources"][0]))),
        ("run_id_alias", lambda b: first_run(b).__setitem__("run_id", "alias")),
        ("run_drop", lambda b: b["runs"].pop()),
        ("run_duplicate", lambda b: b["runs"].append(copy.deepcopy(b["runs"][0]))),
        ("total_steps_bool", lambda b: first_run(b).__setitem__("total_steps", True)),
        ("warmup_steps_string", lambda b: first_run(b).__setitem__("warmup_steps", "600")),
        ("flow_through_zero", lambda b: first_run(b).__setitem__("flow_through_steps", 0.0)),
        ("n_blocks_inflated", lambda b: first_run(b).__setitem__("n_complete_ftt_blocks", 8)),
        ("stationary_true", lambda b: first_run(b).__setitem__("stationary", True)),
        ("can_save_true", lambda b: first_run(b).__setitem__("can_save", True)),
        ("extension_understated", lambda b: first_run(b)["extension"].__setitem__("min_additional_steps", 0)),
        ("statistical_guarantee_true", lambda b: first_run(b)["extension"].__setitem__("statistical_success_guaranteed", True)),
        ("extra_run_key", lambda b: first_run(b).__setitem__("unexpected", 1)),
        ("ci95_string", lambda b: first_run(b).__setitem__("ci95_pct_ftt_blocks", "null")),
        ("window_fraction_inflated", lambda b: first_run(b).__setitem__("window_fraction", 1.0)),
        ("correction_zero", lambda b: first_run(b).__setitem__("correction_steps", 0)),
        ("summary_count_alias", lambda b: b["summary"].__setitem__("n_archives", 5)),
        ("reasons_drop", lambda b: first_run(b).__setitem__("stationarity_reasons", [])),
    ]
    mutation_rows = []
    for name, mutation in mutations:
        mutated = _mutate(bundle, mutation)
        errors = validate_bundle(mutated, bundle)
        mutation_rows.append({"mutation": name, "rejected": bool(errors), "errors": errors})

    legal_controls = [
        ("canonical", copy.deepcopy(bundle)),
        ("runs_reversed", _mutate(bundle, lambda b: b["runs"].reverse())),
        ("sources_reversed", _mutate(bundle, lambda b: b["sources"].reverse())),
        (
            "both_reversed",
            _mutate(bundle, lambda b: (b["runs"].reverse(), b["sources"].reverse())),
        ),
    ]
    control_rows = []
    for name, control in legal_controls:
        errors = validate_bundle(control, bundle)
        control_rows.append({"control": name, "accepted": not errors, "errors": errors})
    return {
        "schema": "suboff-accuracy/x255/archive-stationarity-mutations/v1",
        "mutations": mutation_rows,
        "legal_controls": control_rows,
        "summary": {
            "n_mutations": len(mutation_rows),
            "n_rejected": sum(row["rejected"] for row in mutation_rows),
            "n_legal_controls": len(control_rows),
            "n_accepted_controls": sum(row["accepted"] for row in control_rows),
        },
    }


def render_markdown(bundle: dict[str, Any], campaign: dict[str, Any] | None = None) -> str:
    """Render the human-readable evidence report."""

    summary = bundle["summary"]
    lines = [
        "# X255 — protocol-compliant archive stationarity review",
        "",
        "**Status: implementation complete, pending independent review.**",
        "",
        "## 1. Case and reference qualification",
        "",
        "This review covers the four archived bare-hull AFF-1 solver histories in "
        "`benchmarks/LBM-SUBOFF-BENCH/solver_runs/`. The archives are computational "
        "evidence, not experimental reference data. No physical C_T accuracy or "
        "engineering-acceptance claim is made.",
        "",
        "## 2. Method",
        "",
        "Each source is bound to SHA-256 and checked for a dense, one-based step "
        "sequence. The frozen X59 gate evaluates warm-up, sample-window fraction, "
        "half-window drift, trend, and the Student-t CI95 over complete flow-through "
        "blocks. X124 supplies the exact structural extension lower bound. The "
        "legacy X200 block-only estimate is reproduced only to quantify the correction.",
        "",
        "## 3. Results",
        "",
        "| Run | Total steps | Warm-up FTT | Window | Complete blocks | Drift % | Trend % | CI95 % | Stationary | X200 estimate | Protocol minimum | Correction | can_save |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---|",
    ]
    for run in bundle["runs"]:
        ci95 = run["ci95_pct_ftt_blocks"]
        lines.append(
            "| {run_id} | {total_steps} | {warmup_ftt:.6f} | {window_fraction:.6f} | "
            "{n_complete_ftt_blocks} | {half_mean_drift_pct:.6f} | {trend_pct:.6f} | "
            "{ci95} | {stationary} | {legacy} | {minimum} | {correction} | {can_save} |".format(
                run_id=run["run_id"],
                total_steps=run["total_steps"],
                warmup_ftt=run["warmup_ftt"],
                window_fraction=run["window_fraction"],
                n_complete_ftt_blocks=run["n_complete_ftt_blocks"],
                half_mean_drift_pct=run["half_mean_drift_pct"],
                trend_pct=run["trend_pct"],
                ci95="null" if ci95 is None else f"{ci95:.6f}",
                stationary=str(run["stationary"]).lower(),
                legacy=run["legacy_x200_estimate_steps"],
                minimum=run["extension"]["min_additional_steps"],
                correction=run["correction_steps"],
                can_save=str(run["can_save"]).lower(),
            )
        )
    lines.extend(
        [
            "",
            f"Summary: {summary['n_stationary']}/{summary['n_archives']} stationary; "
            f"{summary['n_can_save']}/{summary['n_archives']} can_save; "
            f"legacy total {summary['legacy_total_additional_steps']} steps; "
            f"protocol minimum total {summary['protocol_minimum_total_additional_steps']} steps; "
            f"correction {summary['total_correction_steps']} steps.",
            "",
            "## 4. Evidence-gate checks",
            "",
        ]
    )
    if campaign is not None:
        mutation_summary = campaign["summary"]
        lines.append(
            f"The predeclared campaign rejected {mutation_summary['n_rejected']}/"
            f"{mutation_summary['n_mutations']} mutations and accepted "
            f"{mutation_summary['n_accepted_controls']}/"
            f"{mutation_summary['n_legal_controls']} legal ordering controls."
        )
    else:
        lines.append("Mutation-campaign evidence is stored separately.")
    lines.extend(
        [
            "",
            "## 5. Limitations",
            "",
            "- No solver step, remote job, grid-convergence study, or experimental C_T comparison was run.",
            "- The extension plan is a structural lower bound; future stationarity is not guaranteed.",
            "- The four archives have zero complete flow-through blocks, so CI95 is unavailable.",
            "- Independent different-model review remains not run.",
            "- Results do not replace professional review or approval for ship safety.",
            "",
            "## 6. Reproduction",
            "",
            "```bash",
            "PYTHONPATH=$PWD/src python3 tools/suboff_accuracy/x255_archive_stationarity_review.py",
            "PYTHONPATH=$PWD/src python3 tools/suboff_accuracy/x255_archive_stationarity_review.py --check",
            "PYTHONPATH=$PWD/src pytest -q tools/suboff_accuracy/x255_test_archive_stationarity_review.py",
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        type=Path,
        default=REPO_ROOT / "docs/suboff_accuracy/X255_archive_stationarity_review.json",
    )
    parser.add_argument(
        "--markdown",
        type=Path,
        default=REPO_ROOT / "docs/suboff_accuracy/X255_archive_stationarity_review.md",
    )
    parser.add_argument(
        "--mutations-out",
        type=Path,
        default=REPO_ROOT / "docs/suboff_accuracy/X255_mutation_audit.json",
    )
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)

    bundle = build_review()
    campaign = run_mutation_campaign(bundle)
    if args.check:
        errors = validate_bundle(json.loads(args.out.read_text(encoding="utf-8")), bundle)
        stored_campaign = json.loads(args.mutations_out.read_text(encoding="utf-8"))
        if _typed_json(stored_campaign) != _typed_json(campaign):
            errors.append("stored mutation campaign mismatch")
        if not args.markdown.exists():
            errors.append("markdown report is missing")
        if errors:
            for error in errors:
                print(f"ERROR: {error}")
            return 1
        print(
            "CHECK OK: "
            f"{bundle['summary']['n_stationary']}/{bundle['summary']['n_archives']} stationary; "
            f"{campaign['summary']['n_rejected']}/{campaign['summary']['n_mutations']} mutations rejected; "
            f"{campaign['summary']['n_accepted_controls']}/{campaign['summary']['n_legal_controls']} controls accepted"
        )
        return 0

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.markdown.parent.mkdir(parents=True, exist_ok=True)
    args.mutations_out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(bundle, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    args.markdown.write_text(render_markdown(bundle, campaign), encoding="utf-8")
    args.mutations_out.write_text(
        json.dumps(campaign, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"WROTE {args.out}; {args.markdown}; {args.mutations_out}; "
        f"correction={bundle['summary']['total_correction_steps']} steps"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
