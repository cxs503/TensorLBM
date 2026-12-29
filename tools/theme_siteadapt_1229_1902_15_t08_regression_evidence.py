#!/usr/bin/env python3
"""Reproduce the evidence bundle for the cross-run throughput regression gate.

The script

1. runs the CPU GEMM microbenchmark ``--runs`` times in fresh subprocesses and
   ``--noise-runs`` further times for the run-to-run noise characterisation,
2. compares the archived baseline with every fresh run and every fresh run with
   every other fresh run (plus one self comparison),
3. builds a noise matrix over all ordered pairs of fresh runs (per-route ratio
   spread and how often the predeclared threshold fires),
4. runs the predeclared mutation battery on a real pair,
5. sweeps a synthetic uniform slowdown of one real run to show where the
   predeclared threshold flips,

and writes the gate reports plus summary JSON and Markdown files.  The
synthetic sweep is a gate characterisation, not a performance measurement;
every real timing in the bundle comes from a real benchmark run.
"""

from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import os
import statistics
import subprocess
import sys
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
GATE_PATH = REPO / "tools" / "theme_siteadapt_1229_1902_15_t08_regression_gate.py"
BENCHMARK_PATH = REPO / "benchmarks" / "t08_cpu_gemm_micro_history" / "theme_siteadapt_t08_micro.py"
DEFAULT_ARCHIVE = REPO / "docs" / "evidence" / "theme_siteadapt_t08" / "micro.json"
SENSITIVITY_FACTORS = (1.05, 1.10, 1.20, 1.25, 1.30, 1.50, 2.00, 3.00)


def _load_gate():
    spec = importlib.util.spec_from_file_location("t08_regression_gate", GATE_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


GATE = _load_gate()


def run_benchmark(out_path: Path, threads: int, repeats: int) -> dict[str, Any]:
    """Run the microbenchmark once in a fresh subprocess and load its report."""
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO / "src")
    env.setdefault("OMP_NUM_THREADS", str(threads))
    proc = subprocess.run(
        [
            sys.executable,
            str(BENCHMARK_PATH),
            "--out",
            str(out_path),
            "--threads",
            str(threads),
            "--repeats",
            str(repeats),
        ],
        capture_output=True,
        text=True,
        env=env,
        cwd=str(REPO),
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"microbenchmark failed with rc={proc.returncode}: {proc.stdout[-400:]}")
    return GATE.load_report(out_path)


def _loadavg() -> list[float]:
    try:
        return [round(value, 2) for value in os.getloadavg()]
    except OSError:  # pragma: no cover - platform dependent
        return []


def _row_label(row: dict[str, Any]) -> str:
    return f"{row['precision']}{row['shape']}/{row['route']}"


def _pair_summary(label: str, result: dict[str, Any]) -> dict[str, Any]:
    summary = result["summary"]
    return {
        "pair": label,
        "status": summary["status"],
        "compared_count": summary["compared_count"],
        "regressed_count": summary["regressed_count"],
        "improved_count": summary["improved_count"],
        "max_ratio": summary["max_ratio"],
        "min_ratio": summary["min_ratio"],
        "median_ratio": summary["median_ratio"],
        "comparability_reasons": result["comparability"]["reasons"],
        "regressed_rows": [
            _row_label(row) for row in result["rows"] if row["verdict"] == GATE.VERDICT_REGRESSED
        ],
        "row_ratios": {
            _row_label(row): row["median_ratio"]
            for row in result["rows"]
            if row["verdict"] != GATE.VERDICT_SKIPPED
        },
    }


def _noise_matrix(
    reports: dict[str, dict[str, Any]],
    names: list[str],
    archive: dict[str, Any],
    thresholds: dict[str, Any],
) -> dict[str, Any]:
    """Compare every ordered pair of fresh runs and summarise the spread."""
    per_route: dict[str, list[float]] = {}
    regressed_routes: dict[str, int] = {}
    status_counts: dict[str, int] = {}
    flagged: list[dict[str, Any]] = []
    pair_count = 0
    for base_name in names:
        for cand_name in names:
            if base_name == cand_name:
                continue
            pair_count += 1
            result = GATE.evaluate(
                reports[base_name],
                reports[cand_name],
                max_ratio=thresholds["max_ratio"],
                min_delta_ns=thresholds["min_delta_ns"],
                baseline_source=f"{base_name}.json",
                candidate_source=f"{cand_name}.json",
            )
            status = str(result["summary"]["status"])
            status_counts[status] = status_counts.get(status, 0) + 1
            regressed_here = []
            for row in result["rows"]:
                if row["verdict"] == GATE.VERDICT_SKIPPED:
                    continue
                label = _row_label(row)
                per_route.setdefault(label, []).append(float(row["median_ratio"]))
                if row["verdict"] == GATE.VERDICT_REGRESSED:
                    regressed_routes[label] = regressed_routes.get(label, 0) + 1
                    regressed_here.append(label)
            if status == GATE.STATUS_REGRESSION:
                flagged.append(
                    {"baseline": base_name, "candidate": cand_name, "rows": regressed_here}
                )

    sweep_ratios = (1.25, 1.35, 1.50, 2.00)
    threshold_sweep: list[dict[str, Any]] = []
    for ratio in sweep_ratios:
        flagged_here = 0
        pair_total = 0
        for base_name in names:
            for cand_name in names:
                if base_name == cand_name:
                    continue
                pair_total += 1
                result = GATE.evaluate(
                    reports[base_name],
                    reports[cand_name],
                    max_ratio=ratio,
                    min_delta_ns=thresholds["min_delta_ns"],
                    baseline_source=f"{base_name}.json",
                    candidate_source=f"{cand_name}.json",
                )
                if result["summary"]["status"] == GATE.STATUS_REGRESSION:
                    flagged_here += 1
        threshold_sweep.append(
            {"max_ratio": ratio, "ordered_pairs": pair_total, "flagged_pairs": flagged_here}
        )

    archive_pairs = []
    for name in names:
        result = GATE.evaluate(
            archive,
            reports[name],
            max_ratio=thresholds["max_ratio"],
            min_delta_ns=thresholds["min_delta_ns"],
            baseline_source="archive.json",
            candidate_source=f"{name}.json",
        )
        archive_pairs.append(
            {
                "candidate": name,
                "status": result["summary"]["status"],
                "max_ratio": result["summary"]["max_ratio"],
                "regressed_rows": [
                    _row_label(row)
                    for row in result["rows"]
                    if row["verdict"] == GATE.VERDICT_REGRESSED
                ],
            }
        )

    per_baseline: dict[str, list[str]] = {}
    for entry in flagged:
        per_baseline.setdefault(entry["baseline"], []).append(entry["candidate"])
    confirmed = {
        baseline: sorted(candidates)
        for baseline, candidates in sorted(per_baseline.items())
        if len(candidates) >= 2
    }
    route_spread = {
        label: {
            "pair_count": len(values),
            "min_ratio": min(values),
            "max_ratio": max(values),
            "median_ratio": float(statistics.median(values)),
            "regressed_count": regressed_routes.get(label, 0),
        }
        for label, values in sorted(per_route.items())
    }
    return {
        "fresh_run_count": len(names),
        "ordered_pair_count": pair_count,
        "status_counts": status_counts,
        "flagged_pairs": flagged,
        "threshold_sweep": {
            "note": (
                "post-hoc operating characteristic of the predeclared gate; the shipped default "
                "stays at the predeclared max_ratio"
            ),
            "rows": threshold_sweep,
        },
        "per_baseline_flagged_candidates": {
            baseline: sorted(candidates) for baseline, candidates in sorted(per_baseline.items())
        },
        "confirmed_by_second_run": confirmed,
        "route_spread": route_spread,
        "archive_vs_fresh": archive_pairs,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", required=True, help="evidence directory")
    parser.add_argument("--archive", default=str(DEFAULT_ARCHIVE))
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--noise-runs", type=int, default=6)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--max-ratio", type=float, default=GATE.DEFAULT_MAX_RATIO)
    parser.add_argument("--min-delta-ns", type=int, default=GATE.DEFAULT_MIN_DELTA_NS)
    parser.add_argument(
        "--skip-benchmark",
        action="store_true",
        help="reuse run JSON files already present in the evidence directory",
    )
    args = parser.parse_args(argv)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    thresholds = {
        "max_ratio": args.max_ratio,
        "min_delta_ns": args.min_delta_ns,
        "require_disjoint": True,
    }

    archive = GATE.load_report(args.archive)
    reports: dict[str, dict[str, Any]] = {"archive": archive}
    loadavg: dict[str, list[float]] = {}
    previous_loadavg: dict[str, list[float]] = {}
    previous_summary = out / "gate_summary.json"
    if args.skip_benchmark and previous_summary.exists():
        try:
            previous = json.loads(previous_summary.read_text(encoding="utf-8"))
            for name, meta in previous.get("reports", {}).items():
                value = meta.get("loadavg_before_run")
                if isinstance(value, list):
                    previous_loadavg[name] = value
        except (OSError, ValueError):  # pragma: no cover - defensive
            previous_loadavg = {}
    fresh_names: list[str] = []
    for index in range(1, args.runs + 1):
        name = f"run{index}"
        path = out / f"fresh_run_{index}.json"
        if args.skip_benchmark and path.exists():
            reports[name] = GATE.load_report(path)
            loadavg[name] = previous_loadavg.get(name, [])
        else:
            loadavg[name] = _loadavg()
            reports[name] = run_benchmark(path, args.threads, args.repeats)
        fresh_names.append(name)
    for index in range(1, args.noise_runs + 1):
        name = f"noise{index}"
        path = out / f"noise_run_{index}.json"
        if args.skip_benchmark and path.exists():
            reports[name] = GATE.load_report(path)
            loadavg[name] = previous_loadavg.get(name, [])
        else:
            loadavg[name] = _loadavg()
            reports[name] = run_benchmark(path, args.threads, args.repeats)
        fresh_names.append(name)

    pairs: list[tuple[str, str, str]] = []
    for index in range(1, args.runs + 1):
        pairs.append((f"archive_vs_run{index}", "archive", f"run{index}"))
    for i in range(1, args.runs + 1):
        for j in range(i + 1, args.runs + 1):
            pairs.append((f"run{i}_vs_run{j}", f"run{i}", f"run{j}"))
    pairs.append(("run1_self", "run1", "run1"))

    pair_summaries: list[dict[str, Any]] = []
    for label, base_key, cand_key in pairs:
        result = GATE.evaluate(
            reports[base_key],
            reports[cand_key],
            max_ratio=args.max_ratio,
            min_delta_ns=args.min_delta_ns,
            baseline_source=f"{base_key}.json",
            candidate_source=f"{cand_key}.json",
        )
        (out / f"gate_{label}.json").write_text(
            json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        pair_summaries.append(_pair_summary(label, result))
        if label == f"archive_vs_run{args.runs}":
            (out / f"gate_{label}.md").write_text(GATE.render_markdown(result), encoding="utf-8")

    noise = _noise_matrix(reports, fresh_names, archive, thresholds)
    (out / "noise_matrix.json").write_text(
        json.dumps(noise, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )

    battery = GATE.run_mutations(
        archive,
        reports["run1"],
        max_ratio=args.max_ratio,
        min_delta_ns=args.min_delta_ns,
    )
    (out / "mutation_battery.json").write_text(
        json.dumps(battery, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )

    sensitivity: list[dict[str, Any]] = []
    for factor in SENSITIVITY_FACTORS:
        candidate = copy.deepcopy(reports["run1"])
        for row in candidate["rows"]:
            if row["available"]:
                GATE._scale_row_timing(row, factor)
        GATE._rescale_control_table(candidate)
        result = GATE.evaluate(
            archive,
            candidate,
            max_ratio=args.max_ratio,
            min_delta_ns=args.min_delta_ns,
            baseline_source="archive.json",
            candidate_source=f"run1_scaled_x{factor}",
        )
        sensitivity.append(
            {
                "factor": factor,
                "status": result["summary"]["status"],
                "regressed_count": result["summary"]["regressed_count"],
                "compared_count": result["summary"]["compared_count"],
                "max_ratio": result["summary"]["max_ratio"],
                "min_ratio": result["summary"]["min_ratio"],
            }
        )

    validation = {name: GATE.validate_report(report) for name, report in reports.items()}
    summary = {
        "tool": GATE.TOOL_NAME,
        "thresholds": thresholds,
        "reports": {
            name: {
                "created_utc": report["created_utc"],
                "git_sha": report["git_sha"],
                "environment": report["environment"],
                "config": report["config"],
                "duration_s": report["summary"]["duration_s"],
                "loadavg_before_run": loadavg.get(name),
                "validation_problems": validation[name],
            }
            for name, report in reports.items()
        },
        "pairs": pair_summaries,
        "noise_matrix": {
            "fresh_run_count": noise["fresh_run_count"],
            "ordered_pair_count": noise["ordered_pair_count"],
            "status_counts": noise["status_counts"],
            "flagged_pair_count": len(noise["flagged_pairs"]),
            "baseline_with_two_or_more_flagged_candidates": len(noise["confirmed_by_second_run"]),
        },
        "mutation_battery": {
            "probe_count": battery["probe_count"],
            "caught_count": battery["caught_count"],
            "uncaught": battery["uncaught"],
            "status_mismatch": battery["status_mismatch"],
            "crashes": battery["crashes"],
        },
        "sensitivity": {
            "synthetic": True,
            "note": (
                "uniform scaling of the real run1 timings; characterises the gate response, "
                "not a performance measurement"
            ),
            "rows": sensitivity,
        },
    }
    (out / "gate_summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )

    lines = [
        "# Cross-run throughput regression gate evidence",
        "",
        f"- thresholds: max_ratio={thresholds['max_ratio']},"
        f" min_delta_ns={thresholds['min_delta_ns']}, require_disjoint=True",
        f"- reports: {', '.join(reports)}",
        "",
        "## Primary pairs",
        "",
        "| pair | status | compared | regressed | max ratio | min ratio | median ratio |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for entry in pair_summaries:
        if entry["max_ratio"] is None:
            lines.append(
                f"| {entry['pair']} | {entry['status']} | {entry['compared_count']} |"
                f" {entry['regressed_count']} | - | - | - |"
            )
            continue
        lines.append(
            f"| {entry['pair']} | {entry['status']} | {entry['compared_count']} |"
            f" {entry['regressed_count']} | {entry['max_ratio']:.4f} |"
            f" {entry['min_ratio']:.4f} | {entry['median_ratio']:.4f} |"
        )
    lines.extend(
        [
            "",
            "## Run-to-run noise matrix (fresh runs only, all ordered pairs)",
            "",
            f"- fresh runs: {noise['fresh_run_count']}, ordered pairs:"
            f" {noise['ordered_pair_count']}, status counts: {noise['status_counts']}",
            f"- pairs flagged as REGRESSION: {len(noise['flagged_pairs'])}",
            f"- baselines whose regression is confirmed by a second candidate run:"
            f" {len(noise['confirmed_by_second_run'])}",
            "",
            "| route | pairs | min ratio | median ratio | max ratio | regressed |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for label, spread in noise["route_spread"].items():
        lines.append(
            f"| {label} | {spread['pair_count']} | {spread['min_ratio']:.4f} |"
            f" {spread['median_ratio']:.4f} | {spread['max_ratio']:.4f} |"
            f" {spread['regressed_count']} |"
        )
    lines.extend(
        [
            "",
            "## Post-hoc threshold sweep over the same fresh-run pairs",
            "",
            "| max_ratio | ordered pairs | flagged |",
            "|---:|---:|---:|",
            *[f"| {row['max_ratio']:.2f} | {row['ordered_pairs']} | {row['flagged_pairs']} |" for row in noise["threshold_sweep"]["rows"]],
            "",
            "## Archived baseline versus fresh runs",
            "",
            "| candidate | status | max ratio | regressed rows |",
            "|---|---|---:|---|",
        ]
    )
    for entry in noise["archive_vs_fresh"]:
        max_ratio = entry["max_ratio"]
        ratio_text = f"{max_ratio:.4f}" if max_ratio is not None else "-"
        rows_text = ", ".join(entry["regressed_rows"]) or "-"
        lines.append(
            f"| {entry['candidate']} | {entry['status']} | {ratio_text} | {rows_text} |"
        )
    lines.extend(
        [
            "",
            f"- mutation battery: {battery['caught_count']}/{battery['probe_count']} caught,"
            f" uncaught={battery['uncaught']}, mismatch={battery['status_mismatch']},"
            f" crashes={battery['crashes']}",
            "",
            "## Synthetic sensitivity sweep (gate characterisation only)",
            "",
            "| factor | status | regressed | max ratio |",
            "|---:|---|---:|---:|",
        ]
    )
    for row in sensitivity:
        lines.append(
            f"| {row['factor']:.2f} | {row['status']} | {row['regressed_count']} |"
            f" {row['max_ratio']:.4f} |"
        )
    lines.append("")
    (out / "gate_summary.md").write_text("\n".join(lines), encoding="utf-8")

    print(
        json.dumps(
            {
                "pairs": len(pair_summaries),
                "statuses": {entry["pair"]: entry["status"] for entry in pair_summaries},
                "noise_pairs": noise["ordered_pair_count"],
                "noise_status_counts": noise["status_counts"],
                "battery_caught": f"{battery['caught_count']}/{battery['probe_count']}",
            },
            allow_nan=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
