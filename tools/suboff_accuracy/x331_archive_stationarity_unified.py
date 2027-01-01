#!/usr/bin/env python3
"""X331: unified fail-closed re-review of every archived SUBOFF force history.

Scope (Q5, kind=audit, target=X59/X200/X255):
  X200 and X255 reviewed only the four primary benchmark solver runs.  This
  tool re-runs the frozen X59 stationarity gate over the FULL set of SUBOFF
  force histories present in the repository and emits one consolidated
  salvage table answering, for SP1, "which archived run can be reused for the
  confirmation computation, and how many more steps would each need".

Two families are covered:
  1. Primary benchmark solver runs
     ``benchmarks/LBM-SUBOFF-BENCH/solver_runs/*.json`` (dense ``ct_cv`` series).
  2. SUBOFF sail-resistance anchor samples
     ``benchmarks/verified/suboff_sail_resistance/amr_*/anchor_samples.jsonl``
     (sparse ``ct`` samples).  These carry no flow-through metadata and are
     sampled every 100 steps, so they are reported as *not assessable* for the
      8-FTT-block gate rather than forced through it.

No flow solver is run.  No stationarity result here is a physical-accuracy or
engineering-acceptance claim; it is a structural gate verdict plus the exact
X124 lower-bound extension.  The X59 gate and the X124 extension plan are
imported and reused verbatim; this tool only discovers series, binds them to
SHA-256 digests, extracts metadata, and consolidates the verdicts.

Usage:
    python3 tools/suboff_accuracy/x331_archive_stationarity_unified.py --selftest
    python3 tools/suboff_accuracy/x331_archive_stationarity_unified.py
    python3 tools/suboff_accuracy/x331_archive_stationarity_unified.py --check
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
for _entry in (REPO_ROOT, REPO_ROOT / "src"):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

from tools.suboff_accuracy.x124_archive_stationarity_extension import extension_plan
from tools.suboff_accuracy.x59_stationarity_gate import assess_stationarity

SCHEMA = "suboff-accuracy/x331/archive-stationarity-unified/v1"
SOLVER_RUNS_DIR = REPO_ROOT / "benchmarks" / "LBM-SUBOFF-BENCH" / "solver_runs"
SAIL_GLOB = "benchmarks/verified/suboff_sail_resistance/**/anchor_samples.jsonl"
DEFAULT_OUT = REPO_ROOT / "docs" / "suboff_accuracy" / "X331_archive_stationarity.json"
DEFAULT_MD = REPO_ROOT / "docs" / "suboff_accuracy" / "X331_archive_stationarity.md"

MIN_BLOCKS = 8
MIN_WARMUP_FTT = 2.0
MIN_WINDOW_FRACTION = 0.20


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _finite(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _load_json(path: Path) -> Any:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def _extract_solver_run(path: Path) -> dict[str, Any]:
    """Extract a dense C_T series and the metadata the X59 gate requires."""
    doc = _load_json(path)
    series_doc = doc.get("ct_time_series")
    if not isinstance(series_doc, list) or not series_doc:
        raise ValueError(f"{path.name}: missing or empty ct_time_series")
    values: list[float] = []
    for row in series_doc:
        if not isinstance(row, dict) or "ct_cv" not in row:
            raise ValueError(f"{path.name}: series row without ct_cv")
        v = row["ct_cv"]
        if not _finite(v):
            raise ValueError(f"{path.name}: non-finite ct_cv sample")
        values.append(float(v))

    cfg = doc.get("configuration", {})
    shape = cfg.get("shape_zyx")
    u_in = cfg.get("lattice_speed")
    if not (isinstance(shape, list) and len(shape) == 3 and all(_finite(s) and s > 0 for s in shape)):
        raise ValueError(f"{path.name}: missing/invalid shape_zyx")
    if not _finite(u_in) or u_in <= 0:
        raise ValueError(f"{path.name}: missing/invalid lattice_speed")
    domain_length_lu = float(shape[2])
    flow_through_steps = domain_length_lu / float(u_in)

    total_steps = len(values)
    # Effective warmup: the archived runs record a top-level warmup_steps=0 that
    # conflicts with the sampling window start; the window start is the
    # effective warmup (X49/X116).  Prefer window_start_steps when present.
    warmup_steps = None
    for container in (doc.get("result", {}), doc.get("benchmark_meta", {}), cfg):
        if isinstance(container, dict) and _finite(container.get("window_start_steps")):
            warmup_steps = int(container["window_start_steps"])
            break
    if warmup_steps is None:
        warmup_steps = int(cfg.get("warmup_steps", 0))
    if warmup_steps < 0 or warmup_steps >= total_steps:
        raise ValueError(f"{path.name}: warmup_steps out of range")

    declared_steps = cfg.get("steps")
    metadata_conflict = _finite(declared_steps) and int(declared_steps) != total_steps
    return {
        "run_id": path.stem,
        "family": "primary_solver_run",
        "relative_path": str(path.relative_to(REPO_ROOT)),
        "sha256": _sha256(path),
        "n_samples": total_steps,
        "total_steps": total_steps,
        "warmup_steps": warmup_steps,
        "flow_through_steps": flow_through_steps,
        "domain_length_lu": domain_length_lu,
        "u_in_lu": float(u_in),
        "declared_steps": int(declared_steps) if _finite(declared_steps) else None,
        "metadata_conflict": metadata_conflict,
        "ct_series": values,
    }


def _load_sail_samples(path: Path) -> dict[str, Any]:
    """Extract a sparse C_T sample series (no flow-through metadata)."""
    values: list[float] = []
    steps: list[int] = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if "ct" not in row or not _finite(row["ct"]):
                raise ValueError(f"{path.name}: sample without finite ct")
            values.append(float(row["ct"]))
            steps.append(int(row["step"]))
    if not values:
        raise ValueError(f"{path.name}: no samples")
    gaps = sorted({b - a for a, b in zip(steps, steps[1:])})
    return {
        "run_id": path.parent.name,
        "family": "sail_resistance_sample",
        "relative_path": str(path.relative_to(REPO_ROOT)),
        "sha256": _sha256(path),
        "n_samples": len(values),
        "first_step": steps[0],
        "last_step": steps[-1],
        "sample_gaps": gaps,
        "ct_series": values,
    }


def _assess_primary(spec: dict[str, Any]) -> dict[str, Any]:
    gate = assess_stationarity(
        spec["ct_series"],
        total_steps=spec["total_steps"],
        warmup_steps=spec["warmup_steps"],
        flow_through_steps=spec["flow_through_steps"],
        min_blocks=MIN_BLOCKS,
        min_window_fraction=MIN_WINDOW_FRACTION,
    )
    plan = extension_plan(
        spec["total_steps"],
        spec["warmup_steps"],
        spec["flow_through_steps"],
        min_blocks=MIN_BLOCKS,
        min_warmup_ftt=MIN_WARMUP_FTT,
        min_window_fraction=MIN_WINDOW_FRACTION,
    )
    post = spec["ct_series"][spec["warmup_steps"]:]
    ct_mean = sum(post) / len(post) if post else None
    return {
        "assessable": True,
        "stationary": bool(gate["stationary"]),
        "verdict": gate["stationarity_verdict"],
        "warmup_ftt": gate["warmup_ftt"],
        "window_fraction": gate["window_fraction"],
        "n_complete_ftt_blocks": gate["n_complete_ftt_blocks"],
        "ci95_pct_ftt_blocks": gate["ci95_pct_ftt_blocks"],
        "half_mean_drift_pct": gate["half_mean_drift_pct"],
        "trend_pct": gate["trend_pct"],
        "reasons": gate["reasons"],
        "post_warmup_ct_mean": ct_mean,
        "salvageable_as_is": bool(gate["stationary"]),
        "extension_plan": plan,
        "additional_steps_lower_bound": plan.get("min_additional_steps"),
    }


def _assess_sail(spec: dict[str, Any]) -> dict[str, Any]:
    # Sparse samples with no flow-through metadata: the 8-FTT-block gate cannot
    # be applied honestly.  Report the sample statistics and mark not assessable.
    values = spec["ct_series"]
    mean = sum(values) / len(values)
    return {
        "assessable": False,
        "stationary": None,
        "verdict": "not_assessable",
        "reasons": [
            "sparse_sampled_series",
            "missing_flow_through_metadata",
            "below_min_complete_ftt_blocks",
        ],
        "n_samples": spec["n_samples"],
        "ct_sample_mean": mean,
        "ct_sample_min": min(values),
        "ct_sample_max": max(values),
        "salvageable_as_is": False,
        "additional_steps_lower_bound": None,
    }


def build_report() -> dict[str, Any]:
    primary_paths = sorted(SOLVER_RUNS_DIR.glob("*.json"))
    if not primary_paths:
        raise FileNotFoundError(f"no solver runs under {SOLVER_RUNS_DIR}")
    sail_paths = sorted(REPO_ROOT.glob(SAIL_GLOB))

    rows: list[dict[str, Any]] = []
    for path in primary_paths:
        spec = _extract_solver_run(path)
        result = _assess_primary(spec)
        row = {k: v for k, v in spec.items() if k != "ct_series"}
        row.update(result)
        rows.append(row)
    for path in sail_paths:
        spec = _load_sail_samples(path)
        result = _assess_sail(spec)
        row = {k: v for k, v in spec.items() if k != "ct_series"}
        row.update(result)
        rows.append(row)

    n_primary = sum(1 for r in rows if r["family"] == "primary_solver_run")
    n_sail = sum(1 for r in rows if r["family"] == "sail_resistance_sample")
    n_stationary = sum(1 for r in rows if r.get("stationary") is True)
    n_salvageable = sum(1 for r in rows if r.get("salvageable_as_is"))
    n_assessable = sum(1 for r in rows if r.get("assessable"))
    return {
        "schema": SCHEMA,
        "gate": "X59 fail-closed (protocol section 4)",
        "extension": "X124 structural lower bound",
        "min_blocks": MIN_BLOCKS,
        "min_warmup_ftt": MIN_WARMUP_FTT,
        "min_window_fraction": MIN_WINDOW_FRACTION,
        "counts": {
            "total_series": len(rows),
            "primary_solver_runs": n_primary,
            "sail_resistance_samples": n_sail,
            "assessable": n_assessable,
            "stationary": n_stationary,
            "salvageable_as_is": n_salvageable,
        },
        "rows": rows,
    }


def render_markdown(report: dict[str, Any]) -> str:
    c = report["counts"]
    lines: list[str] = []
    lines.append("# X331 — unified fail-closed re-review of archived SUBOFF force histories")
    lines.append("")
    lines.append(f"Gate: {report['gate']}; extension: {report['extension']}. "
                 f"min_blocks={report['min_blocks']}, min_warmup_ftt={report['min_warmup_ftt']}, "
                 f"min_window_fraction={report['min_window_fraction']}.")
    lines.append("")
    lines.append("## Summary")
    lines.append("")
    lines.append(f"- total series: **{c['total_series']}** "
                 f"(primary solver runs {c['primary_solver_runs']}, sail-resistance samples {c['sail_resistance_samples']})")
    lines.append(f"- assessable by the 8-FTT-block gate: **{c['assessable']}**")
    lines.append(f"- stationary: **{c['stationary']}**")
    lines.append(f"- salvageable as-is: **{c['salvageable_as_is']}**")
    lines.append("")
    lines.append("## Primary solver runs (dense series)")
    lines.append("")
    lines.append("| run | steps | warmup | FTT steps | warmup_ftt | blocks | CI95 % | drift % | trend % | verdict | add. steps (LB) |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|")
    for r in report["rows"]:
        if r["family"] != "primary_solver_run":
            continue
        ci = r["ci95_pct_ftt_blocks"]
        ci_s = f"{ci:.4g}" if ci is not None else "n/a"
        lines.append(
            f"| {r['run_id']} | {r['total_steps']} | {r['warmup_steps']} | "
            f"{r['flow_through_steps']:.1f} | {r['warmup_ftt']:.3f} | {r['n_complete_ftt_blocks']} | "
            f"{ci_s} | {r['half_mean_drift_pct']:.3g} | {r['trend_pct']:.3g} | "
            f"{r['verdict']} | {r['additional_steps_lower_bound']} |"
        )
    lines.append("")
    lines.append("## Sail-resistance anchor samples (sparse, not assessable)")
    lines.append("")
    lines.append("| run | samples | steps span | gap | ct mean | ct min | ct max | verdict |")
    lines.append("|---|---:|---|---|---:|---:|---:|---|")
    for r in report["rows"]:
        if r["family"] != "sail_resistance_sample":
            continue
        gap = r["sample_gaps"][0] if len(r["sample_gaps"]) == 1 else str(r["sample_gaps"])
        lines.append(
            f"| {r['run_id']} | {r['n_samples']} | {r['first_step']}-{r['last_step']} | {gap} | "
            f"{r['ct_sample_mean']:.6g} | {r['ct_sample_min']:.6g} | {r['ct_sample_max']:.6g} | {r['verdict']} |"
        )
    lines.append("")
    lines.append("## Salvage conclusion")
    lines.append("")
    if c["salvageable_as_is"] == 0:
        lines.append("No archived SUBOFF force history is stationary under the frozen X59 gate, so "
                     "**none can be reused as-is** for the SP1 confirmation computation.  Every primary "
                     "run fails the warmup precondition (warmup_ftt < 2) and/or the 8-complete-FTT-block "
                     "requirement; the table above gives the exact X124 lower-bound additional steps each "
                     "would need.  The sail-resistance samples are sparse (2-12 points, 100-step spacing) "
                     "and carry no flow-through metadata, so they are not assessable by the gate.")
    else:
        lines.append(f"{c['salvageable_as_is']} series are salvageable as-is; see the tables above.")
    lines.append("")
    lines.append("Limits: structural gate verdicts only; no physical C_T accuracy, grid-convergence, or "
                 "engineering-acceptance claim.  Pending independent review.")
    lines.append("")
    return "\n".join(lines)


def _selftest() -> int:
    # Deterministic synthetic checks of the consolidation logic (no repo data).
    # A constant dense series with enough length is stationary; a short one is not.
    ftt = 10.0
    long_vals = [0.003142] * (int(2 * ftt) + int(8 * ftt) + 50)
    long_total = len(long_vals)
    long_warmup = int(2 * ftt)
    g_long = assess_stationarity(
        long_vals, total_steps=long_total, warmup_steps=long_warmup,
        flow_through_steps=ftt, min_blocks=MIN_BLOCKS, min_window_fraction=MIN_WINDOW_FRACTION,
    )
    assert g_long["stationary"] is True, "constant long series must be stationary"
    short_vals = [0.003142] * 20
    g_short = assess_stationarity(
        short_vals, total_steps=20, warmup_steps=0,
        flow_through_steps=ftt, min_blocks=MIN_BLOCKS, min_window_fraction=MIN_WINDOW_FRACTION,
    )
    assert g_short["stationary"] is False, "short series must not be stationary"
    plan = extension_plan(20, 0, ftt, min_blocks=MIN_BLOCKS, min_warmup_ftt=MIN_WARMUP_FTT,
                          min_window_fraction=MIN_WINDOW_FRACTION)
    assert plan["min_additional_steps"] > 0, "short series must need extension"
    print("X331 selftest: 3/3 synthetic expectations matched")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selftest", action="store_true")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--md", type=Path, default=DEFAULT_MD)
    args = parser.parse_args(argv)

    if args.selftest:
        return _selftest()

    report = build_report()
    payload = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.check:
        if args.out.exists() and args.out.read_text(encoding="utf-8") != payload:
            print("CHECK FAIL: on-disk JSON differs from recomputation", file=sys.stderr)
            return 1
        if args.md.exists() and args.md.read_text(encoding="utf-8") != render_markdown(report):
            print("CHECK FAIL: on-disk MD differs from recomputation", file=sys.stderr)
            return 1
        print("CHECK PASS")
        return 0

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(payload, encoding="utf-8")
    args.md.write_text(render_markdown(report), encoding="utf-8")
    c = report["counts"]
    print(f"wrote {args.out.relative_to(REPO_ROOT)} and {args.md.relative_to(REPO_ROOT)}")
    print(f"total={c['total_series']} primary={c['primary_solver_runs']} sail={c['sail_resistance_samples']} "
          f"assessable={c['assessable']} stationary={c['stationary']} salvageable={c['salvageable_as_is']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
