#!/usr/bin/env python3
"""Collect and audit the SUBOFF L=120 shape-optimisation evidence.

The module is deliberately solver-agnostic: it consumes JSON records and force
histories produced by the unchanged ``suboff_shape_opt`` and fast-path entry
points.  All report numbers are derived here rather than copied by hand.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import re
import statistics
import sys
from pathlib import Path
from typing import Any

SCHEMA = "tensorlbm-suboff-opt120-evidence/1"
TAIL_FRACTION = 0.20
N_BLOCKS = 4
MAX_BLOCK_CHANGE = 0.01
MAX_LINEAR_R2 = 0.25
RHO0 = 1.0
U_IN = 0.06


def read_json(path: str | Path) -> Any:
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def write_json(path: str | Path, value: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(value, fh, indent=1, sort_keys=True)
        fh.write("\n")


def read_fx(path: str | Path) -> list[dict[str, float | int]]:
    rows: list[dict[str, float | int]] = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            fields = line.split()
            if len(fields) < 2:
                continue
            rows.append(
                {
                    "step": int(fields[0]),
                    "fx": float(fields[1]),
                    "fy": float(fields[2]) if len(fields) > 2 else 0.0,
                    "fz": float(fields[3]) if len(fields) > 3 else 0.0,
                }
            )
    if not rows:
        raise ValueError(f"no force samples in {path}")
    rows.sort(key=lambda r: int(r["step"]))
    return rows


def parse_sres(path: str | Path) -> dict[str, Any]:
    records = []
    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith("SRES "):
                records.append(json.loads(line[5:]))
    if not records:
        raise ValueError(f"no SRES record in {path}")
    return records[-1]


def batch_record() -> dict[str, Any]:
    """Classify the exclusive node from MemTotal, without naming the node."""
    mem_total_kb = None
    with open("/proc/meminfo", encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("MemTotal:"):
                mem_total_kb = int(line.split()[1])
                break
    if mem_total_kb is None:
        raise ValueError("MemTotal is unavailable")
    # The two observed batches are separated by a wide margin.  The threshold
    # is expressed in kB because that is the kernel's native unit.
    batch = "slow" if mem_total_kb >= 560_000_000 else "fast"
    return {
        "batch": batch,
        "mem_total_kb": mem_total_kb,
        "mem_total_gb_decimal": mem_total_kb / 1_000_000.0,
        "affinity_cpus": len(os.sched_getaffinity(0)),
        "rule": "MemTotal_kb >= 560000000 -> slow; otherwise fast",
    }


def _linear_r2(x: list[float], y: list[float]) -> float:
    mx = statistics.fmean(x)
    my = statistics.fmean(y)
    sxx = sum((v - mx) ** 2 for v in x)
    if sxx <= 0.0:
        return 0.0
    slope = sum((a - mx) * (b - my) for a, b in zip(x, y)) / sxx
    intercept = my - slope * mx
    ss_res = sum((b - (intercept + slope * a)) ** 2 for a, b in zip(x, y))
    ss_tot = sum((b - my) ** 2 for b in y)
    return 0.0 if ss_tot <= 0.0 else 1.0 - ss_res / ss_tot


def force_stability(
    fx: list[dict[str, float | int]],
    s_ref: float | None = None,
    *,
    rho0: float = RHO0,
    u_in: float = U_IN,
) -> dict[str, Any]:
    """Apply the predeclared last-20% block-mean stability criterion.

    A case is stable only when the largest adjacent change among four block
    means in the last 20% of steps is below 1% and the linear-fit R^2 is below
    0.25.  The second condition rejects a dominant monotonic drift while
    allowing the small period-2 force oscillation of the production solver.
    """
    steps = [int(r["step"]) for r in fx]
    vals = [float(r["fx"]) for r in fx]
    last = steps[-1]
    start = (1.0 - TAIL_FRACTION) * last
    tail = [(s, v) for s, v in zip(steps, vals) if s > start]
    tail_vals = [v for _, v in tail]
    q = 0.5 * rho0 * u_in * u_in
    out: dict[str, Any] = {
        "criterion": {
            "tail_fraction": TAIL_FRACTION,
            "blocks": N_BLOCKS,
            "max_adjacent_block_change_rel": MAX_BLOCK_CHANGE,
            "max_linear_r2": MAX_LINEAR_R2,
        },
        "window": {
            "start_step_exclusive": start,
            "first_step": tail[0][0] if tail else None,
            "last_step": last,
            "n_samples": len(tail),
        },
        "mean_fx": statistics.fmean(vals),
        "tail_mean_fx": statistics.fmean(tail_vals) if tail_vals else None,
        "last_fx": vals[-1],
        "mean_cd": statistics.fmean(tail_vals) / (q * s_ref) if s_ref else None,
        "stable": None,
        "status": "not_assessed",
    }
    if len(tail) < N_BLOCKS * 4:
        out["reason"] = "fewer than 16 samples in the last 20% of steps"
        return out
    blocks = []
    for i in range(N_BLOCKS):
        part = tail[i * len(tail) // N_BLOCKS : (i + 1) * len(tail) // N_BLOCKS]
        blocks.append(statistics.fmean(v for _, v in part))
    changes = [abs(b - a) / abs(b) if b else math.inf for a, b in zip(blocks, blocks[1:])]
    r2 = _linear_r2([float(s) for s, _ in tail], [v for _, v in tail])
    stable = max(changes) < MAX_BLOCK_CHANGE and r2 < MAX_LINEAR_R2
    out["window"].update(
        {
            "block_mean_fx": blocks,
            "block_mean_cd": [v / (q * s_ref) for v in blocks] if s_ref else None,
            "max_adjacent_block_change_rel": max(changes),
            "linear_r2": r2,
        }
    )
    out["stable"] = bool(stable)
    out["status"] = "stable" if stable else "unstable"
    return out


def geometry_row(path: str | Path, L: float) -> dict[str, Any]:
    raw = read_json(path)
    rows = raw.get("rows", raw if isinstance(raw, list) else [])
    for row in rows:
        if abs(float(row["L"]) - float(L)) < 1e-9:
            return row
    raise ValueError(f"geometry record for L={L} not found in {path}")



def reference_geometry(args: argparse.Namespace) -> None:
    """Write a lightweight geometry record without voxelising the full grid.

    L=240 full-grid geometry is unnecessarily memory-heavy for a force-only
    evaluation.  The baseline discrete area and volume are scaled from the
    L=120 record by the grid-refinement factors; the optimised/baseline volume
    ratio comes from the module's independent revolved-hull measure.
    """
    from tensorlbm.suboff_shape_opt import revolved_hull_measure

    theta = json.loads(args.theta0) if args.theta0 else None
    base_rev = revolved_hull_measure(None, float(args.L))
    case_rev = revolved_hull_measure(theta, float(args.L)) if theta else base_rev
    if args.scale_from:
        src = read_json(args.scale_from)
        row = src.get("geometry", src)
        if "rows" in row:
            row = row["rows"][0]
        src_L = float(row["L"])
        volume_scale = (float(args.L) / src_L) ** 3
        area_scale = (float(args.L) / src_L) ** 2
        volume = float(row["volume_grid"]) * volume_scale
        area = float(row["wetted_area_grid"]) * area_scale
        method = "discrete_L120_scaled_by_grid_refinement"
    else:
        volume = float(base_rev["volume"])
        area = float(base_rev["wetted_area"])
        method = "revolved_hull_measure"
    volume_ratio = float(case_rev["volume"]) / float(base_rev["volume"])
    if args.loop and abs(float(args.L) - 120.0) < 1e-9:
        loop = read_json(args.loop)["loop"]
        volume_ratio = 1.0 + float(loop["history"][-1]["dv"])
    volume *= volume_ratio
    area *= float(case_rev["wetted_area"]) / float(base_rev["wetted_area"])
    out = {
        "schema": SCHEMA,
        "rows": [
            {
                "L": float(args.L),
                "volume_grid": volume,
                "wetted_area_grid": area,
                "volume": float(case_rev["volume"]),
                "wetted_area": float(case_rev["wetted_area"]),
                "r_max_lu": float(case_rev["r_max_lu"]),
                "samples": case_rev["samples"],
                "method": method,
                "theta0": theta,
            }
        ],
    }
    write_json(args.out, out)

def _with_batch(raw: dict[str, Any], batch: dict[str, Any]) -> dict[str, Any]:
    raw["batch"] = batch
    raw["schema"] = SCHEMA
    return raw


def package_time(args: argparse.Namespace) -> None:
    batch = read_json(args.batch)
    ad = read_json(args.ad_raw)
    fast = parse_sres(args.fast_log)
    fx = read_fx(args.fx)
    row = ad["audit"]["windows"][0]
    rec = {
        "batch": batch,
        "schema": SCHEMA,
        "ad": {
            "L": ad["L"],
            "world_size": ad["world_size"],
            "threads": ad["threads"],
            "window": row["steps"],
            "ad_s": row["ad_s"],
            "ad_step_s": row["ad_s"] / row["steps"],
            "ad_fwd_s": row.get("ad_fwd_s"),
            "ad_bwd_s": row.get("ad_bwd_s"),
            "peak_rss_mb_max": row.get("peak_rss_mb_max"),
            "peak_rss_mb_min": row.get("peak_rss_mb_min"),
        },
        "fast": fast,
        "fast_stability": force_stability(fx),
    }
    write_json(args.out, rec)


def _baseline_record(args: argparse.Namespace, batch: dict[str, Any]) -> dict[str, Any]:
    fast = parse_sres(args.fast_log)
    fx = read_fx(args.fx)
    geom = geometry_row(args.geometry, float(fast["L"]))
    return {
        "fast": fast,
        "fx": fx,
        "stability": force_stability(fx, float(geom["wetted_area_grid"])),
        "geometry": geom,
        "batch": batch,
    }


def package_audit(args: argparse.Namespace) -> None:
    batch = read_json(args.batch)
    rec = _baseline_record(args, batch)
    rec["schema"] = SCHEMA
    rec["audit"] = read_json(args.audit_raw)
    rows = rec["audit"]["audit"]["windows"]
    rec["audit_summary"] = {
        "windows": [int(r["steps"]) for r in rows],
        "rows": [
            {
                "W": int(r["steps"]),
                "J": r["J"],
                "cs": r["cs"],
                "ad_s": r.get("ad_s"),
                "peak_rss_mb_max": r.get("peak_rss_mb_max"),
                "grads": r["grads"],
                "fd_max_rel_err": max(
                    (v["rel_err"] for fd in r.get("fd", {}).values() for v in fd.values()),
                    default=None,
                ),
            }
            for r in rows
        ],
    }
    write_json(args.out, rec)


def package_loop(args: argparse.Namespace) -> None:
    batch = read_json(args.batch)
    rec = _baseline_record(args, batch)
    rec["schema"] = SCHEMA
    raw = read_json(args.loop_raw)
    rec["loop"] = raw["loop"]
    rec["theta_final"] = raw["loop"]["theta_final"]
    rec["x_final"] = raw["loop"]["x_final"]
    rec["loop_summary"] = {
        "options": raw["loop"]["options"],
        "stop": raw["loop"]["stop"],
        "wall_s": raw.get("wall_s"),
        "history": [
            {
                k: r.get(k)
                for k in (
                    "iter",
                    "J",
                    "cs",
                    "dv",
                    "grad_norm",
                    "grad_norm_reduced",
                    "direction",
                    "alpha",
                    "accepted",
                    "ad_s",
                    "wall_s",
                    "peak_rss_mb_max",
                )
            }
            for r in raw["loop"]["history"]
        ],
    }
    write_json(args.out, rec)


def package_eval(args: argparse.Namespace) -> None:
    batch = read_json(args.batch)
    rec = _baseline_record(args, batch)
    rec["schema"] = SCHEMA
    rec["L"] = float(args.L)
    rec["case"] = args.case
    rec["repeat"] = int(args.repeat)
    requested_mults: dict[str, float] = {}
    if args.case == "optimized":
        loop = read_json(args.loop)
        requested_mults = loop["loop"]["theta_final"]
    rec["mults"] = requested_mults
    if args.opt_geometry:
        opt_geom = geometry_row(args.opt_geometry, float(args.L))
        rec["optimized_geometry"] = opt_geom
        rec["volume_rel"] = float(opt_geom["volume_grid"]) / float(rec["geometry"]["volume_grid"]) - 1.0
        rec["wetted_area_rel"] = float(opt_geom["wetted_area_grid"]) / float(rec["geometry"]["wetted_area_grid"]) - 1.0
    rec["cd"] = {
        "s_ref": float(rec["geometry"]["wetted_area_grid"]),
        "q": 0.5 * RHO0 * U_IN * U_IN,
        "mean": rec["stability"]["mean_cd"],
        "definition": "fx / (0.5 * rho0 * u_in^2 * S_ref_baseline)",
    }
    write_json(args.out, rec)



def reanalyze_eval(args: argparse.Namespace) -> None:
    rec = read_json(args.input)
    rec["stability"] = force_stability(rec["fx"], float(rec["cd"]["s_ref"]))
    rec["cd"]["mean"] = rec["stability"]["mean_cd"]
    write_json(args.out, rec)

def _group_eval(runs: list[dict[str, Any]]) -> dict[str, Any]:
    vals = [float(r["cd"]["mean"]) for r in runs]
    mean = statistics.fmean(vals)
    return {
        "runs": [r["repeat"] for r in runs],
        "mean_cd": mean,
        "spread_rel": (max(vals) - min(vals)) / abs(mean) if len(vals) > 1 else 0.0,
        "all_stable": all(r["stability"]["stable"] is True for r in runs),
        "max_abs_block_change_rel": max(
            float(r["stability"]["window"].get("max_adjacent_block_change_rel", math.inf))
            for r in runs
        ),
        "max_linear_r2": max(
            float(r["stability"]["window"].get("linear_r2", math.inf)) for r in runs
        ),
    }


def aggregate_eval(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {}
    for L in (120, 240):
        parts = [read_json(p) for p in sorted(glob.glob(str(out_dir / f"eval_part_L{L}_*.json")))]
        if not parts:
            continue
        base = [r for r in parts if r["case"] == "baseline"]
        opt = [r for r in parts if r["case"] == "optimized"]
        if not base or not opt:
            raise ValueError(f"L={L}: both baseline and optimized parts are required")
        groups = {"baseline": _group_eval(base), "optimized": _group_eval(opt)}
        delta = groups["baseline"]["mean_cd"] - groups["optimized"]["mean_cd"]
        summary[str(L)] = {
            "L": L,
            "batches": sorted({r["batch"]["batch"] for r in parts}),
            "groups": groups,
            "delta_cd": delta,
            "improvement_rel": delta / abs(groups["baseline"]["mean_cd"]),
            "direction": "decrease" if delta > 0 else "increase" if delta < 0 else "unchanged",
            "all_stable": groups["baseline"]["all_stable"] and groups["optimized"]["all_stable"],
            "parts": parts,
        }
    if len(summary) == 2:
        a = summary["120"]["improvement_rel"]
        b = summary["240"]["improvement_rel"]
        summary["direction_consistent"] = (a > 0 and b > 0) or (a < 0 and b < 0)
        summary["all_stable"] = summary["120"]["all_stable"] and summary["240"]["all_stable"]
    write_json(out_dir / "eval_L120.json", {"schema": SCHEMA, **summary.get("120", {})})
    write_json(out_dir / "eval_L240.json", {"schema": SCHEMA, **summary.get("240", {})})
    if args.combined:
        write_json(args.combined, summary)


def _fmt(v: Any, digits: int = 6) -> str:
    if v is None:
        return "-"
    if isinstance(v, float):
        return f"{v:.{digits}g}"
    return str(v)


def markdown_tables(args: argparse.Namespace) -> str:
    root = Path(args.evidence_dir)
    lines = ["<!-- Generated by tools/opt120_collect.py; do not hand-edit. -->"]
    if (root / "timing.json").exists():
        d = read_json(root / "timing.json")
        lines += [
            "### Timing",
            "",
            "| quantity | value |",
            "|---|---:|",
            f"| batch | {d['batch']['batch']} |",
            f"| MemTotal (decimal GB) | {_fmt(d['batch']['mem_total_gb_decimal'], 3)} |",
            f"| AD W=20 step (s) | {_fmt(d['ad']['ad_step_s'])} |",
            f"| AD peak RSS max (MB) | {_fmt(d['ad']['peak_rss_mb_max'])} |",
            f"| fast-path step (ms) | {_fmt(d['fast'].get('ms_per_step'))} |",
            f"| fast-path stability | {d['fast_stability']['status']} |",
            "",
        ]
    if (root / "loop.json").exists():
        d = read_json(root / "loop.json")
        lines += [
            "### Loop trajectory",
            "",
            "| iter | J | C_D | volume rel. | grad norm | direction | alpha | accepted | AD s |",
            "|---:|---:|---:|---:|---:|---|---:|---|---:|",
        ]
        for r in d["loop_summary"]["history"]:
            lines.append(
                "| {iter} | {J} | {cs} | {dv} | {grad_norm} | {direction} | {alpha} | {accepted} | {ad_s} |".format(
                    **{k: _fmt(r.get(k)) for k in ("iter", "J", "cs", "dv", "grad_norm", "direction", "alpha", "accepted", "ad_s")}
                )
            )
        lines += ["", f"Stop: `{d['loop']['stop']}`", ""]
    if (root / "audit.json").exists():
        d = read_json(root / "audit.json")
        lines += [
            "### Gradient audit",
            "",
            "| W | J | AD s | peak RSS max (MB) | max FD rel. err |",
            "|---:|---:|---:|---:|---:|",
        ]
        for r in d["audit_summary"]["rows"]:
            lines.append(
                f"| {r['W']} | {_fmt(r['J'])} | {_fmt(r['ad_s'])} | {_fmt(r['peak_rss_mb_max'])} | {_fmt(r['fd_max_rel_err'])} |"
            )
        lines.append("")
    for L in (120, 240):
        p = root / f"eval_L{L}.json"
        if not p.exists() or not p.read_text().strip():
            continue
        d = read_json(p)
        lines += [
            f"### Forward-only evaluation, L={L}",
            "",
            "| case | repeat | steps | mean C_D | stable | window (steps) | max block change | linear R^2 | volume rel. |",
            "|---|---:|---:|---:|---|---:|---:|---:|---:|",
        ]
        for part in d["parts"]:
            st = part["stability"]
            w = st["window"]
            lines.append(
                f"| {part['case']} | {part['repeat']} | {part.get('completed_steps', part['fast'].get('steps'))} | {_fmt(part['cd']['mean'])} | {st['status']} | {w.get('first_step')}-{w.get('last_step')} | {_fmt(w.get('max_adjacent_block_change_rel'))} | {_fmt(w.get('linear_r2'))} | {_fmt(part.get('volume_rel'))} |"
            )
        lines.append("")
        if d.get("status") == "blocked":
            lines += [f"Status: **BLOCKED**. {d['reason']}", ""]
        else:
            lines += [
                f"Baseline mean C_D: {_fmt(d['groups']['baseline']['mean_cd'])}; optimized mean C_D: {_fmt(d['groups']['optimized']['mean_cd'])}.",
                f"Delta C_D (baseline - optimized): {_fmt(d['delta_cd'])}; relative improvement: {_fmt(100.0 * d['improvement_rel'], 4)}%; direction: {d['direction']}; all stable: {d['all_stable']}.",
                "",
            ]
    if (root / "jobs.json").exists():
        jobs = read_json(root / "jobs.json")
        lines += [
            "### Machine-time ledger",
            "",
            "| job | cores | nodes | waited s | wall s | run s | queue s (est.) | rc | batch | outcome |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---|---|",
        ]
        for j in jobs["jobs"]:
            lines.append(
                f"| {j['job_id']} | {j.get('cores')} | {j.get('nodes')} | {_fmt(j.get('waited_s'))} | {_fmt(j.get('wall_s'))} | {_fmt(j.get('run_s'))} | {_fmt(j.get('queue_s_est'))} | {j.get('rc')} | {j.get('batch')} | {j.get('outcome')} |"
            )
        lines += ["", f"Total run node-hours: {_fmt(jobs.get('run_node_hours'), 4)}; budget: {_fmt(jobs.get('budget_node_hours'), 1)}; within budget: {jobs.get('within_budget')}.", ""]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("batch")
    p.add_argument("--out", required=True)
    p.set_defaults(func=lambda a: write_json(a.out, batch_record()))


    p = sub.add_parser("reference-geometry")
    p.add_argument("--L", type=float, required=True)
    p.add_argument("--theta0", default="")
    p.add_argument("--scale-from", default="")
    p.add_argument("--loop", default="")
    p.add_argument("--out", required=True)
    p.set_defaults(func=reference_geometry)

    p = sub.add_parser("package-time")
    p.add_argument("--batch", required=True)
    p.add_argument("--ad-raw", required=True)
    p.add_argument("--fast-log", required=True)
    p.add_argument("--fx", required=True)
    p.add_argument("--out", required=True)
    p.set_defaults(func=package_time)

    for name in ("package-audit", "package-loop"):
        p = sub.add_parser(name)
        p.add_argument("--batch", required=True)
        p.add_argument("--fast-log", required=True)
        p.add_argument("--fx", required=True)
        p.add_argument("--geometry", required=True)
        if name == "package-audit":
            p.add_argument("--audit-raw", required=True)
        else:
            p.add_argument("--loop-raw", required=True)
        p.add_argument("--out", required=True)
        p.set_defaults(func=package_audit if name == "package-audit" else package_loop)

    p = sub.add_parser("package-eval")
    p.add_argument("--batch", required=True)
    p.add_argument("--fast-log", required=True)
    p.add_argument("--fx", required=True)
    p.add_argument("--geometry", required=True)
    p.add_argument("--loop", default="")
    p.add_argument("--opt-geometry", default="")
    p.add_argument("--L", type=float, required=True)
    p.add_argument("--case", choices=["baseline", "optimized"], required=True)
    p.add_argument("--repeat", type=int, required=True)
    p.add_argument("--out", required=True)
    p.set_defaults(func=package_eval)


    p = sub.add_parser("reanalyze-eval")
    p.add_argument("--in", dest="input", required=True)
    p.add_argument("--out", required=True)
    p.set_defaults(func=reanalyze_eval)

    p = sub.add_parser("aggregate")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--combined", default="")
    p.set_defaults(func=aggregate_eval)

    p = sub.add_parser("tables")
    p.add_argument("--evidence-dir", required=True)
    p.add_argument("--out", default="")
    p.set_defaults(func=lambda a: Path(a.out).write_text(markdown_tables(a) + "\n", encoding="utf-8") if a.out else print(markdown_tables(a)))

    args = ap.parse_args(argv)
    args.func(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
