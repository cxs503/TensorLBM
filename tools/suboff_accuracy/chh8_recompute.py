#!/usr/bin/env python3
"""Independent, container-only recomputation helpers for the H8 challenge.

This module deliberately does not import any H8 lane module.  It reconstructs the
small set of quantities needed to challenge the H8 headlines from primary JSON
evidence and from the frozen statistical protocol.
"""

from __future__ import annotations

import argparse
import ast
import json
import math
import statistics
from pathlib import Path
from typing import Any, Iterable

U_IN = 0.06
NX_OVER_L = 6.0
L240_CELLS = 365_783_040
CELLS_OVER_L3 = 26.46


def relative_difference(recomputed: float, original: float) -> float | None:
    """Return (recomputed-original)/original as a fraction."""
    if original == 0:
        return None
    return (recomputed - original) / original


def mlups(cells: int, s_per_step: float) -> float:
    if s_per_step <= 0:
        raise ValueError("s_per_step must be positive")
    return cells / s_per_step / 1e6


def step_seconds(cells: int, throughput_mlups: float) -> float:
    if throughput_mlups <= 0:
        raise ValueError("throughput_mlups must be positive")
    return cells / (throughput_mlups * 1e6)


def flow_through_steps(L: float, u_in: float = U_IN, nx_over_l: float = NX_OVER_L) -> int:
    if L <= 0 or u_in <= 0:
        raise ValueError("L and u_in must be positive")
    return int(round(L * nx_over_l / u_in))


def cells_for_L(L: float) -> int:
    if L <= 0:
        raise ValueError("L must be positive")
    return int(round(CELLS_OVER_L3 * L**3))


def rectangle_area(width: float, height: float) -> float:
    if width < 0 or height < 0:
        raise ValueError("rectangle dimensions must be non-negative")
    return width * height


def shoelace_area(points: Iterable[tuple[float, float]]) -> float:
    """Area of a simple polygon from the shoelace formula."""
    pts = list(points)
    if len(pts) < 3:
        raise ValueError("a polygon needs at least three points")
    twice_signed = 0.0
    for (x1, y1), (x2, y2) in zip(pts, pts[1:] + pts[:1]):
        twice_signed += x1 * y2 - x2 * y1
    return abs(twice_signed) * 0.5


def grid_area(nx: int, ny: int, dx: float, dy: float) -> float:
    if nx < 0 or ny < 0 or dx < 0 or dy < 0:
        raise ValueError("grid counts and spacings must be non-negative")
    return nx * dx * ny * dy


def _t_critical_95(df: int) -> float:
    """Two-sided 95% Student-t critical values for small block counts."""
    table = {
        1: 12.7062047364,
        2: 4.3026527297,
        3: 3.1824463053,
        4: 2.7764451052,
        5: 2.5705818356,
        6: 2.4469118488,
        7: 2.3646242516,
        8: 2.3060041352,
        9: 2.2621571628,
        10: 2.2281388520,
        11: 2.2009851601,
        12: 2.1788128297,
        13: 2.1603686565,
        14: 2.1447866879,
        15: 2.1314495456,
        16: 2.1199052992,
        17: 2.1098155778,
        18: 2.1009220402,
        19: 2.0930240544,
        20: 2.0859634473,
        21: 2.0796138447,
        22: 2.0738730679,
        23: 2.0686576104,
        24: 2.0638985616,
        25: 2.0595385528,
        26: 2.0555294386,
        27: 2.0518305165,
        28: 2.0484071418,
        29: 2.0452296421,
        30: 2.0422724563,
    }
    if df <= 0:
        raise ValueError("df must be positive")
    if df in table:
        return table[df]
    return 1.9599639845


def _linear_slope(values: list[float]) -> float:
    n = len(values)
    if n < 2:
        return 0.0
    x_mean = (n - 1) / 2.0
    y_mean = statistics.fmean(values)
    numerator = sum((i - x_mean) * (y - y_mean) for i, y in enumerate(values))
    denominator = sum((i - x_mean) ** 2 for i in range(n))
    return numerator / denominator if denominator else 0.0


def stationarity_triad(
    values: list[float],
    total_steps: int,
    warmup_flow_throughs: float,
    steps_per_flow_through: int,
    *,
    min_blocks: int = 8,
    half_diff_threshold_pct: float = 2.0,
    trend_threshold_pct: float = 1.0,
    ci_threshold_pct: float = 1.0,
) -> dict[str, Any]:
    """Apply the frozen warm-up / half-window / trend / block-CI protocol.

    One block is one complete flow-through.  Consequently a valid run needs at
    least ``min_blocks`` sampled flow-throughs in addition to the warm-up.
    """
    if total_steps <= 0 or steps_per_flow_through <= 0:
        raise ValueError("total_steps and steps_per_flow_through must be positive")
    if len(values) != total_steps:
        raise ValueError("values length must equal total_steps")
    if min_blocks < 2:
        raise ValueError("min_blocks must be at least two")
    if not all(math.isfinite(v) for v in values):
        return {
            "stationary": False,
            "status": "not_stationary",
            "status_zh": "未定常",
            "warmup_flow_throughs": warmup_flow_throughs,
            "warmup_steps": int(math.ceil(warmup_flow_throughs * steps_per_flow_through)),
            "sample_steps": total_steps - int(math.ceil(warmup_flow_throughs * steps_per_flow_through)),
            "n_blocks": 0,
            "reasons": ["nonfinite_values"],
        }

    warmup_steps = int(math.ceil(warmup_flow_throughs * steps_per_flow_through))
    sample_steps = total_steps - warmup_steps
    reasons: list[str] = []

    if warmup_flow_throughs < 2.0:
        reasons.append("warmup_lt_2_flow_throughs")
    if sample_steps < 0.2 * total_steps:
        reasons.append("sample_window_lt_20pct")
    if sample_steps <= 0:
        return {
            "stationary": False,
            "status": "not_stationary",
            "status_zh": "未定常",
            "warmup_steps": warmup_steps,
            "sample_steps": sample_steps,
            "n_blocks": 0,
            "reasons": reasons + ["no_sample_window"],
        }

    sample = values[warmup_steps:]
    mid = len(sample) // 2
    first = sample[:mid]
    second = sample[mid:]
    mean_first = statistics.fmean(first)
    mean_second = statistics.fmean(second)
    denom = abs(mean_first) + abs(mean_second)
    half_diff_pct = 200.0 * abs(mean_first - mean_second) / denom if denom else 0.0

    slope = _linear_slope(second)
    trend_pct = abs(slope) * len(second) / abs(mean_second) * 100.0 if mean_second else math.inf

    n_blocks = sample_steps // steps_per_flow_through
    used_steps = n_blocks * steps_per_flow_through
    block_means = [
        statistics.fmean(sample[i * steps_per_flow_through : (i + 1) * steps_per_flow_through])
        for i in range(n_blocks)
    ]
    if n_blocks >= 2:
        ci_half_width = (
            _t_critical_95(n_blocks - 1)
            * statistics.stdev(block_means)
            / math.sqrt(n_blocks)
        )
    else:
        ci_half_width = math.inf
    block_mean = statistics.fmean(block_means) if block_means else math.nan
    ci_pct = ci_half_width / abs(block_mean) * 100.0 if block_mean else math.inf

    if half_diff_pct > half_diff_threshold_pct:
        reasons.append("half_window_diff_gt_threshold")
    if trend_pct > trend_threshold_pct:
        reasons.append("trend_gt_threshold")
    if n_blocks < min_blocks:
        reasons.append("insufficient_flow_through_blocks")
    if ci_pct > ci_threshold_pct:
        reasons.append("ci95_gt_threshold")

    stationary = not reasons
    return {
        "stationary": stationary,
        "status": "stationary" if stationary else "not_stationary",
        "status_zh": "定常" if stationary else "未定常",
        "warmup_flow_throughs": warmup_flow_throughs,
        "warmup_steps": warmup_steps,
        "sample_steps": sample_steps,
        "sample_fraction": sample_steps / total_steps,
        "half_window_diff_pct": half_diff_pct,
        "trend_pct": trend_pct,
        "n_blocks": n_blocks,
        "block_steps": steps_per_flow_through,
        "block_means": block_means,
        "ci95_half_width": ci_half_width,
        "ci95_pct": ci_pct,
        "leftover_sample_steps": sample_steps - used_steps,
        "thresholds_pct": {
            "half_window_diff": half_diff_threshold_pct,
            "trend": trend_threshold_pct,
            "ci95": ci_threshold_pct,
        },
        "reasons": reasons,
    }


def protocol_minimum_flow_throughs(warmup: int = 2, min_blocks: int = 8) -> int:
    return warmup + min_blocks


def inspect_fast_path(source_path: Path) -> dict[str, Any]:
    """Count direct torch.mm and gemm-dispatch calls inside step()."""
    tree = ast.parse(source_path.read_text(encoding="utf-8"))
    step_nodes = [
        node for node in ast.walk(tree) if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == "step"
    ]
    direct_mm: list[int] = []
    dispatch_mm: list[int] = []
    for step in step_nodes:
        for node in ast.walk(step):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            if (
                isinstance(func, ast.Attribute)
                and func.attr == "mm"
                and isinstance(func.value, ast.Name)
                and func.value.id == "torch"
            ):
                direct_mm.append(node.lineno)
            if isinstance(func, ast.Attribute) and func.attr == "_mm":
                dispatch_mm.append(node.lineno)
            if isinstance(func, ast.Name) and func.id == "_mm":
                dispatch_mm.append(node.lineno)
    text = source_path.read_text(encoding="utf-8")
    return {
        "step_definitions": len(step_nodes),
        "direct_torch_mm_calls": direct_mm,
        "gemm_dispatch_mm_calls": dispatch_mm,
        "env_switch_occurrences": {
            name: text.count(name) for name in ("TENSORLBM_GEMM_MM", "TENSORLBM_SME_F64_GEMM")
        },
    }


def _batch_from_mem_kb(mem_kb: float) -> str:
    mem_gb = mem_kb / 1e6
    if 500.0 <= mem_gb <= 555.0:
        return "fast"
    if mem_gb >= 570.0:
        return "slow"
    return "unknown"


def load_bench_l2401(repo: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    paths = sorted((repo / "docs/evidence/bench_l2401").glob("node-*.json"))
    for index, path in enumerate(paths):
        doc = json.loads(path.read_text(encoding="utf-8"))
        evidence_set = chr(ord("A") + index)
        for rep in doc.get("repeats", []):
            sres = rep.get("sres") or {}
            if rep.get("returncode") != 0 or not sres:
                continue
            snap = rep.get("node_snapshot") or {}
            mem_kb = float((snap.get("mem") or {}).get("MemTotal_kb") or 0.0)
            rows.append(
                {
                    "evidence_set": evidence_set,
                    "repeat": rep.get("repeat"),
                    "cells": int(sres["n_cells"]),
                    "L": float(sres["L"]),
                    "P": int(sres["P"]),
                    "steps": int(sres["steps"]),
                    "s_per_step": float(sres["ms_per_step"]) / 1000.0,
                    "s_per_step_min": float(sres["ms_min"]) / 1000.0,
                    "mlups": float(sres["mlups"]),
                    "setup_s": float(sres["setup_s_max"]),
                    "wall_external_s": float(rep["wall_external_s"]),
                    "wall_module_s": float(sres["wall_s"]),
                    "batch": _batch_from_mem_kb(mem_kb),
                    "exclusive": True,
                }
            )
    return rows


def summarize_bench(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        raise ValueError("no benchmark rows")
    s_values = [r["s_per_step"] for r in rows]
    s_mean = statistics.fmean(s_values)
    return {
        "n": len(rows),
        "cells": rows[0]["cells"],
        "s_per_step_mean": s_mean,
        "s_per_step_min_of_means": min(s_values),
        "s_per_step_max_of_means": max(s_values),
        "s_per_step_fastest_single_step": min(r["s_per_step_min"] for r in rows),
        "mlups_mean_of_ratios": statistics.fmean(r["mlups"] for r in rows),
        "mlups_ratio_of_means": rows[0]["cells"] / s_mean / 1e6,
        "repeat_range_pct": (max(s_values) - min(s_values)) / s_mean * 100.0,
        "mixed_range_pct": (max(s_values) - min(r["s_per_step_min"] for r in rows)) / s_mean * 100.0,
        "setup_s_min": min(r["setup_s"] for r in rows),
        "setup_s_max": max(r["setup_s"] for r in rows),
    }


def leave_one_out(rows: list[dict[str, Any]], *, holdout: str = "run") -> list[dict[str, Any]]:
    if holdout not in {"run", "evidence_set"}:
        raise ValueError("holdout must be run or evidence_set")
    results: list[dict[str, Any]] = []
    groups = (
        [(i, rows[:i] + rows[i + 1 :]) for i in range(len(rows))]
        if holdout == "run"
        else [
            (i, [r for r in rows if r["evidence_set"] != row["evidence_set"]])
            for i, row in enumerate(rows)
        ]
    )
    for i, train in groups:
        test = rows[i]
        s_mean = statistics.fmean(r["s_per_step"] for r in train)
        setup_mean = statistics.fmean(r["setup_s"] for r in train)
        overhead_mean = statistics.fmean(
            r["wall_external_s"] - r["setup_s"] - r["steps"] * r["s_per_step"] for r in train
        )
        predicted = overhead_mean + setup_mean + test["steps"] * s_mean
        measured = test["wall_external_s"]
        results.append(
            {
                "evidence_set": test["evidence_set"],
                "repeat": test["repeat"],
                "predicted_wall_s": predicted,
                "measured_wall_s": measured,
                "rel_err_pct": 100.0 * (predicted - measured) / measured,
            }
        )
    return results


def load_two_node_p16(repo: Path) -> dict[str, Any]:
    summary_path = repo / "docs/evidence/mn_r3/summary_mnr3a_17.json"
    rung_path = repo / "docs/evidence/suboff_multinode_scaling_2026-12/rung_2n_slow_mnr3a17.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    rung = json.loads(rung_path.read_text(encoding="utf-8"))
    run = summary["runs"][0]
    return {
        "source_summary": str(summary_path.relative_to(repo)),
        "source_rung": str(rung_path.relative_to(repo)),
        "nodes": int(run["n_nodes"]),
        "P": int(run["P"]),
        "p_local": int(run["p_local"]),
        "steps": int(run["steps"]),
        "steps_done": int(run["steps_done"]),
        "s_per_step": float(run["ms_step_max"]) / 1000.0,
        "mlups": float(run["mlups"]),
        "batch": rung.get("batch"),
        "rc": int(summary["rc"]),
        "same_batch_reference_s_per_step": float(summary["ref_single_node_ms"]) / 1000.0,
        "speedup": float(run["speedup_vs_single_node"]),
        "efficiency": float(run["efficiency"]),
        "carried_over": "carried over" in rung.get("note", ""),
    }


def load_fast_reference(repo: Path) -> dict[str, Any]:
    summary_path = repo / "docs/evidence/mn_r3/summary_mnr3a_4.json"
    rung_path = repo / "docs/evidence/suboff_multinode_scaling_2026-12/rung_1n_fast_mnr3a4.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    rung = json.loads(rung_path.read_text(encoding="utf-8"))
    return {
        "source_summary": str(summary_path.relative_to(repo)),
        "source_rung": str(rung_path.relative_to(repo)),
        "reference_s_per_step": float(summary["ref_single_node_ms"]) / 1000.0,
        "reference_s_per_step_min": float(summary["ref_single_node_ms_min"]) / 1000.0,
        "rc": int(summary["rc"]),
        "completed_runs": len(summary.get("runs", [])),
        "batch": rung.get("batch"),
        "carried_over": "carried over" in rung.get("note", ""),
    }


def load_h8_jobs(h8_root: Path) -> list[dict[str, Any]]:
    path = h8_root / "docs/suboff_accuracy/H8_jobs.json"
    doc = json.loads(path.read_text(encoding="utf-8"))
    return doc.get("jobs", [])


def load_h8_ledger(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("lane") == "H8":
                rows.append(row)
    return rows


def l120_ab_summary(ledger_rows: list[dict[str, Any]]) -> dict[str, Any]:
    names = {
        "P8_off": "sah8c_L120_P8_off",
        "P8_on": "sah8c_L120_P8_on",
        "P4_off": "sah8c_L120_P4_off",
        "P4_on": "sah8c_L120_P4_on",
    }
    out: dict[str, Any] = {}
    for key, run_id in names.items():
        rows = [r for r in ledger_rows if r.get("run_id") == run_id and r.get("s_per_step") is not None]
        vals = [float(r["s_per_step"]) for r in rows]
        ratios = [float(r["cells_total"]) / float(r["s_per_step"]) / 1e6 for r in rows]
        out[key] = {
            "run_id": run_id,
            "s_per_step": vals,
            "s_per_step_mean": statistics.fmean(vals),
            "mlups": ratios,
            "mlups_mean_of_ratios": statistics.fmean(ratios),
        }
    for p in ("P8", "P4"):
        off = out[f"{p}_off"]["s_per_step_mean"]
        on = out[f"{p}_on"]["s_per_step_mean"]
        out[p] = {
            "on_off_ratio": on / off,
            "mean_improvement_pct": 100.0 * (1.0 - on / off),
            "prereg_5pct_mean_pass": 100.0 * (1.0 - on / off) >= 5.0,
        }
    return out


def build_summary(repo: Path, ledger: Path | None = None, h8_root: Path | None = None) -> dict[str, Any]:
    bench = load_bench_l2401(repo)
    summary: dict[str, Any] = {
        "fast_path": inspect_fast_path(repo / "src/tensorlbm/suboff_fast_cpu.py"),
        "bench_l2401": summarize_bench(bench),
        "leave_one_out_run": leave_one_out(bench, holdout="run"),
        "leave_one_out_evidence_set": leave_one_out(bench, holdout="evidence_set"),
        "two_node_p16": load_two_node_p16(repo),
        "fast_reference": load_fast_reference(repo),
        "protocol_minimum_flow_throughs": protocol_minimum_flow_throughs(),
    }
    if ledger is not None:
        ledger_rows = load_h8_ledger(ledger)
        summary["l120_ab"] = l120_ab_summary(ledger_rows)
        summary["h8_ledger_rows"] = len(ledger_rows)
    if h8_root is not None:
        jobs = load_h8_jobs(h8_root)
        wanted = {"sah8_l240_a2", "sah8_l120_3", "sah8_l240_b2"}
        summary["named_site_jobs"] = [j for j in jobs if j.get("job_id") in wanted]
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--repo", type=Path, default=Path("."))
    parser.add_argument("--ledger", type=Path)
    parser.add_argument("--h8-root", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    summary = build_summary(args.repo.resolve(), args.ledger, args.h8_root)
    text = json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True)
    if args.output:
        args.output.write_text(text + "\n", encoding="utf-8")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
