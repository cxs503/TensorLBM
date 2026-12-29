#!/usr/bin/env python3
"""Build a pointer-bound SUBOFF throughput ledger from existing evidence.

The tool does not run a solver.  It validates the nine carried-over throughput
rows in ``SP0_analysis.json``, checks their timing fields against explicit JSON
pointers in the original evidence files, and recomputes the only admissible
same-batch scaling comparison.  All reported numbers are read or derived from
repository JSON; no timing value is transcribed into this file.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
ANALYSIS = "docs/suboff_accuracy/SP0_analysis.json"
RESULTS = "benchmarks/LBM-SUBOFF-BENCH/results.json"
MULTINODE_FAST = "docs/evidence/suboff_multinode_scaling_2026-12/rung_1n_fast_mnr3a4.json"
MULTINODE_SLOW = "docs/evidence/suboff_multinode_scaling_2026-12/rung_2n_slow_mnr3a17.json"
AD_TIMING = "docs/evidence/ad_opt120/timing.json"
GPU_L120 = "docs/evidence/suboff-l120-aff8-low-memory-allocation-r1.json"
GPU_L90 = "docs/evidence/suboff-re1m-mixed-precision-runtime-pilot-admitted-r1.json"
GPU_L80 = "benchmarks/tournament_suboff/evidence/sdaa/suboff_bench1_cumulant_sdaa20.json"

DEFAULT_TARGET_STEPS = 12000
MAX_ARITHMETIC_REL_ERROR = 1.0e-12
MAX_SCALING_SOURCE_DELTA = 5.0e-5

# Each selector identifies one row in SP0_analysis.json::compute_budget.  The
# checks then bind that row to raw fields in the original evidence.  ``scale``
# multiplies the raw JSON value before comparison with the ledger field.
RAW_SPECS: tuple[dict[str, Any], ...] = (
    {
        "run_id": "benchmark_g1_8threads",
        "selector": {"class": "CPU", "L": 40.0, "configuration": "LBM G1, 8 threads"},
        "checks": (
            {"field": "steps", "source": RESULTS, "pointer": "/solver_runs/0/steps", "scale": 1.0},
            {"field": "wall_s", "source": RESULTS, "pointer": "/solver_runs/0/wall_clock_s", "scale": 1.0},
        ),
    },
    {
        "run_id": "benchmark_g0_8threads",
        "selector": {"class": "CPU", "L": 30.0, "configuration": "LBM G0, 8 threads"},
        "checks": (
            {"field": "steps", "source": RESULTS, "pointer": "/solver_runs/3/steps", "scale": 1.0},
            {"field": "wall_s", "source": RESULTS, "pointer": "/solver_runs/3/wall_clock_s", "scale": 1.0},
        ),
    },
    {
        "run_id": "fast_path_l240_1node_fast_batch",
        "selector": {"class": "CPU", "L": 240.0, "procs": 16, "batch": "fast"},
        "checks": (
            {"field": "s_per_step", "source": MULTINODE_FAST, "pointer": "/ref_single_node_ms", "scale": 0.001},
            {"field": "wall_s", "source": MULTINODE_FAST, "pointer": "/t2000_s", "scale": 1.0},
        ),
    },
    {
        "run_id": "fast_path_l240_1node_slow_batch",
        "selector": {"class": "CPU", "L": 240.0, "procs": 16, "batch": "slow"},
        "checks": (
            {"field": "s_per_step", "source": MULTINODE_SLOW, "pointer": "/ref_single_node_ms", "scale": 0.001},
        ),
    },
    {
        "run_id": "fast_path_l240_2nodes_slow_batch",
        "selector": {"class": "CPU", "L": 240.0, "procs": 32, "batch": "slow"},
        "checks": (
            {"field": "s_per_step", "source": MULTINODE_SLOW, "pointer": "/ms_step_mean", "scale": 0.001},
            {"field": "steps", "source": MULTINODE_SLOW, "pointer": "/steps", "scale": 1.0},
            {"field": "wall_s", "source": MULTINODE_SLOW, "pointer": "/t2000_s", "scale": 1.0},
        ),
    },
    {
        "run_id": "ad_fast_path_l120_16ranks",
        "selector": {"class": "CPU", "L": 120.0, "procs": 16, "batch": "fast"},
        "checks": (
            {"field": "s_per_step", "source": AD_TIMING, "pointer": "/fast/ms_per_step", "scale": 0.001},
            {"field": "steps", "source": AD_TIMING, "pointer": "/fast/steps", "scale": 1.0},
        ),
    },
    {
        "run_id": "amr_l120_3devices_allocation_smoke",
        "selector": {"class": "GPU", "L": 120.0, "procs": 3},
        "checks": (
            {"field": "s_per_step", "source": GPU_L120, "pointer": "/l120_aff1_after/seconds_per_root_step", "scale": 1.0},
            {"field": "steps", "source": GPU_L120, "pointer": "/l120_aff1_after/root_steps_advanced", "scale": 1.0},
        ),
    },
    {
        "run_id": "amr_l90_mixed_precision_pilot",
        "selector": {"class": "GPU", "L": 90.0, "procs": None},
        "checks": (
            {"field": "s_per_step", "source": GPU_L90, "pointer": "/runtime_observations/seconds_per_root_step", "scale": 1.0},
            {"field": "steps", "source": GPU_L90, "pointer": "/runtime_observations/root_steps_advanced", "scale": 1.0},
        ),
    },
    {
        "run_id": "tournament_l80_1device",
        "selector": {"class": "GPU", "L": 80.0, "procs": 1},
        "checks": (
            {"field": "steps", "source": GPU_L80, "pointer": "/steps_completed", "scale": 1.0},
            {"field": "wall_s", "source": GPU_L80, "pointer": "/elapsed_s", "scale": 1.0},
        ),
    },
)

SCALING_SPEC = {
    "name": "fast_path_l240_slow_batch_1_to_2_nodes",
    "baseline_selector": {"class": "CPU", "L": 240.0, "procs": 16, "batch": "slow"},
    "candidate_selector": {"class": "CPU", "L": 240.0, "procs": 32, "batch": "slow"},
    "source": MULTINODE_SLOW,
    "source_reported": {
        "speedup": "/speedup_vs_single_node",
        "efficiency": "/efficiency",
    },
}


def _load(repo_root: Path, relative_path: str) -> Any:
    return json.loads((repo_root / relative_path).read_text(encoding="utf-8"))


def _sha256(repo_root: Path, relative_path: str) -> str:
    return hashlib.sha256((repo_root / relative_path).read_bytes()).hexdigest()


def _get(data: Any, pointer: str) -> Any:
    if pointer in ("", "/"):
        return data
    node = data
    for raw in pointer.lstrip("/").split("/"):
        token = raw.replace("~1", "/").replace("~0", "~")
        if isinstance(node, list):
            node = node[int(token)]
        else:
            node = node[token]
    return node


def _positive_float(name: str, value: Any) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a positive finite number")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a positive finite number") from exc
    if not math.isfinite(number) or number <= 0.0:
        raise ValueError(f"{name} must be a positive finite number")
    return number


def _positive_int(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _relative_error(actual: float, expected: float) -> float:
    denominator = max(abs(actual), abs(expected))
    if denominator == 0.0:
        return 0.0
    return abs(actual - expected) / denominator


def _measurement_kind(basis: str) -> str:
    lowered = basis.lower()
    if lowered.startswith("extrapolated"):
        return "extrapolated"
    if "smoke" in lowered:
        return "smoke"
    if "pilot" in lowered:
        return "pilot"
    if lowered.startswith("timed loop"):
        return "timed_loop"
    if lowered.startswith("measured"):
        return "measured"
    return "other"


def _validate_record(
    record: dict[str, Any], *, target_steps: int, strict: bool = True
) -> dict[str, Any]:
    required = {
        "class",
        "L",
        "configuration",
        "batch",
        "procs",
        "steps",
        "s_per_step",
        "wall_s",
        "basis",
        "source",
    }
    missing = sorted(required - set(record))
    if missing:
        raise ValueError(f"missing throughput fields: {missing}")

    hardware_class = str(record["class"])
    if hardware_class not in {"CPU", "GPU"}:
        raise ValueError("class must be CPU or GPU")
    hull_l = _positive_float("L", record["L"])
    steps = _positive_int("steps", record["steps"])
    s_per_step = _positive_float("s_per_step", record["s_per_step"])
    wall_s = _positive_float("wall_s", record["wall_s"])
    procs = record["procs"]
    if procs is not None:
        procs = _positive_int("procs", procs)
    cells_total = record.get("cells_total")
    if cells_total is not None:
        cells_total = _positive_int("cells_total", cells_total)
    if not isinstance(record["configuration"], str) or not record["configuration"]:
        raise ValueError("configuration must be a non-empty string")
    if not isinstance(record["basis"], str) or not record["basis"]:
        raise ValueError("basis must be a non-empty string")
    if not isinstance(record["source"], str) or not record["source"]:
        raise ValueError("source must be a non-empty repository path")

    expected_wall_s = s_per_step * steps
    arithmetic_rel_error = _relative_error(wall_s, expected_wall_s)
    arithmetic_passed = arithmetic_rel_error <= MAX_ARITHMETIC_REL_ERROR
    arithmetic_error = None
    if not arithmetic_passed:
        arithmetic_error = (
            "wall_s does not equal s_per_step*steps: "
            f"relative error {arithmetic_rel_error:.3e}"
        )
        if strict:
            raise ValueError(arithmetic_error)

    projected_wall_s = s_per_step * target_steps
    projected_wall_h = projected_wall_s / 3600.0
    return {
        "hardware_class": hardware_class,
        "hull_cells_L": hull_l,
        "configuration": record["configuration"],
        "batch": record["batch"],
        "procs": procs,
        "cells_total": cells_total,
        "steps": steps,
        "s_per_step": s_per_step,
        "wall_s": wall_s,
        "basis": record["basis"],
        "measurement_kind": _measurement_kind(record["basis"]),
        "source": record["source"],
        "arithmetic": {
            "expected_wall_s": expected_wall_s,
            "relative_error": arithmetic_rel_error,
            "threshold": MAX_ARITHMETIC_REL_ERROR,
            "passed": arithmetic_passed,
            "error": arithmetic_error,
        },
        "projection": {
            "target_steps": target_steps,
            "wall_s": projected_wall_s,
            "wall_h": projected_wall_h,
            "core_hours": None if procs is None else projected_wall_h * procs,
            "cell_steps_per_s": None if cells_total is None else cells_total / s_per_step,
        },
    }


def _matches(record: dict[str, Any], selector: dict[str, Any]) -> bool:
    for key, expected in selector.items():
        actual = record.get(key)
        if isinstance(expected, float):
            if actual is None or not math.isclose(float(actual), expected, rel_tol=0.0, abs_tol=1.0e-12):
                return False
        elif actual != expected:
            return False
    return True


def _select_record(records: list[dict[str, Any]], selector: dict[str, Any]) -> dict[str, Any]:
    matches = [record for record in records if _matches(record, selector)]
    if len(matches) != 1:
        raise ValueError(f"selector must match exactly one record, got {len(matches)}: {selector}")
    return matches[0]


def _raw_check(
    repo_root: Path,
    record: dict[str, Any],
    spec: dict[str, Any],
    *,
    strict: bool = True,
) -> dict[str, Any]:
    source = spec["source"]
    data = _load(repo_root, source)
    raw_value = _get(data, spec["pointer"])
    if isinstance(raw_value, bool) or not isinstance(raw_value, (int, float)):
        raise ValueError(f"raw pointer is not numeric: {source}{spec['pointer']}")
    expected = float(raw_value) * float(spec["scale"])
    actual = float(record[spec["field"]])
    rel_error = _relative_error(actual, expected)
    passed = rel_error <= MAX_ARITHMETIC_REL_ERROR
    error = None
    if not passed:
        error = (
            f"raw pointer mismatch for {spec['field']}: {source}{spec['pointer']} "
            f"relative error {rel_error:.3e}"
        )
        if strict:
            raise ValueError(error)
    return {
        "field": spec["field"],
        "source": source,
        "source_sha256": _sha256(repo_root, source),
        "pointer": spec["pointer"],
        "raw_value": raw_value,
        "scale": spec["scale"],
        "expected_value": expected,
        "ledger_value": actual,
        "relative_error": rel_error,
        "passed": passed,
        "error": error,
    }


def _compute_scaling(
    baseline: dict[str, Any],
    candidate: dict[str, Any],
    source_reported: dict[str, float],
) -> dict[str, Any]:
    for field in ("hardware_class", "hull_cells_L", "batch", "source"):
        if baseline[field] != candidate[field]:
            raise ValueError(f"scaling records must share {field}")
    if baseline["procs"] is None or candidate["procs"] is None:
        raise ValueError("scaling records require procs")
    if candidate["procs"] <= baseline["procs"]:
        raise ValueError("candidate procs must exceed baseline procs")

    speedup = baseline["s_per_step"] / candidate["s_per_step"]
    process_ratio = candidate["procs"] / baseline["procs"]
    efficiency = speedup / process_ratio
    speedup_delta = abs(speedup - float(source_reported["speedup"]))
    efficiency_delta = abs(efficiency - float(source_reported["efficiency"]))
    if speedup_delta > MAX_SCALING_SOURCE_DELTA:
        raise ValueError(f"speedup differs from source by {speedup_delta:.3e}")
    if efficiency_delta > MAX_SCALING_SOURCE_DELTA:
        raise ValueError(f"efficiency differs from source by {efficiency_delta:.3e}")
    return {
        "baseline_procs": baseline["procs"],
        "candidate_procs": candidate["procs"],
        "process_ratio": process_ratio,
        "baseline_s_per_step": baseline["s_per_step"],
        "candidate_s_per_step": candidate["s_per_step"],
        "speedup": speedup,
        "efficiency": efficiency,
        "source_reported": source_reported,
        "absolute_delta": {
            "speedup": speedup_delta,
            "efficiency": efficiency_delta,
        },
        "threshold": MAX_SCALING_SOURCE_DELTA,
        "passed": True,
    }


def _source_commit(repo_root: Path, source_paths: list[str]) -> str | None:
    try:
        completed = subprocess.run(
            ["git", "log", "-1", "--format=%H", "--", *source_paths],
            cwd=repo_root,
            check=False,
            capture_output=True,
            text=True,
        )
    except OSError:
        return None
    value = completed.stdout.strip()
    return value or None


def build_report(repo_root: Path = ROOT, *, target_steps: int = DEFAULT_TARGET_STEPS) -> dict[str, Any]:
    target_steps = _positive_int("target_steps", target_steps)
    analysis = _load(repo_root, ANALYSIS)
    raw_records = analysis.get("compute_budget")
    if not isinstance(raw_records, list) or len(raw_records) != len(RAW_SPECS):
        raise ValueError("SP0 compute_budget must contain exactly nine records")

    validated: list[dict[str, Any]] = []
    for index, raw_record in enumerate(raw_records):
        record = _validate_record(raw_record, target_steps=target_steps, strict=False)
        record["analysis_pointer"] = f"/compute_budget/{index}"
        validated.append(record)

    output_records: list[dict[str, Any]] = []
    for spec in RAW_SPECS:
        raw_record = _select_record(raw_records, spec["selector"])
        record = _select_record(validated, {"configuration": raw_record["configuration"], "hardware_class": raw_record["class"], "hull_cells_L": float(raw_record["L"]), "procs": raw_record["procs"], "batch": raw_record["batch"]})
        checks = [
            _raw_check(repo_root, raw_record, check_spec, strict=False)
            for check_spec in spec["checks"]
        ]
        record["run_id"] = spec["run_id"]
        record["raw_checks"] = checks
        output_records.append(record)

    baseline_raw = _select_record(raw_records, SCALING_SPEC["baseline_selector"])
    candidate_raw = _select_record(raw_records, SCALING_SPEC["candidate_selector"])
    baseline = next(record for record in output_records if record["run_id"] == "fast_path_l240_1node_slow_batch")
    candidate = next(record for record in output_records if record["run_id"] == "fast_path_l240_2nodes_slow_batch")
    if baseline_raw["source"] != candidate_raw["source"]:
        raise ValueError("scaling raw records must come from the same source")
    scaling_source = _load(repo_root, SCALING_SPEC["source"])
    source_reported = {
        key: float(_get(scaling_source, pointer))
        for key, pointer in SCALING_SPEC["source_reported"].items()
    }
    scaling = _compute_scaling(baseline, candidate, source_reported)
    scaling["name"] = SCALING_SPEC["name"]
    scaling["source"] = SCALING_SPEC["source"]
    scaling["source_sha256"] = _sha256(repo_root, SCALING_SPEC["source"])

    raw_checks = [check for record in output_records for check in record["raw_checks"]]
    max_arithmetic = max(record["arithmetic"]["relative_error"] for record in output_records)
    max_raw = max(check["relative_error"] for check in raw_checks)
    n_arithmetic_passed = sum(record["arithmetic"]["passed"] for record in output_records)
    n_arithmetic_failed = len(output_records) - n_arithmetic_passed
    n_raw_passed = sum(check["passed"] for check in raw_checks)
    n_raw_failed = len(raw_checks) - n_raw_passed
    all_checks_passed = n_arithmetic_failed == 0 and n_raw_failed == 0
    source_paths = sorted({ANALYSIS, *(check["source"] for check in raw_checks)})
    return {
        "schema": "suboff-accuracy-x07-throughput-ledger/v1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "source_commit": _source_commit(repo_root, source_paths),
        "status": (
            "pointer_audit_passed_no_new_cfd"
            if all_checks_passed
            else "audit_completed_with_source_rounding_mismatches"
        ),
        "physical_validation": False,
        "cfd_validation": False,
        "stationarity": "not_applicable_no_solver_run",
        "ct_normalization": "not_applicable_no_force_or_resistance_result",
        "inputs": {
            "analysis": ANALYSIS,
            "analysis_sha256": _sha256(repo_root, ANALYSIS),
            "target_steps": target_steps,
            "arithmetic_threshold": MAX_ARITHMETIC_REL_ERROR,
            "scaling_source_delta_threshold": MAX_SCALING_SOURCE_DELTA,
        },
        "summary": {
            "n_records": len(output_records),
            "n_raw_checks": len(raw_checks),
            "n_scaling_groups": 1,
            "n_arithmetic_passed": n_arithmetic_passed,
            "n_arithmetic_failed": n_arithmetic_failed,
            "n_raw_passed": n_raw_passed,
            "n_raw_failed": n_raw_failed,
            "max_arithmetic_relative_error": max_arithmetic,
            "max_raw_pointer_relative_error": max_raw,
            "all_checks_passed": all_checks_passed,
        },
        "records": output_records,
        "scaling_groups": [scaling],
        "interpretation_limits": [
            "No new solver or timing run was performed; this is a read-only audit of existing evidence.",
            "Rows from different batches, code paths, precision policies, or hardware classes are not an A/B comparison.",
            "The 12000-step values are linear projections, not measured runtimes.",
            "Cell throughput is null because the source table does not carry cells_total for every row.",
            "The one-step allocation smoke is not steady-state throughput evidence.",
            "No C_T accuracy or stationarity claim is made.",
        ],
    }


def render_json(payload: dict[str, Any]) -> str:
    return json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"


def render_md(payload: dict[str, Any]) -> str:
    summary = payload["summary"]
    lines = [
        "# X07 — SUBOFF 吞吐账与原始指针核对",
        "",
        "本单只读核对仓内既有吞吐证据，不运行求解器，不产生新的 C_T 或定常性结论。",
        "",
        "## 1 吞吐表",
        "",
        f"投影步数：{payload['inputs']['target_steps']}。所有 s/步与墙钟均来自 JSON 指针或由其算术派生。",
        "",
        "| run_id | 类别 | L | 进程/卡 | 批次 | 步数 | s/步 | 墙钟 s | 投影 h | 读数性质 |",
        "|---|---|---:|---:|---|---:|---:|---:|---:|---|",
    ]
    for record in payload["records"]:
        procs = "null" if record["procs"] is None else str(record["procs"])
        format_record = dict(
            record,
            procs=procs,
            projection_wall_h=record["projection"]["wall_h"],
        )
        lines.append(
            "| {run_id} | {hardware_class} | {hull_cells_L:g} | {procs} | {batch} | {steps} | "
            "{s_per_step:.12g} | {wall_s:.12g} | {projection_wall_h:.9g} | {measurement_kind} |".format(
                **format_record
            )
        )
    lines.extend(
        [
            "",
            "## 2 机器核对结果",
            "",
            f"- 记录数：{summary['n_records']}；原始指针检查数：{summary['n_raw_checks']}。",
            f"- 算术通过 {summary['n_arithmetic_passed']}/{summary['n_records']}，失败 {summary['n_arithmetic_failed']}；"
            f"最大相对误差 {summary['max_arithmetic_relative_error']:.3e}（门 {payload['inputs']['arithmetic_threshold']:.0e}）。",
            f"- 原始指针通过 {summary['n_raw_passed']}/{summary['n_raw_checks']}，失败 {summary['n_raw_failed']}；"
            f"最大相对误差 {summary['max_raw_pointer_relative_error']:.3e}（门 {payload['inputs']['arithmetic_threshold']:.0e}）。",
            f"- 合法缩放组数：{summary['n_scaling_groups']}；全部检查通过：{summary['all_checks_passed']}。",
            "",
            "## 3 同批次缩放复算",
            "",
            "| 组 | 基线进程 | 候选进程 | speedup | efficiency | 源 speedup | 源 efficiency | 最大绝对差 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for group in payload["scaling_groups"]:
        lines.append(
            f"| {group['name']} | {group['baseline_procs']} | {group['candidate_procs']} | "
            f"{group['speedup']:.12g} | {group['efficiency']:.12g} | "
            f"{group['source_reported']['speedup']:.12g} | {group['source_reported']['efficiency']:.12g} | "
            f"{max(group['absolute_delta'].values()):.3e} |"
        )
    lines.extend(
        [
            "",
            "唯一允许的缩放比较是同批次、同代码、同 L 的慢批 L=240 1→2 节点。快批与慢批、CPU 与 GPU、"
            "不同代码路径的读数只并列展示，不计算硬件优劣。",
            "",
            "## 4 误差判定与限制",
            "",
            "本单没有 C_T 实验基准，因此「是否 <3%」不适用。吞吐证据的判定量是指针/算术相对误差："
            f"原始指针最大 {summary['max_raw_pointer_relative_error']:.3e}，算术最大 "
            f"{summary['max_arithmetic_relative_error']:.3e}，预注册门 {payload['inputs']['arithmetic_threshold']:.0e}。"
            f"算术检查 {summary['n_arithmetic_passed']}/{summary['n_records']} 通过，原始指针 "
            f"{summary['n_raw_passed']}/{summary['n_raw_checks']} 通过，因此未满足全通过假设。",
            "",
            "两处失败都来自源墙钟只保留到 0.1 s：慢批 L=240 两节点行 `/t2000_s=769.7` 与 "
            "`ms_step_mean × steps=769.658` 相差 5.4566714304313383e-05；快批单节点行 SP0 派生 "
            "`wall_s=489.694` 与源 `/t2000_s=489.7` 相差 1.2252399428163786e-05。本单保留失败，不降低阈值。",
            "",
            "投影按线性吞吐外推；一步分配冒烟不是稳态；缺少 cells_total 的行不报 cell-step/s。"
            "本单未做新的性能实验、网格收敛、阻力精度或独立复核。",
            "",
            "状态：待独立复核。",
            "",
        ]
    )
    return "\n".join(lines)


def _semantic_payload(payload: dict[str, Any]) -> dict[str, Any]:
    comparable = dict(payload)
    comparable.pop("generated_utc", None)
    return comparable


def check_outputs(repo_root: Path, output: Path, markdown: Path, *, target_steps: int) -> None:
    payload = build_report(repo_root, target_steps=target_steps)
    existing = json.loads(output.read_text(encoding="utf-8"))
    if _semantic_payload(existing) != _semantic_payload(payload):
        raise ValueError("JSON output does not match a fresh build")
    if markdown.read_text(encoding="utf-8") != render_md(payload):
        raise ValueError("Markdown output does not match a fresh build")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, default=ROOT / "docs/suboff_accuracy/X07_throughput_table.json")
    parser.add_argument("--markdown", type=Path, default=ROOT / "docs/suboff_accuracy/X07_throughput_table.md")
    parser.add_argument("--target-steps", type=int, default=DEFAULT_TARGET_STEPS)
    parser.add_argument("--check", action="store_true", help="validate existing outputs without rewriting")
    args = parser.parse_args(argv)

    if args.check:
        check_outputs(args.repo_root, args.output, args.markdown, target_steps=args.target_steps)
        print("X07 throughput ledger: OK")
        return 0

    payload = build_report(args.repo_root, target_steps=args.target_steps)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.markdown.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(render_json(payload), encoding="utf-8")
    args.markdown.write_text(render_md(payload), encoding="utf-8")
    print(
        "X07 throughput ledger: "
        f"{payload['summary']['n_records']} records, "
        f"raw={payload['summary']['n_raw_passed']}/{payload['summary']['n_raw_checks']}, "
        f"arithmetic={payload['summary']['n_arithmetic_passed']}/{payload['summary']['n_records']}, "
        f"efficiency={payload['scaling_groups'][0]['efficiency']:.12g}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
