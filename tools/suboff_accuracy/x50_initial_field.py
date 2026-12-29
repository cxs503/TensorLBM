#!/usr/bin/env python3
"""Compare SUBOFF uniform and rest initial fields from raw force histories.

The production solver is invoked only by ``run``.  ``check`` recomputes every
metric from the force text embedded in the evidence JSON with an independent
pure-Python implementation; it does not trust the stored metric fields.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Any

import numpy as np

SCHEMA = "suboff-initial-field-comparison/v1"
EARLY_STEPS = 40
TAIL_FRACTION = 0.20
BAND_FRACTION = 0.05
L1_RATIO_MAX = 0.50
PERIOD2_RATIO_MAX = 0.20


def parse_fx_text(text: str) -> np.ndarray:
    """Parse ``# step fx fy fz`` history and enforce a dense finite sequence."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines or lines[0] != "# step fx fy fz":
        raise ValueError("missing exact fx header")
    rows: list[list[float]] = []
    for line in lines[1:]:
        fields = line.split()
        if len(fields) != 4:
            raise ValueError("fx row must contain step fx fy fz")
        rows.append([float(value) for value in fields])
    if len(rows) < 8:
        raise ValueError("at least eight force samples are required")
    array = np.asarray(rows, dtype=np.float64)
    if not np.isfinite(array).all():
        raise ValueError("non-finite force history")
    expected = np.arange(1, len(array) + 1, dtype=np.float64)
    if not np.array_equal(array[:, 0], expected):
        raise ValueError("force steps must be dense and start at one")
    return array


def _tail_count(n: int) -> int:
    return max(4, int(math.ceil(n * TAIL_FRACTION)))


def metrics_numpy(uniform: np.ndarray, rest: np.ndarray) -> dict[str, Any]:
    """Primary vectorized metric implementation."""
    if uniform.shape != rest.shape or uniform.ndim != 2 or uniform.shape[1] != 4:
        raise ValueError("uniform and rest histories must have matching (n, 4) shape")
    n = len(uniform)
    if n < 8:
        raise ValueError("at least eight samples are required")
    if not np.isfinite(uniform).all() or not np.isfinite(rest).all():
        raise ValueError("non-finite force history")
    u = uniform[:, 1]
    r = rest[:, 1]
    steps = uniform[:, 0].astype(np.int64)
    tail_n = _tail_count(n)
    common_tail = float(np.mean(np.concatenate((u[-tail_n:], r[-tail_n:]))))
    if abs(common_tail) <= 1e-15:
        raise ValueError("common tail mean is zero")
    early_n = min(EARLY_STEPS, n)
    early_steps = steps[:early_n]

    def one_arm(values: np.ndarray) -> dict[str, Any]:
        early = values[:early_n]
        second_difference = early[1:-1] - 0.5 * (early[:-2] + early[2:])
        inside = np.flatnonzero(np.abs(values - common_tail) <= BAND_FRACTION * abs(common_tail))
        return {
            "tail_mean": float(np.mean(values[-tail_n:])),
            "last": float(values[-1]),
            "startup_l1": float(np.mean(np.abs(early - common_tail))),
            "startup_l1_relative": float(np.mean(np.abs(early - common_tail)) / abs(common_tail)),
            "period2_alt_projection": float(abs(np.mean(((-1.0) ** early_steps) * early))),
            "period2_detrended_amplitude": float(0.5 * np.mean(np.abs(second_difference))),
            "first_inside_band_step": int(inside[0] + 1) if len(inside) else None,
        }

    uniform_metrics = one_arm(u)
    rest_metrics = one_arm(r)
    def ratio(numerator: float, denominator: float) -> float | None:
        return None if abs(denominator) <= 1e-15 else numerator / denominator

    ratios = {
        "startup_l1_rest_over_uniform": ratio(rest_metrics["startup_l1"], uniform_metrics["startup_l1"]),
        "period2_alt_rest_over_uniform": ratio(
            rest_metrics["period2_alt_projection"], uniform_metrics["period2_alt_projection"]
        ),
        "period2_detrended_rest_over_uniform": ratio(
            rest_metrics["period2_detrended_amplitude"], uniform_metrics["period2_detrended_amplitude"]
        ),
    }
    u_hit = uniform_metrics["first_inside_band_step"]
    r_hit = rest_metrics["first_inside_band_step"]
    first_entry_pass = None if u_hit is None or r_hit is None else r_hit <= u_hit
    checks = {
        "startup_l1_ratio_pass": (
            ratios["startup_l1_rest_over_uniform"] is not None
            and ratios["startup_l1_rest_over_uniform"] <= L1_RATIO_MAX
        ),
        "period2_alt_ratio_pass": (
            ratios["period2_alt_rest_over_uniform"] is not None
            and ratios["period2_alt_rest_over_uniform"] <= PERIOD2_RATIO_MAX
        ),
        "period2_detrended_ratio_pass": (
            ratios["period2_detrended_rest_over_uniform"] is not None
            and ratios["period2_detrended_rest_over_uniform"] <= PERIOD2_RATIO_MAX
        ),
        "first_entry_pass": first_entry_pass,
    }
    return {
        "common_tail_mean": common_tail,
        "tail_samples_per_arm": tail_n,
        "early_samples": early_n,
        "uniform": uniform_metrics,
        "rest": rest_metrics,
        "ratios": ratios,
        "hypothesis_checks": checks,
        "transient_removal_supported": bool(
            checks["startup_l1_ratio_pass"]
            and checks["period2_alt_ratio_pass"]
            and checks["first_entry_pass"] is not False
        ),
    }


def _parse_fx_rows_python(text: str) -> list[tuple[float, float, float, float]]:
    """Independent scalar parser used only by the check implementation."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines or lines[0] != "# step fx fy fz":
        raise ValueError("missing exact fx header")
    rows: list[tuple[float, float, float, float]] = []
    for expected_step, line in enumerate(lines[1:], start=1):
        fields = line.split()
        if len(fields) != 4:
            raise ValueError("fx row must contain step fx fy fz")
        row = tuple(float(value) for value in fields)
        if not all(math.isfinite(value) for value in row):
            raise ValueError("non-finite force history")
        if row[0] != expected_step:
            raise ValueError("force steps must be dense and start at one")
        rows.append(row)
    if len(rows) < 8:
        raise ValueError("at least eight force samples are required")
    return rows


def metrics_python(uniform_text: str, rest_text: str) -> dict[str, Any]:
    """Independent scalar-loop implementation used by ``check``."""
    u_rows = _parse_fx_rows_python(uniform_text)
    r_rows = _parse_fx_rows_python(rest_text)
    if len(u_rows) != len(r_rows):
        raise ValueError("history shape mismatch")
    u = [row[1] for row in u_rows]
    r = [row[1] for row in r_rows]
    steps = [int(row[0]) for row in u_rows]
    n = len(u)
    tail_n = _tail_count(n)
    common_tail = (sum(u[-tail_n:]) + sum(r[-tail_n:])) / (2 * tail_n)
    if abs(common_tail) <= 1e-15:
        raise ValueError("common tail mean is zero")
    early_n = min(EARLY_STEPS, n)

    def one_arm(values: list[float]) -> dict[str, Any]:
        early = values[:early_n]
        second = [
            early[index] - 0.5 * (early[index - 1] + early[index + 1])
            for index in range(1, len(early) - 1)
        ]
        alternating = sum(((-1.0) ** steps[index]) * early[index] for index in range(early_n))
        hit = next(
            (index + 1 for index, value in enumerate(values) if abs(value - common_tail) <= BAND_FRACTION * abs(common_tail)),
            None,
        )
        return {
            "tail_mean": sum(values[-tail_n:]) / tail_n,
            "last": values[-1],
            "startup_l1": sum(abs(value - common_tail) for value in early) / early_n,
            "startup_l1_relative": sum(abs(value - common_tail) for value in early) / early_n / abs(common_tail),
            "period2_alt_projection": abs(alternating / early_n),
            "period2_detrended_amplitude": 0.5 * sum(abs(value) for value in second) / len(second),
            "first_inside_band_step": hit,
        }

    um = one_arm(u)
    rm = one_arm(r)
    def ratio(numerator: float, denominator: float) -> float | None:
        return None if abs(denominator) <= 1e-15 else numerator / denominator

    ratios = {
        "startup_l1_rest_over_uniform": ratio(rm["startup_l1"], um["startup_l1"]),
        "period2_alt_rest_over_uniform": ratio(rm["period2_alt_projection"], um["period2_alt_projection"]),
        "period2_detrended_rest_over_uniform": ratio(
            rm["period2_detrended_amplitude"], um["period2_detrended_amplitude"]
        ),
    }
    u_hit, r_hit = um["first_inside_band_step"], rm["first_inside_band_step"]
    first_entry_pass = None if u_hit is None or r_hit is None else r_hit <= u_hit
    checks = {
        "startup_l1_ratio_pass": (
            ratios["startup_l1_rest_over_uniform"] is not None
            and ratios["startup_l1_rest_over_uniform"] <= L1_RATIO_MAX
        ),
        "period2_alt_ratio_pass": (
            ratios["period2_alt_rest_over_uniform"] is not None
            and ratios["period2_alt_rest_over_uniform"] <= PERIOD2_RATIO_MAX
        ),
        "period2_detrended_ratio_pass": (
            ratios["period2_detrended_rest_over_uniform"] is not None
            and ratios["period2_detrended_rest_over_uniform"] <= PERIOD2_RATIO_MAX
        ),
        "first_entry_pass": first_entry_pass,
    }
    return {
        "common_tail_mean": common_tail,
        "tail_samples_per_arm": tail_n,
        "early_samples": early_n,
        "uniform": um,
        "rest": rm,
        "ratios": ratios,
        "hypothesis_checks": checks,
        "transient_removal_supported": bool(
            checks["startup_l1_ratio_pass"]
            and checks["period2_alt_ratio_pass"]
            and checks["first_entry_pass"] is not False
        ),
    }


def _close(actual: Any, expected: Any, path: str = "") -> list[str]:
    if isinstance(expected, dict):
        if not isinstance(actual, dict) or set(actual) != set(expected):
            return [path or "<root>"]
        errors: list[str] = []
        for key in expected:
            errors.extend(_close(actual[key], expected[key], f"{path}/{key}"))
        return errors
    if isinstance(expected, list):
        if not isinstance(actual, list) or len(actual) != len(expected):
            return [path or "<root>"]
        errors = []
        for index, value in enumerate(expected):
            errors.extend(_close(actual[index], value, f"{path}/{index}"))
        return errors
    if isinstance(expected, bool) or expected is None or isinstance(expected, str):
        return [] if actual == expected else [path]
    if isinstance(expected, (int, float)):
        if not isinstance(actual, (int, float)) or isinstance(actual, bool):
            return [path]
        tolerance = 1e-12 * abs(float(expected)) + 1e-15
        return [] if abs(float(actual) - float(expected)) <= tolerance else [path]
    return [] if actual == expected else [path]


def _solver_command(L: int, init: str, fx_path: Path) -> list[str]:
    return [
        sys.executable,
        "-m",
        "tensorlbm.suboff_fast_cpu",
        "--L",
        str(L),
        "--re",
        "1000",
        "--u-in",
        "0.06",
        "--eps",
        "0.5",
        "--steps",
        "80",
        "--warm",
        "0",
        "--init",
        init,
        "--threads",
        "4",
        "--pin",
        "none",
        "--log-every",
        "1",
        "--fx-file",
        str(fx_path),
        "--tag",
        f"x50_L{L}_{init}_80",
    ]


def _run_one(repo_root: Path, work: Path, L: int, init: str) -> dict[str, Any]:
    fx_path = work / f"L{L}_{init}_fx.txt"
    command = _solver_command(L, init, fx_path)
    env = os.environ.copy()
    env["PYTHONPATH"] = str(repo_root / "src") + os.pathsep + env.get("PYTHONPATH", "")
    completed = subprocess.run(
        command,
        cwd=repo_root,
        env=env,
        text=True,
        capture_output=True,
        timeout=110,
        check=False,
    )
    if completed.returncode != 0:
        raise RuntimeError(f"solver failed for L={L} init={init}: rc={completed.returncode}")
    sres = None
    for line in completed.stdout.splitlines():
        if line.startswith("SRES "):
            sres = json.loads(line[5:])
    if sres is None or "SDONE" not in completed.stdout.splitlines():
        raise RuntimeError(f"solver completion record missing for L={L} init={init}")
    fx_text = fx_path.read_text(encoding="utf-8")
    parse_fx_text(fx_text)
    keep = (
        "tag",
        "L",
        "grid",
        "n_cells",
        "P",
        "init",
        "threads",
        "tau",
        "u_in",
        "re",
        "eps",
        "warm",
        "steps",
        "ms_per_step",
        "finite",
        "r_over_l",
        "fx_last",
        "fx_mean_tail",
        "wall_s",
    )
    return {
        "sres": {key: sres[key] for key in keep if key in sres},
        "fx_sha256": hashlib.sha256(fx_text.encode("utf-8")).hexdigest(),
        "fx_text": fx_text,
    }


def _max_relative_difference(actual: Any, expected: Any) -> float:
    if isinstance(expected, dict):
        return max((_max_relative_difference(actual[key], value) for key, value in expected.items()), default=0.0)
    if isinstance(expected, list):
        return max((_max_relative_difference(a, b) for a, b in zip(actual, expected)), default=0.0)
    if isinstance(expected, bool) or expected is None or isinstance(expected, str):
        return 0.0 if actual == expected else math.inf
    if isinstance(expected, (int, float)):
        return abs(float(actual) - float(expected)) / max(abs(float(expected)), 1e-15)
    return 0.0 if actual == expected else math.inf


def _summarize(cases: list[dict[str, Any]]) -> dict[str, Any]:
    supported = [case["metrics"]["transient_removal_supported"] for case in cases]

    def maximum(ratio_name: str) -> float | None:
        values = [
            case["metrics"]["ratios"][ratio_name]
            for case in cases
            if case["metrics"]["ratios"][ratio_name] is not None
        ]
        return max(values, default=None)

    return {
        "n_cases": len(cases),
        "n_force_histories": 2 * len(cases),
        "n_transient_removal_supported": sum(supported),
        "all_transient_removal_supported": all(supported),
        "max_startup_l1_ratio": maximum("startup_l1_rest_over_uniform"),
        "max_period2_alt_ratio": maximum("period2_alt_rest_over_uniform"),
        "max_period2_detrended_ratio": maximum("period2_detrended_rest_over_uniform"),
        "max_independent_recompute_rel_diff": max(
            (case["independent_recompute_max_rel_diff"] for case in cases), default=0.0
        ),
    }


def build_evidence(repo_root: Path, generated_utc: str | None = None) -> dict[str, Any]:
    cases: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="suboff_initial_field_") as temporary:
        work = Path(temporary)
        for L in (12, 20):
            runs = {init: _run_one(repo_root, work, L, init) for init in ("uniform", "rest")}
            uniform = parse_fx_text(runs["uniform"]["fx_text"])
            rest = parse_fx_text(runs["rest"]["fx_text"])
            metrics = metrics_numpy(uniform, rest)
            independent = metrics_python(runs["uniform"]["fx_text"], runs["rest"]["fx_text"])
            independent_difference = _max_relative_difference(metrics, independent)
            flow_through = 80 * 0.06 / L
            cases.append(
                {
                    "L": L,
                    "config": {
                        "Re": 1000.0,
                        "u_in": 0.06,
                        "eps": 0.5,
                        "steps": 80,
                        "warmup_steps": 0,
                        "collision": "BGK D3Q19",
                        "stream": "slice",
                    },
                    "runs": runs,
                    "metrics": metrics,
                    "independent_recompute_max_rel_diff": independent_difference,
                    "flow_through": flow_through,
                    "warmup_flow_through": 0.0,
                    "stationary": "未定常",
                    "stationarity_reason": "warmup is 0 flow-throughs (<2); no valid block CI95; no C_T is reported",
                    "C_T": None,
                }
            )
    return {
        "schema": SCHEMA,
        "lane": "X50",
        "generated_utc": generated_utc or dt.datetime.now(dt.timezone.utc).isoformat(),
        "scope": "container micro-smoke; initial-transient diagnosis only; no physical-accuracy claim",
        "reference": {"C_T_exp": 0.003142, "used_for_error_gate": False},
        "metric_definitions": {
            "common_tail_mean": "mean of both arms over their last max(4, ceil(0.2*n)) samples",
            "startup_l1": "mean |fx-common_tail_mean| over first min(40,n) samples",
            "period2_alt_projection": "abs(mean((-1)^step * fx)) over first min(40,n) samples",
            "period2_detrended_amplitude": "0.5*mean(abs(second difference)) over early interior samples",
            "first_inside_band_step": "first step with |fx-common_tail_mean| <= 0.05*abs(common_tail_mean)",
            "flow_through": "steps*u_in/L in lattice units",
        },
        "thresholds": {
            "startup_l1_rest_over_uniform_max": L1_RATIO_MAX,
            "period2_rest_over_uniform_max": PERIOD2_RATIO_MAX,
            "band_fraction": BAND_FRACTION,
        },
        "cases": cases,
        "summary": _summarize(cases),
    }


def check_evidence(evidence: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    if evidence.get("schema") != SCHEMA:
        errors.append("/schema")
    cases = evidence.get("cases", [])
    if [case.get("L") for case in cases] != [12, 20]:
        errors.append("/cases/L")
    for index, case in enumerate(cases):
        base = f"/cases/{index}"
        config = case.get("config", {})
        expected_config = {
            "Re": 1000.0,
            "u_in": 0.06,
            "eps": 0.5,
            "steps": 80,
            "warmup_steps": 0,
            "collision": "BGK D3Q19",
            "stream": "slice",
        }
        errors.extend(_close(config, expected_config, base + "/config"))
        runs = case.get("runs", {})
        for init in ("uniform", "rest"):
            run = runs.get(init, {})
            text = run.get("fx_text", "")
            if hashlib.sha256(text.encode("utf-8")).hexdigest() != run.get("fx_sha256"):
                errors.append(f"{base}/runs/{init}/fx_sha256")
            sres = run.get("sres", {})
            expected_sres = {
                "L": float(case.get("L")),
                "init": init,
                "re": 1000.0,
                "u_in": 0.06,
                "eps": 0.5,
                "steps": 80,
                "warm": 0,
                "finite": True,
            }
            for key, expected_value in expected_sres.items():
                errors.extend(_close(sres.get(key), expected_value, f"{base}/runs/{init}/sres/{key}"))
        try:
            recomputed = metrics_python(runs["uniform"]["fx_text"], runs["rest"]["fx_text"])
        except (KeyError, ValueError) as error:
            errors.append(f"{base}/metrics:<{type(error).__name__}>")
            continue
        errors.extend(_close(case.get("metrics"), recomputed, base + "/metrics"))
        expected_difference = _max_relative_difference(case.get("metrics"), recomputed)
        errors.extend(_close(case.get("independent_recompute_max_rel_diff"), expected_difference, base + "/independent_recompute_max_rel_diff"))
        expected_flow_through = config.get("steps", 0) * config.get("u_in", 0.0) / case.get("L", 1)
        errors.extend(_close(case.get("flow_through"), expected_flow_through, base + "/flow_through"))
        if case.get("stationary") != "未定常" or case.get("C_T") is not None:
            errors.append(base + "/stationarity")
    try:
        recomputed_summary = _summarize(cases)
    except (KeyError, TypeError) as error:
        errors.append(f"/summary:<{type(error).__name__}>")
    else:
        errors.extend(_close(evidence.get("summary"), recomputed_summary, "/summary"))
    return errors


def render_markdown(evidence: dict[str, Any]) -> str:
    summary = evidence["summary"]
    lines = [
        "# X50 — uniform vs rest initial-field transient audit",
        "",
        f"Generated UTC: {evidence['generated_utc']}",
        "",
        "## Scope and method",
        "",
        "Four production D3Q19 BGK fast-path micro-runs use identical geometry and flow settings; only the initial field changes. All force metrics are recomputed from the raw `fx` text embedded in the JSON evidence. The 80-step runs are shorter than one flow-through and have zero warm-up, so every case is **未定常** and no `C_T` is reported.",
        "",
        "## Results",
        "",
        "| L | flow-through | uniform startup L1 | rest startup L1 | rest/uniform | uniform period-2 projection | rest period-2 projection | rest/uniform | uniform first ±5% | rest first ±5% | supported |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|",
    ]
    for case in evidence["cases"]:
        metric = case["metrics"]
        u, r = metric["uniform"], metric["rest"]
        lines.append(
            f"| {case['L']} | {case['flow_through']:.6f} | {u['startup_l1']:.12g} | {r['startup_l1']:.12g} | "
            f"{metric['ratios']['startup_l1_rest_over_uniform']:.12g} | {u['period2_alt_projection']:.12g} | "
            f"{r['period2_alt_projection']:.12g} | {metric['ratios']['period2_alt_rest_over_uniform']:.12g} | "
            f"{u['first_inside_band_step']} | {r['first_inside_band_step']} | {metric['transient_removal_supported']} |"
        )
    lines.extend(
        [
            "",
            "## Preregistered decision",
            "",
            f"- Maximum startup-L1 ratio: **{summary['max_startup_l1_ratio']:.12g}** (required <= 0.50).",
            f"- Maximum period-2 projection ratio: **{summary['max_period2_alt_ratio']:.12g}** (required <= 0.20).",
            f"- Maximum detrended period-2 ratio: **{summary['max_period2_detrended_ratio']:.12g}** (secondary check, required <= 0.20).",
            f"- Cases supporting the transient-removal claim: **{summary['n_transient_removal_supported']}/{summary['n_cases']}**.",
            f"- Independent pure-Python recompute maximum relative difference: **{summary['max_independent_recompute_rel_diff']:.12g}** (required <= 1e-12).",
            "",
            (
                "The production claim that `rest` removes the uniform-initialization transient is supported at the preregistered magnitude in these micro-runs. This still does not establish convergence to steady state."
                if summary["all_transient_removal_supported"]
                else "The production claim that `rest` removes the uniform-initialization transient is not supported at the preregistered magnitude in these micro-runs. `rest` lowers the first force and the alternating component, but the reduction is smaller than predicted and does not establish convergence to steady state."
            ),
            "",
            "## Limitations",
            "",
            "- No remote job, no long-time run, no grid-convergence claim, and no comparison to the experimental drag anchor.",
            "- The common late-window mean is a transient diagnostic reference, not a certified stationary force.",
            "- Results apply to the tested L=12/20, Re=1000, u_in=0.06, eps=0.5 configuration only.",
            "",
        ]
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("run", "check", "selftest"))
    parser.add_argument("--json", type=Path, default=Path("docs/suboff_accuracy/X50_initial_field.json"))
    parser.add_argument("--md", type=Path, default=Path("docs/suboff_accuracy/X50_initial_field.md"))
    args = parser.parse_args(argv)
    repo_root = Path(__file__).resolve().parents[2]

    if args.mode == "selftest":
        steps = np.arange(1, 81, dtype=np.float64)
        uniform = np.column_stack((steps, 1.0 + 0.5 * ((-1.0) ** steps), np.zeros(80), np.zeros(80)))
        rest = np.column_stack((steps, 1.0 + 0.05 * ((-1.0) ** steps), np.zeros(80), np.zeros(80)))
        result = metrics_numpy(uniform, rest)
        assert result["transient_removal_supported"]
        print(json.dumps({"selftest": "PASS", "ratios": result["ratios"]}, sort_keys=True))
        return 0

    if args.mode == "run":
        evidence = build_evidence(repo_root)
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.md.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(evidence, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        args.md.write_text(render_markdown(evidence), encoding="utf-8")
        print(json.dumps({"mode": "run", "summary": evidence["summary"]}, ensure_ascii=False, sort_keys=True))
        return 0

    evidence = json.loads(args.json.read_text(encoding="utf-8"))
    errors = check_evidence(evidence)
    if errors:
        print(json.dumps({"mode": "check", "pass": False, "errors": errors}, ensure_ascii=False))
        return 1
    print(json.dumps({"mode": "check", "pass": True, "n_cases": len(evidence["cases"])}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
