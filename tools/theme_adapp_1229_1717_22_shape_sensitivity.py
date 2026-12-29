#!/usr/bin/env python3
"""Reproducible small-scale AD sensitivity audit for the SUBOFF shape chain.

The tool runs the production differentiable GEMM path through
``tensorlbm.suboff_shape_opt.Evaluator`` and compares its seven geometry
gradients with central finite differences at two predeclared rollout windows.
It writes a raw audit, a machine-readable sensitivity summary, and a Markdown
report.  The default workload is deliberately small enough for a local CPU
smoke test; it is not a stationary-drag validation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import torch

from tensorlbm.diff_voxelize import DIFF_PARAM_NAMES
from tensorlbm.suboff_shape_opt import Evaluator, run_audit

TASK_KEY = "theme-adapp-1229-1717-22"
HULL_PARAMS = ("r_over_l", "l_over_d_mult", "nose_len_mult", "stern_len_mult")
APPENDAGE_PARAMS = ("sail_scale", "fin_scale", "sail_x_mult")
DEFAULT_WINDOWS = (4, 8)
DEFAULT_REL_STEP = 1e-3
DEFAULT_ATOL = 1e-8
DEFAULT_RTOL = 1e-3
ZERO_TOL = 1e-10


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git_commit() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        )
        return out.strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def mixed_error_pass(g_ad: float, g_fd: float, *, atol: float, rtol: float) -> bool:
    """Predeclared mixed absolute/relative AD-FD acceptance rule."""
    if atol < 0.0 or rtol < 0.0:
        raise ValueError("atol and rtol must be non-negative")
    if not (math.isfinite(g_ad) and math.isfinite(g_fd)):
        return False
    return abs(g_ad - g_fd) <= atol + rtol * abs(g_fd)


def elasticity(theta0: float, gradient: float, objective: float) -> float:
    """Return ``d log(J) / d log(theta)`` at the baseline point."""
    if not all(math.isfinite(v) for v in (theta0, gradient, objective)):
        raise ValueError("elasticity inputs must be finite")
    if theta0 == 0.0 or objective == 0.0:
        raise ValueError("theta0 and objective must be nonzero")
    return theta0 * gradient / objective


def _fd_key(rel_step: float) -> str:
    return f"{rel_step:g}"


def summarize_window(
    window: Mapping[str, Any],
    theta0: Mapping[str, float],
    *,
    rel_step: float = DEFAULT_REL_STEP,
    atol: float = DEFAULT_ATOL,
    rtol: float = DEFAULT_RTOL,
) -> dict[str, Any]:
    """Bind one raw audit window to ranked, normalized sensitivity rows."""
    missing = [name for name in DIFF_PARAM_NAMES if name not in theta0]
    if missing:
        raise ValueError(f"missing baseline parameters: {missing}")
    objective = float(window["J"])
    if not math.isfinite(objective) or objective == 0.0:
        raise ValueError("window J must be finite and nonzero")
    grads = window.get("grads")
    fd = window.get("fd")
    if not isinstance(grads, Mapping) or not isinstance(fd, Mapping):
        raise ValueError("window must contain grads and fd mappings")

    rows: list[dict[str, Any]] = []
    key = _fd_key(rel_step)
    for name in DIFF_PARAM_NAMES:
        if name not in grads or name not in fd or key not in fd[name]:
            raise ValueError(f"window is missing AD/FD evidence for {name!r} at {key}")
        th = float(theta0[name])
        g_ad = float(grads[name])
        g_fd = float(fd[name][key]["g_fd"])
        e_ad = elasticity(th, g_ad, objective)
        e_fd = elasticity(th, g_fd, objective)
        abs_err = abs(g_ad - g_fd)
        tol = atol + rtol * abs(g_fd)
        rel_err = abs_err / abs(g_fd) if abs(g_fd) > ZERO_TOL else 0.0
        rows.append(
            {
                "param": name,
                "family": "hull" if name in HULL_PARAMS else "appendage",
                "theta0": th,
                "g_ad": g_ad,
                "g_fd": g_fd,
                "scaled_g_ad": th * g_ad,
                "scaled_g_fd": th * g_fd,
                "elasticity_ad": e_ad,
                "elasticity_fd": e_fd,
                "predicted_rel_change_plus_1pct": 0.01 * e_ad,
                "abs_error": abs_err,
                "tolerance": tol,
                "relative_error": rel_err,
                "ad_fd_pass": mixed_error_pass(g_ad, g_fd, atol=atol, rtol=rtol),
                "zero_pass": abs(g_ad) <= ZERO_TOL and abs(g_fd) <= ZERO_TOL,
            }
        )

    order = {name: i for i, name in enumerate(DIFF_PARAM_NAMES)}
    rows.sort(key=lambda row: (-abs(row["elasticity_ad"]), order[row["param"]]))
    for rank, row in enumerate(rows, start=1):
        row["rank"] = rank
    return {
        "window": int(window["steps"]),
        "J": objective,
        "cs": float(window.get("cs", objective)),
        "volume": float(window.get("volume", 0.0)),
        "wetted_area": float(window.get("wetted_area", 0.0)),
        "rows": rows,
    }


def window_drift(summaries: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Relative change in elasticity between the first and last windows."""
    if len(summaries) < 2:
        raise ValueError("at least two windows are required")
    first = {row["param"]: row for row in summaries[0]["rows"]}
    last = {row["param"]: row for row in summaries[-1]["rows"]}
    out: dict[str, Any] = {}
    for name in DIFF_PARAM_NAMES:
        e0 = float(first[name]["elasticity_ad"])
        e1 = float(last[name]["elasticity_ad"])
        if abs(e0) <= ZERO_TOL:
            drift = 0.0 if abs(e1) <= ZERO_TOL else None
        else:
            drift = (e1 - e0) / abs(e0)
        out[name] = {
            "first": e0,
            "last": e1,
            "relative_change": drift,
        }
    return out


def _nonzero_order(summary: Mapping[str, Any]) -> list[str]:
    rows = [row for row in summary["rows"] if abs(row["elasticity_ad"]) > ZERO_TOL]
    rows.sort(key=lambda row: (-abs(row["elasticity_ad"]), DIFF_PARAM_NAMES.index(row["param"])))
    return [row["param"] for row in rows]


def build_results(
    raw: Mapping[str, Any],
    *,
    script_sha256: str,
    raw_sha256: str,
    atol: float = DEFAULT_ATOL,
    rtol: float = DEFAULT_RTOL,
) -> dict[str, Any]:
    """Build the final evidence object and all predeclared pass/fail checks."""
    theta0 = raw["theta0"]
    summaries = [
        summarize_window(window, theta0, rel_step=float(raw["rel_step"]), atol=atol, rtol=rtol)
        for window in raw["audit"]["windows"]
    ]
    windows = [summary["window"] for summary in summaries]
    if len(windows) != len(set(windows)):
        raise ValueError("duplicate audit windows")
    rows = [row for summary in summaries for row in summary["rows"]]
    hull_rows = [row for row in rows if row["family"] == "hull"]
    appendage_rows = [row for row in rows if row["family"] == "appendage"]
    orders = [_nonzero_order(summary) for summary in summaries]
    top_two_stable = all(len(order) >= 2 and order[:2] == orders[0][:2] for order in orders)
    nonzero_errors = [row["relative_error"] for row in rows if abs(row["g_fd"]) > ZERO_TOL]
    max_relative_error = max(nonzero_errors, default=0.0)
    checks = {
        "ad_fd_all_pass": all(row["ad_fd_pass"] for row in rows),
        "hull_nonzero_all_pass": all(abs(row["g_ad"]) > ZERO_TOL for row in hull_rows),
        "appendage_zero_all_pass": all(row["zero_pass"] for row in appendage_rows),
        "top_two_stable": bool(top_two_stable),
        "all_nonzero_relative_errors_below_3pct": max_relative_error < 0.03,
    }
    return {
        "schema": "suboff-ad-shape-sensitivity/v1",
        "task_key": TASK_KEY,
        "source_commit": raw.get("source_commit", "unknown"),
        "script_sha256": script_sha256,
        "raw_audit_sha256": raw_sha256,
        "config": raw["config"],
        "theta0": theta0,
        "reference": raw["reference"],
        "thresholds": {
            "rel_step": float(raw["rel_step"]),
            "atol": atol,
            "rtol": rtol,
            "zero_tol": ZERO_TOL,
            "relative_error_reporting_limit": 0.03,
        },
        "windows": summaries,
        "window_drift": window_drift(summaries),
        "nonzero_order_by_window": {str(w): order for w, order in zip(windows, orders)},
        "max_relative_error_nonzero": max_relative_error,
        "checks": checks,
        "overall_pass": all(checks.values()),
    }


def _md_table(headers: Sequence[str], rows: Iterable[Sequence[Any]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    for row in rows:
        lines.append("| " + " | ".join(str(value) for value in row) + " |")
    return "\n".join(lines)


def render_report(results: Mapping[str, Any]) -> str:
    """Render the evidence report without transcribing any numeric result."""
    cfg = results["config"]
    thresholds = results["thresholds"]
    checks = results["checks"]
    parts = [
        f"# {TASK_KEY}: SUBOFF AD geometry sensitivity",
        "",
        f"**Overall predeclared checks: {'PASS' if results['overall_pass'] else 'FAIL'}.**",
        "",
        "## 1. Case and predeclared design",
        "",
        "The case is the bare-hull SUBOFF differentiable GEMM chain at small scale. "
        "The objective is the window-mean drag coefficient `J = C_s` because the volume "
        "penalty weight is zero. Four hull axes are expected to be active; three appendage "
        "axes are structural zero controls for the bare-hull SDF.",
        "",
        _md_table(
            ["setting", "value"],
            [
                ["L", cfg["L"]],
                ["dtype", cfg["dtype"]],
                ["solver/form", f"{cfg['solver']}/{cfg['form']}"],
                ["initial field", cfg["init"]],
                ["Re", cfg["re"]],
                ["u_in", cfg["u_in"]],
                ["epsilon", cfg["epsilon"]],
                ["windows", ", ".join(str(s["window"]) for s in results["windows"])],
                ["FD relative step", thresholds["rel_step"]],
                ["AD/FD rule", f"atol={thresholds['atol']}, rtol={thresholds['rtol']}"],
                ["threads", cfg["threads"]],
            ],
        ),
        "",
        "Predeclared hypotheses: H1 all four hull axes are nonzero; H2 all three appendage "
        "axes have zero AD and FD gradients; H3 the first two nonzero sensitivity ranks are "
        "identical at both windows. The acceptance rule was fixed before the run.",
        "",
        "## 2. Method",
        "",
        "For each window, the tool runs one AD evaluation and two forward evaluations per "
        "geometry axis from the same rest field. It computes `g = dJ/dtheta`, the scaled "
        "gradient `theta0*g`, and the elasticity `E = theta0*g/J0`. The reported +1% response "
        "is the first-order prediction `0.01*E`; it is not a nonlinear finite perturbation.",
        "",
        "## 3. Results",
        "",
    ]
    for summary in results["windows"]:
        parts += [
            f"### Window {summary['window']} (J={summary['J']:.12g})",
            "",
            _md_table(
                [
                    "rank",
                    "parameter",
                    "g_AD",
                    "g_FD",
                    "abs error",
                    "tolerance",
                    "E_AD",
                    "+1% predicted",
                    "AD/FD",
                ],
                [
                    [
                        row["rank"],
                        row["param"],
                        f"{row['g_ad']:.10g}",
                        f"{row['g_fd']:.10g}",
                        f"{row['abs_error']:.3e}",
                        f"{row['tolerance']:.3e}",
                        f"{row['elasticity_ad']:.8g}",
                        f"{100.0 * row['predicted_rel_change_plus_1pct']:.6g}%",
                        "PASS" if row["ad_fd_pass"] else "FAIL",
                    ]
                    for row in summary["rows"]
                ],
            ),
            "",
        ]
    parts += [
        "### Window drift",
        "",
        _md_table(
            ["parameter", "E first", "E last", "relative change"],
            [
                [
                    name,
                    f"{values['first']:.8g}",
                    f"{values['last']:.8g}",
                    "undefined" if values["relative_change"] is None else f"{values['relative_change']:.6g}",
                ]
                for name, values in results["window_drift"].items()
            ],
        ),
        "",
        "### Predeclared checks",
        "",
        _md_table(["check", "result"], [[name, "PASS" if value else "FAIL"] for name, value in checks.items()]),
        "",
        "## 4. Error judgment",
        "",
        f"The maximum relative AD/FD discrepancy over nonzero axes is "
        f"{results['max_relative_error_nonzero']:.6e}. The explicit answer to whether every "
        f"nonzero AD/FD discrepancy is below 3% is "
        f"**{'YES' if checks['all_nonzero_relative_errors_below_3pct'] else 'NO'}**. "
        "Zero axes are judged by the predeclared absolute threshold, not by a relative ratio.",
        "",
        "There is no experimental or literature drag reference in this small-window audit, "
        "so no accuracy claim against physical SUBOFF data is made. The only reference is "
        "the independent central finite difference of the same differentiable objective.",
        "",
        "## 5. Interpretation and limitations",
        "",
        "The ranking is a sensitivity ranking of the short-window objective, not a proof of "
        "steady drag improvement. The rest initialization produces a large startup transient "
        "at these window lengths. The result applies only to the recorded L, precision, "
        "initial field, and windows; it must not be extrapolated to production-scale "
        "stationary resistance or to appendage geometry.",
        "",
        "## 6. Reproduction and provenance",
        "",
        "```bash",
        "PYTHONPATH=src python3 tools/theme_adapp_1229_1717_22_shape_sensitivity.py \\",
        "  --out-dir docs/theme-adapp-1229-1717-22",
        "```",
        "",
        f"- Source commit at run time: `{results['source_commit']}`",
        f"- Tool SHA256: `{results['script_sha256']}`",
        f"- Raw audit SHA256: `{results['raw_audit_sha256']}`",
        "- Status: pending independent review.",
        "",
    ]
    return "\n".join(parts)


def write_figure(results: Mapping[str, Any], path: Path) -> None:
    """Optional sensitivity plot for external reports; not required by the audit."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    summaries = results["windows"]
    order = [row["param"] for row in summaries[-1]["rows"]]
    x = list(range(len(order)))
    width = 0.38
    fig, ax = plt.subplots(figsize=(9.0, 4.8))
    for i, summary in enumerate(summaries):
        by_name = {row["param"]: row for row in summary["rows"]}
        values = [by_name[name]["elasticity_ad"] for name in order]
        ax.bar([v + (i - 0.5) * width for v in x], values, width=width, label=f"W={summary['window']}")
    ax.axhline(0.0, color="black", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(order, rotation=25, ha="right")
    ax.set_ylabel(r"$\partial \ln J / \partial \ln \theta$")
    ax.set_title("SUBOFF bare-hull AD sensitivity by rollout window")
    ax.legend()
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def run_experiment(
    out_dir: Path,
    *,
    L: float = 12.0,
    windows: Sequence[int] = DEFAULT_WINDOWS,
    threads: int = 1,
    dtype: str = "float64",
    checkpoint: bool = False,
    rel_step: float = DEFAULT_REL_STEP,
    figure: Path | None = None,
) -> dict[str, Any]:
    """Run the real small-scale chain and write all evidence artifacts."""
    if not windows or len(windows) != len(set(windows)) or any(w <= 0 for w in windows):
        raise ValueError("windows must be distinct positive integers")
    if rel_step <= 0.0 or rel_step >= 1.0:
        raise ValueError("rel_step must be in (0, 1)")
    if threads <= 0:
        raise ValueError("threads must be positive")
    if dtype not in ("float32", "float64"):
        raise ValueError("dtype must be float32 or float64")

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = {
        "L": float(L),
        "n_steps": 1,
        "device": "cpu",
        "dtype": dtype,
        "solver": "gemm",
        "form": "split",
        "init": "rest",
        "checkpoint": bool(checkpoint),
        "re": 1000.0,
        "u_in": 0.06,
        "rho0": 1.0,
        "epsilon": 0.5,
    }
    evaluator = Evaluator(
        cfg,
        1,
        str(out_dir / "ranks"),
        threads=threads,
        sdf_dtype=dtype,
    )
    geometry = evaluator("geometry", theta=None, grad=False)
    theta0 = geometry["theta"]
    reference = {"V0": geometry["volume"], "S_ref": geometry["wetted_area"], "lam": 0.0}
    audit = run_audit(
        evaluator,
        theta0,
        [int(w) for w in windows],
        [{"params": list(DIFF_PARAM_NAMES), "rel_steps": [float(rel_step)]}],
        reference,
    )
    raw = {
        "schema": "suboff-ad-shape-sensitivity-raw/v1",
        "task_key": TASK_KEY,
        "source_commit": _git_commit(),
        "python_version": __import__("sys").version.split()[0],
        "torch_version": torch.__version__,
        "config": {**cfg, "threads": int(threads)},
        "grid": geometry["grid"],
        "rel_step": float(rel_step),
        "theta0": theta0,
        "reference": reference,
        "audit": audit,
    }
    raw_path = out_dir / "raw_audit.json"
    raw_path.write_text(json.dumps(raw, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    results = build_results(
        raw,
        script_sha256=_sha256(Path(__file__)),
        raw_sha256=_sha256(raw_path),
    )
    results_path = out_dir / "results.json"
    results_path.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (out_dir / "report.md").write_text(render_report(results), encoding="utf-8")
    if figure is not None:
        write_figure(results, Path(figure))
    return results


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out-dir", type=Path, default=Path("docs") / TASK_KEY)
    parser.add_argument("--L", type=float, default=12.0)
    parser.add_argument("--windows", default=",".join(str(w) for w in DEFAULT_WINDOWS))
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--dtype", choices=["float32", "float64"], default="float64")
    parser.add_argument("--checkpoint", action="store_true")
    parser.add_argument("--rel-step", type=float, default=DEFAULT_REL_STEP)
    parser.add_argument("--figure", type=Path, default=None)
    args = parser.parse_args(argv)
    windows = [int(item) for item in args.windows.split(",") if item]
    results = run_experiment(
        args.out_dir,
        L=args.L,
        windows=windows,
        threads=args.threads,
        dtype=args.dtype,
        checkpoint=args.checkpoint,
        rel_step=args.rel_step,
        figure=args.figure,
    )
    print(
        json.dumps(
            {
                "overall_pass": results["overall_pass"],
                "checks": results["checks"],
                "max_relative_error_nonzero": results["max_relative_error_nonzero"],
                "nonzero_order_by_window": results["nonzero_order_by_window"],
                "out_dir": str(args.out_dir),
            },
            indent=2,
        )
    )
    return 0 if results["overall_pass"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
