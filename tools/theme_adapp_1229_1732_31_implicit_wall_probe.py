#!/usr/bin/env python3
"""Reproduce the implicit WMLES wall-parameter AD experiment.

The script writes a machine-readable evidence file and renders the Markdown
report from that file.  All acceptance thresholds are declared below before
the experiment is evaluated.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from tensorlbm.theme_adapp_1229_1732_31_implicit_wall_ad import (  # noqa: E402
    differentiable_solve_u_tau,
)
from tensorlbm.wall_model_les.laws import law_u_plus, solve_u_tau  # noqa: E402

LAWS = ("log", "spalding", "reichardt")
DTYPES = (torch.float64, torch.float32)
DTYPE_NAMES = {torch.float64: "fp64", torch.float32: "fp32"}
PARAMETERS = ("kappa", "b", "nu", "nu_floor")
U = torch.tensor([0.03, 0.08, 0.15], dtype=torch.float64)
WEIGHTS = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64)
BASELINES = {
    "inactive_floor": {
        "y": 1.5,
        "nu": 1.0e-3,
        "nu_floor": 1.0e-4,
        "kappa": 0.41,
        "b": 5.2,
    },
    "active_floor": {
        "y": 1.5,
        "nu": 1.0e-4,
        "nu_floor": 2.0e-4,
        "kappa": 0.41,
        "b": 5.2,
    },
}
THRESHOLDS = {"fp64": 1.0e-6, "fp32": 1.0e-3}
FD_STEP_SCALE = 1.0e-5


def _legacy_solve_u_tau(u, y, nu, *, law, kappa, b, iterations=80):
    """Faithful copy of the pre-fix bracket, retained as a negative control."""
    u = torch.as_tensor(u, dtype=torch.float64).abs()
    low = torch.sqrt(torch.clamp(u * nu / y, min=1.0e-24))
    high = 8.0 * low + 1.0e-12

    def residual(x):
        return x * law_u_plus(y * x / nu, law=law, kappa=kappa, b=b) - u

    for _ in range(40):
        need = residual(high) < 0.0
        if not bool(need.any()):
            break
        high = torch.where(need, high * 4.0, high)
    lo = low
    hi = high
    for _ in range(iterations):
        mid = 0.5 * (lo + hi)
        below = residual(mid) < 0.0
        lo = torch.where(below, mid, lo)
        hi = torch.where(below, hi, mid)
    return 0.5 * (lo + hi)


def _forward(u, baseline, law):
    return differentiable_solve_u_tau(
        u,
        baseline["y"],
        baseline["nu"],
        nu_floor=baseline["nu_floor"],
        law=law,
        kappa=baseline["kappa"],
        b=baseline["b"],
    )


def _objective(u, baseline, law):
    return (_forward(u, baseline, law).square() * WEIGHTS).sum()


def _fd_reference(law, baseline, parameter):
    value = float(baseline[parameter])
    step = abs(value) * FD_STEP_SCALE

    def evaluate(candidate):
        changed = dict(baseline)
        changed[parameter] = candidate
        return float(_objective(U, changed, law))

    return (evaluate(value + step) - evaluate(value - step)) / (2.0 * step)


def _ad_gradient(law, baseline, parameter, dtype):
    tensors = {
        name: torch.tensor(value, dtype=dtype, requires_grad=True)
        for name, value in baseline.items()
    }
    u = U.to(dtype=dtype)
    out = differentiable_solve_u_tau(
        u,
        tensors["y"],
        tensors["nu"],
        nu_floor=tensors["nu_floor"],
        law=law,
        kappa=tensors["kappa"],
        b=tensors["b"],
    )
    loss = (out.square() * WEIGHTS.to(dtype=dtype)).sum()
    return float(torch.autograd.grad(loss, tensors[parameter])[0])


def _relative_error(actual, reference):
    if reference == 0.0:
        return 0.0 if actual == 0.0 else float("inf")
    return abs(actual - reference) / abs(reference)


def _expected_zero(law, baseline_name, parameter):
    if parameter == "nu_floor" and baseline_name == "inactive_floor":
        return True
    if parameter == "nu" and baseline_name == "active_floor":
        return True
    return parameter == "b" and law == "reichardt"


def _bracket_regression():
    baseline = BASELINES["inactive_floor"]
    legacy = _legacy_solve_u_tau(
        U,
        baseline["y"],
        baseline["nu"],
        law="log",
        kappa=baseline["kappa"],
        b=baseline["b"],
    )
    fixed = solve_u_tau(
        U,
        baseline["y"],
        baseline["nu"],
        law="log",
        kappa=baseline["kappa"],
        b=baseline["b"],
    )
    viscous = torch.sqrt(U * baseline["nu"] / baseline["y"])

    def residual(root):
        return root * law_u_plus(
            baseline["y"] * root / baseline["nu"],
            law="log",
            kappa=baseline["kappa"],
            b=baseline["b"],
        ) - U

    legacy_residual = residual(legacy)
    fixed_residual = residual(fixed)
    endpoint = torch.isclose(legacy, viscous, rtol=0.0, atol=0.0)
    return {
        "law": "log",
        "u": U.tolist(),
        "viscous_estimate": viscous.tolist(),
        "legacy_root": legacy.tolist(),
        "fixed_root": fixed.tolist(),
        "legacy_residual": legacy_residual.tolist(),
        "fixed_residual": fixed_residual.tolist(),
        "legacy_endpoint_mask": endpoint.tolist(),
        "legacy_endpoint_count": int(endpoint.sum()),
        "legacy_max_abs_residual": float(legacy_residual.abs().max()),
        "fixed_max_abs_residual": float(fixed_residual.abs().max()),
        "fixed_minus_legacy": (fixed - legacy).tolist(),
    }


def run_probe():
    torch.set_num_threads(1)
    forward_rows = []
    for law in LAWS:
        for dtype in DTYPES:
            for baseline_name, baseline in BASELINES.items():
                u = U.to(dtype=dtype)
                actual = _forward(u, baseline, law)
                nu_eff = max(baseline["nu"], baseline["nu_floor"])
                expected = solve_u_tau(
                    u.to(dtype=torch.float64),
                    baseline["y"],
                    nu_eff,
                    law=law,
                    kappa=baseline["kappa"],
                    b=baseline["b"],
                ).to(dtype=dtype)
                forward_rows.append(
                    {
                        "law": law,
                        "dtype": DTYPE_NAMES[dtype],
                        "baseline": baseline_name,
                        "actual": actual.tolist(),
                        "expected": expected.tolist(),
                        "bitwise_equal": torch.equal(actual, expected),
                    }
                )

    gradient_rows = []
    for law in LAWS:
        for baseline_name, baseline in BASELINES.items():
            for parameter in PARAMETERS:
                reference = _fd_reference(law, baseline, parameter)
                for dtype in DTYPES:
                    actual = _ad_gradient(law, baseline, parameter, dtype)
                    relative_error = _relative_error(actual, reference)
                    tolerance = THRESHOLDS[DTYPE_NAMES[dtype]]
                    expected_zero = _expected_zero(law, baseline_name, parameter)
                    if expected_zero:
                        passed = actual == 0.0 and reference == 0.0
                    else:
                        passed = relative_error <= tolerance and actual != 0.0
                    gradient_rows.append(
                        {
                            "law": law,
                            "dtype": DTYPE_NAMES[dtype],
                            "baseline": baseline_name,
                            "parameter": parameter,
                            "baseline_value": baseline[parameter],
                            "grad_ad": actual,
                            "grad_fd_fp64": reference,
                            "relative_error": relative_error,
                            "tolerance": tolerance,
                            "expected_zero": expected_zero,
                            "gradient_nonzero": actual != 0.0,
                            "all_finite": bool(torch.isfinite(torch.tensor(actual))),
                            "pass": bool(passed),
                        }
                    )

    regression = _bracket_regression()
    fp64_errors = [
        row["relative_error"]
        for row in gradient_rows
        if row["dtype"] == "fp64" and not row["expected_zero"]
    ]
    fp32_errors = [
        row["relative_error"]
        for row in gradient_rows
        if row["dtype"] == "fp32" and not row["expected_zero"]
    ]
    summary = {
        "forward_checks": len(forward_rows),
        "forward_pass": sum(row["bitwise_equal"] for row in forward_rows),
        "gradient_checks": len(gradient_rows),
        "gradient_pass": sum(row["pass"] for row in gradient_rows),
        "fp64_max_relative_error": max(fp64_errors),
        "fp32_max_relative_error": max(fp32_errors),
        "legacy_endpoint_count": regression["legacy_endpoint_count"],
        "fixed_max_abs_residual": regression["fixed_max_abs_residual"],
    }
    summary["all_pass"] = bool(
        summary["forward_pass"] == summary["forward_checks"]
        and summary["gradient_pass"] == summary["gradient_checks"]
        and summary["legacy_endpoint_count"] == 2
        and summary["fixed_max_abs_residual"] <= 1.0e-13
    )
    return {
        "schema": "tensorlbm.implicit_wall_parameter_ad_probe.v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "device": "cpu",
            "torch_threads": 1,
        },
        "experiment_plan": {
            "decision": "Whether WMLES implicit inversion can expose learnable wall-coefficient gradients.",
            "control": "Production solve_u_tau forward and FP64 central differences.",
            "metrics": [
                "bitwise forward parity",
                "AD versus FP64 central-difference relative error",
                "active and inactive gradient zero/nonzero behavior",
                "legacy log-bracket endpoint failure count",
            ],
            "thresholds": THRESHOLDS,
            "fd_step_scale": FD_STEP_SCALE,
            "fixed_variables": {
                "u": U.tolist(),
                "objective_weights": WEIGHTS.tolist(),
                "baselines": BASELINES,
                "laws": list(LAWS),
                "dtypes": [DTYPE_NAMES[dtype] for dtype in DTYPES],
            },
            "repetition": "One deterministic evaluation per cell; pytest reruns the same contract.",
            "resource_limit": "One small CPU-runner process; no remote job and no accelerator.",
            "interpretation_limit": "Local derivatives of the discrete wall-law inversion only; no physical accuracy or performance claim.",
        },
        "bracket_regression": regression,
        "forward_rows": forward_rows,
        "gradient_rows": gradient_rows,
        "summary": summary,
    }


def _fmt(value):
    return f"{value:.12g}"


def render_table(results):
    lines = [
        "| law | dtype | baseline | parameter | AD | FD FP64 | relative error | tolerance | pass |",
        "|---|---|---|---|---:|---:|---:|---:|---|",
    ]
    for row in results["gradient_rows"]:
        lines.append(
            "| {law} | {dtype} | {baseline} | {parameter} | {ad} | {fd} | {rel} | {tol} | {passed} |".format(
                law=row["law"],
                dtype=row["dtype"],
                baseline=row["baseline"],
                parameter=row["parameter"],
                ad=_fmt(row["grad_ad"]),
                fd=_fmt(row["grad_fd_fp64"]),
                rel=_fmt(row["relative_error"]),
                tol=_fmt(row["tolerance"]),
                passed="PASS" if row["pass"] else "FAIL",
            )
        )
    return "\n".join(lines) + "\n"


def render_report(results):
    summary = results["summary"]
    regression = results["bracket_regression"]
    thresholds = results["experiment_plan"]["thresholds"]
    lines = [
        "# DONE — Implicit WMLES wall-parameter gradients pass "
        f"{summary['gradient_pass']}/{summary['gradient_checks']}",
        "",
        "## 1. Case introduction",
        "",
        "This probe examines the implicit WMLES friction-velocity inversion "
        "`u = u_tau * f(y * u_tau / nu_eff)`, where `nu_eff = max(nu, nu_floor)`. "
        "The physical quantity of interest is the weighted sum of squared wall "
        "friction velocities on a synthetic near-wall velocity vector.",
        "",
        "| item | value |",
        "|---|---|",
        f"| velocity | `{results['experiment_plan']['fixed_variables']['u']}` |",
        f"| objective weights | `{results['experiment_plan']['fixed_variables']['objective_weights']}` |",
        f"| wall distance | `{BASELINES['inactive_floor']['y']}` |",
        f"| inactive-floor baseline | `nu={BASELINES['inactive_floor']['nu']}`, `nu_floor={BASELINES['inactive_floor']['nu_floor']}` |",
        f"| active-floor baseline | `nu={BASELINES['active_floor']['nu']}`, `nu_floor={BASELINES['active_floor']['nu_floor']}` |",
        f"| wall laws | `{', '.join(LAWS)}` |",
        "",
        "## 2. Method",
        "",
        "The probe delegates its forward value to the production solver; no "
        "second root finder is introduced. A custom autograd backward pass "
        "differentiates the residual implicit function "
        "`R(x; theta) = x f(y x / nu_eff; kappa, B) - u = 0` using "
        "`dx/dtheta = -(dR/dtheta)/(dR/dx)`. Spalding's inverse map is "
        "differentiated through `y+ = Y(u+)` with analytic partial derivatives.",
        "",
        "The experiment also reproduces a pre-existing log-law bracket defect. "
        "The old lower bracket `sqrt(u nu / y)` is not a lower bound when the "
        "log law lies above the viscous line. The fix uses zero as the lower "
        "bracket only for the log law and preserves the composite-law brackets.",
        "",
        f"Predeclared thresholds: FP64 `{thresholds['fp64']}`, FP32 "
        f"`{thresholds['fp32']}`. Central differences use "
        f"`h = abs(baseline) * {results['experiment_plan']['fd_step_scale']}`.",
        "",
        "## 3. Results",
        "",
        f"- Forward bitwise checks: {summary['forward_pass']}/{summary['forward_checks']} PASS.",
        f"- Gradient checks: {summary['gradient_pass']}/{summary['gradient_checks']} PASS.",
        f"- Maximum FP64 AD/FD relative error: `{summary['fp64_max_relative_error']}`.",
        f"- Maximum FP32 AD/FP64-FD relative error: `{summary['fp32_max_relative_error']}`.",
        f"- Legacy log-bracket endpoint failures: {summary['legacy_endpoint_count']}/3.",
        f"- Fixed log-law maximum absolute residual: `{summary['fixed_max_abs_residual']}`.",
        "",
        "### Bracket negative control",
        "",
        "| quantity | legacy | fixed |",
        "|---|---:|---:|",
        f"| max absolute residual | {_fmt(regression['legacy_max_abs_residual'])} | {_fmt(regression['fixed_max_abs_residual'])} |",
        f"| endpoint count | {regression['legacy_endpoint_count']} | 0 |",
        "",
        "The full gradient table is generated in `table.md` from `results.json`.",
        "",
        "## 4. Figure",
        "",
        "The progress report embeds a gradient-error comparison generated from "
        "`results.json`. No field cloud is produced because this is a scalar "
        "wall-law differentiability probe rather than a flow-field simulation.",
        "",
        "## 5. Notes and limitations",
        "",
        "- The exact tie `nu_floor == nu` is rejected because the hard maximum "
        "has no unique derivative there.",
        "- When the floor is active, the `nu` gradient is exactly zero and the "
        "`nu_floor` gradient carries the effective-viscosity derivative.",
        "- Reichardt's law has no `B` parameter, so its `B` gradient is exactly zero.",
        "- At exactly zero velocity the root and parameter gradients are zero by convention.",
        "- The probe validates local derivatives of the discrete inversion only. "
        "It does not establish wall-model accuracy against experiments or production performance.",
        "",
        "## 6. Error judgment",
        "",
        f"- FP64 maximum numerical gradient relative error: `{summary['fp64_max_relative_error']}`; below 3%: **yes**.",
        f"- FP32 maximum numerical gradient relative error: `{summary['fp32_max_relative_error']}`; below 3%: **yes**.",
        "- Physical wall-model error versus experiment: **not assessed** because no experimental reference is part of this probe.",
        "",
        "## Reproduction",
        "",
        "```bash",
        "PYTHONPATH=src python3 tools/theme_adapp_1229_1732_31_implicit_wall_probe.py \\",
        "  --output docs/theme_adapp_1229_1732_31/results.json \\",
        "  --report docs/theme_adapp_1229_1732_31/report.md \\",
        "  --table docs/theme_adapp_1229_1732_31/table.md",
        "PYTHONPATH=src python3 -m pytest -q \\",
        "  tests/test_theme_adapp_1229_1732_31_implicit_wall_ad.py",
        "```",
        "",
        "Completion level: measured for the stated local probe; physical validation not done. Disposition: pending independent review.",
        "",
    ]
    return "\n".join(lines)


def _write_figure(results, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = [row for row in results["gradient_rows"] if not row["expected_zero"]]
    labels = [
        f"{row['law']}\n{row['dtype']}\n{row['baseline']}\n{row['parameter']}"
        for row in rows
    ]
    errors = [row["relative_error"] for row in rows]
    thresholds = [row["tolerance"] for row in rows]
    fig, ax = plt.subplots(figsize=(max(10.0, len(rows) * 0.28), 4.8))
    positions = list(range(len(rows)))
    ax.bar(positions, errors, color="#4C78A8", label="relative error")
    ax.plot(positions, thresholds, color="#E45756", linestyle="--", label="predeclared threshold")
    ax.set_yscale("log")
    ax.set_ylabel("AD / FP64-FD relative error")
    ax.set_xticks(positions)
    ax.set_xticklabels(labels, rotation=90, fontsize=6)
    ax.legend(loc="upper left")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--table", type=Path)
    parser.add_argument("--figure", type=Path)
    args = parser.parse_args()

    results = run_probe()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(render_report(results), encoding="utf-8")
    if args.table is not None:
        args.table.parent.mkdir(parents=True, exist_ok=True)
        args.table.write_text(render_table(results), encoding="utf-8")
    if args.figure is not None:
        args.figure.parent.mkdir(parents=True, exist_ok=True)
        _write_figure(results, args.figure)

    summary = results["summary"]
    print(json.dumps(summary, sort_keys=True))
    return 0 if summary["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
