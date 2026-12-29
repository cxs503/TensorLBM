"""Reproduce the fail-closed wall-law inversion evidence bundle."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import torch

from tensorlbm.theme_adapp_1229_1948_43_wall_law_hardened import (
    differentiable_solve_u_tau_hardened,
    solve_u_tau_hardened,
)
from tensorlbm.wall_model_les.laws import solve_u_tau

SCHEMA = "theme-adapp-1229-1948-43-wall-law-hardened-v1"
LAWS = ("log", "spalding", "reichardt")
PARAMETERS = ("u", "y", "nu", "nu_floor", "kappa", "b")
BASELINE = {
    "u": 0.08,
    "y": 1.5,
    "nu": 1.0e-3,
    "nu_floor": 2.0e-3,
    "kappa": 0.41,
    "b": 5.2,
}
THRESHOLDS = {
    "reichardt_max_rel_err": 1.0e-9,
    "reichardt_max_abs_residual": 1.0e-12,
    "fp64_gradient_max_rel_err": 1.0e-6,
    "fp32_gradient_max_rel_err": 1.0e-3,
}


def _relative_error(actual: float, reference: float) -> float:
    if reference == 0.0:
        return 0.0 if actual == 0.0 else math.inf
    return abs(actual - reference) / abs(reference)


def _reichardt_u_plus(y_plus: float, kappa: float = 0.41) -> float:
    return math.log1p(kappa * y_plus) / kappa + 7.8 * (
        1.0
        - math.exp(-y_plus / 11.0)
        - (y_plus / 11.0) * math.exp(-y_plus / 3.0)
    )


def _independent_reichardt_root(u: float, y: float, nu: float, kappa: float = 0.41) -> float:
    if u == 0.0:
        return 0.0

    def residual(root: float) -> float:
        return root * _reichardt_u_plus(y * root / nu, kappa) - u

    low = 0.0
    high = max(8.0 * math.sqrt(u * nu / y), 1.0e-12)
    for _ in range(80):
        if residual(high) >= 0.0:
            break
        high *= 4.0
    else:  # pragma: no cover
        raise RuntimeError("independent bracket failed")
    for _ in range(200):
        mid = 0.5 * (low + high)
        if residual(mid) < 0.0:
            low = mid
        else:
            high = mid
    return 0.5 * (low + high)


def _forward64(values: dict[str, float], law: str) -> torch.Tensor:
    return solve_u_tau_hardened(
        torch.tensor([values["u"]], dtype=torch.float64),
        values["y"],
        max(values["nu"], values["nu_floor"]),
        law=law,
        kappa=values["kappa"],
        b=values["b"],
    )


def _fd_gradient(law: str, parameter: str) -> float:
    value = BASELINE[parameter]
    step = abs(value) * 1.0e-5

    def objective(candidate: float) -> float:
        values = dict(BASELINE)
        values[parameter] = candidate
        return float(_forward64(values, law).square().sum())

    return (objective(value + step) - objective(value - step)) / (2.0 * step)


def _ad_gradient(law: str, parameter: str, dtype: torch.dtype) -> float:
    values = dict(BASELINE)
    target = torch.tensor(values[parameter], dtype=dtype, requires_grad=True)
    values[parameter] = target
    u = values["u"] if parameter == "u" else torch.tensor(values["u"], dtype=dtype)
    out = differentiable_solve_u_tau_hardened(
        u,
        values["y"],
        values["nu"],
        nu_floor=values["nu_floor"],
        law=law,
        kappa=values["kappa"],
        b=values["b"],
    )
    return float(torch.autograd.grad(out.square().sum(), target)[0])


def run_reichardt_grid() -> dict[str, Any]:
    u_values = torch.logspace(-6.0, 0.0, 16, dtype=torch.float64)
    y_values = (0.01, 0.05, 0.2, 1.5, 10.0)
    nu_values = (1.0e-5, 1.0e-4, 1.0e-3)
    rows: list[dict[str, Any]] = []
    for y in y_values:
        for nu in nu_values:
            actual = solve_u_tau_hardened(u_values, y, nu, law="reichardt")
            old = solve_u_tau(u_values, y, nu, law="reichardt")
            for u_value, new_value, old_value in zip(u_values, actual, old):
                u = float(u_value)
                reference = _independent_reichardt_root(u, y, nu)
                new = float(new_value)
                previous = float(old_value)
                residual = new * _reichardt_u_plus(y * new / nu) - u
                rows.append(
                    {
                        "u": u,
                        "y": y,
                        "nu": nu,
                        "reference": reference,
                        "hardened": new,
                        "historical": previous,
                        "hardened_rel_err": _relative_error(new, reference),
                        "historical_rel_err": _relative_error(previous, reference),
                        "hardened_abs_residual": abs(residual),
                        "y_plus_reference": y * reference / nu,
                    }
                )
    rows.sort(key=lambda row: row["y_plus_reference"])
    return {
        "n_points": len(rows),
        "max_rel_err": max(row["hardened_rel_err"] for row in rows),
        "max_abs_residual": max(row["hardened_abs_residual"] for row in rows),
        "historical_max_rel_err": max(row["historical_rel_err"] for row in rows),
        "historical_material_error_points": sum(
            row["historical_rel_err"] > 1.0e-3 for row in rows
        ),
        "rows": rows,
    }


def run_invalid_inputs() -> dict[str, Any]:
    base_u = torch.tensor([0.03], dtype=torch.float64)
    cases = [
        ("negative-u", lambda: solve_u_tau_hardened(torch.tensor([-0.03]), 1.5, 1.0e-3)),
        ("nan-u", lambda: solve_u_tau_hardened(torch.tensor([float("nan")]), 1.5, 1.0e-3)),
        ("inf-u", lambda: solve_u_tau_hardened(torch.tensor([float("inf")]), 1.5, 1.0e-3)),
        ("zero-y", lambda: solve_u_tau_hardened(base_u, 0.0, 1.0e-3)),
        ("negative-y", lambda: solve_u_tau_hardened(base_u, -1.5, 1.0e-3)),
        ("nan-y", lambda: solve_u_tau_hardened(base_u, float("nan"), 1.0e-3)),
        ("zero-nu", lambda: solve_u_tau_hardened(base_u, 1.5, 0.0)),
        ("negative-nu", lambda: solve_u_tau_hardened(base_u, 1.5, -1.0e-3)),
        ("inf-nu", lambda: solve_u_tau_hardened(base_u, 1.5, float("inf"))),
        ("zero-kappa", lambda: solve_u_tau_hardened(base_u, 1.5, 1.0e-3, kappa=0.0)),
        ("negative-kappa", lambda: solve_u_tau_hardened(base_u, 1.5, 1.0e-3, kappa=-0.41)),
        ("nan-kappa", lambda: solve_u_tau_hardened(base_u, 1.5, 1.0e-3, kappa=float("nan"))),
        ("nan-b", lambda: solve_u_tau_hardened(base_u, 1.5, 1.0e-3, b=float("nan"))),
        ("inf-b", lambda: solve_u_tau_hardened(base_u, 1.5, 1.0e-3, b=float("inf"))),
        ("spalding-overflow", lambda: solve_u_tau_hardened(base_u, 1.5, 1.0e-3, b=-1.0e300)),
        ("spalding-underflow", lambda: solve_u_tau_hardened(base_u, 1.5, 1.0e-3, b=1.0e300)),
        ("unknown-law", lambda: solve_u_tau_hardened(base_u, 1.5, 1.0e-3, law="unknown")),
        ("zero-iterations", lambda: solve_u_tau_hardened(base_u, 1.5, 1.0e-3, iterations=0)),
        ("bool-iterations", lambda: solve_u_tau_hardened(base_u, 1.5, 1.0e-3, iterations=True)),
        ("excess-iterations", lambda: solve_u_tau_hardened(base_u, 1.5, 1.0e-3, iterations=10001)),
        ("zero-rtol", lambda: solve_u_tau_hardened(base_u, 1.5, 1.0e-3, rtol=0.0)),
        ("nan-atol", lambda: solve_u_tau_hardened(base_u, 1.5, 1.0e-3, atol=float("nan"))),
        ("list-u", lambda: solve_u_tau_hardened([0.03], 1.5, 1.0e-3)),
        ("float16-u", lambda: solve_u_tau_hardened(torch.tensor([0.03], dtype=torch.float16), 1.5, 1.0e-3)),
    ]
    records = []
    for name, call in cases:
        try:
            call()
        except (TypeError, ValueError) as exc:
            records.append({"case": name, "fail_closed": True, "exception": type(exc).__name__})
        else:  # pragma: no cover - a failure is the point of the test
            records.append({"case": name, "fail_closed": False, "exception": None})
    return {
        "n_cases": len(records),
        "n_fail_closed": sum(row["fail_closed"] for row in records),
        "all_fail_closed": all(row["fail_closed"] for row in records),
        "cases": records,
    }


def run_iteration_guard() -> dict[str, Any]:
    records = []
    for iterations in (1, 10):
        try:
            solve_u_tau_hardened(
                torch.tensor([0.03], dtype=torch.float64),
                1.5,
                1.0e-3,
                law="spalding",
                iterations=iterations,
            )
        except RuntimeError as exc:
            records.append({"iterations": iterations, "raised": True, "message": str(exc)})
        else:  # pragma: no cover
            records.append({"iterations": iterations, "raised": False, "message": ""})
    return {"cases": records, "all_raised": all(row["raised"] for row in records)}


def run_spalding_range() -> dict[str, Any]:
    try:
        solve_u_tau_hardened(
            torch.tensor([10.0], dtype=torch.float64),
            1000.0,
            1.0e-4,
            law="spalding",
        )
    except ValueError as exc:
        return {"raised": True, "exception": type(exc).__name__, "message": str(exc)}
    return {"raised": False, "exception": None, "message": ""}  # pragma: no cover


def run_gradient_table() -> dict[str, Any]:
    rows = []
    for law in LAWS:
        for parameter in PARAMETERS:
            reference = _fd_gradient(law, parameter)
            for dtype_name, dtype in (("fp64", torch.float64), ("fp32", torch.float32)):
                actual = _ad_gradient(law, parameter, dtype)
                rel = _relative_error(actual, reference)
                tolerance = THRESHOLDS[f"{dtype_name}_gradient_max_rel_err"]
                rows.append(
                    {
                        "law": law,
                        "parameter": parameter,
                        "dtype": dtype_name,
                        "ad": actual,
                        "fd_fp64": reference,
                        "rel_err": rel,
                        "tolerance": tolerance,
                        "pass": rel <= tolerance,
                    }
                )
    return {
        "n_rows": len(rows),
        "n_pass": sum(row["pass"] for row in rows),
        "max_rel_err_fp64": max(row["rel_err"] for row in rows if row["dtype"] == "fp64"),
        "max_rel_err_fp32": max(row["rel_err"] for row in rows if row["dtype"] == "fp32"),
        "rows": rows,
    }


def build_results() -> dict[str, Any]:
    grid = run_reichardt_grid()
    invalid = run_invalid_inputs()
    iteration = run_iteration_guard()
    spalding = run_spalding_range()
    gradients = run_gradient_table()
    passed = (
        grid["n_points"] >= 200
        and grid["max_rel_err"] <= THRESHOLDS["reichardt_max_rel_err"]
        and grid["max_abs_residual"] <= THRESHOLDS["reichardt_max_abs_residual"]
        and invalid["all_fail_closed"]
        and iteration["all_raised"]
        and spalding["raised"]
        and gradients["n_pass"] == gradients["n_rows"]
    )
    return {
        "schema": SCHEMA,
        "environment": {"device": "cpu", "torch_version": torch.__version__},
        "thresholds": THRESHOLDS,
        "reichardt_grid": grid,
        "invalid_inputs": invalid,
        "iteration_guard": iteration,
        "spalding_range": spalding,
        "gradients": gradients,
        "verdict": {"passed": bool(passed), "review_status": "pending independent review"},
    }


def _plot_reichardt(results: dict[str, Any], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = results["reichardt_grid"]["rows"]
    x = [row["y_plus_reference"] for row in rows]
    old = [max(row["historical_rel_err"], 1.0e-17) for row in rows]
    new = [max(row["hardened_rel_err"], 1.0e-17) for row in rows]
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.scatter(x, old, s=14, label="historical solver", alpha=0.75)
    ax.scatter(x, new, s=14, label="fail-closed solver", alpha=0.9)
    ax.set_yscale("log")
    ax.set_xlabel(r"reference $y^+$")
    ax.set_ylabel("relative error vs independent scalar root")
    ax.set_title("Reichardt inversion: historical bracket defect and strict repair")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def write_report(results: dict[str, Any], path: Path, figure: Path | None = None) -> None:
    grid = results["reichardt_grid"]
    invalid = results["invalid_inputs"]
    gradients = results["gradients"]
    lines = [
        "# Fail-closed wall-law inversion and implicit gradients",
        "",
        "## 1. Case and parameters",
        "",
        "Wall-modelled LES needs the friction velocity that satisfies "
        "`u = u_tau * f(y * u_tau / nu)`.  The historical vectorised solver used "
        "a viscous lower bracket for Reichardt, accepted non-finite inputs, and "
        "returned a value when the iteration budget or Spalding range was invalid. "
        "This study adds a strict companion solver without changing the historical "
        "implementation, which remains the negative control.",
        "",
        "| item | value |",
        "|---|---:|",
        f"| Reichardt grid points | {grid['n_points']} |",
        "| u range | 1e-6 to 1 |",
        "| y values | 0.01, 0.05, 0.2, 1.5, 10 |",
        "| nu values | 1e-5, 1e-4, 1e-3 |",
        f"| invalid-input probes | {invalid['n_cases']} |",
        f"| AD/FD rows | {gradients['n_rows']} |",
        "",
        "## 2. Method",
        "",
        "The strict solver validates tensor dtype, finiteness, signs, wall-law name, "
        "iteration count, and tolerances.  It uses a zero lower bracket for every "
        "law, expands the upper bracket, performs FP64 bisection, and rejects a "
        "result whose normalized model residual exceeds the declared tolerance "
        "after a root-scaled roundoff floor. "
        "Spalding roots above the invertible `u+ <= 40` range are rejected.  The "
        "differentiable wrapper keeps this strict forward and applies the implicit "
        "function theorem in a custom backward.  Central differences use the same "
        "discrete forward objective and a relative step of `1e-5`.",
        "",
        "## 3. Numerical results",
        "",
        "| metric | value | gate | pass |",
        "|---|---:|---:|:---:|",
        f"| Reichardt max relative error | {grid['max_rel_err']:.6e} | <= {THRESHOLDS['reichardt_max_rel_err']:.1e} | {grid['max_rel_err'] <= THRESHOLDS['reichardt_max_rel_err']} |",
        f"| Reichardt max absolute residual | {grid['max_abs_residual']:.6e} | <= {THRESHOLDS['reichardt_max_abs_residual']:.1e} | {grid['max_abs_residual'] <= THRESHOLDS['reichardt_max_abs_residual']} |",
        f"| historical material-error points | {grid['historical_material_error_points']} / {grid['n_points']} | negative control | n/a |",
        f"| invalid inputs rejected | {invalid['n_fail_closed']} / {invalid['n_cases']} | all | {invalid['all_fail_closed']} |",
        f"| low-iteration guards raised | {sum(row['raised'] for row in results['iteration_guard']['cases'])} / 2 | all | {results['iteration_guard']['all_raised']} |",
        f"| Spalding range guard raised | {results['spalding_range']['raised']} | true | {results['spalding_range']['raised']} |",
        f"| AD/FD rows passed | {gradients['n_pass']} / {gradients['n_rows']} | all | {gradients['n_pass'] == gradients['n_rows']} |",
        f"| max FP64 AD/FD relative error | {gradients['max_rel_err_fp64']:.6e} | <= {THRESHOLDS['fp64_gradient_max_rel_err']:.1e} | {gradients['max_rel_err_fp64'] <= THRESHOLDS['fp64_gradient_max_rel_err']} |",
        f"| max FP32 AD/FD relative error | {gradients['max_rel_err_fp32']:.6e} | <= {THRESHOLDS['fp32_gradient_max_rel_err']:.1e} | {gradients['max_rel_err_fp32'] <= THRESHOLDS['fp32_gradient_max_rel_err']} |",
        "",
        "## Reproduction",
        "",
        "```bash",
        "PYTHONPATH=src python3 -m pytest -q tests/test_theme_adapp_1229_1948_43_wall_law_hardened.py",
        "PYTHONPATH=src python3 tools/theme_adapp_1229_1948_43_wall_law_hardened.py \\",
        "  --json docs/theme_adapp_1229_1948_43/theme_adapp_1229_1948_43_results.json \\",
        "  --md docs/theme_adapp_1229_1948_43/theme_adapp_1229_1948_43_report.md \\",
        "  --figure docs/theme_adapp_1229_1948_43/theme_adapp_1229_1948_43_reichardt_error.png",
        "PYTHONPATH=src python3 tools/theme_adapp_1229_1948_43_wall_law_hardened.py \\",
        "  --verify docs/theme_adapp_1229_1948_43/theme_adapp_1229_1948_43_results.json",
        "```",
        "",
        "## 4. Figure",
        "",
    ]
    if figure is not None:
        lines.extend(
            [
                f"![Reichardt inversion error]({figure.name})",
                "",
                "The historical solver has material errors where its viscous lower "
                "bracket lies above the Reichardt root; the strict solver stays at "
                "roundoff level across the same grid.",
                "",
            ]
        )
    else:
        lines.extend(["No figure was requested.", ""])
    lines.extend(
        [
            "## 5. Notes and limitations",
            "",
            "- The strict log branch evaluates the unclamped law for positive `y+`, keeping "
            "the forward residual and implicit backward on the same equation.",
            "- The exact-zero convention `u_tau(0)=0` and zero gradients at `u=0` "
            "are preserved for compatibility.  For the pure log law this is a "
            "convention, not the one-sided `u -> 0+` limit; the pure log law is not "
            "physically valid in the viscous sublayer.",
            "- The evidence covers local inversion and first-order derivatives only. "
            "It does not claim physical flow accuracy, grid convergence, long-time "
            "stability, second-order AD, distributed execution, or accelerator performance.",
            "- The historical solver is intentionally unchanged so existing audit "
            "evidence and negative controls remain reproducible.",
            "",
            "## 6. Error judgment",
            "",
            f"Reichardt inversion maximum relative error is {grid['max_rel_err']:.6e}; "
            f"FP64 AD/FD maximum relative error is {gradients['max_rel_err_fp64']:.6e}; "
            f"FP32 AD/FD maximum relative error is {gradients['max_rel_err_fp32']:.6e}. "
            "Each is explicitly **<3%** against its numerical reference.  No physical "
            "reference is applicable to this solver-contract study, so no physical "
            "accuracy claim is made.",
            "",
            "Review status: pending independent review.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def verify_results(results: dict[str, Any]) -> None:
    if results.get("schema") != SCHEMA:
        raise ValueError("schema mismatch")
    grid = results["reichardt_grid"]
    invalid = results["invalid_inputs"]
    gradients = results["gradients"]
    checks = {
        "grid_points": grid["n_points"] >= 200,
        "reichardt_rel": grid["max_rel_err"] <= THRESHOLDS["reichardt_max_rel_err"],
        "reichardt_residual": grid["max_abs_residual"] <= THRESHOLDS["reichardt_max_abs_residual"],
        "invalid_inputs": invalid["all_fail_closed"] and invalid["n_cases"] >= 16,
        "iteration_guard": results["iteration_guard"]["all_raised"],
        "spalding_range": results["spalding_range"]["raised"],
        "gradient_rows": gradients["n_pass"] == gradients["n_rows"] == 36,
        "fp64_gradients": gradients["max_rel_err_fp64"] <= THRESHOLDS["fp64_gradient_max_rel_err"],
        "fp32_gradients": gradients["max_rel_err_fp32"] <= THRESHOLDS["fp32_gradient_max_rel_err"],
        "verdict": results["verdict"]["passed"],
    }
    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        raise ValueError("evidence verification failed: " + ", ".join(failed))
    print(
        "PASS "
        f"points={grid['n_points']} "
        f"reichardt_rel={grid['max_rel_err']:.3e} "
        f"invalid={invalid['n_fail_closed']}/{invalid['n_cases']} "
        f"gradients={gradients['n_pass']}/{gradients['n_rows']}"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--json", type=Path)
    parser.add_argument("--md", type=Path)
    parser.add_argument("--figure", type=Path)
    parser.add_argument("--verify", type=Path)
    args = parser.parse_args()
    if args.verify is not None:
        verify_results(json.loads(args.verify.read_text(encoding="utf-8")))
        return
    if args.json is None or args.md is None:
        parser.error("--json and --md are required unless --verify is used")
    results = build_results()
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.md.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    figure = args.figure
    if figure is not None:
        figure.parent.mkdir(parents=True, exist_ok=True)
        _plot_reichardt(results, figure)
    write_report(results, args.md, figure)
    verify_results(results)
    print(f"wrote {args.json}")
    print(f"wrote {args.md}")
    if figure is not None:
        print(f"wrote {figure}")


if __name__ == "__main__":
    main()
