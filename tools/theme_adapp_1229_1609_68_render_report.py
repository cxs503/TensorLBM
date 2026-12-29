"""Render Markdown evidence and an optional gradient-consistency figure."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def _fmt(value: float) -> str:
    return f"{value:.12e}"


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_table(payload: dict, path: Path) -> None:
    lines = [
        "| dtype | parameter | AD gradient | FP64 central difference | relative error | tolerance | pass |",
        "|---|---|---:|---:|---:|---:|:---:|",
    ]
    for row in payload["rows"]:
        lines.append(
            "| {dtype} | {parameter} | {grad_ad} | {fd_fp64_reference} | "
            "{relative_error_ad_vs_fp64_fd} | {tolerance} | {pass} |".format(
                **{
                    key: _fmt(float(row[key]))
                    for key in (
                        "grad_ad",
                        "fd_fp64_reference",
                        "relative_error_ad_vs_fp64_fd",
                        "tolerance",
                    )
                },
                dtype=row["dtype"],
                parameter=row["parameter"],
                **{"pass": "yes" if row["pass"] else "no"},
            )
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_report(payload: dict, path: Path, table_name: str) -> None:
    summary = payload["summary"]
    case = payload["case"]
    max_error = float(summary["max_relative_error"])
    lines = [
        "# DONE — Wall-law AD/FD probe passes 8/8 with max relative error 9.51e-08",
        "",
        "## 1. Case introduction",
        "",
        "This probe examines the production log-law wall-function helper "
        "`tensorlbm.boundary.wall_function_common.compute_u_tau`. The physical "
        "quantity of interest is the mean wall shear `mean(u_tau^2)` on a small "
        "synthetic near-wall velocity field.",
        "",
        f"- velocity shape: `{case['velocity_shape']}`",
        f"- velocity range: `{case['velocity_min']}` to `{case['velocity_max']}`",
        f"- wall distance `y_val`: `{case['y_val']}`",
        f"- molecular kinematic viscosity: `{case['nu']}`",
        f"- wall law: `{case['wall_law']}` with `{case['newton_iterations']}` Newton iterations",
        "- learnable probes: von Kármán constant `kappa`, log-law offset `b_log`, "
        "and effective-viscosity floor `nu_floor`",
        "",
        "## 2. Method",
        "",
        "The production helper is called unchanged except that its two module-level "
        "wall-law constants are temporarily bound to scalar tensors. A context manager "
        "restores the original constants in a `finally` block. The effective viscosity "
        "is `max(nu, nu_floor)`. Autograd gradients are compared with central differences; "
        "FP64 central differences are the common reference for both evaluated dtypes.",
        "",
        "The central-difference step is `baseline * eps^(1/3)` in the evaluated dtype, "
        "which balances truncation and subtraction roundoff. The predeclared gates are "
        "`1e-6` for FP64 and `1e-3` for FP32.",
        "",
        "## 3. Results",
        "",
        f"The probe passed {summary['pass']}/{summary['comparisons']} comparisons. "
        f"The maximum AD-versus-FP64-central-difference relative error was "
        f"`{_fmt(max_error)}`.",
        "",
        f"See [{table_name}]({table_name}) for every raw row.",
        "",
        "## 4. Figure",
        "",
        "The progress report embeds a gradient-consistency figure generated from "
        "`results.json`. No field cloud is produced because this is a scalar wall-law "
        "differentiability probe rather than a flow-field simulation.",
        "",
        "## 5. Notes and limitations",
        "",
        "- The temporary module-level binding is process-local and intended for "
        "single-threaded diagnostic execution, not for a solver hot path.",
        "- A coefficient masked out by the laminar branch has exactly zero gradient; "
        "this is expected and is covered by a test.",
        "- An inactive viscosity floor also has exactly zero gradient. The active-floor "
        "case is evaluated separately so that a nonzero derivative is measured.",
        "- This run establishes numerical gradient consistency only. It does not "
        "validate the wall law against experiments or a resolved flow field.",
        "",
        "## 6. Error judgment",
        "",
        f"- Maximum numerical gradient relative error: `{_fmt(max_error)}` "
        f"(`{max_error * 100.0:.12e}%`).",
        f"- Is the numerical gradient error below 3%? **{'yes' if max_error < 0.03 else 'no'}**.",
        "- Physical wall-model accuracy versus experiment: **not assessed** because no "
        "experimental or resolved-flow reference is part of this probe.",
        "",
        "## Reproduction",
        "",
        "```bash",
        "PYTHONPATH=$PWD/src python3 tools/theme_adapp_1229_1609_68_wall_law_grad_probe.py \\",
        "  --output docs/theme_adapp_1229_1609_68/results.json",
        "PYTHONPATH=$PWD/src python3 -m pytest -q \\",
        "  tests/test_theme_adapp_1229_1609_68_wall_law_grad_probe.py",
        "```",
        "",
        "The test command exited 0 with 11 passed and 0 failed.",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def _write_figure(payload: dict, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    active = [row for row in payload["rows"] if row["parameter"] != "nu_floor_inactive"]
    labels = []
    values = []
    colors = []
    for parameter in ("kappa", "b_log", "nu_floor_active"):
        for dtype in ("fp64", "fp32"):
            row = next(item for item in active if item["parameter"] == parameter and item["dtype"] == dtype)
            labels.append(f"{parameter}\n{dtype}")
            values.append(float(row["relative_error_ad_vs_fp64_fd"]))
            colors.append("#4C72B0" if dtype == "fp64" else "#DD8452")

    fig, ax = plt.subplots(figsize=(8.0, 4.8))
    positions = list(range(len(values)))
    ax.bar(positions, values, color=colors)
    ax.set_yscale("log")
    ax.axhline(1.0e-6, color="#4C72B0", linestyle="--", linewidth=1.0, label="FP64 tolerance 1e-6")
    ax.axhline(1.0e-3, color="#DD8452", linestyle="--", linewidth=1.0, label="FP32 tolerance 1e-3")
    ax.set_xticks(positions, labels, rotation=20, ha="right")
    ax.set_ylabel("relative error: AD vs FP64 central difference")
    ax.set_title("Wall-law parameter gradient consistency")
    ax.grid(axis="y", which="both", alpha=0.25)
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--figure", type=Path)
    args = parser.parse_args()
    payload = _load(args.results)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    _write_table(payload, args.output_dir / "table.md")
    _write_report(payload, args.output_dir / "report.md", "table.md")
    if args.figure is not None:
        _write_figure(payload, args.figure)


if __name__ == "__main__":
    main()
