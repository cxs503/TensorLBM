#!/usr/bin/env python3
"""Combine real solver receipts from identical sources; plot the recorded fields.

This command never runs a solver or substitutes an analytical curve for a
measurement.  It rejects duplicate cases and mixed source/configuration hashes.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent


def number_or_nan(value):
    return float(value) if isinstance(value, (int, float)) else float("nan")


def case_key(case):
    variant = case["inputs"]["target_angle_deg"] if case["case"] == "contact" else case["inclusion"]
    return case["case"], variant, case["scale"]


def combine(reports, config, config_sha256):
    if not reports or any(not report.get("cases") for report in reports):
        raise ValueError("each input must contain actual measured cases")
    first = reports[0]
    cases, seen = [], set()
    sources_unchanged = True
    for report in reports:
        if report.get("evidence_kind") != "evolved_lattice_boltzmann_fields":
            raise ValueError("only evolved LBM field receipts may be combined")
        provenance = report["provenance"]
        if (
            provenance["source_sha256"] != first["provenance"]["source_sha256"]
            or provenance["config_sha256"] != config_sha256
            or report["criteria"] != config["criteria"]
        ):
            raise ValueError("mixed source hashes, configuration or acceptance criteria")
        if any(
            case["case"] == "contact" and case["closure"] != "no_flux" for case in report["cases"]
        ):
            raise ValueError("legacy closures must be reported separately")
        sources_unchanged &= report["acceptance"]["sources_unchanged_during_run"]
        for case in report["cases"]:
            key = case_key(case)
            if key in seen:
                raise ValueError(f"duplicate measured case: {key}")
            seen.add(key)
            cases.append(case)
    expected, finest = set(), set()
    for name, variant_key in (("contact", "target_angles_deg"), ("laplace", "inclusions")):
        scales = config[name]["resolution_scales"]
        variants = config[name][variant_key]
        if not scales or not variants:
            raise ValueError("configuration must include nonempty cases and scales")
        expected.update((name, variant, scale) for variant in variants for scale in scales)
        finest.update((name, variant, max(scales)) for variant in variants)
    if not seen.issubset(expected):
        raise ValueError("receipt contains cases outside the configuration")
    finest_cases = [case for case in cases if case_key(case) in finest]
    cases.sort(key=lambda case: (case["case"], str(case_key(case)[1]), case["scale"]))
    return {
        "schema_version": 1,
        "evidence_kind": "evolved_lattice_boltzmann_fields",
        "scope": config["scope"],
        "criteria": config["criteria"],
        "provenance": first["provenance"],
        "run_wall_times_seconds": [report["wall_time_seconds"] for report in reports],
        "cases": cases,
        "acceptance": {
            "selected_cases_passed": sources_unchanged and all(case["passed"] for case in cases),
            "selected_case_count": len(cases),
            "full_configured_suite": seen == expected,
            "sources_unchanged_during_run": sources_unchanged,
            "finest_resolution_passed": sources_unchanged
            and finest.issubset(seen)
            and all(case["passed"] for case in finest_cases),
            "soil_experiment_validated": False,
            "compressible_air_validated": False,
            "washburn_speed_validated": False,
        },
    }


def summary_rows(report):
    for case in report["cases"]:
        measurement = case["measurement"]
        yield {
            "case": case["case"],
            "variant": case_key(case)[1],
            "scale": case["scale"],
            "steps": case["inputs"]["steps"],
            "angle_error_deg": measurement.get("absolute_error_deg", ""),
            "laplace_relative_error": measurement.get("relative_error", ""),
            "tail_max_capillary_number": measurement["tail_max_capillary_number"],
            "liquid_max_relative_balance_error": case["phase_balance"]["liquid"][
                "max_relative_residual"
            ],
            "gas_max_relative_balance_error": case["phase_balance"]["gas"]["max_relative_residual"],
            "passed": case["passed"],
            "failed_checks": ";".join(key for key, passed in case["checks"].items() if not passed),
        }


def plot(report, destination):
    matplotlib.rcParams["svg.hashsalt"] = "soil-water-air-capillary-v1"
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), constrained_layout=True)
    criteria = report["criteria"]
    for case in report["cases"]:
        scale, history = case["scale"], case["history"]
        name, variant, _ = case_key(case)
        if name == "laplace":
            t = [row["step"] / scale**2 for row in history]
            ratio = [
                number_or_nan(row.get("pressure_jump"))
                / number_or_nan(row.get("pressure_reference"))
                for row in history
            ]
            axes[0, 0].plot(t, ratio, label=f"{variant}, s={scale:g}")
        else:
            t = [row["step"] / scale**2 for row in history]
            angles = [number_or_nan(row.get("angle_deg")) - variant for row in history]
            axes[0, 1].plot(t, angles, label=f"{variant:g} deg, s={scale:g}")
    axes[0, 0].axhspan(
        1 - criteria["laplace_relative_error"],
        1 + criteria["laplace_relative_error"],
        color="gray",
        alpha=0.15,
    )
    axes[0, 0].set(
        title="Measured Laplace relaxation",
        xlabel="Steps / scale²",
        ylabel="Measured pressure jump / (sigma / measured radius)",
    )
    axes[0, 1].axhspan(
        -criteria["contact_absolute_error_deg"],
        criteria["contact_absolute_error_deg"],
        color="gray",
        alpha=0.15,
    )
    axes[0, 1].set(
        title="Contact-angle relaxation from a common 90° cap",
        xlabel="Steps / scale²",
        ylabel="Measured angle - target (deg)",
    )
    for name in ("laplace", "contact"):
        variants = sorted(
            {case_key(case)[1] for case in report["cases"] if case["case"] == name}, key=str
        )
        for variant in variants:
            group = [case for case in report["cases"] if case_key(case)[:2] == (name, variant)]
            scales = [case["scale"] for case in group]
            axes[1, 0].semilogy(
                scales,
                [number_or_nan(case["measurement"]["tail_max_capillary_number"]) for case in group],
                "o-",
                label=f"{name} {variant}",
            )
            residual = [
                max(
                    number_or_nan(value["max_relative_residual"])
                    for value in case["phase_balance"].values()
                )
                for case in group
            ]
            axes[1, 1].semilogy(scales, residual, "o-", label=f"{name} {variant}")
    axes[1, 0].axhline(
        criteria["stationary_capillary_number"], color="k", linestyle=":", label="gate"
    )
    axes[1, 1].axhline(criteria["phase_balance_relative"], color="k", linestyle=":", label="gate")
    axes[1, 0].set(
        title="Residual-flow criterion",
        xlabel="Resolution scale",
        ylabel="Tail max mu_l u_max / sigma",
    )
    axes[1, 1].set(
        title="Fluid-domain phase-volume conservation",
        xlabel="Resolution scale",
        ylabel="Max relative residual (worst of two phases)",
    )
    for axis in axes.flat:
        axis.grid(alpha=0.2)
        axis.legend(fontsize=7, ncol=2)
    fig.savefig(destination, metadata={"Date": None})
    plt.close(fig)
    if destination.suffix == ".svg":
        destination.write_text(
            "\n".join(line.rstrip() for line in destination.read_text().splitlines()) + "\n"
        )


def write_markdown(report, destination):
    def formatted(value, percent=False):
        numeric = number_or_nan(value)
        if not math.isfinite(numeric):
            return "unavailable"
        return f"{100 * numeric:.4f}%" if percent else f"{numeric:.5g}"

    acceptance = report["acceptance"]
    lines = [
        "# Recorded capillary verification campaign",
        "",
        "These are measurements from evolved CPU float64 LBM distributions.",
        "",
        f"- Complete configured study: **{acceptance['full_configured_suite']}**.",
        f"- All selected cases passed: **{acceptance['selected_cases_passed']}**.",
        f"- All finest-resolution cases passed: **{acceptance['finest_resolution_passed']}**.",
        f"- Source hashes unchanged during all runs: **{acceptance['sources_unchanged_during_run']}**.",
        "",
        "A passed individual angle or pressure comparison does not override other failed checks. "
        "This campaign does not establish experimental soil, compressible-air or Washburn-speed validation.",
        "",
        "| Case | Variant | Scale | Pressure error | Angle error (deg) | Tail Ca | Max phase residual | Failed checks |",
        "|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for row in summary_rows(report):
        phase_error = max(
            number_or_nan(row["liquid_max_relative_balance_error"]),
            number_or_nan(row["gas_max_relative_balance_error"]),
        )
        pressure = (
            formatted(row["laplace_relative_error"], True) if row["case"] == "laplace" else "—"
        )
        angle = formatted(row["angle_error_deg"]) if row["case"] == "contact" else "—"
        failed = row["failed_checks"] or "none (PASS)"
        lines.append(
            f"| {row['case']} | {row['variant']} | {row['scale']:g} | {pressure} | "
            f"{angle} | {formatted(row['tail_max_capillary_number'])} | "
            f"{formatted(phase_error)} | {failed} |"
        )
    lines += [
        "",
        "![Recorded pressure, angle, residual flow and conservation](summary.svg)",
        "",
        "The shaded bands and dotted lines are configured limits, not fitted targets. "
        "The time coordinate uses diffusive scaling; no analytical curve replaces a measured trajectory.",
        "",
        "[Full metrics and trajectories](results.json) · [Machine-readable summary](summary.csv) · "
        "[Case assumptions, commands and limitations](../README.md)",
        "",
        "## Source identity",
        "",
        f"Execution checkout base: `{report['provenance']['base_commit']}`. "
        "Exact executed source SHA-256 hashes are stored in results.json. "
        "This is a versioned run receipt; it is not acceptance of arbitrary future source versions.",
        "",
    ]
    destination.write_text("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", type=Path, nargs="+")
    parser.add_argument("--config", type=Path, default=HERE / "config.json")
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/soil_water_air_capillary/combined")
    )
    args = parser.parse_args()
    config_bytes = args.config.read_bytes()
    report = combine(
        [json.loads(path.read_text()) for path in args.reports],
        json.loads(config_bytes),
        hashlib.sha256(config_bytes).hexdigest(),
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "results.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    rows = list(summary_rows(report))
    with (args.output_dir / "summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    plot(report, args.output_dir / "summary.svg")
    write_markdown(report, args.output_dir / "REPORT.md")
    print(json.dumps(report["acceptance"]))


if __name__ == "__main__":
    main()
