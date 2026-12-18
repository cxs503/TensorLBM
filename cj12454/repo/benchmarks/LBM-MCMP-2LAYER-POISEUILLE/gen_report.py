"""Render a report from a recorded MCMP run and optionally skip submission."""

from __future__ import annotations

import argparse
import base64
import json
import os
from pathlib import Path

CASE_DIR = Path("benchmarks/LBM-MCMP-2LAYER-POISEUILLE")
FIGURES = (
    ("velocity_profile", "Velocity Profile: LBM vs Analytic", "fig_velocity_profile.png"),
    ("interface", "Interface Position Comparison", "fig_interface.png"),
    ("spurious", "Spurious Current Comparison", "fig_spurious.png"),
)


def submit_report(report: dict) -> None:
    import requests

    base_url = os.environ.get("TENSOR_API_BASE", "http://localhost:8001")
    login_data = {
        "username": os.environ.get("TENSOR_AGENT_USER", "admin"),
        "password": os.environ.get("TENSOR_AGENT_PASS", "admin"),
    }
    try:
        login = requests.post(f"{base_url}/tensor/login", json=login_data)
        if login.status_code != 200:
            print(f"Login failed: {login.status_code} - {login.text}")
            return
        token = login.json().get("token")
        if not token:
            print("No token in login response")
            return
        response = requests.post(
            f"{base_url}/tensor/reports",
            json=report,
            headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
        )
        if response.status_code == 200:
            print(f"Report submitted successfully: {response.json()}")
        else:
            print(f"Failed to submit report: {response.status_code} - {response.text}")
    except requests.RequestException as error:
        print(f"Error submitting report: {error}")


def build_report(data: dict, input_path: Path, figures_dir: Path) -> dict:
    case = data["case"]
    run = data["run"]
    comparison = data["comparison"]
    verdict = data["verdict"]
    rows = (
        ("Velocity profile relative L2", "l2_err", "l2_tol", "l2_pass"),
        ("Interface relative error", "interface_err", "interface_tol", "interface_pass"),
        ("Spurious current ratio", "spurious_ratio", "spurious_ref", "spurious_pass"),
    )
    lines = [
        "# Benchmark Report: LBM-MCMP-2LAYER-POISEUILLE",
        "",
        f"Recorded run: `{input_path}`",
        f"Model: {data['model']}. Grid: {case['nx']} × {case['ny']}.",
        f"Steps: {run['steps_total']}. G_x: {case['G_x']:.6g}. Finite: {run['finite']}.",
        f"Interface crossing: {run['interface_crossing']:.6g}; "
        f"reference: {data['analytical']['h']:.6g}.",
        "",
        "| Metric | Value | Limit | Recorded gate |",
        "| --- | ---: | ---: | --- |",
    ]
    for label, metric, limit, gate in rows:
        status = "PASS" if comparison[gate] else "FAIL"
        lines.append(f"| {label} | {comparison[metric]:.8g} | {comparison[limit]:.8g} | {status} |")
    lines += ["", f"Recorded verdict: **{verdict}**.", ""]
    figures = []
    for name, caption, filename in FIGURES:
        path = figures_dir / filename
        lines.append(f"- ![{caption}]({path.as_posix()})")
        figures.append(
            {
                "name": name,
                "caption": caption,
                "png_base64": base64.b64encode(path.read_bytes()).decode("ascii"),
            }
        )
    return {
        "title": "Benchmark LBM-MCMP-2LAYER-POISEUILLE: Free-energy binary model validation",
        "summary": f"Recorded verdict: {verdict} for the {run['steps_total']}-step input.",
        "scenario_key": "LBM-MCMP-2LAYER-POISEUILLE",
        "mission_id": 31927,
        "tags": ["benchmark", "mcmp", "poiseuille", "free-energy"],
        "markdown": "\n".join(lines) + "\n",
        "figures": figures,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("runs/mcmp_2layer_poiseuille.json"))
    parser.add_argument("--figures-dir", type=Path, default=CASE_DIR)
    parser.add_argument("--output", type=Path, default=Path("/tmp/report.json"))
    parser.add_argument("--offline", action="store_true", help="write report JSON locally")
    args = parser.parse_args()
    data = json.loads(args.input.read_text(encoding="utf-8"))
    report = build_report(data, args.input, args.figures_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Report generated and saved to {args.output}")
    if not args.offline:
        submit_report(report)


if __name__ == "__main__":
    main()
