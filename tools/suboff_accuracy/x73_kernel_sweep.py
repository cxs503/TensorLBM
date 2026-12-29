#!/usr/bin/env python3
"""X73 wall-kernel sweep: single-factor variants of the BFL startup probe.

Every case runs the same single-level geometry and numerics as
``x73_wall_kernel_probe.py`` and changes exactly one setting, so the table
isolates which part of the wall treatment drives the startup growth.

Two geometries are available:

``l80``
    hull length 80 in a 200x36x36 box with the lattice viscosity of the H1
    probe family (Re = 1.33e5);
``nested_finest``
    hull length 160 in a 192x32x32 box with the lattice viscosity that the
    nested frontend gives its finest level at hull length 20 (Re = 3.33e4).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from x73_wall_kernel_probe import parser, run_case  # noqa: E402

GEOMETRIES: dict[str, list[str]] = {
    "l80": [
        "--nx", "200", "--ny", "36", "--nz", "36",
        "--hull-length", "80", "--cx", "100", "--cy", "18", "--cz", "18",
        "--nu", "3.6e-5",
    ],
    "nested_finest": [
        "--nx", "192", "--ny", "32", "--nz", "32",
        "--hull-length", "160", "--cx", "96", "--cy", "16", "--cz", "16",
        "--nu", "2.88e-4",
    ],
}

CASES: list[tuple[str, dict[str, object]]] = [
    ("base_slip_activation1", {}),
    ("slip_activation0", {"activation": 0.0}),
    ("stationary_mode", {"mode": "stationary"}),
    ("frozen_wall_velocity", {"wall_velocity_feedback": "frozen"}),
    ("pure_bounce_back_q_half", {"q_mode": "half"}),
    ("q_clamped_0p25_0p75", {"q_mode": "clamped"}),
    ("u_0p03", {"u": 0.03}),
    ("nu_10x", {"nu": "10x"}),
    ("wall_stress_on", {"apply_wall_stress": True}),
    ("natural_kbc", {"collision": "natural_kbc"}),
    ("float64", {"dtype": "float64"}),
    ("no_positivity_limiter", {"positivity_limiter": False}),
    ("cumulant_smagorinsky_cs0p05", {"cs_smag": 0.05}),
]


def build_argv(name: str, overrides: dict[str, object], geometry: str, steps: int, base_nu: float) -> list[str]:
    argv: list[str] = ["--label", name, "--steps", str(steps)] + list(GEOMETRIES[geometry])
    for key, value in overrides.items():
        if value == "10x":
            argv += ["--nu", repr(base_nu * 10.0)]
            continue
        flag = "--" + key.replace("_", "-")
        if isinstance(value, bool):
            argv.append(flag if value else "--no-" + key.replace("_", "-"))
        else:
            argv += [flag, str(value)]
    return argv


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--geometry", choices=sorted(GEOMETRIES), default="nested_finest")
    ap.add_argument("--only", default="", help="comma separated case names")
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    base_nu = float(GEOMETRIES[args.geometry][GEOMETRIES[args.geometry].index("--nu") + 1])
    selected = [case for case in CASES if not args.only or case[0] in args.only.split(",")]
    rows = []
    for name, overrides in selected:
        argv = build_argv(name, overrides, args.geometry, args.steps, base_nu)
        payload = run_case(parser().parse_args(argv))
        payload["geometry"] = args.geometry
        payload["overrides"] = {key: value for key, value in overrides.items()}
        rows.append(payload)
        print(
            f"{name:<30} status={payload['status']:<16} "
            f"fail={payload['failure_step']} growth={payload['peak_speed_growth_per_step']:.5f} "
            f"peak={payload['final_peak_speed']:.4f} src_ratio={payload['first_call_ratio']:.7f}",
            flush=True,
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps({"geometry": args.geometry, "steps": args.steps, "cases": rows}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
