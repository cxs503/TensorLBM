#!/usr/bin/env python3
"""X73 container-scale bisect of the nested SUBOFF AMR startup failure.

The nested frontend (``examples/suboff_nested_static_amr_smoke.py``) fails
within a few root steps at every hull length that the H1 lane tried.  This tool
runs that frontend in-process at the smallest failing scale (hull length 20,
four levels, the wrapper margins of the H1 probe family), applies single-factor
overrides and records, for every root step, the per-level health record that the
frontend itself prints.

Two extra switches exist because the frontend hard-codes its wall treatment:

``--wall-mode stationary``
    wraps ``bfl_wall_function_3d`` so the kernel runs in its plain BFL mode
    instead of the moving-wall ``wall_model_slip`` closure;
``--instrument``
    records density range, peak speed and minimum population after every
    collision, streaming, wall and interface call.

No resistance coefficient is produced: the runs stop within tens of root steps
and no stationarity three-piece applies.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import sys
import time
from pathlib import Path
from typing import Any

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "examples"))
sys.path.insert(0, str(REPO_ROOT / "src"))

import suboff_nested_static_amr_smoke as frontend  # noqa: E402

BASE_ARGV: list[str] = [
    "--device", "cpu",
    "--hull-type", "bare_hull",
    "--nx", "100",
    "--ny", "20",
    "--nz", "20",
    "--hull-length", "20",
    "--center-x-fraction", "0.3",
    "--speed-knots", "5.92",
    "--rho-water", "1000.0",
    "--nu-water", "1.139e-6",
    "--resolved-reynolds", "33333.333333333336",
    "--resolved-reynolds-start", "33333.333333333336",
    "--viscosity-ramp-start-step", "0",
    "--viscosity-ramp-end-step", "0",
    "--steps", "6",
    "--warmup-steps", "0",
    "--statistics-window-steps", "0",
    "--ramp-steps", "0",
    "--outer-wall-margin", "4",
    "--outer-wake-cells", "50",
    "--inner-wall-margin", "4",
    "--inner-wake-cells", "6",
    "--deep-wall-margin", "3",
    "--deep-wake-cells", "7",
    "--cv-margin", "3",
    "--aux-cv-margins", "2,4",
    "--interface-filter-width", "0",
    "--interface-filter-strength", "0",
    "--stress-exchange-distance", "1.0",
    "--collision-model", "cumulant_smagorinsky",
    "--cs-smag", "0.0",
    "--ghost-interpolation", "trilinear",
    "--population-storage-dtype", "float32",
    "--memory-bytes-per-cell", "1100.0",
    "--wall-law", "musker",
    "--sponge-width", "18",
    "--sponge-strength", "0.0",
    "--report-interval", "10",
    "--wall-diagnostic-interval", "10",
    "--surface-force-interval", "10",
    "--health-interval", "1",
    "--disable-wall-stress",
    "--regularize-restriction",
    "--enforce-transfer-positivity",
]


def apply_overrides(argv: list[str], overrides: dict[str, Any]) -> list[str]:
    result = list(argv)
    for key, value in overrides.items():
        flag = "--" + key.replace("_", "-")
        if flag in result:
            index = result.index(flag)
            following = result[index + 1] if index + 1 < len(result) else None
            if value is None:
                if following is not None and not following.startswith("--"):
                    del result[index : index + 2]
                else:
                    del result[index : index + 1]
            else:
                result[index + 1] = str(value)
        elif value is None:
            result = [item for item in result if item != flag]
        elif value is True:
            result.append(flag)
        else:
            result += [flag, str(value)]
    return result


def patch_wall_mode(mode: str) -> None:
    original = frontend.bfl_wall_function_3d

    def wrapper(*args: Any, **kwargs: Any):
        if mode == "stationary":
            kwargs["bfl_wall_mode"] = "stationary"
            kwargs["wall_normal_activation"] = 1.0
            kwargs["wall_shear_activation"] = 1.0
        return original(*args, **kwargs)

    frontend.bfl_wall_function_3d = wrapper


def install_stage_probe() -> list[dict[str, Any]]:
    from tensorlbm.d3q19 import C as C19

    c = C19.to(torch.float64)
    log: list[dict[str, Any]] = []
    counter = {"calls": 0}

    def stats(tensor: torch.Tensor) -> dict[str, Any]:
        f = tensor.detach().to(torch.float64)
        rho = f.sum(0)
        u = torch.stack([(f * c[:, axis, None, None, None]).sum(0) for axis in range(3)]) / rho
        speed = u.norm(dim=0)
        index = int(speed.argmax())
        z, y, x = (int(v) for v in torch.unravel_index(torch.tensor(index), speed.shape))
        return {
            "shape": list(f.shape[1:]),
            "rho_min": float(rho.min()),
            "rho_max": float(rho.max()),
            "peak_speed": float(speed.max()),
            "peak_zyx": [z, y, x],
            "minimum_population": float(f.min()),
        }

    for name in (
        "stream3d",
        "bfl_wall_function_3d",
        "collide_cumulant_d3q19",
        "limit_nonequilibrium_for_positivity",
        "apply_equilibrium_difference_sponge",
        "non_equilibrium_far_field_bc_3d",
    ):
        original = getattr(frontend, name)

        def inner(*args: Any, _original=original, _name=name, **kwargs: Any):
            result = _original(*args, **kwargs)
            tensor = result[0] if isinstance(result, tuple) else result
            if torch.is_tensor(tensor):
                record = stats(tensor)
                record.update(stage=_name, call=counter["calls"])
                log.append(record)
            return result

        setattr(frontend, name, inner)

    original_health = frontend.inspect_population_health

    def health(populations: torch.Tensor):
        counter["calls"] += 1
        return original_health(populations)

    frontend.inspect_population_health = health
    return log


def parse_health(text: str) -> list[dict[str, Any]]:
    records = []
    for line in text.splitlines():
        if not line.startswith("nested health "):
            continue
        record = json.loads(line[len("nested health ") :])
        levels = record.get("levels") or []
        interfaces = record.get("interfaces") or []
        records.append(
            {
                "step": record.get("step"),
                "levels": [
                    {
                        "minimum_population": level.get("minimum_population"),
                        "maximum_speed": level.get("maximum_speed"),
                        "minimum_density": level.get("minimum_density"),
                        "maximum_density": level.get("maximum_density"),
                        "finite": level.get("finite"),
                    }
                    for level in levels
                ],
                "interfaces": [
                    {
                        "raw_mass_mismatch": interface.get("raw_mass_mismatch"),
                        "raw_momentum_mismatch_norm": interface.get("raw_momentum_mismatch_norm"),
                        "maximum_applied_correction_fraction": interface.get(
                            "maximum_applied_correction_fraction"
                        ),
                    }
                    for interface in interfaces
                ],
                "finest_peak_speed_context": record.get("finest_peak_speed_context"),
                "collision_tau_by_level": record.get("collision_tau_by_level"),
            }
        )
    return records


def run_case(args: argparse.Namespace) -> dict[str, Any]:
    overrides = json.loads(args.set)
    wall_mode = args.wall_mode
    if args.preset is not None:
        preset_overrides, preset_wall_mode = PRESETS[args.preset]
        overrides = {**preset_overrides, **overrides}
        wall_mode = preset_wall_mode
    argv = apply_overrides(BASE_ARGV, overrides)
    parsed = frontend.parser().parse_args(argv)
    if wall_mode != "frontend":
        patch_wall_mode(wall_mode)
    stage_log = install_stage_probe() if args.instrument else []
    buffer = io.StringIO()
    started = time.perf_counter()
    status = "completed"
    failure_message = None
    with contextlib.redirect_stdout(buffer):
        try:
            frontend.run(parsed)
        except Exception as exc:  # noqa: BLE001 - the failure mode is the subject
            status = type(exc).__name__
            failure_message = str(exc)[:240]
    wall_s = time.perf_counter() - started
    text = buffer.getvalue()
    health = parse_health(text)
    failure_step = None
    if health and status != "completed":
        failure_step = health[-1]["step"]
    return {
        "label": args.label,
        "status": status,
        "failure_message": failure_message,
        "failure_step": failure_step,
        "root_steps_completed": len(health),
        "wall_mode": wall_mode,
        "overrides": overrides,
        "argv": argv,
        "wall_s": wall_s,
        "health": health,
        "stage_log": stage_log,
    }


CASES: list[tuple[str, dict[str, Any], str]] = [
    ("base", {"steps": 6}, "frontend"),
    ("float64_storage", {"steps": 6, "population_storage_dtype": "float64"}, "frontend"),
    ("wall_ramp_3000", {"steps": 6, "ramp_steps": 3000}, "frontend"),
    ("lattice_speed_0p03", {"steps": 6, "lattice_speed": 0.03,
                             "resolved_reynolds": 16666.666666666668,
                             "resolved_reynolds_start": 16666.666666666668}, "frontend"),
    ("reynolds_3000", {"steps": 6, "resolved_reynolds": 3000,
                       "resolved_reynolds_start": 3000}, "frontend"),
    ("no_deep_level", {"steps": 6, "deep_wall_margin": 0, "deep_wake_cells": 0}, "frontend"),
    ("deep_block_wide", {"steps": 6, "deep_wall_margin": 6, "deep_wake_cells": 14}, "frontend"),
    ("wall_stress_on", {"steps": 6, "disable_wall_stress": None}, "frontend"),
    ("natural_kbc", {"steps": 6, "collision_model": "natural_kbc"}, "frontend"),
    ("ghost_injection", {"steps": 6, "ghost_interpolation": "injection"}, "frontend"),
    ("smagorinsky_cs_0p05", {"steps": 6, "cs_smag": 0.05}, "frontend"),
    ("stationary_wall_mode", {"steps": 10}, "stationary"),
    ("stationary_wall_mode_stress_on", {"steps": 10, "disable_wall_stress": None}, "stationary"),
]


PRESETS: dict[str, tuple[dict[str, Any], str]] = {
    "l60_three_pop_stationary": (
        {
            "steps": 20,
            "nx": 300,
            "ny": 60,
            "nz": 60,
            "hull-length": 60,
            "deep_wall_margin": 0,
            "deep_wake_cells": 0,
            "resolved_reynolds": 100000.0,
            "resolved_reynolds_start": 100000.0,
        },
        "stationary",
    ),
    "l60_three_pop_frontend": (
        {
            "steps": 20,
            "nx": 300,
            "ny": 60,
            "nz": 60,
            "hull-length": 60,
            "deep_wall_margin": 0,
            "deep_wake_cells": 0,
            "resolved_reynolds": 100000.0,
            "resolved_reynolds_start": 100000.0,
        },
        "frontend",
    ),
    "l20_four_pop_stationary_60": ({"steps": 60}, "stationary"),
}


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--label", default="base")
    result.add_argument("--preset", choices=sorted(PRESETS), help="named override set")
    result.add_argument("--set", default="{}", help="JSON object of frontend overrides")
    result.add_argument("--wall-mode", choices=("frontend", "stationary"), default="frontend")
    result.add_argument("--instrument", action="store_true")
    result.add_argument("--table", action="store_true", help="run the predefined case table")
    result.add_argument("--only", default="", help="comma separated case names for --table")
    result.add_argument("--output", type=Path)
    return result


def main() -> None:
    args = parser().parse_args()
    if not args.table:
        payload = run_case(args)
        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        summary = {key: value for key, value in payload.items() if key not in {"health", "stage_log", "argv"}}
        print(json.dumps(summary, ensure_ascii=False))
        return
    selected = [case for case in CASES if not args.only or case[0] in args.only.split(",")]
    rows = []
    for name, overrides, wall_mode in selected:
        case_args = parser().parse_args(
            ["--label", name, "--set", json.dumps(overrides), "--wall-mode", wall_mode]
        )
        payload = run_case(case_args)
        payload.pop("argv", None)
        rows.append(payload)
        print(
            f"{name:<32} status={payload['status']:<18} "
            f"fail_step={payload['failure_step']} root_steps={payload['root_steps_completed']} "
            f"wall_s={payload['wall_s']:.1f}",
            flush=True,
        )
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps({"cases": rows}, ensure_ascii=False, indent=2), encoding="utf-8")



if __name__ == "__main__":
    main()
