"""End-to-end global conservation audit for the nested static AMR runtime.

The audit advances the real D3Q27 collide/stream/restrict/reflux path on a
small periodic, nonuniform field.  It independently recomputes mass and the
three momentum components from the canonical coarse representation after
every root step.  No SUBOFF force coefficient is produced.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import sys
from pathlib import Path
from typing import Any

import torch

from tensorlbm.d3q27 import C, collide_mrt27, equilibrium27, stream27_roll
from tensorlbm.refinement import BoxRegion
from tensorlbm.static_block_amr import (
    AMRAdvanceResult,
    NestedStaticBlockAMR3D,
    StaticBlockAMRConfig,
)

SCHEMA = "x84.nested_amr_global_conservation.v1"
DEFAULT_STEPS = 20
DEFAULT_ROOT_SIZE = 8
DEFAULT_TAU = 0.56
THRESHOLDS = {"float64": 1.0e-10, "float32": 1.0e-5}


def _configs(levels: int) -> tuple[StaticBlockAMRConfig, ...]:
    """Build strictly nested boxes whose finest allocation is 22^3."""

    if isinstance(levels, bool) or levels not in (1, 2, 3, 4):
        raise ValueError("levels must be one of 1, 2, 3, 4")
    boxes = (
        (2, 5),
        (2, 6),
        (2, 8),
        (2, 12),
    )
    configs: list[StaticBlockAMRConfig] = []
    tau = DEFAULT_TAU
    for lower, upper in boxes[:levels]:
        config = StaticBlockAMRConfig(
            BoxRegion(x0=lower, x1=upper, y0=lower, y1=upper, z0=lower, z1=upper),
            tau_coarse=tau,
            ratio=2,
            reflux=True,
        )
        configs.append(config)
        tau = config.tau_fine
    return tuple(configs)


def _initial_field(root_size: int, dtype: torch.dtype) -> torch.Tensor:
    if root_size < 8:
        raise ValueError("root_size must be at least 8")
    z = torch.arange(root_size, dtype=torch.float64).view(root_size, 1, 1)
    y = torch.arange(root_size, dtype=torch.float64).view(1, root_size, 1)
    x = torch.arange(root_size, dtype=torch.float64).view(1, 1, root_size)
    rho = 1.01 + 0.002 * torch.sin(0.41 * z + 0.23 * y - 0.17 * x)
    ux = 0.025 + 0.0015 * torch.cos(0.19 * z - 0.13 * y + 0.11 * x)
    uy = -0.008 + 0.0012 * torch.sin(0.17 * z + 0.29 * y - 0.07 * x)
    uz = 0.004 + 0.0009 * torch.cos(0.31 * z + 0.09 * y + 0.21 * x)
    field = equilibrium27(rho, ux, uy, uz)
    if not bool(torch.isfinite(field).all()) or float(field.min()) <= 0.0:
        raise RuntimeError("initial field is not finite and positive")
    return field.to(dtype=dtype)


def _advance(
    state: torch.Tensor,
    tau: float,
    level: int,
    substep: int,
) -> AMRAdvanceResult:
    del level, substep
    post = collide_mrt27(state, tau=tau)
    return AMRAdvanceResult(stream27_roll(post), post)


def _moments(field: torch.Tensor) -> dict[str, float]:
    """Accumulate stored populations in float64 for an independent readout."""

    values = field.to(dtype=torch.float64)
    directions = C.to(dtype=torch.float64)
    mass = values.sum()
    momentum = (values.unsqueeze(1) * directions[:, :, None, None, None]).sum(dim=(0, 2, 3, 4))
    return {
        "mass": float(mass.item()),
        "px": float(momentum[0].item()),
        "py": float(momentum[1].item()),
        "pz": float(momentum[2].item()),
    }


def _relative_drift(current: dict[str, float], initial: dict[str, float]) -> dict[str, float]:
    result: dict[str, float] = {}
    for key in ("mass", "px", "py", "pz"):
        scale = abs(initial[key])
        if scale == 0.0:
            result[key] = abs(current[key] - initial[key])
        else:
            result[key] = abs(current[key] - initial[key]) / scale
    return result


def _ledger_moments(ledger: Any) -> dict[str, float]:
    residual = ledger.residual.to(dtype=torch.float64)
    directions = C.to(dtype=torch.float64)
    momentum = (residual[:, None] * directions).sum(dim=0)
    return {
        "mass": float(residual.sum().item()),
        "px": float(momentum[0].item()),
        "py": float(momentum[1].item()),
        "pz": float(momentum[2].item()),
    }


def _pearson(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) != len(ys) or len(xs) < 2:
        return None
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    dx = [x - mx for x in xs]
    dy = [y - my for y in ys]
    denom = math.sqrt(sum(v * v for v in dx) * sum(v * v for v in dy))
    if denom == 0.0:
        return None
    return sum(a * b for a, b in zip(dx, dy, strict=True)) / denom


def run_case(levels: int, dtype: torch.dtype, steps: int = DEFAULT_STEPS, root_size: int = DEFAULT_ROOT_SIZE) -> dict[str, Any]:
    if steps < 1:
        raise ValueError("steps must be positive")
    torch.set_num_threads(1)
    configs = _configs(levels)
    hierarchy = NestedStaticBlockAMR3D(_initial_field(root_size, dtype), configs)
    initial = _moments(hierarchy.coarse_f)
    per_step: list[dict[str, Any]] = []
    minimum_population = float(hierarchy.coarse_f.min().item())
    finite = bool(torch.isfinite(hierarchy.coarse_f).all())
    ledger_mass: list[float] = []
    ledger_px: list[float] = []
    ledger_py: list[float] = []
    ledger_pz: list[float] = []

    for step in range(1, steps + 1):
        ledgers = hierarchy.step(_advance)
        current = _moments(hierarchy.coarse_f)
        drift = _relative_drift(current, initial)
        residuals = [_ledger_moments(ledger) for ledger in ledgers]
        step_ledger = {
            key: max(abs(item[key]) for item in residuals)
            for key in ("mass", "px", "py", "pz")
        }
        ledger_mass.append(step_ledger["mass"])
        ledger_px.append(step_ledger["px"])
        ledger_py.append(step_ledger["py"])
        ledger_pz.append(step_ledger["pz"])
        populations = hierarchy.level_populations
        minimum_population = min(minimum_population, *(float(level.min().item()) for level in populations))
        finite = finite and all(bool(torch.isfinite(level).all()) for level in populations)
        per_step.append(
            {
                "step": step,
                "moments": current,
                "relative_drift": drift,
                "ledger_residual_max_abs": step_ledger,
                "minimum_population": min(float(level.min().item()) for level in populations),
                "finite": all(bool(torch.isfinite(level).all()) for level in populations),
            }
        )

    final = per_step[-1]["moments"]
    max_drift = {
        key: max(row["relative_drift"][key] for row in per_step)
        for key in ("mass", "px", "py", "pz")
    }
    threshold = THRESHOLDS[str(dtype).removeprefix("torch.")]
    max_global = max(max_drift.values())
    positive = minimum_population > 0.0
    passed = bool(finite and positive and max_global <= threshold)
    mass_ratio = max_drift["mass"] / max(ledger_mass) if max(ledger_mass) > 0.0 else None
    momentum_ratio = max(max_drift[key] for key in ("px", "py", "pz")) / max(
        max(ledger_px), max(ledger_py), max(ledger_pz)
    ) if max(max(ledger_px), max(ledger_py), max(ledger_pz)) > 0.0 else None
    return {
        "levels": levels,
        "dtype": str(dtype).removeprefix("torch."),
        "root_shape": [root_size, root_size, root_size],
        "allocated_shapes": [list(level.shape[1:]) for level in hierarchy.level_populations],
        "steps": steps,
        "tau_by_level": [configs[0].tau_coarse, *(config.tau_fine for config in configs)],
        "threshold": threshold,
        "initial_moments": initial,
        "final_moments": final,
        "max_relative_drift": max_drift,
        "max_relative_drift_all": max_global,
        "minimum_population": minimum_population,
        "finite": finite,
        "positive": positive,
        "pass": passed,
        "ledger_summary": {
            "mass_residual_max_abs": max(ledger_mass),
            "momentum_residual_max_abs": {
                "px": max(ledger_px),
                "py": max(ledger_py),
                "pz": max(ledger_pz),
            },
            "global_mass_drift_to_ledger_ratio": mass_ratio,
            "global_momentum_drift_to_ledger_ratio": momentum_ratio,
            "pearson_global_mass_drift_vs_ledger_mass": _pearson(
                [row["relative_drift"]["mass"] for row in per_step], ledger_mass
            ),
            "pearson_global_momentum_drift_vs_ledger_momentum": _pearson(
                [max(row["relative_drift"][key] for key in ("px", "py", "pz")) for row in per_step],
                [max(a, b, c) for a, b, c in zip(ledger_px, ledger_py, ledger_pz, strict=True)],
            ),
        },
        "per_step": per_step,
    }


def negative_control() -> dict[str, Any]:
    """A zero-mass, unit-x-momentum perturbation defeats a mass-only gate."""

    directions = C.to(dtype=torch.float64)
    perturbation = directions[:, 0] / directions[:, 0].square().sum()
    mass = float(perturbation.sum().item())
    momentum = (perturbation[:, None] * directions).sum(dim=0)
    mass_only_pass = abs(mass) <= 1.0e-12
    momentum_aware_pass = bool(
        abs(mass) <= 1.0e-12 and float(momentum.abs().max().item()) <= 1.0e-12
    )
    return {
        "perturbation": perturbation.tolist(),
        "mass": mass,
        "momentum": momentum.tolist(),
        "mass_only_pass": mass_only_pass,
        "momentum_aware_pass": momentum_aware_pass,
        "expected": {
            "mass_only_pass": True,
            "momentum_aware_pass": False,
        },
        "pass": bool(mass_only_pass and not momentum_aware_pass),
    }


def build_report(
    steps: int = DEFAULT_STEPS,
    root_size: int = DEFAULT_ROOT_SIZE,
    workers: int = 4,
) -> dict[str, Any]:
    if workers < 1:
        raise ValueError("workers must be positive")
    requests = [
        (levels, dtype, steps, root_size)
        for levels in (1, 2, 3, 4)
        for dtype in (torch.float64, torch.float32)
    ]
    if workers == 1:
        cases = [run_case(*request) for request in requests]
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as executor:
            futures = [executor.submit(run_case, *request) for request in requests]
            cases = [future.result() for future in futures]
    control = negative_control()
    return {
        "schema": SCHEMA,
        "scope": {
            "solver_run": True,
            "remote_run": False,
            "suboff_ct_claim": False,
            "stationarity": "not_applicable_no_force_history",
            "description": "Periodic micro-field global conservation only; no hull, force coefficient, or experimental comparison.",
        },
        "parameters": {
            "steps": steps,
            "root_size": root_size,
            "workers": workers,
            "refinement_ratio": 2,
            "collision": "D3Q27 MRT",
            "streaming": "periodic",
            "thresholds": THRESHOLDS,
        },
        "negative_control": control,
        "cases": cases,
        "summary": {
            "n_cases": len(cases),
            "n_pass": sum(case["pass"] for case in cases),
            "overall_pass": bool(all(case["pass"] for case in cases) and control["pass"]),
            "worst_float64_relative_drift": max(
                case["max_relative_drift_all"] for case in cases if case["dtype"] == "float64"
            ),
            "worst_float32_relative_drift": max(
                case["max_relative_drift_all"] for case in cases if case["dtype"] == "float32"
            ),
            "minimum_population": min(case["minimum_population"] for case in cases),
        },
    }


def _markdown(report: dict[str, Any]) -> str:
    lines = [
        "# X84 actual nested-AMR global conservation audit",
        "",
        "## Scope and method",
        "",
        "The production `NestedStaticBlockAMR3D` runtime advances a nonuniform periodic",
        "D3Q27 field with MRT collision, periodic streaming, fine-to-coarse restriction,",
        "and face-local reflux. Mass and all three momentum components are independently",
        "summed in float64 from the canonical coarse representation after every root step.",
        "No hull or SUBOFF force coefficient is used.",
        "",
        "## Results",
        "",
        "| levels | dtype | steps | max mass drift | max momentum drift | min population | pass |",
        "|---:|---|---:|---:|---:|---:|---|",
    ]
    for case in report["cases"]:
        drift = case["max_relative_drift"]
        lines.append(
            f"| {case['levels']} | {case['dtype']} | {case['steps']} | "
            f"{drift['mass']:.3e} | {max(drift['px'], drift['py'], drift['pz']):.3e} | "
            f"{case['minimum_population']:.3e} | {case['pass']} |"
        )
    lines.extend(
        [
            "",
            "## Reflux residual relationship",
            "",
            "Ledger residuals are the post-correction requested-minus-applied inventories.",
            "The ratio below compares the largest global relative momentum drift with the",
            "largest per-step ledger momentum residual; it is descriptive, not causal.",
            "",
            "| levels | dtype | ledger mass max | ledger momentum max | global/ledger momentum | Pearson r |",
            "|---:|---|---:|---:|---:|---:|",
        ]
    )
    for case in report["cases"]:
        ledger = case["ledger_summary"]
        momentum_residual = max(ledger["momentum_residual_max_abs"].values())
        ratio = ledger["global_momentum_drift_to_ledger_ratio"]
        correlation = ledger["pearson_global_momentum_drift_vs_ledger_momentum"]
        ratio_text = "null" if ratio is None else f"{ratio:.3e}"
        correlation_text = "null" if correlation is None else f"{correlation:.3f}"
        lines.append(
            f"| {case['levels']} | {case['dtype']} | {ledger['mass_residual_max_abs']:.3e} | "
            f"{momentum_residual:.3e} | {ratio_text} | {correlation_text} |"
        )
    summary = report["summary"]
    control = report["negative_control"]
    lines.extend(
        [
            "",
            "## Error decision",
            "",
            f"- Cases passed: **{summary['n_pass']}/{summary['n_cases']}**",
            f"- Worst float64 relative drift: **{summary['worst_float64_relative_drift']:.3e}**",
            f"- Worst float32 relative drift: **{summary['worst_float32_relative_drift']:.3e}**",
            f"- Minimum population: **{summary['minimum_population']:.3e}**",
            f"- Zero-mass/nonzero-momentum control: mass-only gate={control['mass_only_pass']}, "
            f"momentum-aware gate={control['momentum_aware_pass']}",
            f"- Overall pass: **{summary['overall_pass']}**",
            "",
            "## Limitations",
            "",
            "- This is a small periodic conservation test, not a SUBOFF accuracy or stationarity result.",
            "- Ledger residuals and global drift are reported together; their ratio is descriptive, not a causal error budget.",
            "- Independent review remains pending.",
            "",
        ]
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=DEFAULT_STEPS)
    parser.add_argument("--root-size", type=int, default=DEFAULT_ROOT_SIZE)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--markdown", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    report = build_report(steps=args.steps, root_size=args.root_size, workers=args.workers)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if args.markdown is not None:
        args.markdown.parent.mkdir(parents=True, exist_ok=True)
        args.markdown.write_text(_markdown(report), encoding="utf-8")
    if args.check:
        print(json.dumps(report["summary"], ensure_ascii=False, sort_keys=True))
    return 0 if report["summary"]["overall_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
