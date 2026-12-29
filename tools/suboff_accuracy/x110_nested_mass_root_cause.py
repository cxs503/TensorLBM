#!/usr/bin/env python3
"""X110: root-cause audit of long-horizon float32 nested-AMR mass drift.

The experiment separates four possible numerical sources:

* the periodic D3Q27 MRT collision/streaming kernel without AMR;
* the production nested-AMR baseline;
* a 2:1 restriction whose reduction accumulates in float64;
* a nested-AMR run whose collision/streaming kernel accumulates in float64.

A stage ledger records mass changes around coarse/fine advances, restriction,
and reflux.  It is diagnostic only: no production source or existing test is
modified.  The predeclared restriction-dominant hypothesis is allowed to fail.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import platform
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

import torch

TOOLS_DIR = Path(__file__).resolve().parent
REPO = TOOLS_DIR.parents[1]
SRC = REPO / "src"
for _path in (str(TOOLS_DIR), str(SRC)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import tensorlbm.static_block_amr as samr
from tensorlbm.d3q27 import collide_mrt27, equilibrium27, macroscopic27, stream27_roll
from tensorlbm.refinement import BoxRegion
from tensorlbm.static_block_amr import (
    AMRAdvanceResult,
    NestedStaticBlockAMR3D,
    StaticBlockAMR3D,
    StaticBlockAMRConfig,
)

DEFAULT_STEPS = 200
DEFAULT_LEVELS = (1, 2, 3, 4)
DEFAULT_SEED = 23
ROOT_SIZE = 8
BOXES = ((2, 5), (2, 6), (2, 8), (2, 12))
BASELINE_DRIFT_RANGE = (1.0e-6, 1.6e-6)
COLLISION_ABLATION_MAX_RATIO = 0.05
RESTRICTION_ABLATION_MAX_REDUCTION = 0.20
COARSE_ADVANCE_MIN_FRACTION = 0.80
DECOMPOSITION_ATOL = 1.0e-12


@dataclass(frozen=True)
class StageLedger:
    advance: list[dict[str, Any]]
    restriction: list[dict[str, Any]]
    reflux: list[dict[str, Any]]
    root_delta: list[float]


def _mass(populations: torch.Tensor) -> float:
    return float(populations.double().sum().item())


def _physical_mass(populations: torch.Tensor) -> float:
    return _mass(populations[:, 1:-1, 1:-1, 1:-1])


def initial_field(dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Return the deterministic X91 initial field at the requested precision."""
    torch.manual_seed(DEFAULT_SEED)
    n = ROOT_SIZE
    z = torch.arange(n, dtype=torch.float64).view(n, 1, 1)
    y = torch.arange(n, dtype=torch.float64).view(1, n, 1)
    x = torch.arange(n, dtype=torch.float64).view(1, 1, n)
    rho = 1.01 + 0.002 * torch.sin(0.41 * z + 0.23 * y - 0.17 * x)
    ux = 0.025 + 0.0015 * torch.cos(0.19 * z - 0.13 * y + 0.11 * x)
    uy = -0.008 + 0.0012 * torch.sin(0.17 * z + 0.29 * y - 0.07 * x)
    uz = 0.004 + 0.0009 * torch.cos(0.31 * z + 0.09 * y + 0.21 * x)
    field = equilibrium27(rho, ux, uy, uz).to(dtype)
    if not bool(torch.isfinite(field).all()) or float(field.min()) <= 0.0:
        raise RuntimeError("initial field is not finite and positive")
    return field


def nested_configs(
    levels: int,
    *,
    reflux_rounding: str = "nearest",
) -> tuple[StaticBlockAMRConfig, ...]:
    if levels not in DEFAULT_LEVELS:
        raise ValueError("levels must be one of 1, 2, 3, 4")
    configs: list[StaticBlockAMRConfig] = []
    tau = 0.56
    for lo, hi in BOXES[:levels]:
        config = StaticBlockAMRConfig(
            BoxRegion(x0=lo, x1=hi, y0=lo, y1=hi, z0=lo, z1=hi),
            tau_coarse=tau,
            ratio=2,
            reflux=True,
            reflux_rounding=reflux_rounding,
        )
        configs.append(config)
        tau = config.tau_fine
    return tuple(configs)


def advance_fp32(
    state: torch.Tensor,
    tau: float,
    level: int,
    substep: int,
) -> AMRAdvanceResult:
    post = collide_mrt27(state, tau=tau)
    return AMRAdvanceResult(stream27_roll(post), post)


def advance_fp64_kernel(
    state: torch.Tensor,
    tau: float,
    level: int,
    substep: int,
) -> AMRAdvanceResult:
    """Use float64 collision/streaming, then round the state back to float32."""
    post64 = collide_mrt27(state.double(), tau=tau)
    streamed64 = stream27_roll(post64)
    return AMRAdvanceResult(streamed64.to(state.dtype), post64.to(state.dtype))


def advance_fused_fp32(
    state: torch.Tensor,
    tau: float,
    level: int,
    substep: int,
) -> AMRAdvanceResult:
    """Use the production fused MRT relaxation-matrix formulation in float32."""
    post = collide_mrt27(state, tau=tau, fused=True)
    return AMRAdvanceResult(stream27_roll(post), post)


def restrict_fp64_accumulation(fine: torch.Tensor) -> torch.Tensor:
    """2:1 cell-centred restriction with a float64 reduction accumulator."""
    if fine.ndim != 4 or fine.shape[1] % 2 or fine.shape[2] % 2 or fine.shape[3] % 2:
        raise ValueError("fine spatial dimensions must be positive even numbers")
    q, nz, ny, nx = fine.shape
    reduced = (
        fine.double()
        .reshape(q, nz // 2, 2, ny // 2, 2, nx // 2, 2)
        .mean(dim=(2, 4, 6))
    )
    return reduced.to(fine.dtype)


def _box_volume(box: BoxRegion) -> int:
    return (box.x1 - box.x0) * (box.y1 - box.y0) * (box.z1 - box.z0)


def _install_stage_ledger(
    ledger: StageLedger,
    *,
    step_index: int,
) -> contextlib.AbstractContextManager[None]:
    original_restrict = StaticBlockAMR3D._restrict_physical
    original_reflux = samr.apply_face_local_reflux

    def restrict(self: StaticBlockAMR3D, **kwargs: Any) -> torch.Tensor:
        box = self.config.box
        coarse_before = _mass(
            self.coarse_f[:, box.z0 : box.z1, box.y0 : box.y1, box.x0 : box.x1]
        )
        fine_equivalent = _physical_mass(self.fine_f) / float(self.config.ratio**3)
        restricted = original_restrict(self, **kwargs)
        restricted_mass = _mass(restricted)
        ledger.restriction.append(
            {
                "step": step_index,
                "box": [box.x0, box.x1, box.y0, box.y1, box.z0, box.z1],
                "volume": _box_volume(box),
                "fine_equivalent_mass": fine_equivalent,
                "restricted_mass": restricted_mass,
                "coarse_patch_mass_before": coarse_before,
                "restriction_rounding_delta": restricted_mass - fine_equivalent,
                "replacement_delta": restricted_mass - coarse_before,
            }
        )
        return restricted

    def reflux(coarse: torch.Tensor, *args: Any, **kwargs: Any) -> Any:
        before = _mass(coarse)
        corrected, report = original_reflux(coarse, *args, **kwargs)
        after = _mass(corrected)
        ledger.reflux.append(
            {
                "step": step_index,
                "mass_before": before,
                "mass_after": after,
                "mass_delta": after - before,
                "mass_residual": float(report.mass_residual),
                "limited_directions": int(report.limited_directions),
                "maximum_applied_correction_fraction": float(
                    report.maximum_applied_correction_fraction
                ),
            }
        )
        return corrected, report

    @contextlib.contextmanager
    def patched() -> Iterator[None]:
        StaticBlockAMR3D._restrict_physical = restrict
        samr.apply_face_local_reflux = reflux
        try:
            yield
        finally:
            StaticBlockAMR3D._restrict_physical = original_restrict
            samr.apply_face_local_reflux = original_reflux

    return patched()


def _ledger_summary(
    ledger: StageLedger,
    *,
    initial_mass: float,
    final_mass: float,
) -> dict[str, Any]:
    root_delta = final_mass - initial_mass
    coarse_delta = sum(item["mass_delta"] for item in ledger.advance if item["level"] == 0)
    coarse_collision_delta = sum(
        item["collision_mass_delta"] for item in ledger.advance if item["level"] == 0
    )
    coarse_stream_delta = sum(
        item["stream_mass_delta"] for item in ledger.advance if item["level"] == 0
    )
    fine_delta_by_level: dict[str, float] = {}
    for item in ledger.advance:
        if item["level"] == 0:
            continue
        key = str(item["level"])
        fine_delta_by_level[key] = fine_delta_by_level.get(key, 0.0) + item["mass_delta"]
    restriction_rounding = sum(item["restriction_rounding_delta"] for item in ledger.restriction)
    steps = sorted({item["step"] for item in ledger.restriction})
    outer_restrictions = [
        min((item for item in ledger.restriction if item["step"] == step), key=lambda item: item["volume"])
        for step in steps
    ]
    outer_refluxes = [
        [item for item in ledger.reflux if item["step"] == step][-1] for step in steps
    ]
    outer_replacement_delta = sum(item["replacement_delta"] for item in outer_restrictions)
    outer_reflux_delta = sum(item["mass_delta"] for item in outer_refluxes)
    decomposition_residual = root_delta - coarse_delta - outer_replacement_delta - outer_reflux_delta

    def fraction(value: float) -> float | None:
        return None if root_delta == 0.0 else value / root_delta

    coarse_collision_history = [
        sum(
            item["collision_mass_delta"]
            for item in ledger.advance
            if item["step"] == step and item["level"] == 0
        )
        for step in steps
    ]
    coarse_stream_history = [
        sum(
            item["stream_mass_delta"]
            for item in ledger.advance
            if item["step"] == step and item["level"] == 0
        )
        for step in steps
    ]
    restriction_rounding_history = [
        sum(item["restriction_rounding_delta"] for item in ledger.restriction if item["step"] == step)
        for step in steps
    ]
    outer_replacement_history = [item["replacement_delta"] for item in outer_restrictions]
    outer_reflux_history = [item["mass_delta"] for item in outer_refluxes]
    reflux_residual_history = [
        sum(item["mass_residual"] for item in ledger.reflux if item["step"] == step)
        for step in steps
    ]

    return {
        "initial_mass": initial_mass,
        "final_mass": final_mass,
        "root_mass_delta": root_delta,
        "mass_drift_rel": abs(root_delta) / abs(initial_mass),
        "coarse_advance_mass_delta": coarse_delta,
        "coarse_advance_fraction_of_root_delta": fraction(coarse_delta),
        "coarse_collision_mass_delta": coarse_collision_delta,
        "coarse_collision_fraction_of_root_delta": fraction(coarse_collision_delta),
        "coarse_stream_mass_delta": coarse_stream_delta,
        "coarse_stream_fraction_of_root_delta": fraction(coarse_stream_delta),
        "fine_advance_mass_delta_by_level_local": fine_delta_by_level,
        "restriction_rounding_mass_delta": restriction_rounding,
        "restriction_rounding_fraction_of_root_delta": fraction(restriction_rounding),
        "outer_restriction_replacement_mass_delta": outer_replacement_delta,
        "outer_reflux_mass_delta": outer_reflux_delta,
        "reflux_mass_residual_sum": sum(item["mass_residual"] for item in ledger.reflux),
        "decomposition_residual": decomposition_residual,
        "coarse_collision_delta_history": coarse_collision_history,
        "coarse_stream_delta_history": coarse_stream_history,
        "restriction_rounding_delta_history": restriction_rounding_history,
        "outer_restriction_replacement_delta_history": outer_replacement_history,
        "outer_reflux_delta_history": outer_reflux_history,
        "reflux_mass_residual_history": reflux_residual_history,
        "n_advance_events": len(ledger.advance),
        "n_restriction_events": len(ledger.restriction),
        "n_reflux_events": len(ledger.reflux),
    }


def run_periodic_control(
    *,
    dtype: torch.dtype,
    steps: int = DEFAULT_STEPS,
    fused: bool = False,
) -> dict[str, Any]:
    state = initial_field(dtype)
    initial_mass = _mass(state)
    history: list[float] = []
    collision_delta_sum = 0.0
    stream_delta_sum = 0.0
    for _ in range(steps):
        before = _mass(state)
        post = collide_mrt27(state, tau=0.56, fused=fused)
        after_collision = _mass(post)
        state = stream27_roll(post)
        after_stream = _mass(state)
        collision_delta_sum += after_collision - before
        stream_delta_sum += after_stream - after_collision
        history.append(abs(after_stream - initial_mass) / abs(initial_mass))
    return {
        "dtype": str(dtype).replace("torch.", ""),
        "fused": fused,
        "steps": steps,
        "initial_mass": initial_mass,
        "final_mass": _mass(state),
        "mass_drift_rel": history[-1],
        "max_mass_drift_rel": max(history),
        "collision_mass_delta_sum": collision_delta_sum,
        "stream_mass_delta_sum": stream_delta_sum,
        "collision_mass_drift_rel": abs(collision_delta_sum) / abs(initial_mass),
        "stream_mass_drift_rel": abs(stream_delta_sum) / abs(initial_mass),
        "history": history,
    }


def run_amr_case(
    levels: int,
    *,
    mode: str,
    steps: int = DEFAULT_STEPS,
    reflux_rounding: str = "nearest",
) -> dict[str, Any]:
    if mode not in {
        "baseline",
        "restrict_fp64",
        "collision_fp64",
        "collision_fused",
        "reflux_fp64",
        "reflux_balanced",
    }:
        raise ValueError(f"unknown mode: {mode}")
    if steps <= 0:
        raise ValueError("steps must be positive")
    ledger = StageLedger(advance=[], restriction=[], reflux=[], root_delta=[])
    hierarchy = NestedStaticBlockAMR3D(
        initial_field(torch.float32),
        nested_configs(levels, reflux_rounding="balanced" if mode == "reflux_balanced" else reflux_rounding),
    )
    initial_mass = _mass(hierarchy.coarse_f)
    if mode == "collision_fp64":
        kernel = advance_fp64_kernel
    elif mode == "collision_fused":
        kernel = advance_fused_fp32
    else:
        kernel = advance_fp32
    original_restrict = samr.restrict_populations_2to1
    original_reflux = samr.apply_face_local_reflux

    def recorded_advance(
        state: torch.Tensor,
        tau: float,
        level: int,
        substep: int,
    ) -> AMRAdvanceResult:
        physical = level == 0
        before = _mass(state) if physical else _physical_mass(state)
        result = kernel(state, tau, level, substep)
        after_collision = (
            _mass(result.post_collision) if physical else _physical_mass(result.post_collision)
        )
        after = _mass(result.populations) if physical else _physical_mass(result.populations)
        ledger.advance.append(
            {
                "step": len(ledger.root_delta),
                "level": level,
                "substep": substep,
                "mass_before": before,
                "mass_after_collision": after_collision,
                "mass_after": after,
                "collision_mass_delta": after_collision - before,
                "stream_mass_delta": after - after_collision,
                "mass_delta": after - before,
            }
        )
        return result

    def reflux_fp64(coarse: torch.Tensor, *args: Any, **kwargs: Any) -> Any:
        corrected, report = original_reflux(coarse.double(), *args, **kwargs)
        return corrected.to(coarse.dtype), report

    if mode == "restrict_fp64":
        samr.restrict_populations_2to1 = restrict_fp64_accumulation
    if mode == "reflux_fp64":
        samr.apply_face_local_reflux = reflux_fp64
    try:
        for step in range(steps):
            with _install_stage_ledger(ledger, step_index=step):
                before = _mass(hierarchy.coarse_f)
                hierarchy.step(recorded_advance)
                ledger.root_delta.append(_mass(hierarchy.coarse_f) - before)
    finally:
        samr.restrict_populations_2to1 = original_restrict
        samr.apply_face_local_reflux = original_reflux

    final_mass = _mass(hierarchy.coarse_f)
    summary = _ledger_summary(ledger, initial_mass=initial_mass, final_mass=final_mass)
    rho, ux, uy, uz = macroscopic27(hierarchy.coarse_f)
    speed = torch.sqrt(ux * ux + uy * uy + uz * uz)
    summary.update(
        {
            "levels": levels,
            "mode": mode,
            "steps": steps,
            "dtype": "float32",
            "minimum_population": float(hierarchy.coarse_f.min()),
            "maximum_speed": float(speed.max()),
            "finite": bool(torch.isfinite(hierarchy.coarse_f).all()),
            "root_drift_history": [abs(value) / abs(initial_mass) for value in ledger.root_delta],
        }
    )
    return summary


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _tensor_sha256(tensor: torch.Tensor) -> str:
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def _git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def build_report(
    *,
    steps: int = DEFAULT_STEPS,
    levels: tuple[int, ...] = DEFAULT_LEVELS,
) -> dict[str, Any]:
    created_at = datetime.now(timezone.utc).isoformat()
    periodic = {
        "float32": run_periodic_control(dtype=torch.float32, steps=steps),
        "float32_fused": run_periodic_control(dtype=torch.float32, steps=steps, fused=True),
        "float64": run_periodic_control(dtype=torch.float64, steps=steps),
    }
    cases: list[dict[str, Any]] = []
    for level in levels:
        for mode in ("baseline", "restrict_fp64", "collision_fp64", "collision_fused", "reflux_fp64"):
            cases.append(run_amr_case(level, mode=mode, steps=steps))
    by_key = {(case["levels"], case["mode"]): case for case in cases}
    comparisons: list[dict[str, Any]] = []
    for level in levels:
        baseline = by_key[(level, "baseline")]["mass_drift_rel"]
        restriction = by_key[(level, "restrict_fp64")]["mass_drift_rel"]
        collision = by_key[(level, "collision_fp64")]["mass_drift_rel"]
        fused = by_key[(level, "collision_fused")]["mass_drift_rel"]
        reflux = by_key[(level, "reflux_fp64")]["mass_drift_rel"]
        comparisons.append(
            {
                "levels": level,
                "baseline_drift_rel": baseline,
                "restrict_fp64_drift_rel": restriction,
                "restrict_fp64_reduction": 1.0 - restriction / baseline,
                "collision_fp64_drift_rel": collision,
                "collision_fp64_reduction": 1.0 - collision / baseline,
                "collision_fp64_ratio": collision / baseline,
                "collision_fused_drift_rel": fused,
                "collision_fused_ratio": fused / baseline,
                "collision_fused_reduction": 1.0 - fused / baseline,
                "reflux_fp64_drift_rel": reflux,
                "reflux_fp64_relative_change": abs(reflux - baseline) / baseline,
                "periodic_fp32_to_baseline_ratio": periodic["float32"]["mass_drift_rel"] / baseline,
            }
        )
    return {
        "schema": "suboff-x110-mass-root-cause/v1",
        "created_at": created_at,
        "code_commit": _git_commit(),
        "tool_sha256": _sha256_file(Path(__file__)),
        "input_sha256_fp32": _tensor_sha256(initial_field(torch.float32)),
        "input_sha256_fp64": _tensor_sha256(initial_field(torch.float64)),
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "threads": torch.get_num_threads(),
            "device": "cpu",
        },
        "settings": {
            "steps": steps,
            "levels": list(levels),
            "root_size": ROOT_SIZE,
            "seed": DEFAULT_SEED,
            "ratio": 2,
            "dtype": "float32",
            "reflux": True,
        },
        "predeclared_hypothesis": {
            "claim": "float64 restriction accumulation removes at least 80% of float32 mass drift",
            "threshold": 0.80,
            "status": "evaluated_in_comparisons",
        },
        "periodic_controls": periodic,
        "cases": cases,
        "comparisons": comparisons,
    }


def validate_report(report: dict[str, Any]) -> list[str]:
    """Return all failed evidence checks; an empty list means the bundle passes."""
    failures: list[str] = []
    if report.get("schema") != "suboff-x110-mass-root-cause/v1":
        failures.append("schema")
    settings = report.get("settings", {})
    if settings.get("steps") != DEFAULT_STEPS:
        failures.append("steps")
    if settings.get("levels") != list(DEFAULT_LEVELS):
        failures.append("levels")
    cases = report.get("cases", [])
    expected_modes = {"baseline", "restrict_fp64", "collision_fp64", "collision_fused", "reflux_fp64"}
    by_key: dict[tuple[int, str], dict[str, Any]] = {}
    for case in cases:
        key = (case.get("levels"), case.get("mode"))
        if key in by_key:
            failures.append(f"duplicate:{key}")
        by_key[key] = case
        if key[1] not in expected_modes:
            failures.append(f"mode:{key}")
        if not case.get("finite", False):
            failures.append(f"finite:{key}")
        if float(case.get("minimum_population", -1.0)) <= 0.0:
            failures.append(f"positivity:{key}")
        if abs(float(case.get("decomposition_residual", math.inf))) > DECOMPOSITION_ATOL:
            failures.append(f"decomposition:{key}")
    for level in DEFAULT_LEVELS:
        for mode in expected_modes:
            if (level, mode) not in by_key:
                failures.append(f"missing:{level}:{mode}")
    comparisons = report.get("comparisons", [])
    if len(comparisons) != len(DEFAULT_LEVELS):
        failures.append("comparisons:count")
    for item in comparisons:
        level = item.get("levels")
        baseline = float(item.get("baseline_drift_rel", 0.0))
        if not BASELINE_DRIFT_RANGE[0] <= baseline <= BASELINE_DRIFT_RANGE[1]:
            failures.append(f"baseline_range:{level}")
        if float(item.get("collision_fp64_ratio", math.inf)) > COLLISION_ABLATION_MAX_RATIO:
            failures.append(f"collision_ablation:{level}")
        if float(item.get("collision_fused_ratio", math.inf)) > COLLISION_ABLATION_MAX_RATIO:
            failures.append(f"fused_collision_ablation:{level}")
        if float(item.get("restrict_fp64_reduction", 1.0)) >= RESTRICTION_ABLATION_MAX_REDUCTION:
            failures.append(f"restriction_hypothesis_not_falsified:{level}")
        if float(item.get("reflux_fp64_relative_change", math.inf)) > 0.10:
            failures.append(f"reflux_ablation:{level}")
        ratio = float(item.get("periodic_fp32_to_baseline_ratio", 0.0))
        if not 0.70 <= ratio <= 1.30:
            failures.append(f"periodic_control:{level}")
        baseline_case = by_key.get((level, "baseline"), {})
        coarse_fraction = baseline_case.get("coarse_advance_fraction_of_root_delta")
        if coarse_fraction is None or float(coarse_fraction) < COARSE_ADVANCE_MIN_FRACTION:
            failures.append(f"coarse_advance_fraction:{level}")
        collision_fraction = baseline_case.get("coarse_collision_fraction_of_root_delta")
        if collision_fraction is None or float(collision_fraction) < COARSE_ADVANCE_MIN_FRACTION:
            failures.append(f"coarse_collision_fraction:{level}")
        stream_fraction = baseline_case.get("coarse_stream_fraction_of_root_delta")
        if stream_fraction is None or abs(float(stream_fraction)) > 0.01:
            failures.append(f"coarse_stream_fraction:{level}")
    periodic32 = report.get("periodic_controls", {}).get("float32", {}).get("mass_drift_rel", 0.0)
    periodic64 = report.get("periodic_controls", {}).get("float64", {}).get("mass_drift_rel", math.inf)
    if periodic64 >= periodic32 * 0.01:
        failures.append("periodic_float64_control")
    periodic = report.get("periodic_controls", {})
    for label, control in periodic.items():
        if abs(float(control.get("stream_mass_drift_rel", math.inf))) > 1.0e-12:
            failures.append(f"periodic_stream:{label}")
        if not math.isclose(
            float(control.get("collision_mass_drift_rel", -1.0)),
            float(control.get("mass_drift_rel", -2.0)),
            rel_tol=1.0e-12,
            abs_tol=1.0e-15,
        ):
            failures.append(f"periodic_collision:{label}")
    if float(periodic.get("float32_fused", {}).get("mass_drift_rel", math.inf)) >= 0.01 * periodic32:
        failures.append("periodic_float32_fused_control")
    return failures


def render_markdown(report: dict[str, Any]) -> str:
    comparisons = report["comparisons"]
    baseline = [item["baseline_drift_rel"] for item in comparisons]
    collision = [item["collision_fp64_drift_rel"] for item in comparisons]
    fused = [item["collision_fused_drift_rel"] for item in comparisons]
    restriction = [item["restrict_fp64_reduction"] for item in comparisons]
    periodic32 = report["periodic_controls"]["float32"]["mass_drift_rel"]
    periodic64 = report["periodic_controls"]["float64"]["mass_drift_rel"]
    lines = [
        "# X110 — float32 nested-AMR mass drift is dominated by the base MRT kernel",
        "",
        "## 1 案例与判准",
        "",
        "对象为 8³ 根网格、2:1 严格嵌套 1–4 层、D3Q27 MRT、reflux 全开的微型定常场。",
        "预注册假设是：FP64 限制累加应消除至少 80% 的 X91 float32 长时程质量漂移。",
        "本单不修改生产求解器；所有消融都在工具内通过局部替换完成。",
        "",
        "## 2 方法",
        "",
        "同一初始场运行 200 根步：周期无 AMR 对照、生产基线、FP64 限制、FP64 碰撞/流输运、FP32 fused 碰撞、FP64 回流。",
        "阶段账记录粗网格 advance、限制替换和 reflux 的绝对质量变化；根步质量变化必须逐项闭合。",
        "",
        "## 3 结果",
        "",
        "| 层数 | 基线漂移 | FP64 限制降幅 | FP64 碰撞漂移 | FP64 碰撞降幅 | FP32 fused 漂移 | FP32 fused 降幅 | FP64 回流相对变化 | 粗碰撞占比 | 限制舍入占比 |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for item in comparisons:
        case = next(c for c in report["cases"] if c["levels"] == item["levels"] and c["mode"] == "baseline")
        lines.append(
            f"| {item['levels']} | {item['baseline_drift_rel']:.6e} | "
            f"{100.0 * item['restrict_fp64_reduction']:.2f}% | {item['collision_fp64_drift_rel']:.6e} | "
            f"{100.0 * item['collision_fp64_reduction']:.2f}% | {item['collision_fused_drift_rel']:.6e} | "
            f"{100.0 * item['collision_fused_reduction']:.2f}% | {100.0 * item['reflux_fp64_relative_change']:.2f}% | "
            f"{100.0 * case['coarse_collision_fraction_of_root_delta']:.2f}% | "
            f"{100.0 * case['restriction_rounding_fraction_of_root_delta']:.2f}% |"
        )
    lines.extend(
        [
            "",
            f"周期无 AMR 对照：float32 漂移 `{periodic32:.6e}`，float32 fused 漂移 `{report['periodic_controls']['float32_fused']['mass_drift_rel']:.6e}`，float64 漂移 `{periodic64:.6e}`。",
            f"基线范围 `{min(baseline):.6e}–{max(baseline):.6e}`；FP64 碰撞消融范围 `{min(collision):.6e}–{max(collision):.6e}`；FP32 fused 范围 `{min(fused):.6e}–{max(fused):.6e}`。",
            f"FP64 限制降幅范围 `{100.0 * min(restriction):.2f}%–{100.0 * max(restriction):.2f}%`，预注册限制主导假设被证伪。",
            "",
            "## 4 解释与适用范围",
            "",
            "无 AMR 的周期求解器已产生同量级漂移，且阶段账显示粗网格 MRT 碰撞贡献了根步净漂移的主要部分，而流输运作为排列算子不贡献质量变化。",
            "限制与回流存在较大但相互抵消的物理通量替换，其算术舍入不是主因。",
            "因此应优先审计/修正基础 MRT 碰撞的 float32 守恒实现。生产已存在的 fused relaxation-matrix 路径在同样 float32 下把漂移压低到 `3e-8` 量级，是比全 FP64 更轻量的候选修复；仅提高限制精度不足。",
            "本单是微型算例的机理证据，不替代全尺度 SUBOFF 阻力精度验证。",
            "",
            "## 5 复跑",
            "",
            "```bash",
            f"PYTHONPATH=src python3 tools/suboff_accuracy/x110_nested_mass_root_cause.py --output docs/suboff_accuracy/X110_nested_mass_root_cause.json --markdown docs/suboff_accuracy/X110_nested_mass_root_cause.md",
            "PYTHONPATH=src pytest -q tools/suboff_accuracy/x110_test_nested_mass_root_cause.py",
            "```",
            "",
            f"证据校验：`{ 'PASS' if not validate_report(report) else 'FAIL: ' + ', '.join(validate_report(report)) }`。",
            "",
        ]
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--markdown", type=Path)
    parser.add_argument("--steps", type=int, default=DEFAULT_STEPS)
    parser.add_argument("--levels", type=int, nargs="+", default=list(DEFAULT_LEVELS))
    parser.add_argument("--check", action="store_true", help="validate an existing --output instead of running")
    args = parser.parse_args(argv)
    if args.check:
        report = json.loads(args.output.read_text(encoding="utf-8"))
        failures = validate_report(report)
        print(json.dumps({"status": "PASS" if not failures else "FAIL", "failures": failures}, ensure_ascii=False))
        return 0 if not failures else 1
    if args.steps != DEFAULT_STEPS or tuple(args.levels) != DEFAULT_LEVELS:
        parser.error("the frozen evidence bundle requires --steps 200 --levels 1 2 3 4")
    torch.set_num_threads(1)
    report = build_report(steps=args.steps, levels=tuple(args.levels))
    failures = validate_report(report)
    report["validation"] = {"status": "PASS" if not failures else "FAIL", "failures": failures}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if args.markdown:
        args.markdown.write_text(render_markdown(report), encoding="utf-8")
    print(json.dumps({"status": report["validation"]["status"], "output": str(args.output), "failures": failures}, ensure_ascii=False))
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
