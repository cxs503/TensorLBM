#!/usr/bin/env python3
"""Reproducible AD/FD audit for the full SUBOFF solid geometry."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tensorlbm.autograd_path import obstacle_force
from tensorlbm.diff_voxelize import DIFF_PARAM_NAMES, DiffParams
from tensorlbm.suboff_ad import (
    SuboffAdConfig,
    SuboffAdGeometry,
    suboff_bare_hull_rollout,
    suboff_drag_loss,
)
from tensorlbm.theme_adapp_1230_1002_82_full_geometry_ad import (
    FullSuboffAdGeometry,
    full_suboff_drag_loss,
    full_suboff_rollout,
)

TASK_KEY = "theme-adapp-1230-1002-82"
SCHEMA = "suboff-full-geometry-ad-fd/v1"
DEFAULT_L = 20.0
DEFAULT_STEPS = 30
DEFAULT_FD_STEPS = (1.0e-4, 3.0e-5)
APPENDAGE_PARAMS = ("sail_scale", "fin_scale", "sail_x_mult")
THRESHOLDS = {
    "nonzero_abs": 1.0e-10,
    "ad_fd_rtol": 1.0e-5,
    "gemm_eager_rtol": 1.0e-9,
    "structural_zero_abs": 1.0e-12,
}
ADAPTER_PATH = "src/tensorlbm/theme_adapp_1230_1002_82_full_geometry_ad.py"
SCRIPT_PATH = "tools/theme-adapp-1230-1002-82_full_geometry_ad_probe.py"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _source_commit() -> str:
    supplied = os.environ.get("TENSORLBM_SOURCE_COMMIT", "").strip()
    if supplied:
        if len(supplied) != 40 or any(ch not in "0123456789abcdef" for ch in supplied):
            raise ValueError("TENSORLBM_SOURCE_COMMIT must be a full lowercase commit id")
        return supplied
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError) as exc:
        raise RuntimeError("source commit unavailable; set TENSORLBM_SOURCE_COMMIT") from exc


def _relative_error(value: float, reference: float) -> float:
    if abs(reference) > 1.0e-30:
        return abs(value - reference) / abs(reference)
    return abs(value - reference)


def _max_relative_vector_error(value: Sequence[float], reference: Sequence[float]) -> float:
    if len(value) != len(reference) or not value:
        raise ValueError("vector lengths differ or are empty")
    scale = max(abs(item) for item in reference)
    if scale <= 1.0e-30:
        scale = 1.0
    return max(abs(a - b) for a, b in zip(value, reference)) / scale


def _force_history(run: Any) -> list[float]:
    solid = 1.0 - run.weight
    forces = torch.stack([obstacle_force(probe, solid) for probe in run.probes])
    return [float(value) for value in forces.detach().reshape(-1)]


def _config(*, L: float, steps: int, solver: str = "gemm", checkpoint: bool = False) -> SuboffAdConfig:
    return SuboffAdConfig(
        L=L,
        n_steps=steps,
        re=1000.0,
        u_in=0.06,
        rho0=1.0,
        epsilon=0.5,
        probe_start=0,
        init="rest",
        solver=solver,
        form="split",
        weight_mode="sdf",
        checkpoint=checkpoint,
        wall_method="free-slip",
        device="cpu",
        dtype="float64",
        backward_precision="float64",
    )


def _evaluate_ad(
    cfg: SuboffAdConfig,
    values: Mapping[str, float],
    *,
    full: bool,
) -> dict[str, Any]:
    geometry_type = FullSuboffAdGeometry if full else SuboffAdGeometry
    geom = geometry_type(
        cfg.grid,
        dict(values),
        epsilon=cfg.epsilon,
        device=cfg.device,
        dtype=torch.float64,
        weight_dtype="float64",
    )
    params = [getattr(geom.params, name) for name in DIFF_PARAM_NAMES]
    with torch.enable_grad():
        if full:
            run = full_suboff_rollout(geom, cfg)
            loss = full_suboff_drag_loss(run, cfg)
        else:
            run = suboff_bare_hull_rollout(geom, cfg)
            loss = suboff_drag_loss(run, cfg)
        forces = _force_history(run)
        if loss.ndim != 0 or not bool(torch.isfinite(loss)):
            raise ValueError("objective is not one finite scalar")
        grads = torch.autograd.grad(loss, params, allow_unused=True)
    gradients = {
        name: (0.0 if grad is None else float(grad.detach()))
        for name, grad in zip(DIFF_PARAM_NAMES, grads)
    }
    if not all(math.isfinite(value) for value in gradients.values()):
        raise ValueError("non-finite AD gradient")
    if not all(math.isfinite(value) for value in forces):
        raise ValueError("non-finite force history")
    return {
        "loss": float(loss.detach()),
        "gradients": gradients,
        "force_history": forces,
        "solid_volume_lu3": float((1.0 - run.weight.detach()).sum()),
        "parameter_values": geom.params.values(),
    }


def _evaluate_loss(cfg: SuboffAdConfig, values: Mapping[str, float]) -> float:
    geom = FullSuboffAdGeometry(
        cfg.grid,
        dict(values),
        epsilon=cfg.epsilon,
        device=cfg.device,
        dtype=torch.float64,
        weight_dtype="float64",
    )
    with torch.no_grad():
        run = full_suboff_rollout(geom, cfg)
        loss = full_suboff_drag_loss(run, cfg)
    if loss.ndim != 0 or not bool(torch.isfinite(loss)):
        raise ValueError("non-finite finite-difference objective")
    return float(loss)


def _fd_metrics(ad: Mapping[str, float], fd: Mapping[str, float]) -> dict[str, Any]:
    per_parameter = {
        name: _relative_error(float(ad[name]), float(fd[name])) for name in DIFF_PARAM_NAMES
    }
    numerator = math.sqrt(sum((float(ad[n]) - float(fd[n])) ** 2 for n in DIFF_PARAM_NAMES))
    denominator = math.sqrt(sum(float(fd[n]) ** 2 for n in DIFF_PARAM_NAMES))
    return {
        "per_parameter_relative_error": per_parameter,
        "max_parameter_relative_error": max(per_parameter.values()),
        "active_relative_l2": numerator / denominator if denominator > 0.0 else numerator,
    }


def _gradient_relative_errors(reference: Mapping[str, float], value: Mapping[str, float]) -> dict[str, float]:
    return {name: _relative_error(float(value[name]), float(reference[name])) for name in DIFF_PARAM_NAMES}


def run_probe(
    *,
    L: float = DEFAULT_L,
    steps: int = DEFAULT_STEPS,
    fd_steps: Sequence[float] = DEFAULT_FD_STEPS,
) -> dict[str, Any]:
    """Run the predeclared full-geometry audit and return machine-readable evidence."""

    if not fd_steps or any(step <= 0.0 or not math.isfinite(step) for step in fd_steps):
        raise ValueError("fd_steps must contain finite positive values")
    torch.set_num_threads(1)
    started = time.perf_counter()
    cfg_gemm = _config(L=L, steps=steps, solver="gemm", checkpoint=False)
    cfg_eager = _config(L=L, steps=steps, solver="eager", checkpoint=False)
    baseline = DiffParams.from_values(device="cpu", dtype=torch.float64).values()

    print("AD full GEMM baseline", file=sys.stderr, flush=True)
    ad_gemm = _evaluate_ad(cfg_gemm, baseline, full=True)
    print("AD full GEMM repeat", file=sys.stderr, flush=True)
    ad_repeat = _evaluate_ad(cfg_gemm, baseline, full=True)
    print("AD full eager baseline", file=sys.stderr, flush=True)
    ad_eager = _evaluate_ad(cfg_eager, baseline, full=True)
    print("AD bare-hull negative control", file=sys.stderr, flush=True)
    ad_bare = _evaluate_ad(cfg_gemm, baseline, full=False)

    fd: dict[str, dict[str, dict[str, float]]] = {}
    fd_metrics: dict[str, dict[str, Any]] = {}
    for step in fd_steps:
        key = format(step, ".12g")
        print(f"FD full GEMM step {key}", file=sys.stderr, flush=True)
        rows: dict[str, dict[str, float]] = {}
        for name in DIFF_PARAM_NAMES:
            plus = dict(baseline)
            minus = dict(baseline)
            plus[name] = float(baseline[name]) * (1.0 + step)
            minus[name] = float(baseline[name]) * (1.0 - step)
            loss_plus = _evaluate_loss(cfg_gemm, plus)
            loss_minus = _evaluate_loss(cfg_gemm, minus)
            gradient = (loss_plus - loss_minus) / (2.0 * float(baseline[name]) * step)
            rows[name] = {
                "plus_loss": loss_plus,
                "minus_loss": loss_minus,
                "gradient": gradient,
            }
        fd[key] = rows
        fd_metrics[key] = _fd_metrics(ad_gemm["gradients"], {n: rows[n]["gradient"] for n in DIFF_PARAM_NAMES})

    force_error = _max_relative_vector_error(ad_gemm["force_history"], ad_eager["force_history"])
    gradient_errors = _gradient_relative_errors(ad_gemm["gradients"], ad_eager["gradients"])
    repeat_bitwise = (
        ad_gemm["loss"] == ad_repeat["loss"]
        and ad_gemm["gradients"] == ad_repeat["gradients"]
        and ad_gemm["force_history"] == ad_repeat["force_history"]
    )
    full_nonzero = {name: abs(ad_gemm["gradients"][name]) > THRESHOLDS["nonzero_abs"] for name in DIFF_PARAM_NAMES}
    bare_appendage = {name: abs(ad_bare["gradients"][name]) for name in APPENDAGE_PARAMS}
    full_appendage = {name: abs(ad_gemm["gradients"][name]) for name in APPENDAGE_PARAMS}
    checks = {
        "all_seven_full_gradients_nonzero": all(full_nonzero.values()),
        "all_ad_fd_steps_pass": all(
            metrics["max_parameter_relative_error"] <= THRESHOLDS["ad_fd_rtol"]
            for metrics in fd_metrics.values()
        ),
        "gemm_eager_force_history_pass": force_error <= THRESHOLDS["gemm_eager_rtol"],
        "gemm_eager_gradients_pass": max(gradient_errors.values()) <= THRESHOLDS["gemm_eager_rtol"],
        "bare_hull_appendage_zero_control_pass": max(bare_appendage.values())
        <= THRESHOLDS["structural_zero_abs"],
        "full_appendage_nonzero_control_pass": min(full_appendage.values())
        > THRESHOLDS["nonzero_abs"],
        "repeat_bitwise": repeat_bitwise,
        "full_solid_volume_exceeds_bare": ad_gemm["solid_volume_lu3"]
        > ad_bare["solid_volume_lu3"],
    }
    results = {
        "schema": SCHEMA,
        "task_key": TASK_KEY,
        "source": {
            "commit": _source_commit(),
            "adapter_path": ADAPTER_PATH,
            "adapter_sha256": _sha256(ROOT / ADAPTER_PATH),
            "script_path": SCRIPT_PATH,
            "script_sha256": _sha256(Path(__file__).resolve()),
        },
        "config": {
            "L": float(L),
            "steps": int(steps),
            "dtype": "float64",
            "solver": "gemm",
            "form": "split",
            "init": "rest",
            "re": 1000.0,
            "u_in": 0.06,
            "epsilon": 0.5,
            "fd_relative_steps": [float(step) for step in fd_steps],
            "threads": 1,
        },
        "thresholds": THRESHOLDS,
        "baseline": baseline,
        "full_ad_gemm": ad_gemm,
        "full_ad_gemm_repeat": ad_repeat,
        "full_ad_eager": ad_eager,
        "bare_ad_negative_control": ad_bare,
        "fd": fd,
        "fd_metrics": fd_metrics,
        "cross_solver": {
            "force_history_max_relative_error": force_error,
            "gradient_relative_errors": gradient_errors,
            "gradient_max_relative_error": max(gradient_errors.values()),
        },
        "controls": {
            "full_nonzero": full_nonzero,
            "bare_appendage_abs_gradient": bare_appendage,
            "full_appendage_abs_gradient": full_appendage,
            "repeat_bitwise": repeat_bitwise,
        },
        "checks": checks,
        "overall_pass": all(checks.values()),
        "wall_seconds": time.perf_counter() - started,
        "generated_at_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
    }
    return results


def validation_problems(results: Mapping[str, Any], *, check_hashes: bool = False) -> list[str]:
    """Recompute all acceptance metrics from raw rows; never trust summary flags."""

    problems: list[str] = []
    if results.get("schema") != SCHEMA:
        problems.append("schema mismatch")
    if results.get("task_key") != TASK_KEY:
        problems.append("task key mismatch")
    required = {
        "config",
        "thresholds",
        "baseline",
        "full_ad_gemm",
        "full_ad_eager",
        "bare_ad_negative_control",
        "fd",
        "fd_metrics",
        "cross_solver",
        "controls",
        "checks",
    }
    missing = sorted(required - set(results))
    if missing:
        return problems + [f"missing field: {name}" for name in missing]
    if results["thresholds"] != THRESHOLDS:
        problems.append("thresholds differ from the predeclared contract")
    if check_hashes:
        source = results.get("source", {})
        if source.get("adapter_sha256") != _sha256(ROOT / ADAPTER_PATH):
            problems.append("adapter hash mismatch")
        if source.get("script_sha256") != _sha256(Path(__file__).resolve()):
            problems.append("script hash mismatch")

    ad = results["full_ad_gemm"]["gradients"]
    eager = results["full_ad_eager"]["gradients"]
    bare = results["bare_ad_negative_control"]["gradients"]
    if set(ad) != set(DIFF_PARAM_NAMES) or set(eager) != set(DIFF_PARAM_NAMES) or set(bare) != set(DIFF_PARAM_NAMES):
        problems.append("gradient parameter set mismatch")
        return problems
    if not all(math.isfinite(float(value)) for value in ad.values()):
        problems.append("non-finite AD gradient")

    expected_steps = [format(step, ".12g") for step in results["config"]["fd_relative_steps"]]
    if sorted(results["fd"]) != sorted(expected_steps) or sorted(results["fd_metrics"]) != sorted(expected_steps):
        problems.append("FD step set mismatch")
        return problems
    recomputed_fd: dict[str, dict[str, Any]] = {}
    for key in expected_steps:
        rows = results["fd"][key]
        if set(rows) != set(DIFF_PARAM_NAMES):
            problems.append(f"FD parameter set mismatch at {key}")
            continue
        fd_gradients = {name: float(rows[name]["gradient"]) for name in DIFF_PARAM_NAMES}
        metrics = _fd_metrics(ad, fd_gradients)
        recomputed_fd[key] = metrics
        stored = results["fd_metrics"][key]
        if stored.get("max_parameter_relative_error") != metrics["max_parameter_relative_error"]:
            problems.append(f"FD summary mismatch at {key}")
        if metrics["max_parameter_relative_error"] > THRESHOLDS["ad_fd_rtol"]:
            problems.append(f"AD/FD tolerance failed at {key}")

    force_error = _max_relative_vector_error(
        results["full_ad_gemm"]["force_history"], results["full_ad_eager"]["force_history"]
    )
    gradient_errors = _gradient_relative_errors(ad, eager)
    if force_error > THRESHOLDS["gemm_eager_rtol"]:
        problems.append("GEMM/eager force tolerance failed")
    if max(gradient_errors.values()) > THRESHOLDS["gemm_eager_rtol"]:
        problems.append("GEMM/eager gradient tolerance failed")
    if results["cross_solver"].get("force_history_max_relative_error") != force_error:
        problems.append("cross-solver force summary mismatch")
    if results["cross_solver"].get("gradient_relative_errors") != gradient_errors:
        problems.append("cross-solver gradient summary mismatch")

    if not all(abs(float(ad[name])) > THRESHOLDS["nonzero_abs"] for name in DIFF_PARAM_NAMES):
        problems.append("full geometry has a zero gradient")
    if not all(abs(float(bare[name])) <= THRESHOLDS["structural_zero_abs"] for name in APPENDAGE_PARAMS):
        problems.append("bare-hull appendage negative control failed")
    if not all(abs(float(ad[name])) > THRESHOLDS["nonzero_abs"] for name in APPENDAGE_PARAMS):
        problems.append("full-geometry appendage positive control failed")
    if results["full_ad_gemm"]["solid_volume_lu3"] <= results["bare_ad_negative_control"]["solid_volume_lu3"]:
        problems.append("full solid volume does not exceed bare hull")

    repeat = results.get("full_ad_gemm_repeat")
    if repeat is None or (
        repeat["loss"] != results["full_ad_gemm"]["loss"]
        or repeat["gradients"] != ad
        or repeat["force_history"] != results["full_ad_gemm"]["force_history"]
    ):
        problems.append("repeat is not bitwise identical")

    recomputed_checks = {
        "all_seven_full_gradients_nonzero": all(abs(float(ad[n])) > THRESHOLDS["nonzero_abs"] for n in DIFF_PARAM_NAMES),
        "all_ad_fd_steps_pass": all(m["max_parameter_relative_error"] <= THRESHOLDS["ad_fd_rtol"] for m in recomputed_fd.values()),
        "gemm_eager_force_history_pass": force_error <= THRESHOLDS["gemm_eager_rtol"],
        "gemm_eager_gradients_pass": max(gradient_errors.values()) <= THRESHOLDS["gemm_eager_rtol"],
        "bare_hull_appendage_zero_control_pass": all(abs(float(bare[n])) <= THRESHOLDS["structural_zero_abs"] for n in APPENDAGE_PARAMS),
        "full_appendage_nonzero_control_pass": all(abs(float(ad[n])) > THRESHOLDS["nonzero_abs"] for n in APPENDAGE_PARAMS),
        "repeat_bitwise": repeat is not None
        and repeat["loss"] == results["full_ad_gemm"]["loss"]
        and repeat["gradients"] == ad
        and repeat["force_history"] == results["full_ad_gemm"]["force_history"],
        "full_solid_volume_exceeds_bare": results["full_ad_gemm"]["solid_volume_lu3"]
        > results["bare_ad_negative_control"]["solid_volume_lu3"],
    }
    if results["checks"] != recomputed_checks:
        problems.append("stored checks differ from recomputed checks")
    if results.get("overall_pass") is not True or not all(recomputed_checks.values()):
        problems.append("overall pass flag is not true")
    return problems


def _md_table(headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    lines.extend("| " + " | ".join(str(value) for value in row) + " |" for row in rows)
    return "\n".join(lines)


def render_report(results: Mapping[str, Any], *, figure_name: str = "gradient_audit.png") -> str:
    """Render the report with every numeric result injected from JSON."""

    cfg = results["config"]
    ad = results["full_ad_gemm"]["gradients"]
    first_step = format(cfg["fd_relative_steps"][0], ".12g")
    fd = {name: results["fd"][first_step][name]["gradient"] for name in DIFF_PARAM_NAMES}
    max_fd_error = max(m["max_parameter_relative_error"] for m in results["fd_metrics"].values())
    force_error = results["cross_solver"]["force_history_max_relative_error"]
    gradient_error = results["cross_solver"]["gradient_max_relative_error"]
    rows = [
        [name, f"{ad[name]:.12g}", f"{fd[name]:.12g}", f"{results['fd_metrics'][first_step]['per_parameter_relative_error'][name]:.3e}"]
        for name in DIFF_PARAM_NAMES
    ]
    status = "DONE" if results["overall_pass"] else "HONEST-FAIL"
    return f"""# {status} — full SUBOFF geometry AD/FD audit: 7/7 axes active, max error {max_fd_error:.3e}

## 1. Case introduction
The case is the full SUBOFF solid (bare hull plus sail and cruciform fins) on the production-style grid at `L={cfg['L']:g}`.  The solver uses FP64, `Re={cfg['re']:g}`, `u_in={cfg['u_in']:g}`, soft-band `epsilon={cfg['epsilon']:g}`, and `{cfg['steps']}` steps from the rest initialization.  The objective is the window-mean momentum-exchange drag coefficient on the full solid.

## 2. Method
A task-local adapter evaluates the differentiable union SDF from `diff_voxelize` and feeds it through the existing GEMM and eager rollout interfaces.  One AD baseline, one bitwise repeat, one eager baseline, one bare-hull negative control, and centered finite differences at relative steps {', '.join(format(x, '.12g') for x in cfg['fd_relative_steps'])} are run from the same configuration.  Acceptance thresholds were fixed before execution.

## 3. Numerical results
{_md_table(['parameter', 'g_AD', 'g_FD', 'relative error'], rows)}

- Full/bare solid volume: `{results['full_ad_gemm']['solid_volume_lu3']:.12g}` / `{results['bare_ad_negative_control']['solid_volume_lu3']:.12g}` lattice units cubed.
- Maximum AD/FD relative error over both steps: `{max_fd_error:.12g}`.
- GEMM/eager force-history maximum relative error: `{force_error:.12g}`.
- GEMM/eager gradient maximum relative error: `{gradient_error:.12g}`.
- Bare-hull appendage gradients: `{results['controls']['bare_appendage_abs_gradient']}`.
- Full-geometry appendage absolute gradients: `{results['controls']['full_appendage_abs_gradient']}`.

## 4. Result figure
![AD and finite-difference gradients with per-parameter errors]({figure_name})

The left panel compares AD with the first centered-FD step; the right panel shows the relative error at both predeclared steps on a logarithmic scale.

## 5. Notes and limitations
This is a small-scale numerical-consistency audit, not an experimental SUBOFF drag prediction.  The smooth union SDF and sigmoid occupancy are differentiable surrogates of the CAD solid; their grid convergence and engineering accuracy are not established here.  The bare-hull normalization is retained so the new full-solid path is directly comparable with the existing AD chain.

## 6. Error judgment
- AD versus centered FD: maximum relative error `{max_fd_error:.12g}`; **{'<3%' if max_fd_error < 0.03 else 'not <3%'}**.
- GEMM versus eager force history: `{force_error:.12g}`; **{'<3%' if force_error < 0.03 else 'not <3%'}**.
- GEMM versus eager gradients: `{gradient_error:.12g}`; **{'<3%' if gradient_error < 0.03 else 'not <3%'}**.
- Experimental/reference C_T error: **not assessed**, because this run is an AD/FD consistency audit and uses no experimental reference.

Disposition: **pending independent review**; the executor does not self-approve engineering usability.
"""


def _write_figure(results: Mapping[str, Any], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    cfg = results["config"]
    steps = [format(step, ".12g") for step in cfg["fd_relative_steps"]]
    names = list(DIFF_PARAM_NAMES)
    x = np.arange(len(names))
    ad = np.array([results["full_ad_gemm"]["gradients"][name] for name in names])
    fd = np.array([results["fd"][steps[0]][name]["gradient"] for name in names])
    errors = np.array(
        [[results["fd_metrics"][step]["per_parameter_relative_error"][name] for name in names] for step in steps]
    )
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    width = 0.38
    axes[0].bar(x - width / 2, ad, width, label="AD")
    axes[0].bar(x + width / 2, fd, width, label=f"FD h={steps[0]}")
    axes[0].set_xticks(x, names, rotation=35, ha="right")
    axes[0].set_ylabel("d C_D / d parameter")
    axes[0].set_title("Full SUBOFF geometry gradients")
    axes[0].legend()
    axes[0].grid(axis="y", alpha=0.25)
    for index, step in enumerate(steps):
        axes[1].semilogy(x, np.maximum(errors[index], 1.0e-16), marker="o", label=f"h={step}")
    axes[1].axhline(THRESHOLDS["ad_fd_rtol"], color="black", linestyle="--", label="acceptance")
    axes[1].set_xticks(x, names, rotation=35, ha="right")
    axes[1].set_ylabel("relative error")
    axes[1].set_title("AD/FD consistency")
    axes[1].legend()
    axes[1].grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "docs/theme-adapp-1230-1002-82/results.json")
    parser.add_argument("--markdown", type=Path, default=ROOT / "docs/theme-adapp-1230-1002-82/REPORT.md")
    parser.add_argument("--figure", type=Path, default=ROOT / "docs/theme-adapp-1230-1002-82/gradient_audit.png")
    parser.add_argument("--L", type=float, default=DEFAULT_L)
    parser.add_argument("--steps", type=int, default=DEFAULT_STEPS)
    parser.add_argument("--fd-steps", type=float, nargs="+", default=list(DEFAULT_FD_STEPS))
    parser.add_argument("--check", action="store_true", help="validate existing JSON without rerunning")
    args = parser.parse_args(argv)

    if args.check:
        results = json.loads(args.output.read_text(encoding="utf-8"))
        problems = validation_problems(results, check_hashes=True)
        print(json.dumps({"ok": not problems, "problems": problems}, ensure_ascii=False))
        return 0 if not problems else 1

    results = run_probe(L=args.L, steps=args.steps, fd_steps=args.fd_steps)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    args.markdown.write_text(render_report(results, figure_name=args.figure.name) + "\n", encoding="utf-8")
    _write_figure(results, args.figure)
    print(
        json.dumps(
            {
                "overall_pass": results["overall_pass"],
                "checks": results["checks"],
                "output": str(args.output),
                "wall_seconds": results["wall_seconds"],
            },
            ensure_ascii=False,
        )
    )
    return 0 if results["overall_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
