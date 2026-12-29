"""Audit the objective contract behind SUBOFF geometry-sensitivity rankings.

Two historically reported T09 tables used different drag-like objectives while
labelling both as drag sensitivity:

* ``cd``: production drag coefficient, normalised by the graph-connected
  ``pi * D * L`` area;
* ``cs``: momentum-exchange force normalised by a fixed baseline wetted area.

The audit runs both objectives on the same real FP64 GEMM rollouts at lengths
4, 8, and 50.  It checks AD against central finite differences, compares raw,
scaled, and elasticity rankings, measures real plus/minus one-percent responses,
and verifies the analytical identity that explains the ``r_over_l`` discrepancy::

    g_cd = (J_cd / J_cs) * g_cs - J_cd / r_over_l

Examples::

    PYTHONPATH=src python tools/theme_adapp_1229_2107_02_sensitivity_ranking_audit.py \
        --out docs/theme-adapp-1229-2107-02/results.json

    PYTHONPATH=src python tools/theme_adapp_1229_2107_02_sensitivity_ranking_audit.py \
        --check docs/theme-adapp-1229-2107-02/results.json
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch

from tensorlbm.autograd_path import obstacle_force
from tensorlbm.diff_voxelize import DIFF_PARAM_NAMES
from tensorlbm.suboff_ad import (
    SuboffAdConfig,
    SuboffAdGeometry,
    suboff_bare_hull_rollout,
)

TASK_KEY = "theme-adapp-1229-2107-02"
SCHEMA = "suboff-ad-sensitivity-objective-contract-audit/v1"
OBJECTIVES = ("cd", "cs")
HULL_PARAMS = ("r_over_l", "l_over_d_mult", "nose_len_mult", "stern_len_mult")
APPENDAGE_PARAMS = ("sail_scale", "fin_scale", "sail_x_mult")
DEFAULT_WINDOWS = (4, 8, 50)
ZERO_TOL = 1e-10
AD_FD_RTOL = 1e-4
IDENTITY_RTOL = 1e-10
DEFAULT_FD_REL_STEP = 1e-3
DEFAULT_PERTURB_REL_STEP = 1e-2


def _finite_tree(value: Any, path: str = "$") -> list[str]:
    errors: list[str] = []
    if isinstance(value, dict):
        for key, item in value.items():
            errors.extend(_finite_tree(item, f"{path}.{key}"))
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            errors.extend(_finite_tree(item, f"{path}[{index}]"))
    elif isinstance(value, float) and not math.isfinite(value):
        errors.append(path)
    return errors


def _close(a: float, b: float, *, rel_tol: float = 1e-12, abs_tol: float = 1e-12) -> bool:
    return math.isclose(float(a), float(b), rel_tol=rel_tol, abs_tol=abs_tol)


def elasticity(theta: float, gradient: float, objective: float) -> float:
    """Return ``d ln(J) / d ln(theta)`` for positive ``theta`` and ``J``."""
    if not all(math.isfinite(v) for v in (theta, gradient, objective)):
        raise ValueError("elasticity inputs must be finite")
    if theta <= 0.0 or objective <= 0.0:
        raise ValueError("elasticity requires positive theta and objective")
    return theta * gradient / objective


def rank_names(rows: Sequence[Mapping[str, Any]], metric: str) -> list[str]:
    """Rank parameter names by one predeclared absolute-sensitivity metric."""
    if metric not in {"raw", "scaled", "elasticity"}:
        raise ValueError(f"unknown ranking metric: {metric}")
    order = {name: index for index, name in enumerate(DIFF_PARAM_NAMES)}
    by_name = {str(row["param"]): row for row in rows}
    if set(by_name) != set(DIFF_PARAM_NAMES) or len(rows) != len(DIFF_PARAM_NAMES):
        raise ValueError("ranking requires each geometry parameter exactly once")
    return sorted(
        DIFF_PARAM_NAMES,
        key=lambda name: (-abs(float(by_name[name][metric])), order[name]),
    )


def _rank_rows(rows: Sequence[Mapping[str, Any]]) -> dict[str, list[str]]:
    return {metric: rank_names(rows, metric) for metric in ("raw", "scaled", "elasticity")}


def _relative_ad_fd_error(ad: float, fd: float) -> float:
    if not math.isfinite(ad) or not math.isfinite(fd):
        raise ValueError("AD/FD gradients must be finite")
    if abs(fd) > ZERO_TOL:
        return abs(ad - fd) / abs(fd)
    return abs(ad - fd)


def _config(L: float, steps: int, dtype: str) -> SuboffAdConfig:
    if not math.isfinite(L) or L <= 0.0:
        raise ValueError("L must be positive and finite")
    if steps <= 0:
        raise ValueError("steps must be positive")
    if dtype not in {"float32", "float64"}:
        raise ValueError("dtype must be float32 or float64")
    return SuboffAdConfig(
        L=L,
        n_steps=steps,
        re=1000.0,
        u_in=0.06,
        rho0=1.0,
        epsilon=0.5,
        probe_start=0,
        init="rest",
        solver="gemm",
        form="split",
        weight_mode="sdf",
        checkpoint=False,
        wall_method="free-slip",
        device="cpu",
        dtype=dtype,
        backward_precision="float64",
    )


def _geometry(cfg: SuboffAdConfig, theta: Mapping[str, float]) -> SuboffAdGeometry:
    return SuboffAdGeometry(
        cfg.grid,
        mults={name: float(theta[name]) for name in DIFF_PARAM_NAMES},
        epsilon=cfg.epsilon,
        device=cfg.device,
        dtype=cfg.dt,
        weight_dtype=torch.float64,
    )


def baseline_theta(cfg: SuboffAdConfig) -> dict[str, float]:
    """Return the mother-geometry parameter values as plain floats."""
    geom = SuboffAdGeometry(
        cfg.grid,
        mults={},
        epsilon=cfg.epsilon,
        device=cfg.device,
        dtype=cfg.dt,
        weight_dtype=torch.float64,
    )
    return geom.params.values()


def _wetted_area(weight: torch.Tensor) -> torch.Tensor:
    """Discrete wetted area used by the fixed-area ``cs`` objective."""
    gz = 0.5 * (weight[2:] - weight[:-2])
    gy = 0.5 * (weight[:, 2:] - weight[:, :-2])
    gx = 0.5 * (weight[:, :, 2:] - weight[:, :, :-2])
    core = (
        gz[:, 1:-1, 1:-1].square()
        + gy[1:-1, :, 1:-1].square()
        + gx[1:-1, 1:-1, :].square()
    ).sqrt()
    return core.sum()


def reference_area(cfg: SuboffAdConfig, theta: Mapping[str, float]) -> float:
    """Return the fixed baseline wetted area for the ``cs`` objective."""
    with torch.no_grad():
        weight = _geometry(cfg, theta).fluid_weight(
            cfg.grid.nz, cfg.grid.ny, cfg.grid.nx, dtype=cfg.dt, device=cfg.device
        )
        return float(_wetted_area(weight))


def _losses(run: Any, cfg: SuboffAdConfig, s_ref: float) -> dict[str, torch.Tensor]:
    solid = 1.0 - run.weight
    fx = torch.stack([obstacle_force(probe, solid)[0] for probe in run.probes]).mean()
    cd = cfg.drag_coefficient(fx, r_over_l=run.r_over_l)
    cs = fx / (0.5 * cfg.rho0 * cfg.u_in**2 * s_ref)
    return {"cd": cd, "cs": cs}


def evaluate(
    cfg: SuboffAdConfig,
    theta: Mapping[str, float],
    s_ref: float,
    *,
    want_grad: bool,
) -> tuple[dict[str, float], dict[str, dict[str, float]]]:
    """Run one real rollout from rest and return both objectives and AD gradients."""
    geom = _geometry(cfg, theta)
    if want_grad:
        run = suboff_bare_hull_rollout(geom, cfg)
        losses = _losses(run, cfg, s_ref)
        params = [getattr(geom.params, name) for name in DIFF_PARAM_NAMES]
        grads: dict[str, dict[str, float]] = {}
        for objective in OBJECTIVES:
            values = torch.autograd.grad(
                losses[objective], params, retain_graph=objective == OBJECTIVES[0], allow_unused=True
            )
            grads[objective] = {
                name: 0.0 if value is None else float(value.detach())
                for name, value in zip(DIFF_PARAM_NAMES, values)
            }
        return {name: float(losses[name].detach()) for name in OBJECTIVES}, grads
    with torch.no_grad():
        run = suboff_bare_hull_rollout(geom, cfg)
        losses = _losses(run, cfg, s_ref)
        values = {name: float(losses[name]) for name in OBJECTIVES}
        return values, {name: {param: 0.0 for param in DIFF_PARAM_NAMES} for name in OBJECTIVES}


def _perturbed(theta: Mapping[str, float], name: str, factor: float) -> dict[str, float]:
    return {key: float(value) * (factor if key == name else 1.0) for key, value in theta.items()}


def _objective_block(
    objective: str,
    J: float,
    theta: Mapping[str, float],
    ad_grads: Mapping[str, float],
    fd_grads: Mapping[str, float],
    perturbations: Mapping[str, Any],
) -> dict[str, Any]:
    if not math.isfinite(J) or J <= 0.0:
        raise ValueError("objective must be positive and finite")
    rows: list[dict[str, Any]] = []
    for name in DIFF_PARAM_NAMES:
        theta0 = float(theta[name])
        ad = float(ad_grads[name])
        fd = float(fd_grads[name])
        rel = _relative_ad_fd_error(ad, fd)
        rows.append(
            {
                "param": name,
                "family": "hull" if name in HULL_PARAMS else "appendage",
                "theta0": theta0,
                "g_ad": ad,
                "g_fd": fd,
                "raw": abs(ad),
                "scaled": abs(theta0 * ad),
                "elasticity": elasticity(theta0, ad, J),
                "relative_error": rel,
                "ad_fd_pass": rel < AD_FD_RTOL
                if abs(fd) > ZERO_TOL
                else abs(ad) <= ZERO_TOL and abs(fd) <= ZERO_TOL,
            }
        )
    return {
        "J": J,
        "rows": rows,
        "rankings": _rank_rows(rows),
        "perturbations": dict(perturbations),
    }


def measure_window(
    cfg: SuboffAdConfig,
    theta: Mapping[str, float],
    s_ref: float,
    *,
    fd_rel_step: float = DEFAULT_FD_REL_STEP,
    perturb_rel_step: float = DEFAULT_PERTURB_REL_STEP,
    with_perturbations: bool = True,
) -> dict[str, Any]:
    """Measure both objectives on shared AD, FD, and perturbation rollouts."""
    if fd_rel_step <= 0.0 or fd_rel_step >= 1.0:
        raise ValueError("fd_rel_step must be in (0, 1)")
    if perturb_rel_step <= 0.0 or perturb_rel_step >= 1.0:
        raise ValueError("perturb_rel_step must be in (0, 1)")
    if not math.isfinite(s_ref) or s_ref <= 0.0:
        raise ValueError("s_ref must be positive and finite")
    objectives, ad_grads = evaluate(cfg, theta, s_ref, want_grad=True)

    fd_grads: dict[str, dict[str, float]] = {name: {} for name in OBJECTIVES}
    for param in DIFF_PARAM_NAMES:
        h = fd_rel_step * abs(float(theta[param]))
        if h == 0.0:
            h = fd_rel_step
        plus, _ = evaluate(
            cfg,
            _perturbed(theta, param, 1.0 + h / float(theta[param])),
            s_ref,
            want_grad=False,
        )
        minus, _ = evaluate(
            cfg,
            _perturbed(theta, param, 1.0 - h / float(theta[param])),
            s_ref,
            want_grad=False,
        )
        for objective in OBJECTIVES:
            fd_grads[objective][param] = (plus[objective] - minus[objective]) / (2.0 * h)

    perturbations: dict[str, dict[str, Any]] = {name: {} for name in OBJECTIVES}
    if with_perturbations:
        for param in HULL_PARAMS:
            plus, _ = evaluate(
                cfg,
                _perturbed(theta, param, 1.0 + perturb_rel_step),
                s_ref,
                want_grad=False,
            )
            minus, _ = evaluate(
                cfg,
                _perturbed(theta, param, 1.0 - perturb_rel_step),
                s_ref,
                want_grad=False,
            )
            for objective in OBJECTIVES:
                J0 = objectives[objective]
                e_ad = elasticity(float(theta[param]), ad_grads[objective][param], J0)
                rel_plus = (plus[objective] - J0) / J0
                rel_minus = (minus[objective] - J0) / J0
                pred_plus = perturb_rel_step * e_ad
                pred_minus = -perturb_rel_step * e_ad
                secant = (plus[objective] - minus[objective]) / (2.0 * perturb_rel_step * J0)
                perturbations[objective][param] = {
                    "J_plus": plus[objective],
                    "J_minus": minus[objective],
                    "relative_response_plus": rel_plus,
                    "relative_response_minus": rel_minus,
                    "first_order_plus": pred_plus,
                    "first_order_minus": pred_minus,
                    "plus_error": rel_plus - pred_plus,
                    "minus_error": rel_minus - pred_minus,
                    "secant_elasticity": secant,
                    "secant_minus_ad": secant - e_ad,
                }

    return {
        "steps": int(cfg.n_steps),
        "objectives": {
            objective: _objective_block(
                objective,
                objectives[objective],
                theta,
                ad_grads[objective],
                fd_grads[objective],
                perturbations[objective],
            )
            for objective in OBJECTIVES
        },
    }


def _reverse_top_two(first: Sequence[str], second: Sequence[str]) -> bool:
    return len(first) >= 2 and len(second) >= 2 and list(first[:2]) == list(reversed(list(second[:2])))


def _rows(block: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    return list(block["rows"])


def build_checks(
    windows: Sequence[Mapping[str, Any]],
    *,
    theta0: Mapping[str, float],
    s_ref: float,
    L: float,
) -> dict[str, bool]:
    by_steps = {int(window["steps"]): window for window in windows}
    blocks = [window["objectives"][objective] for window in windows for objective in OBJECTIVES]
    rows = [row for block in blocks for row in _rows(block)]
    hull_rows = [row for row in rows if row["family"] == "hull"]
    appendage_rows = [row for row in rows if row["family"] == "appendage"]
    perturbations = [
        value
        for window in windows
        for objective in OBJECTIVES
        for value in window["objectives"][objective]["perturbations"].values()
    ]
    w4 = by_steps.get(4)
    w50 = by_steps.get(50)
    r0 = float(theta0["r_over_l"])
    expected_ratio = s_ref / (math.pi * 2.0 * r0 * L * L)
    ratio_errors: list[float] = []
    identity_errors: list[float] = []
    for window in windows:
        cd = window["objectives"]["cd"]
        cs = window["objectives"]["cs"]
        ratio_errors.append(abs(float(cd["J"]) / float(cs["J"]) - expected_ratio))
        cd_rows = {row["param"]: row for row in cd["rows"]}
        cs_rows = {row["param"]: row for row in cs["rows"]}
        predicted = (
            float(cd["J"]) / float(cs["J"]) * float(cs_rows["r_over_l"]["g_ad"])
            - float(cd["J"]) / r0
        )
        identity_errors.append(
            abs(float(cd_rows["r_over_l"]["g_ad"]) - predicted)
            / max(abs(float(cd_rows["r_over_l"]["g_ad"])), 1e-30)
        )
    return {
        "ad_fd_all_pass": all(bool(row["ad_fd_pass"]) for row in rows),
        "hull_nonzero_all_pass": all(abs(float(row["g_ad"])) > ZERO_TOL for row in hull_rows),
        "appendage_zero_all_pass": all(
            abs(float(row["g_ad"])) <= ZERO_TOL and abs(float(row["g_fd"])) <= ZERO_TOL
            for row in appendage_rows
        ),
        "normalization_ratio_identity": bool(ratio_errors) and max(ratio_errors) < 1e-12,
        "r_gradient_normalization_identity": bool(identity_errors) and max(identity_errors) < IDENTITY_RTOL,
        "cs_w4_raw_elasticity_top2_reverse": bool(
            w4
            and _reverse_top_two(
                w4["objectives"]["cs"]["rankings"]["raw"],
                w4["objectives"]["cs"]["rankings"]["elasticity"],
            )
        ),
        "cd_w4_raw_elasticity_top2_same": bool(
            w4
            and w4["objectives"]["cd"]["rankings"]["raw"][:2]
            == w4["objectives"]["cd"]["rankings"]["elasticity"][:2]
        ),
        "objective_choice_reverses_elasticity_top2": bool(
            w4
            and w50
            and _reverse_top_two(
                w4["objectives"]["cd"]["rankings"]["elasticity"],
                w4["objectives"]["cs"]["rankings"]["elasticity"],
            )
            and _reverse_top_two(
                w50["objectives"]["cd"]["rankings"]["elasticity"],
                w50["objectives"]["cs"]["rankings"]["elasticity"],
            )
        ),
        "elasticity_top2_stable_4_to_50_within_objective": bool(
            w4
            and w50
            and all(
                w4["objectives"][objective]["rankings"]["elasticity"][:2]
                == w50["objectives"][objective]["rankings"]["elasticity"][:2]
                for objective in OBJECTIVES
            )
        ),
        "perturbations_all_finite": bool(perturbations) and not _finite_tree(perturbations),
        "all_rankings_complete": all(
            sorted(block["rankings"][metric]) == sorted(DIFF_PARAM_NAMES)
            for block in blocks
            for metric in ("raw", "scaled", "elasticity")
        ),
    }


def _git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def run_experiment(
    out_path: Path,
    *,
    L: float = 12.0,
    windows: Sequence[int] = DEFAULT_WINDOWS,
    dtype: str = "float64",
    threads: int = 1,
    fd_rel_step: float = DEFAULT_FD_REL_STEP,
    perturb_rel_step: float = DEFAULT_PERTURB_REL_STEP,
) -> dict[str, Any]:
    if not windows or len(windows) != len(set(windows)) or any(step <= 0 for step in windows):
        raise ValueError("windows must be distinct positive integers")
    if threads <= 0:
        raise ValueError("threads must be positive")
    torch.set_num_threads(threads)
    template = _config(L, max(windows), dtype)
    theta = baseline_theta(template)
    s_ref = reference_area(template, theta)
    measured = [
        measure_window(
            _config(L, int(step), dtype),
            theta,
            s_ref,
            fd_rel_step=fd_rel_step,
            perturb_rel_step=perturb_rel_step,
            with_perturbations=True,
        )
        for step in windows
    ]
    checks = build_checks(measured, theta0=theta, s_ref=s_ref, L=L)
    results = {
        "schema": SCHEMA,
        "task_key": TASK_KEY,
        "source_commit": _git_commit(),
        "config": {
            "L": float(L),
            "windows": [int(step) for step in windows],
            "dtype": dtype,
            "solver": "gemm",
            "form": "split",
            "init": "rest",
            "weight_mode": "sdf",
            "objectives": list(OBJECTIVES),
            "re": 1000.0,
            "u_in": 0.06,
            "rho0": 1.0,
            "epsilon": 0.5,
            "threads": int(threads),
            "fd_rel_step": float(fd_rel_step),
            "perturb_rel_step": float(perturb_rel_step),
            "ad_fd_rtol": AD_FD_RTOL,
            "identity_rtol": IDENTITY_RTOL,
            "zero_tol": ZERO_TOL,
        },
        "theta0": theta,
        "s_ref": s_ref,
        "windows": measured,
        "checks": checks,
        "overall_pass": all(checks.values()),
    }
    errors = _finite_tree(results)
    if errors:
        raise ValueError(f"non-finite evidence at: {errors}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return results


def _recompute_objective(
    stored: Mapping[str, Any],
    theta0: Mapping[str, float],
    delta: float,
) -> dict[str, Any]:
    J = float(stored["J"])
    rows: list[dict[str, Any]] = []
    for item in stored["rows"]:
        name = str(item["param"])
        theta = float(theta0[name])
        ad = float(item["g_ad"])
        fd = float(item["g_fd"])
        rel = _relative_ad_fd_error(ad, fd)
        rows.append(
            {
                "param": name,
                "family": "hull" if name in HULL_PARAMS else "appendage",
                "theta0": theta,
                "g_ad": ad,
                "g_fd": fd,
                "raw": abs(ad),
                "scaled": abs(theta * ad),
                "elasticity": elasticity(theta, ad, J),
                "relative_error": rel,
                "ad_fd_pass": rel < AD_FD_RTOL
                if abs(fd) > ZERO_TOL
                else abs(ad) <= ZERO_TOL and abs(fd) <= ZERO_TOL,
            }
        )
    by_name = {row["param"]: row for row in rows}
    if set(by_name) != set(DIFF_PARAM_NAMES) or len(stored["rows"]) != len(DIFF_PARAM_NAMES):
        raise ValueError("objective must contain each geometry parameter exactly once")
    perturbations: dict[str, Any] = {}
    for name in HULL_PARAMS:
        item = stored["perturbations"][name]
        e_ad = float(by_name[name]["elasticity"])
        plus = float(item["J_plus"])
        minus = float(item["J_minus"])
        rel_plus = (plus - J) / J
        rel_minus = (minus - J) / J
        pred_plus = delta * e_ad
        pred_minus = -delta * e_ad
        secant = (plus - minus) / (2.0 * delta * J)
        perturbations[name] = {
            "J_plus": plus,
            "J_minus": minus,
            "relative_response_plus": rel_plus,
            "relative_response_minus": rel_minus,
            "first_order_plus": pred_plus,
            "first_order_minus": pred_minus,
            "plus_error": rel_plus - pred_plus,
            "minus_error": rel_minus - pred_minus,
            "secant_elasticity": secant,
            "secant_minus_ad": secant - e_ad,
        }
    return {"J": J, "rows": rows, "rankings": _rank_rows(rows), "perturbations": perturbations}


def _recompute_window(
    window: Mapping[str, Any], theta0: Mapping[str, float], delta: float
) -> dict[str, Any]:
    return {
        "steps": int(window["steps"]),
        "objectives": {
            objective: _recompute_objective(window["objectives"][objective], theta0, delta)
            for objective in OBJECTIVES
        },
    }


def _compare_objective(
    stored: Mapping[str, Any], recomputed: Mapping[str, Any], prefix: str
) -> list[str]:
    errors: list[str] = []
    if not _close(stored["J"], recomputed["J"]):
        errors.append(f"{prefix}.J")
    if stored["rankings"] != recomputed["rankings"]:
        errors.append(f"{prefix}.rankings")
    stored_rows = {row["param"]: row for row in stored["rows"]}
    for row in recomputed["rows"]:
        other = stored_rows.get(row["param"])
        if other is None:
            errors.append(f"{prefix}.rows.{row['param']}")
            continue
        for key in ("theta0", "g_ad", "g_fd", "raw", "scaled", "elasticity", "relative_error"):
            if not _close(other[key], row[key]):
                errors.append(f"{prefix}.rows.{row['param']}.{key}")
        if bool(other["ad_fd_pass"]) != bool(row["ad_fd_pass"]):
            errors.append(f"{prefix}.rows.{row['param']}.ad_fd_pass")
    for name, values in recomputed["perturbations"].items():
        other = stored["perturbations"].get(name)
        if other is None:
            errors.append(f"{prefix}.perturbations.{name}")
            continue
        for key, value in values.items():
            if not _close(other[key], value):
                errors.append(f"{prefix}.perturbations.{name}.{key}")
    return errors


def _compare_window(stored: Mapping[str, Any], recomputed: Mapping[str, Any], prefix: str) -> list[str]:
    errors: list[str] = []
    if int(stored["steps"]) != int(recomputed["steps"]):
        errors.append(f"{prefix}.steps")
    for objective in OBJECTIVES:
        errors.extend(
            _compare_objective(
                stored["objectives"][objective],
                recomputed["objectives"][objective],
                f"{prefix}.objectives.{objective}",
            )
        )
    return errors


def check_evidence(results: Mapping[str, Any]) -> list[str]:
    """Recompute every derived field from archived raw values; return failures."""
    errors: list[str] = []
    if results.get("schema") != SCHEMA:
        errors.append("schema")
    if results.get("task_key") != TASK_KEY:
        errors.append("task_key")
    errors.extend(_finite_tree(results))
    try:
        theta0 = results["theta0"]
        s_ref = float(results["s_ref"])
        L = float(results["config"]["L"])
        delta = float(results["config"]["perturb_rel_step"])
        if not math.isfinite(s_ref) or s_ref <= 0.0:
            raise ValueError("s_ref must be positive and finite")
        if not math.isfinite(delta) or delta <= 0.0 or delta >= 1.0:
            raise ValueError("perturbation step must be in (0, 1)")
        config = results["config"]
        if list(config.get("objectives", [])) != list(OBJECTIVES):
            errors.append("config.objectives")
        for key, expected in (
            ("solver", "gemm"),
            ("form", "split"),
            ("init", "rest"),
            ("weight_mode", "sdf"),
            ("dtype", None),
        ):
            if key == "dtype":
                if config.get(key) not in {"float32", "float64"}:
                    errors.append(f"config.{key}")
            elif config.get(key) != expected:
                errors.append(f"config.{key}")
        for key, expected in (
            ("ad_fd_rtol", AD_FD_RTOL),
            ("identity_rtol", IDENTITY_RTOL),
            ("zero_tol", ZERO_TOL),
        ):
            if not _close(config.get(key, math.nan), expected):
                errors.append(f"config.{key}")
        fd_rel_step = float(config["fd_rel_step"])
        if not math.isfinite(fd_rel_step) or fd_rel_step <= 0.0 or fd_rel_step >= 1.0:
            errors.append("config.fd_rel_step")
        if not math.isfinite(L) or L <= 0.0:
            errors.append("config.L")
        if set(theta0) != set(DIFF_PARAM_NAMES) or any(
            not math.isfinite(float(theta0[name])) or float(theta0[name]) <= 0.0
            for name in DIFF_PARAM_NAMES
        ):
            errors.append("theta0")
        windows = results["windows"]
        window_steps = [int(window["steps"]) for window in windows]
        if not window_steps or len(window_steps) != len(set(window_steps)) or any(
            step <= 0 for step in window_steps
        ):
            errors.append("windows")
        recomputed = [_recompute_window(window, theta0, delta) for window in windows]
        for index, (stored, fresh) in enumerate(zip(windows, recomputed)):
            errors.extend(_compare_window(stored, fresh, f"windows[{index}]"))
        checks = build_checks(recomputed, theta0=theta0, s_ref=s_ref, L=L)
        if results.get("checks") != checks:
            errors.append("checks")
        if bool(results.get("overall_pass")) != all(checks.values()):
            errors.append("overall_pass")
        expected_windows = results.get("config", {}).get("windows")
        if [int(window["steps"]) for window in windows] != [int(step) for step in expected_windows]:
            errors.append("config.windows")
        if not all(checks.values()):
            errors.append("predeclared_checks")
    except (KeyError, TypeError, ValueError, ZeroDivisionError) as exc:
        errors.append(f"invalid_evidence:{type(exc).__name__}")
    return sorted(set(errors))


def render_report(results: Mapping[str, Any]) -> str:
    lines = [
        f"# {TASK_KEY}: SUBOFF sensitivity objective-contract audit",
        "",
        f"**Overall predeclared checks: {'PASS' if results['overall_pass'] else 'FAIL'}.**",
        "",
        "## 1. Case",
        "",
        "Bare-hull SUBOFF differentiable GEMM chain, FP64, rest initialization, "
        "`Re=1000`, `u_in=0.06`, `rho0=1`, `epsilon=0.5`. Two objectives are "
        "evaluated on the same rollouts: production drag coefficient `cd` with "
        "graph-connected `pi*D*L` normalisation, and fixed-area `cs` with the "
        "baseline wetted area held constant. No experimental drag reference is used.",
        "",
        "## 2. Method",
        "",
        "For rollout lengths 4, 8, and 50, one AD rollout and two forward rollouts "
        "per parameter produce both objectives' AD and central-FD gradients. "
        "Rankings use `|g|`, `|theta*g|`, and `|theta*g/J|`. Real plus/minus "
        "one-percent perturbations measure nonlinear response. The analytical "
        "normalisation identity `g_cd = (J_cd/J_cs)*g_cs - J_cd/r_over_l` is checked independently.",
        "",
        "## 3. Rankings",
        "",
        "| steps | objective | raw top 4 | scaled top 4 | elasticity top 4 |",
        "|---:|---|---|---|---|",
    ]
    for window in results["windows"]:
        for objective in OBJECTIVES:
            rankings = window["objectives"][objective]["rankings"]
            lines.append(
                f"| {window['steps']} | {objective} | {', '.join(rankings['raw'][:4])} | "
                f"{', '.join(rankings['scaled'][:4])} | {', '.join(rankings['elasticity'][:4])} |"
            )
    lines.extend(
        [
            "",
            "## 4. AD/FD and nonlinear response",
            "",
            "| steps | objective | param | g_AD | g_FD | relative error | secant elasticity | secant - AD elasticity |",
            "|---:|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for window in results["windows"]:
        for objective in OBJECTIVES:
            block = window["objectives"][objective]
            for row in block["rows"]:
                if row["family"] != "hull":
                    continue
                perturb = block["perturbations"][row["param"]]
                lines.append(
                    f"| {window['steps']} | {objective} | {row['param']} | {row['g_ad']:.12e} | "
                    f"{row['g_fd']:.12e} | {row['relative_error']:.3e} | "
                    f"{perturb['secant_elasticity']:.12e} | {perturb['secant_minus_ad']:.3e} |"
                )
    lines.extend(
        [
            "",
            "## 5. Objective-normalisation identity",
            "",
            "| steps | J_cd | J_cs | g_cd(r) | g_cs(r) | (J_cd/J_cs)*g_cs - J_cd/r | relative identity error |",
            "|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    r0 = float(results["theta0"]["r_over_l"])
    for window in results["windows"]:
        cd = window["objectives"]["cd"]
        cs = window["objectives"]["cs"]
        g_cd = float(next(row for row in cd["rows"] if row["param"] == "r_over_l")["g_ad"])
        g_cs = float(next(row for row in cs["rows"] if row["param"] == "r_over_l")["g_ad"])
        predicted = float(cd["J"]) / float(cs["J"]) * g_cs - float(cd["J"]) / r0
        rel = abs(g_cd - predicted) / max(abs(g_cd), 1e-30)
        lines.append(
            f"| {window['steps']} | {cd['J']:.12e} | {cs['J']:.12e} | {g_cd:.12e} | "
            f"{g_cs:.12e} | {predicted:.12e} | {rel:.3e} |"
        )
    lines.extend(
        [
            "",
            "## 6. Checks",
            "",
            "| check | result |",
            "|---|---|",
        ]
    )
    for name, passed in results["checks"].items():
        lines.append(f"| {name} | {'PASS' if passed else 'FAIL'} |")
    lines.extend(
        [
            "",
            "## 7. Interpretation and limits",
            "",
            "The historical ranking discrepancy is explained by the objective "
            "normalisation, not by an AD implementation failure: differentiating "
            "the `r_over_l` factor in the production `cd` denominator subtracts "
            "`J_cd/r_over_l` after rescaling the fixed-area `cs` gradient by "
            "`J_cd/J_cs`. Raw gradients remain "
            "parameterisation-dependent; elasticity is the appropriate dimensionless "
            "ranking, but its sign and magnitude are objective-specific. These "
            "small-grid startup-transient results do not establish steady SUBOFF "
            "resistance accuracy or a production optimisation priority.",
            "",
            "## 8. Reproduction",
            "",
            "```bash",
            f"PYTHONPATH=src python tools/{TASK_KEY.replace('-', '_')}_sensitivity_ranking_audit.py --out docs/{TASK_KEY}/results.json",
            f"PYTHONPATH=src python tools/{TASK_KEY.replace('-', '_')}_sensitivity_ranking_audit.py --check docs/{TASK_KEY}/results.json",
            "```",
            "",
            f"Source commit: `{results['source_commit']}`",
            "",
            "Status: pending independent review.",
            "",
        ]
    )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--check", type=Path, default=None)
    parser.add_argument("--L", type=float, default=12.0)
    parser.add_argument("--windows", default=",".join(str(step) for step in DEFAULT_WINDOWS))
    parser.add_argument("--dtype", choices=("float32", "float64"), default="float64")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--fd-rel-step", type=float, default=DEFAULT_FD_REL_STEP)
    parser.add_argument("--perturb-rel-step", type=float, default=DEFAULT_PERTURB_REL_STEP)
    args = parser.parse_args(argv)
    if args.check is not None:
        results = json.loads(args.check.read_text(encoding="utf-8"))
        errors = check_evidence(results)
        print(json.dumps({"check": str(args.check), "errors": errors}, indent=2))
        return 0 if not errors else 2
    if args.out is None:
        parser.error("--out is required unless --check is used")
    windows = [int(item) for item in args.windows.split(",") if item]
    results = run_experiment(
        args.out,
        L=args.L,
        windows=windows,
        dtype=args.dtype,
        threads=args.threads,
        fd_rel_step=args.fd_rel_step,
        perturb_rel_step=args.perturb_rel_step,
    )
    report_path = args.out.with_name("report.md")
    report_path.write_text(render_report(results), encoding="utf-8")
    print(
        json.dumps(
            {
                "out": str(args.out),
                "report": str(report_path),
                "overall_pass": results["overall_pass"],
                "checks": results["checks"],
                "rankings": {
                    str(window["steps"]): {
                        objective: window["objectives"][objective]["rankings"]
                        for objective in OBJECTIVES
                    }
                    for window in results["windows"]
                },
            },
            indent=2,
        )
    )
    return 0 if results["overall_pass"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
