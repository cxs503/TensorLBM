"""Force-objective AD/FD gate for the MRT and cumulant GEMM-step slots.

The observable is the mean streamwise momentum-exchange force over a short
soft-sphere rollout.  For each declared parameter direction this tool compares
the differentiable GEMM step with the eager production chain and checks the
GEMM gradient against centred finite differences at two step sizes.

Passing this gate establishes numerical consistency for the declared small
cases; it does not validate a physical flow or an engineering drag prediction.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import platform
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import torch

from tensorlbm.autograd_path import (
    InletSpec,
    OutletSpec,
    WallSpec,
    differentiable_step,
    obstacle_force,
)
from tensorlbm.cumulant import collide_cumulant_d3q19
from tensorlbm.d3q19 import equilibrium3d
from tensorlbm.gemm_step import differentiable_step_gemm
from tensorlbm.solver3d import collide_mrt3d_fused
from tensorlbm.soft_geometry import SoftGeometry

SCHEMA = "tensorlbm.ad.force_objective_mrt_cumulant/v1"
TASK_KEY = "theme_adapp_1229_2348_23"
SEED = 20261229
GRID = (6, 6, 6)
STEPS = 3
DTYPE = torch.float64
TAU = 0.8
RADIUS = 1.0
EPSILON = 0.35
INLET_UX = 0.04
FD_STEPS = (1.0e-4, 1.0e-5)
FORCE_REL_LIMIT = 1.0e-12
GRADIENT_REL_LIMIT = 1.0e-9
AD_FD_REL_LIMIT = 1.0e-6
NONZERO_LIMIT = 1.0e-12
REVIEW_STATUS = "pending_independent_review"

BASE_PARAMS: dict[str, float] = {
    "tau": TAU,
    "radius": RADIUS,
    "inlet": INLET_UX,
    "s_e": 1.19,
    "s_eps": 1.4,
    "s_q": 1.2,
    "s_pi": 1.1,
    "omega_b": 1.3,
    "omega_even": 1.1,
}
COLLISION_RATE_KEYS: dict[str, tuple[str, ...]] = {
    "mrt": ("s_e", "s_eps", "s_q", "s_pi"),
    "cumulant": ("omega_b", "omega_even"),
}


@dataclass(frozen=True)
class Scenario:
    name: str
    closures: bool


SCENARIOS = (Scenario("periodic", False), Scenario("closures", True))
CASE_SPECS: tuple[tuple[Scenario, str, tuple[str, ...]], ...] = (
    (
        SCENARIOS[0],
        "mrt",
        ("tau", "s_e", "s_eps", "s_q", "s_pi", "radius"),
    ),
    (
        SCENARIOS[1],
        "mrt",
        ("tau", "s_e", "s_eps", "radius", "inlet"),
    ),
    (
        SCENARIOS[0],
        "cumulant",
        ("tau", "omega_b", "omega_even", "radius"),
    ),
    (
        SCENARIOS[1],
        "cumulant",
        ("tau", "omega_b", "omega_even", "radius", "inlet"),
    ),
)
EXPECTED_ROWS = tuple(
    (scenario.name, collision, direction)
    for scenario, collision, directions in CASE_SPECS
    for direction in directions
)


def _base_state() -> torch.Tensor:
    """Return the deterministic non-equilibrium initial distribution."""
    generator = torch.Generator().manual_seed(SEED)
    ones = torch.ones(GRID, dtype=DTYPE)
    zeros = torch.zeros_like(ones)
    equilibrium = equilibrium3d(ones, 0.03 * ones, zeros, zeros)
    noise = 1.0e-3 * torch.randn(
        (19, *GRID), generator=generator, dtype=DTYPE
    )
    return equilibrium + noise


def _input_hash(state: torch.Tensor) -> str:
    return hashlib.sha256(state.detach().cpu().numpy().tobytes()).hexdigest()


def _relative_error(actual: float, reference: float) -> float:
    return abs(actual - reference) / max(abs(actual), abs(reference), 1.0e-300)


def _max_relative_error(actual: Sequence[float], reference: Sequence[float]) -> float:
    if len(actual) != len(reference):
        raise ValueError("force histories must have the same length")
    scale = max((abs(value) for value in reference), default=0.0)
    return max((abs(a - b) for a, b in zip(actual, reference, strict=True)), default=0.0) / max(
        scale, 1.0e-300
    )


def _params_for(
    collision: str,
    *,
    leaves: bool = False,
    directions: Sequence[str] = (),
) -> dict[str, float | torch.Tensor]:
    """Build one parameter dictionary, optionally making declared directions leaves."""
    params: dict[str, float | torch.Tensor] = {
        "tau": BASE_PARAMS["tau"],
        "radius": BASE_PARAMS["radius"],
        "inlet": BASE_PARAMS["inlet"],
    }
    params.update({key: BASE_PARAMS[key] for key in COLLISION_RATE_KEYS[collision]})
    if leaves:
        for direction in directions:
            params[direction] = torch.tensor(
                BASE_PARAMS[direction], dtype=DTYPE, requires_grad=True
            )
    return params


def _run_rollout(
    chain: str,
    scenario: Scenario,
    collision: str,
    params: dict[str, float | torch.Tensor],
    state: torch.Tensor,
) -> torch.Tensor:
    """Return the three streamwise force samples for one real rollout."""
    if chain not in ("gemm", "eager"):
        raise ValueError(f"unknown chain {chain!r}")
    geometry = SoftGeometry(
        center=((GRID[0] - 1.0) / 2.0, (GRID[1] - 1.0) / 2.0, (GRID[2] - 1.0) / 2.0),
        size=(params["radius"],),
        epsilon=EPSILON,
    )
    solid = geometry.solid_weight(*GRID, dtype=DTYPE)
    rates = {key: params[key] for key in COLLISION_RATE_KEYS[collision]}
    kwargs: dict[str, Any] = {}
    if scenario.closures:
        kwargs = {
            "inlet": InletSpec(ux=params["inlet"], method="equilibrium"),
            "outlet": OutletSpec(method="convective"),
            "walls": WallSpec(method="free-slip"),
        }
    if chain == "gemm":
        step = differentiable_step_gemm
        kwargs.update(collision=collision, collision_rates=rates)
    else:
        step = differentiable_step
        if collision == "mrt":
            def collide(f, tau):
                return collide_mrt3d_fused(f, tau, **rates)
        else:
            def collide(f, tau):
                return collide_cumulant_d3q19(f, tau, **rates)
        kwargs["collide"] = collide

    current = state
    outlet_prev = None
    forces: list[torch.Tensor] = []
    for _ in range(STEPS):
        current, probe = step(
            current,
            params["tau"],
            soft=geometry,
            return_probe=True,
            outlet_prev=outlet_prev,
            **kwargs,
        )
        if scenario.closures:
            outlet_prev = probe[..., -1:]
        forces.append(obstacle_force(probe, solid)[0])
    return torch.stack(forces)


def _finite(values: Sequence[float]) -> bool:
    return all(math.isfinite(value) for value in values)


def _rollout_metrics(
    gemm: Sequence[float], eager: Sequence[float]
) -> dict[str, Any]:
    relative = _max_relative_error(gemm, eager)
    finite = _finite(gemm) and _finite(eager)
    return {
        "force_history_gemm": list(gemm),
        "force_history_eager": list(eager),
        "force_history_max_rel": relative,
        "finite": finite,
        "pass": finite and relative <= FORCE_REL_LIMIT,
    }


def _fd_value(
    scenario: Scenario,
    collision: str,
    direction: str,
    h: float,
    state: torch.Tensor,
) -> float:
    plus = _params_for(collision)
    minus = _params_for(collision)
    plus[direction] = BASE_PARAMS[direction] + h
    minus[direction] = BASE_PARAMS[direction] - h
    with torch.no_grad():
        force_plus = _run_rollout("gemm", scenario, collision, plus, state)
        force_minus = _run_rollout("gemm", scenario, collision, minus, state)
        return float((force_plus.mean() - force_minus.mean()) / (2.0 * h))


def _row_metrics(
    *,
    direction: str,
    gemm_gradient: float,
    eager_gradient: float,
    fd_values: dict[str, float],
) -> dict[str, Any]:
    chain_relative = _relative_error(gemm_gradient, eager_gradient)
    fd_relative = {
        key: _relative_error(gemm_gradient, value) for key, value in fd_values.items()
    }
    finite = all(
        math.isfinite(value)
        for value in (gemm_gradient, eager_gradient, *fd_values.values())
    )
    nonzero = abs(gemm_gradient) > NONZERO_LIMIT and abs(eager_gradient) > NONZERO_LIMIT
    passed = (
        finite
        and nonzero
        and chain_relative <= GRADIENT_REL_LIMIT
        and all(value <= AD_FD_REL_LIMIT for value in fd_relative.values())
    )
    return {
        "gemm_gradient": gemm_gradient,
        "eager_gradient": eager_gradient,
        "fd": fd_values,
        "gradient_chain_rel": chain_relative,
        "ad_fd_rel": fd_relative,
        "finite": finite,
        "nonzero": nonzero,
        "pass": passed,
    }


def evaluate_case(
    scenario: Scenario,
    collision: str,
    directions: Sequence[str],
    state: torch.Tensor,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Evaluate one scenario/collision pair and return its rollout and direction rows."""
    gemm_params = _params_for(collision, leaves=True, directions=directions)
    eager_params = _params_for(collision, leaves=True, directions=directions)
    force_gemm = _run_rollout("gemm", scenario, collision, gemm_params, state)
    force_eager = _run_rollout("eager", scenario, collision, eager_params, state)
    leaves_gemm = [gemm_params[direction] for direction in directions]
    leaves_eager = [eager_params[direction] for direction in directions]
    grads_gemm = torch.autograd.grad(force_gemm.mean(), leaves_gemm)
    grads_eager = torch.autograd.grad(force_eager.mean(), leaves_eager)

    rollout = {
        "scenario": scenario.name,
        "collision": collision,
        **_rollout_metrics(
            [float(value) for value in force_gemm.detach()],
            [float(value) for value in force_eager.detach()],
        ),
    }
    rows: list[dict[str, Any]] = []
    for direction, grad_gemm, grad_eager in zip(
        directions, grads_gemm, grads_eager, strict=True
    ):
        fd_values = {
            f"h{h:.0e}": _fd_value(scenario, collision, direction, h, state)
            for h in FD_STEPS
        }
        rows.append(
            {
                "scenario": scenario.name,
                "collision": collision,
                "direction": direction,
                "value": BASE_PARAMS[direction],
                **_row_metrics(
                    direction=direction,
                    gemm_gradient=float(grad_gemm.detach()),
                    eager_gradient=float(grad_eager.detach()),
                    fd_values=fd_values,
                ),
            }
        )
    return rollout, rows


def _summarize(rollouts: Sequence[dict[str, Any]], rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    passed_rows = sum(bool(row["pass"]) for row in rows)
    passed_rollouts = sum(bool(row["pass"]) for row in rollouts)
    return {
        "directions": len(rows),
        "passed_directions": passed_rows,
        "failed_directions": len(rows) - passed_rows,
        "rollouts": len(rollouts),
        "passed_rollouts": passed_rollouts,
        "failed_rollouts": len(rollouts) - passed_rollouts,
        "max_force_history_rel": max(row["force_history_max_rel"] for row in rollouts),
        "max_gradient_chain_rel": max(row["gradient_chain_rel"] for row in rows),
        "max_ad_fd_rel": max(
            value for row in rows for value in row["ad_fd_rel"].values()
        ),
        "all_finite": all(row["finite"] for row in rollouts)
        and all(row["finite"] for row in rows),
        "all_nonzero": all(row["nonzero"] for row in rows),
        "pass": passed_rows == len(rows) and passed_rollouts == len(rollouts),
    }


def _negative_controls(payload: dict[str, Any]) -> dict[str, Any]:
    """Quantify two predeclared evidence mutations without changing the payload."""
    rollout = copy.deepcopy(payload["rollouts"][0])
    rollout["force_history_gemm"][0] += 1.0e-3
    force_relative = _max_relative_error(
        rollout["force_history_gemm"], rollout["force_history_eager"]
    )
    row = copy.deepcopy(payload["rows"][0])
    row["gemm_gradient"] += 1.0e-3
    gradient_relative = _relative_error(row["gemm_gradient"], row["eager_gradient"])
    return {
        "force_history_delta": 1.0e-3,
        "force_history_detected": force_relative > FORCE_REL_LIMIT,
        "gradient_delta": 1.0e-3,
        "gradient_detected": gradient_relative > GRADIENT_REL_LIMIT,
    }


def _git_sha() -> str:
    try:
        value = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return "0" * 40
    return value if len(value) == 40 else "0" * 40


def run_audit(*, git_sha: str | None = None) -> dict[str, Any]:
    """Run all 20 directions and return a machine-verifiable evidence payload."""
    torch.set_num_threads(1)
    state = _base_state()
    rollouts: list[dict[str, Any]] = []
    rows: list[dict[str, Any]] = []
    for scenario, collision, directions in CASE_SPECS:
        rollout, case_rows = evaluate_case(scenario, collision, directions, state)
        rollouts.append(rollout)
        rows.extend(case_rows)
    payload: dict[str, Any] = {
        "schema": SCHEMA,
        "task_key": TASK_KEY,
        "source_commit": _git_sha() if git_sha is None else git_sha,
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "dtype": str(DTYPE),
            "threads": 1,
        },
        "config": {
            "grid": list(GRID),
            "steps": STEPS,
            "seed": SEED,
            "epsilon": EPSILON,
            "fd_steps": list(FD_STEPS),
            "base_params": BASE_PARAMS,
            "input_sha256": _input_hash(state),
            "thresholds": {
                "force_rel": FORCE_REL_LIMIT,
                "gradient_rel": GRADIENT_REL_LIMIT,
                "ad_fd_rel": AD_FD_REL_LIMIT,
                "nonzero": NONZERO_LIMIT,
            },
        },
        "rollouts": rollouts,
        "rows": rows,
    }
    payload["negative_controls"] = _negative_controls(payload)
    payload["summary"] = _summarize(rollouts, rows)
    payload["verdict"] = {
        "pass": payload["summary"]["pass"]
        and all(payload["negative_controls"].values()),
        "review_status": REVIEW_STATUS,
    }
    return payload


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _check_commit(value: Any) -> None:
    _require(
        isinstance(value, str)
        and len(value) == 40
        and all(character in "0123456789abcdef" for character in value),
        "unexpected source commit",
    )


def verify_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Recompute every derived metric and reject missing, reordered or tampered evidence."""
    _require(payload.get("schema") == SCHEMA, "unexpected schema")
    _require(payload.get("task_key") == TASK_KEY, "unexpected task key")
    _check_commit(payload.get("source_commit"))
    config = payload.get("config", {})
    _require(config.get("grid") == list(GRID), "grid does not match")
    _require(config.get("steps") == STEPS, "steps do not match")
    _require(config.get("seed") == SEED, "seed does not match")
    _require(config.get("epsilon") == EPSILON, "epsilon does not match")
    _require(config.get("fd_steps") == list(FD_STEPS), "FD steps do not match")
    _require(config.get("base_params") == BASE_PARAMS, "base parameters do not match")
    _require(
        config.get("input_sha256") == _input_hash(_base_state()),
        "input hash does not match",
    )
    expected_thresholds = {
        "force_rel": FORCE_REL_LIMIT,
        "gradient_rel": GRADIENT_REL_LIMIT,
        "ad_fd_rel": AD_FD_REL_LIMIT,
        "nonzero": NONZERO_LIMIT,
    }
    _require(config.get("thresholds") == expected_thresholds, "thresholds do not match")

    rollouts = payload.get("rollouts")
    _require(isinstance(rollouts, list), "rollouts must be a list")
    expected_rollouts = [(scenario.name, collision) for scenario, collision, _ in CASE_SPECS]
    _require(
        [(row.get("scenario"), row.get("collision")) for row in rollouts]
        == expected_rollouts,
        "rollout coverage or order",
    )
    for row in rollouts:
        recomputed = _rollout_metrics(
            row.get("force_history_gemm", []), row.get("force_history_eager", [])
        )
        for key, value in recomputed.items():
            _require(row.get(key) == value, f"rollout {key} mismatch")

    rows = payload.get("rows")
    _require(isinstance(rows, list), "rows must be a list")
    _require(
        [(row.get("scenario"), row.get("collision"), row.get("direction")) for row in rows]
        == list(EXPECTED_ROWS),
        "row coverage or order",
    )
    for row in rows:
        direction = row["direction"]
        _require(row.get("value") == BASE_PARAMS[direction], "parameter value mismatch")
        fd_values = row.get("fd", {})
        _require(set(fd_values) == {f"h{h:.0e}" for h in FD_STEPS}, "FD coverage mismatch")
        recomputed = _row_metrics(
            direction=direction,
            gemm_gradient=row.get("gemm_gradient"),
            eager_gradient=row.get("eager_gradient"),
            fd_values=fd_values,
        )
        for key, value in recomputed.items():
            _require(row.get(key) == value, f"row {key} mismatch")

    expected_negative = {
        "force_history_delta": 1.0e-3,
        "force_history_detected": True,
        "gradient_delta": 1.0e-3,
        "gradient_detected": True,
    }
    _require(payload.get("negative_controls") == expected_negative, "negative controls mismatch")
    summary = _summarize(rollouts, rows)
    _require(payload.get("summary") == summary, "summary does not match")
    expected_verdict = {
        "pass": summary["pass"] and all(expected_negative.values()),
        "review_status": REVIEW_STATUS,
    }
    _require(payload.get("verdict") == expected_verdict, "verdict does not match")
    return summary


def render_markdown(payload: dict[str, Any]) -> str:
    """Render the validated evidence without transcribing any number by hand."""
    summary = verify_payload(payload)
    config = payload["config"]
    lines = [
        "# MRT/cumulant force-objective gradient gate",
        "",
        "Generated from `results.json`; every number below is read from the validated payload.",
        ""
        f"Scope: D3Q19, grid {config['grid']}, {config['steps']} steps, "
        f"{payload['environment']['dtype']}, seed {config['seed']}, soft sphere "
        f"radius {config['base_params']['radius']}, epsilon {config['epsilon']}.",
        "The objective is the mean streamwise momentum-exchange force over the rollout.",
        "",
        "## Force-history parity: GEMM versus eager",
        "",
        "| scenario | collision | GEMM force history | eager force history | max relative difference |",
        "|---|---|---|---|---:|",
    ]
    for row in payload["rollouts"]:
        lines.append(
            f"| {row['scenario']} | {row['collision']} | "
            f"{row['force_history_gemm']} | {row['force_history_eager']} | "
            f"{row['force_history_max_rel']:.3e} |"
        )
    lines.extend(
        [
            "",
            "## Gradient and AD/FD results",
            "",
            "| scenario | collision | direction | GEMM gradient | eager gradient | chain rel | AD/FD rel h=1e-4 | AD/FD rel h=1e-5 |",
            "|---|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for row in payload["rows"]:
        lines.append(
            f"| {row['scenario']} | {row['collision']} | {row['direction']} | "
            f"{row['gemm_gradient']:.12e} | {row['eager_gradient']:.12e} | "
            f"{row['gradient_chain_rel']:.3e} | {row['ad_fd_rel']['h1e-04']:.3e} | "
            f"{row['ad_fd_rel']['h1e-05']:.3e} |"
        )
    lines.extend(
        [
            "",
            "## Verdict",
            "",
            f"- directions: {summary['directions']}; passed: {summary['passed_directions']}; "
            f"failed: {summary['failed_directions']}",
            f"- rollouts: {summary['rollouts']}; passed: {summary['passed_rollouts']}; "
            f"failed: {summary['failed_rollouts']}",
            f"- maximum force-history relative difference: {summary['max_force_history_rel']:.3e}",
            f"- maximum GEMM/eager gradient relative difference: "
            f"{summary['max_gradient_chain_rel']:.3e}",
            f"- maximum AD/FD relative difference: {summary['max_ad_fd_rel']:.3e}",
            f"- overall pass: {str(summary['pass']).lower()}",
            f"- review status: {payload['verdict']['review_status']}",
            "",
            "## Limits",
            "",
            "This is a solver-local numerical consistency gate on a small deterministic case. "
            "It does not establish grid convergence, physical drag accuracy, or production-scale "
            "performance. The inert D3Q19 cumulant `omega_odd` option is intentionally excluded.",
            "",
        ]
    )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="JSON evidence path")
    parser.add_argument("--markdown", type=Path, help="optional Markdown report path")
    parser.add_argument("--check", action="store_true", help="validate an existing JSON payload")
    parser.add_argument("--git-sha", help="source commit to bind into newly generated evidence")
    args = parser.parse_args(argv)
    if args.check:
        if args.output is None:
            parser.error("--check requires --output")
        payload = json.loads(args.output.read_text(encoding="utf-8"))
        summary = verify_payload(payload)
        print(json.dumps(summary, sort_keys=True))
        return 0
    if args.output is None:
        parser.error("generation requires --output")
    payload = run_audit(git_sha=args.git_sha)
    verify_payload(payload)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    if args.markdown is not None:
        args.markdown.parent.mkdir(parents=True, exist_ok=True)
        args.markdown.write_text(render_markdown(payload), encoding="utf-8")
    print(json.dumps(payload["summary"], sort_keys=True))
    return 0 if payload["verdict"]["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
