"""Second-order AD gate for the MRT and cumulant slots of the differentiable GEMM step.

The gate compares three independent quantities on small deterministic D3Q19 problems:

* the Hessian-vector product (HVP) from double backward with a central difference of
  first-order AD gradients;
* the directional second derivative ``v.Hv`` with a Richardson-extrapolated central
  difference of the scalar loss;
* the GEMM-step HVP and first-order gradient with the eager production chain.

Only synthetic solver-local states are used.  Passing this gate establishes numerical
consistency for the declared small cases, not engineering validity of a flow solution.
"""

from __future__ import annotations

import argparse
import functools
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import torch

from tensorlbm.autograd_path import (
    InletSpec,
    OutletSpec,
    WallSpec,
    differentiable_step,
)
from tensorlbm.cumulant import collide_cumulant_d3q19
from tensorlbm.gemm_step import differentiable_step_gemm
from tensorlbm.solver3d import collide_mrt3d_fused
from tensorlbm.soft_geometry import SoftGeometry

SCHEMA = "tensorlbm.ad.second_order_mrt_cumulant/v1"
TASK_KEY = "theme_adapp_1229_1804_58"
SEED = 20261229
DTYPE = torch.float64
FD_H = 1e-5
D2_H = 1e-3
HVP_FD_LIMIT = 1e-6
HVP_CHAIN_LIMIT = 1e-9
GRAD_CHAIN_LIMIT = 1e-9
SCALAR_SECOND_LIMIT = 1e-4


@dataclass(frozen=True)
class Scenario:
    name: str
    steps: int
    solid: str = "none"  # none | hard | geometry | weight
    closures: bool = False
    grid: tuple[int, int, int] = (6, 6, 6)

    @property
    def kinds(self) -> tuple[str, ...]:
        kinds = ["tau", "rate1", "rate2", "state"]
        if self.solid == "geometry":
            kinds.append("geometry")
        elif self.solid == "weight":
            kinds.append("weight")
        elif self.closures:
            kinds.append("inlet")
        return tuple(kinds)


SCENARIOS = (
    Scenario("periodic_1", 1),
    Scenario("periodic_3", 3),
    Scenario("hard_mask_2", 2, solid="hard"),
    Scenario("soft_geometry_2", 2, solid="geometry"),
    Scenario("closures_2", 2, closures=True),
    Scenario("free_weight_2", 2, solid="weight"),
)


@dataclass(frozen=True)
class ProblemData:
    state: torch.Tensor
    probe: torch.Tensor
    mask: torch.Tensor
    weight: torch.Tensor
    radius: float


@functools.lru_cache(maxsize=16)
def _problem_data(grid: tuple[int, int, int], seed: int) -> ProblemData:
    generator = torch.Generator().manual_seed(seed)
    nz, ny, nx = grid
    state = 1.0 / 19.0 + 1e-3 * torch.randn(
        (19, nz, ny, nx), generator=generator, dtype=DTYPE
    )
    probe = torch.randn((19, nz, ny, nx), generator=generator, dtype=DTYPE)
    zz, yy, xx = torch.meshgrid(
        torch.arange(nz, dtype=DTYPE),
        torch.arange(ny, dtype=DTYPE),
        torch.arange(nx, dtype=DTYPE),
        indexing="ij",
    )
    center = tuple((n - 1.0) / 2.0 for n in grid)
    radius = 0.22 * min(grid)
    distance2 = (zz - center[0]) ** 2 + (yy - center[1]) ** 2 + (xx - center[2]) ** 2
    mask = distance2 <= radius * radius
    phase = (xx - center[2]) + 0.7 * (yy - center[1]) + 0.3 * (zz - center[0])
    weight = 0.5 + 0.2 * torch.tanh(phase)
    return ProblemData(state=state, probe=probe, mask=mask, weight=weight, radius=radius)


class _FixedWeightGeometry:
    """Eager-chain adapter that exposes a leaf weight field as a soft geometry."""

    def __init__(self, weight: torch.Tensor) -> None:
        self.weight = weight

    def fluid_weight(
        self, nz: int, ny: int, nx: int, *, dtype: torch.dtype, device: torch.device
    ) -> torch.Tensor:
        del nz, ny, nx
        return self.weight.to(dtype=dtype, device=device)


def _base_value(kind: str, scenario: Scenario, data: ProblemData) -> float | torch.Tensor:
    if kind == "tau":
        return 0.8
    if kind == "rate1":
        return 1.19
    if kind == "rate2":
        return 1.54
    if kind == "state":
        return data.state
    if kind == "geometry":
        return data.radius
    if kind == "inlet":
        return 0.03
    if kind == "weight":
        return data.weight
    raise ValueError(f"unknown parameter kind: {kind}")


def _make_leaves(
    scenario: Scenario, collision: str, deltas: dict[str, torch.Tensor] | None
) -> dict[str, torch.Tensor]:
    del collision
    data = _problem_data(scenario.grid, SEED)
    deltas = {} if deltas is None else deltas
    leaves: dict[str, torch.Tensor] = {}
    for kind in scenario.kinds:
        base = _base_value(kind, scenario, data)
        delta = deltas.get(kind, 0.0)
        if isinstance(base, torch.Tensor):
            value = base + delta
            leaves[kind] = value.detach().clone().requires_grad_(True)
        else:
            value = torch.tensor(float(base) + float(delta), dtype=DTYPE)
            leaves[kind] = value.requires_grad_(True)
    return leaves


def _collision_rates(collision: str, leaves: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    if collision == "mrt":
        return {"s_e": leaves["rate1"], "s_eps": leaves["rate2"]}
    if collision == "cumulant":
        return {"omega_b": leaves["rate1"], "omega_even": leaves["rate2"]}
    raise ValueError(f"unknown collision: {collision}")


def _run_chain(
    scenario: Scenario, collision: str, chain: str, leaves: dict[str, torch.Tensor]
) -> torch.Tensor:
    data = _problem_data(scenario.grid, SEED)
    center = tuple((n - 1.0) / 2.0 for n in scenario.grid)
    geometry = (
        SoftGeometry(
            center=center,
            size=(leaves["geometry"],),
            epsilon=0.5,
        )
        if scenario.solid == "geometry"
        else None
    )
    rates = _collision_rates(collision, leaves)

    if chain == "gemm":
        step = differentiable_step_gemm
        kwargs = {"collision": collision, "collision_rates": rates}
        if scenario.solid == "hard":
            kwargs["mask"] = data.mask
        elif scenario.solid == "geometry":
            kwargs["soft"] = geometry
        elif scenario.solid == "weight":
            kwargs["weight"] = leaves["weight"]
    elif chain == "eager":
        if collision == "mrt":
            def collide(f, tau):
                return collide_mrt3d_fused(f, tau, **rates)
        else:
            def collide(f, tau):
                return collide_cumulant_d3q19(f, tau, **rates)

        step = differentiable_step
        kwargs = {"collide": collide}
        if scenario.solid == "hard":
            kwargs["mask"] = data.mask
        elif scenario.solid == "geometry":
            kwargs["soft"] = geometry
        elif scenario.solid == "weight":
            kwargs["soft"] = _FixedWeightGeometry(leaves["weight"])
    else:
        raise ValueError(f"unknown chain: {chain}")

    if scenario.closures:
        kwargs["inlet"] = InletSpec(ux=leaves["inlet"], method="equilibrium")
        kwargs["outlet"] = OutletSpec(method="convective")
        kwargs["walls"] = WallSpec(method="free-slip")

    state = leaves["state"]
    outlet_prev = None
    for _ in range(scenario.steps):
        state, probe = step(
            state,
            leaves["tau"],
            return_probe=True,
            outlet_prev=outlet_prev,
            **kwargs,
        )
        if scenario.closures:
            outlet_prev = probe[..., -1:]
    return state


def _run_problem(
    scenario: Scenario,
    collision: str,
    chain: str,
    deltas: dict[str, torch.Tensor] | None = None,
    *,
    create_graph: bool = False,
    need_grad: bool = True,
):
    leaves = _make_leaves(scenario, collision, deltas)
    output = _run_chain(scenario, collision, chain, leaves)
    probe = _problem_data(scenario.grid, SEED).probe
    loss = (probe * output).sum() / output.numel()
    ordered = [leaves[kind] for kind in scenario.kinds]
    grads = (
        torch.autograd.grad(loss, ordered, create_graph=create_graph)
        if need_grad
        else None
    )
    return loss, ordered, grads


def _direction(kind: str, scenario: Scenario) -> torch.Tensor:
    if kind in {"state", "weight"}:
        data = _problem_data(scenario.grid, SEED)
        shape = data.state.shape if kind == "state" else data.weight.shape
        seed = SEED + (17 if kind == "state" else 29)
        generator = torch.Generator().manual_seed(seed)
        value = torch.randn(shape, generator=generator, dtype=DTYPE)
        return value / value.norm()
    return torch.tensor(1.0, dtype=DTYPE)


def _norm(blocks: Iterable[torch.Tensor]) -> float:
    return math.sqrt(sum(float(block.detach().pow(2).sum()) for block in blocks))


def _relative_l2(left: Iterable[torch.Tensor], right: Iterable[torch.Tensor]) -> float:
    left = list(left)
    right = list(right)
    numerator = _norm(a - b for a, b in zip(left, right, strict=True))
    denominator = max(_norm(left), _norm(right), 1e-300)
    return numerator / denominator


def _per_leaf_relative_l2(
    left: Iterable[torch.Tensor], right: Iterable[torch.Tensor]
) -> list[float]:
    return [
        float((a - b).norm()) / max(float(a.norm()), float(b.norm()), 1e-300)
        for a, b in zip(left, right, strict=True)
    ]


def evaluate_case(scenario: Scenario, collision: str, kind: str) -> dict:
    """Evaluate one predeclared parameter direction for one scenario and collision."""
    if kind not in scenario.kinds:
        raise ValueError(f"{kind} is not a parameter of scenario {scenario.name}")
    direction = _direction(kind, scenario)
    index = scenario.kinds.index(kind)

    base = {}
    for chain in ("gemm", "eager"):
        loss, leaves, grads = _run_problem(
            scenario, collision, chain, create_graph=True
        )
        directional_gradient = (grads[index] * direction).sum()
        raw_hvp = torch.autograd.grad(directional_gradient, leaves, allow_unused=True)
        # Some cross derivatives are structurally zero (for example tau and s_e
        # occupy disjoint diagonal entries of the MRT relaxation matrix).  Autograd
        # reports those blocks as unused; they are exact zero HVP blocks.
        hvp = [
            torch.zeros_like(leaf) if block is None else block
            for leaf, block in zip(leaves, raw_hvp, strict=True)
        ]
        base[chain] = {"loss": loss, "leaves": leaves, "grads": grads, "hvp": hvp}

    plus = _run_problem(scenario, collision, "gemm", {kind: FD_H * direction})[2]
    minus = _run_problem(scenario, collision, "gemm", {kind: -FD_H * direction})[2]
    fd_hvp = [(a - b) / (2.0 * FD_H) for a, b in zip(plus, minus, strict=True)]

    loss0 = base["gemm"]["loss"]
    loss_plus = _run_problem(
        scenario, collision, "gemm", {kind: D2_H * direction}, need_grad=False
    )[0]
    loss_minus = _run_problem(
        scenario, collision, "gemm", {kind: -D2_H * direction}, need_grad=False
    )[0]
    half = D2_H / 2.0
    loss_plus_half = _run_problem(
        scenario, collision, "gemm", {kind: half * direction}, need_grad=False
    )[0]
    loss_minus_half = _run_problem(
        scenario, collision, "gemm", {kind: -half * direction}, need_grad=False
    )[0]
    d2_h = (loss_plus - 2.0 * loss0 + loss_minus) / (D2_H * D2_H)
    d2_half = (loss_plus_half - 2.0 * loss0 + loss_minus_half) / (half * half)
    d2_richardson = (4.0 * d2_half - d2_h) / 3.0

    hvp_gemm = base["gemm"]["hvp"]
    hvp_eager = base["eager"]["hvp"]
    grads_gemm = base["gemm"]["grads"]
    grads_eager = base["eager"]["grads"]
    hvp_fd_rel = _relative_l2(hvp_gemm, fd_hvp)
    hvp_chain_rel = _relative_l2(hvp_gemm, hvp_eager)
    grad_chain_rel = _relative_l2(grads_gemm, grads_eager)
    v_dot_hv = float((direction * hvp_gemm[index]).sum())
    d2_value = float(d2_richardson)
    scalar_scale = max(abs(v_dot_hv), abs(d2_value), 1e-3 * _norm(hvp_gemm), 1e-300)
    scalar_second_rel = abs(v_dot_hv - d2_value) / scalar_scale

    metrics = {
        "hvp_fd_rel_l2": hvp_fd_rel,
        "hvp_chain_rel_l2": hvp_chain_rel,
        "grad_chain_rel_l2": grad_chain_rel,
        "scalar_second_rel": scalar_second_rel,
    }
    finite = all(math.isfinite(value) for value in metrics.values())
    passed = (
        finite
        and hvp_fd_rel <= HVP_FD_LIMIT
        and hvp_chain_rel <= HVP_CHAIN_LIMIT
        and grad_chain_rel <= GRAD_CHAIN_LIMIT
        and scalar_second_rel <= SCALAR_SECOND_LIMIT
    )
    return {
        "scenario": scenario.name,
        "collision": collision,
        "kind": kind,
        "steps": scenario.steps,
        "grid": list(scenario.grid),
        "solid": scenario.solid,
        "closures": scenario.closures,
        "metrics": metrics,
        "hvp_fd_per_leaf_rel_l2": _per_leaf_relative_l2(hvp_gemm, fd_hvp),
        "hvp_norm": _norm(hvp_gemm),
        "fd_hvp_norm": _norm(fd_hvp),
        "v_dot_hv": v_dot_hv,
        "d2_richardson": d2_value,
        "pass": bool(passed),
    }


def _summary(rows: list[dict]) -> dict:
    keys = ("hvp_fd_rel_l2", "hvp_chain_rel_l2", "grad_chain_rel_l2", "scalar_second_rel")
    return {
        "cases": len(rows),
        "passed": sum(bool(row["pass"]) for row in rows),
        "failed": sum(not bool(row["pass"]) for row in rows),
        "all_pass": all(bool(row["pass"]) for row in rows),
        "max": {key: max((row["metrics"][key] for row in rows), default=0.0) for key in keys},
    }


def run_all(
    scenarios: Iterable[Scenario] = SCENARIOS, collisions: Iterable[str] = ("mrt", "cumulant")
) -> dict:
    scenarios = tuple(scenarios)
    collisions = tuple(collisions)
    rows = [
        evaluate_case(scenario, collision, kind)
        for scenario in scenarios
        for collision in collisions
        for kind in scenario.kinds
    ]
    summary = _summary(rows)
    return {
        "schema": SCHEMA,
        "task_key": TASK_KEY,
        "config": {
            "dtype": "float64",
            "seed": SEED,
            "fd_h": FD_H,
            "d2_h": D2_H,
            "loss": "sum(probe * f_final) / number_of_populations",
            "scenarios": [
                {
                    "name": scenario.name,
                    "steps": scenario.steps,
                    "solid": scenario.solid,
                    "closures": scenario.closures,
                    "grid": list(scenario.grid),
                    "kinds": list(scenario.kinds),
                }
                for scenario in scenarios
            ],
            "collisions": list(collisions),
        },
        "thresholds": {
            "hvp_fd_rel_l2": HVP_FD_LIMIT,
            "hvp_chain_rel_l2": HVP_CHAIN_LIMIT,
            "grad_chain_rel_l2": GRAD_CHAIN_LIMIT,
            "scalar_second_rel": SCALAR_SECOND_LIMIT,
        },
        "summary": summary,
        "rows": rows,
        "verdict": {
            "pass": bool(summary["all_pass"]),
            "review_status": "pending_independent_review",
        },
    }


def verify_payload(payload: dict) -> dict:
    """Fail closed on schema, coverage, threshold, or summary inconsistencies."""
    if payload.get("schema") != SCHEMA:
        raise ValueError("unexpected schema")
    if payload.get("task_key") != TASK_KEY:
        raise ValueError("unexpected task key")
    expected_thresholds = {
        "hvp_fd_rel_l2": HVP_FD_LIMIT,
        "hvp_chain_rel_l2": HVP_CHAIN_LIMIT,
        "grad_chain_rel_l2": GRAD_CHAIN_LIMIT,
        "scalar_second_rel": SCALAR_SECOND_LIMIT,
    }
    thresholds = payload.get("thresholds")
    if thresholds != expected_thresholds:
        raise ValueError("thresholds do not match the declared gate")
    config = payload.get("config", {})
    if config.get("dtype") != "float64" or config.get("seed") != SEED:
        raise ValueError("unexpected numerical configuration")
    if config.get("fd_h") != FD_H or config.get("d2_h") != D2_H:
        raise ValueError("unexpected finite-difference configuration")

    expected_keys = []
    scenario_meta = {}
    for scenario in config.get("scenarios", []):
        scenario_meta[scenario["name"]] = scenario
        for collision in config.get("collisions", []):
            for kind in scenario["kinds"]:
                expected_keys.append((scenario["name"], collision, kind))
    rows = payload.get("rows")
    if not isinstance(rows, list) or not rows:
        raise ValueError("rows must be a non-empty list")
    actual_keys = [(row.get("scenario"), row.get("collision"), row.get("kind")) for row in rows]
    if actual_keys != expected_keys:
        raise ValueError("row coverage or order does not match the declared configuration")

    recomputed = []
    for row in rows:
        meta = scenario_meta[row["scenario"]]
        if (
            row.get("steps") != meta["steps"]
            or row.get("grid") != meta["grid"]
            or row.get("solid") != meta["solid"]
            or row.get("closures") != meta["closures"]
        ):
            raise ValueError(f"row metadata mismatch: {row['scenario']}/{row['collision']}/{row['kind']}")
        metrics = row["metrics"]
        expected = (
            all(math.isfinite(float(value)) for value in metrics.values())
            and metrics["hvp_fd_rel_l2"] <= thresholds["hvp_fd_rel_l2"]
            and metrics["hvp_chain_rel_l2"] <= thresholds["hvp_chain_rel_l2"]
            and metrics["grad_chain_rel_l2"] <= thresholds["grad_chain_rel_l2"]
            and metrics["scalar_second_rel"] <= thresholds["scalar_second_rel"]
        )
        if bool(row["pass"]) != bool(expected):
            raise ValueError(f"row verdict mismatch: {row['scenario']}/{row['collision']}/{row['kind']}")
        recomputed.append(expected)
    summary = _summary(rows)
    if payload.get("summary") != summary:
        raise ValueError("summary does not match rows")
    if payload.get("verdict", {}).get("pass") != bool(all(recomputed)):
        raise ValueError("verdict does not match rows")
    return summary


def render_markdown(payload: dict) -> str:
    config = payload["config"]
    summary = payload["summary"]
    lines = [
        "# Second-order AD gate for MRT and cumulant GEMM steps",
        "",
        "## Scope",
        "",
        f"- Schema: `{payload['schema']}`",
        f"- Cases: {summary['cases']}; passed: {summary['passed']}; failed: {summary['failed']}",
        f"- Precision: {config['dtype']}; seed: {config['seed']}",
        f"- Finite-difference steps: gradient `{config['fd_h']:.0e}`, scalar loss `{config['d2_h']:.0e}`",
        "- Loss: `sum(probe * f_final) / number_of_populations` with a fixed seeded probe.",
        "- The gate covers double backward through MRT and cumulant collision, periodic streaming, hard/soft solids, and boundary closures on small synthetic D3Q19 states.",
        "",
        "## Method",
        "",
        "For each parameter direction `v`, the gate computes `Hv` by double backward and compares it with",
        "`(grad(theta + h v) - grad(theta - h v)) / (2h)`.  It also compares `v.Hv` with a",
        "Richardson-extrapolated central difference of the scalar loss.  GEMM-step gradients and HVPs",
        "are finally compared with the eager chain.  The predeclared limits are:",
        "",
        "| metric | limit |",
        "|---|---:|",
    ]
    for key, value in payload["thresholds"].items():
        lines.append(f"| `{key}` | {value:.0e} |")
    lines.extend(
        [
            "",
            "## Results",
            "",
            "| scenario | collision | kind | HVP vs FD | HVP chain | grad chain | scalar D2 | pass |",
            "|---|---|---|---:|---:|---:|---:|:---:|",
        ]
    )
    for row in payload["rows"]:
        metrics = row["metrics"]
        lines.append(
            f"| {row['scenario']} | {row['collision']} | {row['kind']} | "
            f"{metrics['hvp_fd_rel_l2']:.3e} | {metrics['hvp_chain_rel_l2']:.3e} | "
            f"{metrics['grad_chain_rel_l2']:.3e} | {metrics['scalar_second_rel']:.3e} | "
            f"{'yes' if row['pass'] else 'no'} |"
        )
    lines.extend(
        [
            "",
            "## Interpretation and limits",
            "",
            "A pass establishes second-order numerical consistency for the declared synthetic cases only.",
            "It does not validate a physical flow, grid convergence, or production-scale stability.",
            "The cumulant `omega_odd` option is intentionally excluded because the D3Q19 kernel does not",
            "use it; the tested cumulant rates are `omega_b` and `omega_even`.",
            "",
            "## Reproduction",
            "",
            "```bash",
            "PYTHONPATH=src python3 tools/theme_adapp_1229_1804_58_second_order_mrt_cumulant.py \\",
            "    --json docs/theme_adapp_1229_1804_58/results.json \\",
            "    --md docs/theme_adapp_1229_1804_58/report.md",
            "PYTHONPATH=src python3 tools/theme_adapp_1229_1804_58_second_order_mrt_cumulant.py \\",
            "    --verify docs/theme_adapp_1229_1804_58/results.json",
            "```",
            "",
            "Review status: pending independent review.",
            "",
        ]
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--json", type=Path, default=Path("docs/theme_adapp_1229_1804_58/results.json"))
    parser.add_argument("--md", type=Path, default=Path("docs/theme_adapp_1229_1804_58/report.md"))
    parser.add_argument("--verify", type=Path)
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    if args.verify is not None:
        payload = json.loads(args.verify.read_text(encoding="utf-8"))
        summary = verify_payload(payload)
        print(json.dumps({"verified": str(args.verify), "summary": summary}, indent=2))
        return 0 if summary["all_pass"] else 1
    payload = run_all()
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.md.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    args.md.write_text(render_markdown(payload), encoding="utf-8")
    print(json.dumps({"results": str(args.json), "summary": payload["summary"]}, indent=2))
    return 0 if payload["verdict"]["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
