#!/usr/bin/env python3
"""Same-process A/B benchmark for slice-copy versus roll-stream GEMM AD steps."""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import time
from pathlib import Path

import torch

from tensorlbm.gemm_step import differentiable_step_gemm
from tensorlbm.soft_geometry import SoftGeometry
from tensorlbm.theme_adapp_1230_0850_71_roll_step import differentiable_step_gemm_roll

SCOPES = ("periodic", "band", "full")
IMPLEMENTATIONS = {
    "reference": differentiable_step_gemm,
    "roll": differentiable_step_gemm_roll,
}
REQUIRED_REDUCTION = 0.10
REQUIRED_SCOPES = 2
MAX_FD_RELATIVE_ERROR = 1.0e-6


def _case(scope: str, n: int, dtype: torch.dtype, seed: int):
    generator = torch.Generator().manual_seed(seed)
    f = torch.rand((19, n, n, n), generator=generator, dtype=dtype) + 1.0
    if scope == "periodic":
        return f, None
    center = ((n - 1) / 2.0,) * 3
    if scope == "band":
        geometry = SoftGeometry(kind="sphere", center=center, size=(1.2,), epsilon=0.2)
    elif scope == "full":
        geometry = SoftGeometry(kind="sphere", center=center, size=(2.0,), epsilon=1.0)
    else:  # pragma: no cover - fixed scope list
        raise ValueError(scope)
    weight = geometry.fluid_weight(n, n, n, dtype=dtype, device="cpu")
    return f, weight.requires_grad_(True)


def _loss(out: torch.Tensor, probe: torch.Tensor) -> torch.Tensor:
    return (out * probe).sum() + 1.0e-3 * out.square().sum()


def _timed(fn, f: torch.Tensor, weight: torch.Tensor | None, iterations: int = 1):
    forward_s = 0.0
    backward_s = 0.0
    grads = None
    for _ in range(iterations):
        x = f.clone().requires_grad_(True)
        inputs = [x] if weight is None else [x, weight]
        kwargs = {} if weight is None else {"weight": weight}
        start = time.perf_counter()
        out, probe = fn(x, 0.8, return_probe=True, **kwargs)
        middle = time.perf_counter()
        grads = torch.autograd.grad(_loss(out, probe), inputs)
        end = time.perf_counter()
        forward_s += middle - start
        backward_s += end - middle
    return {
        "forward_us": forward_s * 1.0e6 / iterations,
        "backward_us": backward_s * 1.0e6 / iterations,
        "total_us": (forward_s + backward_s) * 1.0e6 / iterations,
    }, grads


def _summary(samples: list[dict]) -> dict:
    return {
        key: {
            "median_us": statistics.median(row[key] for row in samples),
            "min_us": min(row[key] for row in samples),
            "max_us": max(row[key] for row in samples),
            "count": len(samples),
            "samples_us": [row[key] for row in samples],
        }
        for key in ("forward_us", "backward_us", "total_us")
    }


def _parity(scope: str, f, weight, dtype: torch.densor = torch.float64):
    records = {}
    vector = torch.randn_like(f)
    for name, fn in IMPLEMENTATIONS.items():
        x = f.clone().requires_grad_(True)
        w = None if weight is None else weight.detach().clone().requires_grad_(True)
        tau = torch.tensor(0.8, dtype=dtype, requires_grad=True)
        kwargs = {} if w is None else {"weight": w}
        out, probe = fn(x, tau, return_probe=True, **kwargs)
        inputs = [x, tau] if w is None else [x, tau, w]
        grads = torch.autograd.grad(_loss(out, probe), inputs, create_graph=True)
        hvp = torch.autograd.grad((grads[0] * vector).sum(), x)[0]
        records[name] = {
            "out": out.detach(),
            "probe": probe.detach(),
            "grads": tuple(g.detach() for g in grads),
            "hvp": hvp.detach(),
        }
    ref, got = records["reference"], records["roll"]
    return {
        "forward_bitwise": torch.equal(ref["out"], got["out"]),
        "probe_bitwise": torch.equal(ref["probe"], got["probe"]),
        "state_gradient_bitwise": torch.equal(ref["grads"][0], got["grads"][0]),
        "tau_gradient_bitwise": torch.equal(ref["grads"][1], got["grads"][1]),
        "weight_gradient_bitwise": (
            True
            if weight is None
            else torch.equal(ref["grads"][2], got["grads"][2])
        ),
        "hvp_bitwise": torch.equal(ref["hvp"], got["hvp"]),
        "forward_max_abs_diff": float((ref["out"] - got["out"]).abs().max()),
        "state_gradient_max_abs_diff": float((ref["grads"][0] - got["grads"][0]).abs().max()),
        "hvp_max_abs_diff": float((ref["hvp"] - got["hvp"]).abs().max()),
    }


def _finite_difference(f, weight):
    x = f.clone().requires_grad_(True)
    kwargs = {} if weight is None else {"weight": weight.detach()}
    out, probe = differentiable_step_gemm_roll(x, 0.8, return_probe=True, **kwargs)
    grad = torch.autograd.grad(_loss(out, probe), x)[0]
    direction = torch.randn_like(f)
    ad = float((grad * direction).sum())
    h = 1.0e-6
    with torch.no_grad():
        plus, probe_plus = differentiable_step_gemm_roll(
            f + h * direction, 0.8, return_probe=True, **kwargs
        )
        minus, probe_minus = differentiable_step_gemm_roll(
            f - h * direction, 0.8, return_probe=True, **kwargs
        )
        fd = float((_loss(plus, probe_plus) - _loss(minus, probe_minus)) / (2.0 * h))
    return {
        "step": h,
        "ad_directional": ad,
        "fd_directional": fd,
        "relative_error": abs(ad - fd) / max(abs(ad), abs(fd), 1.0e-30),
    }



def _suboff_parity():
    from tensorlbm.autograd_path import obstacle_force, rollout
    from tensorlbm.diff_voxelize import DIFF_PARAM_NAMES
    from tensorlbm.suboff_ad import SuboffAdConfig, SuboffAdGeometry, initial_field

    def run(step_fn):
        config = SuboffAdConfig(
            L=12.0, n_steps=2, device="cpu", dtype="float64", mults={}, checkpoint=False
        )
        geometry = SuboffAdGeometry(
            config.grid, config.mults, device="cpu", dtype=torch.float64, weight_dtype="float64"
        )
        weight = geometry.fluid_weight(
            config.grid.nz, config.grid.ny, config.grid.nx, dtype=torch.float64, device="cpu"
        )
        f0 = initial_field(weight, config)
        inlet, outlet, walls = config.specs
        final, probes = rollout(
            f0,
            config.n_steps,
            config.tau,
            step_fn=step_fn,
            step_kwargs={"weight": weight, "form": "split"},
            return_probes=True,
            inlet=inlet,
            outlet=outlet,
            walls=walls,
        )
        solid = 1.0 - weight
        force = torch.stack([obstacle_force(probe, solid)[0] for probe in probes]).mean()
        drag = config.drag_coefficient(force, r_over_l=geometry.params.r_over_l)
        params = [getattr(geometry.params, name) for name in DIFF_PARAM_NAMES]
        grads = torch.autograd.grad(drag, params, allow_unused=True)
        return {
            "drag": drag.detach(),
            "final": final.detach(),
            "probes": tuple(probe.detach() for probe in probes),
            "grads": tuple(None if grad is None else grad.detach() for grad in grads),
        }

    reference = run(differentiable_step_gemm)
    roll = run(differentiable_step_gemm_roll)
    gradient_rows = []
    gradients_bitwise = True
    for name, expected, actual in zip(DIFF_PARAM_NAMES, reference["grads"], roll["grads"], strict=True):
        if expected is None:
            equal = actual is None
            expected_value = None
            actual_value = None
        else:
            equal = torch.equal(expected, actual)
            expected_value = float(expected)
            actual_value = float(actual)
        gradients_bitwise = gradients_bitwise and equal
        gradient_rows.append(
            {
                "parameter": name,
                "reference": expected_value,
                "roll": actual_value,
                "bitwise": equal,
            }
        )
    return {
        "config": {"L": 12.0, "n_steps": 2, "dtype": "float64"},
        "drag_coefficient_reference": float(reference["drag"]),
        "drag_coefficient_roll": float(roll["drag"]),
        "drag_bitwise": torch.equal(reference["drag"], roll["drag"]),
        "final_state_bitwise": torch.equal(reference["final"], roll["final"]),
        "probes_bitwise": all(
            torch.equal(expected, actual)
            for expected, actual in zip(reference["probes"], roll["probes"], strict=True)
        ),
        "geometry_gradients_bitwise": gradients_bitwise,
        "geometry_gradients": gradient_rows,
    }

def run_benchmark(n: int, iterations: int, repeats: int, warmup: int, seed: int) -> dict:
    torch.set_num_threads(1)
    dtype = torch.float64
    rows = []
    for scope in SCOPES:
        f, weight = _case(scope, n, dtype, seed + SCOPES.index(scope))
        for fn in IMPLEMENTATIONS.values():
            for _ in range(warmup):
                _timed(fn, f, weight)
        samples = {name: [] for name in IMPLEMENTATIONS}
        order = list(IMPLEMENTATIONS)
        for repeat in range(repeats):
            offset = repeat % len(order)
            rotated = order[offset:] + order[:offset]
            for name in rotated:
                timing, _ = _timed(IMPLEMENTATIONS[name], f, weight, iterations)
                samples[name].append(timing)
        ref = _summary(samples["reference"])
        roll = _summary(samples["roll"])
        reduction = 1.0 - roll["total_us"]["median_us"] / ref["total_us"]["median_us"]
        rows.append(
            {
                "scope": scope,
                "shape": [n, n, n],
                "reference": ref,
                "roll": roll,
                "total_reduction": reduction,
                "parity": _parity(scope, f, weight, dtype),
                "finite_difference": _finite_difference(f, weight),
            }
        )
    performance_scopes = sum(row["total_reduction"] >= REQUIRED_REDUCTION for row in rows)
    parity_pass = all(
        all(value for key, value in row["parity"].items() if key.endswith("bitwise"))
        for row in rows
    )
    fd_pass = all(
        row["finite_difference"]["relative_error"] <= MAX_FD_RELATIVE_ERROR for row in rows
    )
    suboff = _suboff_parity()
    suboff_pass = (
        suboff["drag_bitwise"]
        and suboff["final_state_bitwise"]
        and suboff["probes_bitwise"]
        and suboff["geometry_gradients_bitwise"]
    )
    return {
        "schema": "theme-adapp-1230-0850-71-roll-stream-benchmark/v1",
        "source_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        "config": {
            "dtype": "float64",
            "device": "cpu",
            "threads": torch.get_num_threads(),
            "iterations_per_repeat": iterations,
            "repeats": repeats,
            "warmup_per_scope": warmup,
            "seed": seed,
            "measurement_order": "rotating deterministic implementation order",
            "required_reduction": REQUIRED_REDUCTION,
            "required_scopes": REQUIRED_SCOPES,
            "max_fd_relative_error": MAX_FD_RELATIVE_ERROR,
        },
        "environment": {"torch_version": torch.__version__},
        "rows": rows,
        "suboff_parity": suboff,
        "gate": {
            "performance_scopes": performance_scopes,
            "parity_pass": parity_pass,
            "fd_pass": fd_pass,
            "suboff_pass": suboff_pass,
            "pass": performance_scopes >= REQUIRED_SCOPES and parity_pass and fd_pass and suboff_pass,
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--n", type=int, default=8)
    parser.add_argument("--iterations", type=int, default=120)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--seed", type=int, default=71)
    args = parser.parse_args()
    result = run_benchmark(args.n, args.iterations, args.repeats, args.warmup, args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    for row in result["rows"]:
        print(
            f"{row['scope']}: reference={row['reference']['total_us']['median_us']:.3f} us "
            f"roll={row['roll']['total_us']['median_us']:.3f} us "
            f"reduction={100.0 * row['total_reduction']:.3f}% "
            f"fd_rel={row['finite_difference']['relative_error']:.3e}"
        )
    print("suboff", json.dumps({k: result["suboff_parity"][k] for k in ("drag_coefficient_reference", "drag_coefficient_roll", "drag_bitwise", "geometry_gradients_bitwise")}, sort_keys=True))
    print(json.dumps(result["gate"], sort_keys=True))
    return 0 if result["gate"]["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
