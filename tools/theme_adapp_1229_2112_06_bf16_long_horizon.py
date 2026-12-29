"""Long-horizon error envelope for BF16-quantized D3Q19 step VJPs.

The forward pass is always the exact FP64 GEMM step.  Only the first-order
backward matrix products are quantized.  This probe extends the archived
40-step check to 320 steps on three independent initial states and compares
single BF16, split BF16 with FP32/FP64 accumulation, and triple-split BF16.

The split-BF16 envelope is empirical and predeclared, not a theorem about the
nonlinear rollout Jacobian.  Relative-L2 error is reported alongside absolute
error because relative error is ill-conditioned when the reference gradient
nearly cancels.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
from pathlib import Path
from typing import Callable

import torch

from tensorlbm.gemm_step import differentiable_step_gemm
from tools.theme_adapp_1229_1559_63_bf16_vjp import (
    _bf16_fp64_mm,
    _bf16_split_fp32_mm,
    _bf16_split_fp64_mm,
    _exact_mm,
    _initial_state,
    _relative_l2,
    use_mm_backend,
)
from tools.theme_adapp_1229_1727_26_bf16_vjp_both_operands import make_mm_backend


SCHEMA = "tensorlbm.bf16-vjp-long-horizon/v1"
CHECKPOINTS = (1, 10, 40, 80, 160, 320)
DEFAULT_SEEDS = (8201, 8202, 8203)
SPLIT_ENVELOPE_INTERCEPT = 2.0e-5
SPLIT_ENVELOPE_SLOPE = 5.0e-6
ACCUMULATION_DELTA_LIMIT = 5.0e-4
TRIPLE_RELATIVE_LIMIT = 5.0e-6
SINGLE_CONTROL_LIMIT = 5.0e-2
MASS_DRIFT_LIMIT = 1.0e-9
MOMENTUM_DRIFT_LIMIT = 1.0e-11

MatrixBackend = Callable[[torch.Tensor, torch.Tensor, str], torch.Tensor]


def split_envelope(steps: int) -> float:
    """Predeclared empirical relative-L2 envelope for split-BF16 VJPs."""
    if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1:
        raise ValueError("steps must be a positive integer")
    return SPLIT_ENVELOPE_INTERCEPT + SPLIT_ENVELOPE_SLOPE * steps


def _validate_contract(shape: tuple[int, int, int], seeds: tuple[int, ...], checkpoints: tuple[int, ...]) -> None:
    if len(shape) != 3 or any(isinstance(n, bool) or not isinstance(n, int) or n < 3 for n in shape):
        raise ValueError("shape must contain three integers >= 3")
    if not seeds or any(isinstance(seed, bool) or not isinstance(seed, int) for seed in seeds):
        raise ValueError("seeds must be a non-empty sequence of integers")
    if len(set(seeds)) != len(seeds):
        raise ValueError("seeds must be unique")
    if not checkpoints or any(isinstance(n, bool) or not isinstance(n, int) or n < 1 for n in checkpoints):
        raise ValueError("checkpoints must be positive integers")
    if tuple(sorted(set(checkpoints))) != checkpoints:
        raise ValueError("checkpoints must be strictly increasing")


def _probe(shape: tuple[int, int, int], seed: int = 90421) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randn((19,) + shape, generator=generator, dtype=torch.float64)


def _loss(f: torch.Tensor, probe: torch.Tensor) -> torch.Tensor:
    return (f * probe).sum() + 1.0e-3 * f.square().mean()


def _rollout_checkpoints(
    f0: torch.Tensor,
    tau: float,
    steps: int,
    checkpoints: tuple[int, ...],
    probe: torch.Tensor,
    backend: MatrixBackend,
) -> dict[str, object]:
    """Run one forward graph and differentiate each checkpoint loss."""
    from tensorlbm.d3q19 import C

    f = f0
    mass0 = f.detach().sum()
    momentum0 = torch.einsum("qc,qijk->c", C.to(f.dtype), f.detach())
    max_mass_drift = 0.0
    max_momentum_drift = 0.0
    losses: dict[int, torch.Tensor] = {}
    checkpoint_set = set(checkpoints)
    with use_mm_backend(backend):
        for step in range(1, steps + 1):
            f = differentiable_step_gemm(
                f,
                tau,
                None,
                form="split",
                backward_precision="float64" if backend is _exact_mm else "bfloat16",
            )
            mass = f.detach().sum()
            momentum = torch.einsum("qc,qijk->c", C.to(f.dtype), f.detach())
            max_mass_drift = max(max_mass_drift, abs(float(mass - mass0)))
            max_momentum_drift = max(
                max_momentum_drift, float(torch.linalg.vector_norm(momentum - momentum0))
            )
            if step in checkpoint_set:
                losses[step] = _loss(f, probe)

    gradients: dict[int, torch.Tensor] = {}
    ordered = sorted(losses)
    for index, step in enumerate(ordered):
        (gradient,) = torch.autograd.grad(
            losses[step], f0, retain_graph=index + 1 < len(ordered)
        )
        gradients[step] = gradient.detach()

    return {
        "losses": {step: losses[step].detach() for step in ordered},
        "gradients": gradients,
        "diagnostics": {
            "mass_abs_drift": max_mass_drift,
            "momentum_abs_drift": max_momentum_drift,
            "final_finite": bool(torch.isfinite(f).all()),
            "all_gradients_finite": all(bool(torch.isfinite(g).all()) for g in gradients.values()),
        },
    }


def _backend_family() -> dict[str, MatrixBackend]:
    return {
        "reference": _exact_mm,
        "single_bf16_fp64": _bf16_fp64_mm,
        "split_bf16_fp64": _bf16_split_fp64_mm,
        "split_bf16_fp32": _bf16_split_fp32_mm,
        "triple_bf16_fp64": make_mm_backend("fp64", terms=3),
    }


def _source_identity() -> dict[str, str]:
    root = Path(__file__).resolve().parents[1]
    paths = [
        root / "src/tensorlbm/gemm_step.py",
        root / "src/tensorlbm/mixed_ad.py",
        root / "tools/theme_adapp_1229_1559_63_bf16_vjp.py",
        root / "tools/theme_adapp_1229_1727_26_bf16_vjp_both_operands.py",
        Path(__file__).resolve(),
    ]
    identity: dict[str, str] = {}
    for path in paths:
        identity[path.relative_to(root).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    return identity


def run_probe(
    shape: tuple[int, int, int] = (6, 6, 6),
    seeds: tuple[int, ...] = DEFAULT_SEEDS,
    checkpoints: tuple[int, ...] = CHECKPOINTS,
    tau: float = 0.9,
) -> dict[str, object]:
    """Measure all predeclared long-horizon BF16 VJP comparisons."""
    _validate_contract(shape, seeds, checkpoints)
    if isinstance(tau, bool) or not isinstance(tau, (int, float)) or not math.isfinite(tau) or tau <= 0.5:
        raise ValueError("tau must be finite and greater than 0.5")

    backends = _backend_family()
    probe = _probe(shape)
    cases: list[dict[str, object]] = []
    for seed in seeds:
        runs = {
            name: _rollout_checkpoints(
                _initial_state(shape, seed), float(tau), max(checkpoints), checkpoints, probe, backend
            )
            for name, backend in backends.items()
        }
        reference = runs["reference"]
        for steps in checkpoints:
            reference_gradient = reference["gradients"][steps]
            relative = {
                name: _relative_l2(run["gradients"][steps], reference_gradient)
                for name, run in runs.items()
                if name != "reference"
            }
            absolute = {
                name: float(
                    torch.linalg.vector_norm(run["gradients"][steps] - reference_gradient)
                )
                for name, run in runs.items()
                if name != "reference"
            }
            losses_equal = all(
                bool(torch.equal(reference["losses"][steps], run["losses"][steps]))
                for run in runs.values()
            )
            diagnostics = {name: run["diagnostics"] for name, run in runs.items()}
            finite = all(
                item["final_finite"] and item["all_gradients_finite"] for item in diagnostics.values()
            )
            conservation = all(
                item["mass_abs_drift"] < MASS_DRIFT_LIMIT
                and item["momentum_abs_drift"] < MOMENTUM_DRIFT_LIMIT
                for item in diagnostics.values()
            )
            envelope = split_envelope(steps)
            accumulation_delta = _relative_l2(
                runs["split_bf16_fp32"]["gradients"][steps],
                runs["split_bf16_fp64"]["gradients"][steps],
            )
            single_control_failed = relative["single_bf16_fp64"] > SINGLE_CONTROL_LIMIT
            checkpoint_pass = bool(
                losses_equal
                and finite
                and conservation
                and relative["split_bf16_fp64"] <= envelope
                and relative["split_bf16_fp32"] <= envelope
                and accumulation_delta <= ACCUMULATION_DELTA_LIMIT
                and relative["triple_bf16_fp64"] <= TRIPLE_RELATIVE_LIMIT
                and (steps != 40 or single_control_failed)
            )
            cases.append(
                {
                    "seed": seed,
                    "steps": steps,
                    "loss_bitwise_equal": losses_equal,
                    "relative_l2": relative,
                    "absolute_l2": absolute,
                    "split_fp32_vs_fp64_accumulation_relative_l2": accumulation_delta,
                    "split_envelope": envelope,
                    "single_bf16_control_failed": single_control_failed,
                    "diagnostics": diagnostics,
                    "pass": checkpoint_pass,
                }
            )

    def first_step(predicate: Callable[[dict[str, object]], bool]) -> int | None:
        for case in cases:
            if predicate(case):
                return int(case["steps"])
        return None

    single_failure_step = first_step(lambda case: bool(case["single_bf16_control_failed"]))
    split_failure_step = first_step(
        lambda case: bool(case["relative_l2"]["split_bf16_fp64"] > case["split_envelope"])
    )
    triple_failure_step = first_step(
        lambda case: bool(case["relative_l2"]["triple_bf16_fp64"] > TRIPLE_RELATIVE_LIMIT)
    )
    accumulation_failure_step = first_step(
        lambda case: bool(
            case["split_fp32_vs_fp64_accumulation_relative_l2"] > ACCUMULATION_DELTA_LIMIT
        )
    )

    return {
        "schema": SCHEMA,
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "device": "cpu",
            "dtype": "float64",
        },
        "contract": {
            "shape": list(shape),
            "tau": float(tau),
            "seeds": list(seeds),
            "checkpoints": list(checkpoints),
            "probe_seed": 90421,
            "split_envelope": {
                "form": "intercept + slope * steps",
                "intercept": SPLIT_ENVELOPE_INTERCEPT,
                "slope": SPLIT_ENVELOPE_SLOPE,
                "status": "empirical_predeclared_not_a_jacobian_theorem",
            },
            "accumulation_delta_limit": ACCUMULATION_DELTA_LIMIT,
            "triple_relative_l2_limit": TRIPLE_RELATIVE_LIMIT,
            "single_control_limit": SINGLE_CONTROL_LIMIT,
            "mass_drift_limit": MASS_DRIFT_LIMIT,
            "momentum_drift_limit": MOMENTUM_DRIFT_LIMIT,
        },
        "source_sha256": _source_identity(),
        "cases": cases,
        "summary": {
            "case_count": len(cases),
            "all_pass": all(bool(case["pass"]) for case in cases),
            "single_bf16_first_control_failure_step": single_failure_step,
            "split_bf16_first_envelope_failure_step": split_failure_step,
            "triple_bf16_first_limit_failure_step": triple_failure_step,
            "accumulation_first_limit_failure_step": accumulation_failure_step,
            "max_split_bf16_fp64_relative_l2": max(
                float(case["relative_l2"]["split_bf16_fp64"]) for case in cases
            ),
            "max_split_bf16_fp32_relative_l2": max(
                float(case["relative_l2"]["split_bf16_fp32"]) for case in cases
            ),
            "max_accumulation_delta_relative_l2": max(
                float(case["split_fp32_vs_fp64_accumulation_relative_l2"]) for case in cases
            ),
            "max_triple_bf16_fp64_relative_l2": max(
                float(case["relative_l2"]["triple_bf16_fp64"]) for case in cases
            ),
        },
    }


def render_markdown(result: dict[str, object]) -> str:
    """Render the report with every numeric table entry injected from *result*."""
    contract = result["contract"]
    summary = result["summary"]
    lines = [
        "# BF16 VJP long-horizon error envelope",
        "",
        "## Scope and method",
        "",
        "This probe uses the real FP64 D3Q19 `differentiable_step_gemm` chain on a periodic "
        f"{contract['shape']} grid with `tau={contract['tau']}`. The forward pass is exact; "
        "only first-order backward matrix products are BF16-quantized. Three independent "
        "initial states are checked at 1, 10, 40, 80, 160, and 320 steps. The compared paths "
        "are single BF16, split BF16 with FP32 or FP64 accumulation, and triple-split BF16 "
        "with FP64 accumulation.",
        "",
        "The split-BF16 acceptance envelope is empirical and was declared before the run: "
        f"`relative_L2 <= {contract['split_envelope']['intercept']:.1e} + "
        f"{contract['split_envelope']['slope']:.1e} * steps`. It is not a theorem bounding "
        "the nonlinear rollout Jacobian. Relative-L2 error can amplify under cancellation, "
        "so absolute-L2 error is retained in the JSON evidence.",
        "",
        "## Results",
        "",
        "| seed | steps | single BF16 rel. L2 | split FP64 rel. L2 | split FP32 rel. L2 | "
        "FP32-vs-FP64 accum | triple FP64 rel. L2 | split envelope | pass |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|:---:|",
    ]
    for case in result["cases"]:
        relative = case["relative_l2"]
        lines.append(
            f"| {case['seed']} | {case['steps']} | {relative['single_bf16_fp64']:.9e} | "
            f"{relative['split_bf16_fp64']:.9e} | {relative['split_bf16_fp32']:.9e} | "
            f"{case['split_fp32_vs_fp64_accumulation_relative_l2']:.9e} | "
            f"{relative['triple_bf16_fp64']:.9e} | {case['split_envelope']:.9e} | "
            f"{'PASS' if case['pass'] else 'FAIL'} |"
        )
    lines.extend(
        [
            "",
            "## Predeclared gates",
            "",
            f"- All {summary['case_count']} cases pass: `{summary['all_pass']}`.",
            f"- Failed cases: `{[(case['seed'], case['steps']) for case in result['cases'] if not case['pass']]}`.",
            f"- Single-BF16 first exceeds the {contract['single_control_limit']:.1e} control "
            f"limit at step `{summary['single_bf16_first_control_failure_step']}`.",
            f"- Split-BF16 first exceeds its empirical envelope at step "
            f"`{summary['split_bf16_first_envelope_failure_step']}` (null means not observed).",
            f"- Triple-BF16 first exceeds {contract['triple_relative_l2_limit']:.1e} at step "
            f"`{summary['triple_bf16_first_limit_failure_step']}` (null means not observed).",
            f"- FP32-vs-FP64 accumulation first exceeds "
            f"{contract['accumulation_delta_limit']:.1e} at step "
            f"`{summary['accumulation_first_limit_failure_step']}` (null means not observed).",
            f"- Maximum split-FP64 relative L2: "
            f"`{summary['max_split_bf16_fp64_relative_l2']:.9e}`.",
            f"- Maximum accumulation delta: "
            f"`{summary['max_accumulation_delta_relative_l2']:.9e}`.",
            f"- Maximum triple-FP64 relative L2: "
            f"`{summary['max_triple_bf16_fp64_relative_l2']:.9e}`.",
            "",
            "## Falsified claim",
            "",
            f"The predeclared FP32-vs-FP64 accumulation limit was "
            f"`{contract['accumulation_delta_limit']:.1e}`. The held-out run reached "
            f"`{summary['max_accumulation_delta_relative_l2']:.9e}`, first observed at step "
            f"`{summary['accumulation_first_limit_failure_step']}`. The ratio to the limit is "
            f"`{summary['max_accumulation_delta_relative_l2'] / contract['accumulation_delta_limit']:.6f}`. "
            "The accumulation-precision claim is therefore falsified for this workload; the "
            "threshold was not relaxed after inspection.",
            "",
            "## Conservation and finiteness",
            "",
            "Every case requires bitwise-equal forward losses, finite final populations and "
            "gradients, mass drift below "
            f"`{contract['mass_drift_limit']:.1e}`, and momentum drift below "
            f"`{contract['momentum_drift_limit']:.1e}` for every backend.",
            "",
            "## Limitations",
            "",
            "- The envelope is empirical for this grid, relaxation time, initial-state family, "
            "and probe; it is not a general bound for other geometries or boundary conditions.",
            "- The production CUDA-only BF16 path is not exercised. The committed reference "
            "backends emulate quantized operands and FP32/FP64 accumulation on the CPU.",
            "- No performance or memory claim is made.",
            "",
            "## Reproduction",
            "",
            "```bash",
            "PYTHONPATH=src:. python3 tools/theme_adapp_1229_2112_06_bf16_long_horizon.py "
            "--output docs/theme_adapp_1229_2112_06/theme_adapp_1229_2112_06_results.json "
            "--markdown docs/theme_adapp_1229_2112_06/README.md",
            "PYTHONPATH=src:. pytest -q tests/test_theme_adapp_1229_2112_06_bf16_long_horizon.py",
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("docs/theme_adapp_1229_2112_06/theme_adapp_1229_2112_06_results.json"),
    )
    parser.add_argument(
        "--markdown",
        type=Path,
        default=Path("docs/theme_adapp_1229_2112_06/README.md"),
    )
    parser.add_argument("--shape", type=int, nargs=3, default=(6, 6, 6), metavar=("NZ", "NY", "NX"))
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    args = parser.parse_args()

    result = run_probe(shape=tuple(args.shape), seeds=tuple(args.seeds))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8"
    )
    args.markdown.parent.mkdir(parents=True, exist_ok=True)
    args.markdown.write_text(render_markdown(result), encoding="utf-8")
    summary = result["summary"]
    print(
        json.dumps(
            {
                "schema": result["schema"],
                "cases": summary["case_count"],
                "all_pass": summary["all_pass"],
                "single_failure_step": summary["single_bf16_first_control_failure_step"],
                "split_failure_step": summary["split_bf16_first_envelope_failure_step"],
                "max_split_fp64_relative_l2": summary["max_split_bf16_fp64_relative_l2"],
                "max_accumulation_delta_relative_l2": summary[
                    "max_accumulation_delta_relative_l2"
                ],
                "max_triple_fp64_relative_l2": summary["max_triple_bf16_fp64_relative_l2"],
            },
            sort_keys=True,
        )
    )
    return 0 if summary["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
