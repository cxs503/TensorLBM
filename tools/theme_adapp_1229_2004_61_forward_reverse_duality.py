"""Forward/reverse AD duality gate for the differentiable GEMM step.

The gate compares three independent evaluations of the same directional
derivative:

* forward mode: ``torch.autograd.functional.jvp``;
* reverse mode: the contraction ``sum(<g_i, J v_i>)`` from a VJP; and
* a central finite difference of the fixed-cotangent scalar objective.

All cases are deterministic FP64 CPU micro-cases.  The JSON evidence stores the
raw scalar contractions and losses so :func:`verify_payload` can recompute every
reported metric without trusting the summary.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import torch
from torch.utils.checkpoint import checkpoint

from tensorlbm.autograd_path import InletSpec, OutletSpec, WallSpec
from tensorlbm.d3q19 import equilibrium3d
from tensorlbm.gemm_step import differentiable_step_gemm

TASK_KEY = "theme-adapp-1229-2004-61"
SCHEMA = "theme-adapp-1229-2004-61-forward-reverse-duality-v1"
DTYPE = torch.float64
GRID = (5, 6, 7)
SEED = 20261229
THREADS = 1
FD_STEP = 1e-5
JVP_VJP_LIMIT = 1e-10
JVP_FD_LIMIT = 1e-6
MIN_NORM = 1e-12

Tensor = torch.Tensor
Output = Tensor | tuple[Tensor, ...]
Function = Callable[..., Output]


@dataclass(frozen=True)
class Problem:
    """One fixed directional-derivative problem."""

    name: str
    note: str
    fn: Function
    inputs: tuple[Tensor, ...]
    tangents: tuple[Tensor, ...]
    cotangents: tuple[Tensor, ...]


def _generator(offset: int) -> torch.Generator:
    return torch.Generator(device="cpu").manual_seed(SEED + offset)


def _randn(shape: tuple[int, ...], offset: int) -> Tensor:
    return torch.randn(shape, generator=_generator(offset), dtype=DTYPE)


def _cotangent(shape: tuple[int, ...], offset: int) -> Tensor:
    return _randn(shape, offset) / math.sqrt(max(1, math.prod(shape)))


def _base_field(offset: int = 0) -> Tensor:
    """Positive, non-uniform D3Q19 populations with deterministic perturbations."""
    nz, ny, nx = GRID
    rho = 1.0 + 0.01 * _randn((nz, ny, nx), 1 + offset)
    ux = 0.02 + 0.002 * _randn((nz, ny, nx), 2 + offset)
    uy = 0.01 + 0.002 * _randn((nz, ny, nx), 3 + offset)
    uz = 0.003 * _randn((nz, ny, nx), 4 + offset)
    equilibrium = equilibrium3d(rho, ux, uy, uz)
    return equilibrium * (1.0 + 0.01 * _randn(equilibrium.shape, 5 + offset))


def _scalar(value: float, offset: int) -> Tensor:
    del offset
    return torch.tensor(value, dtype=DTYPE)


def _band_weight() -> Tensor:
    weight = torch.ones(GRID, dtype=DTYPE)
    weight[2:4, 2:4, 2:5] = 0.2
    return weight


def _full_weight() -> Tensor:
    weight = torch.ones(GRID, dtype=DTYPE)
    weight[:, :, 0] = 0.2
    return weight


def _periodic_split() -> Problem:
    f, tau = _base_field(), _scalar(0.9, 0)
    return Problem(
        "periodic_bgk_split",
        "periodic BGK split form; state and tau directions",
        lambda state, rate: differentiable_step_gemm(state, rate, form="split"),
        (f, tau),
        (_randn(f.shape, 11), _scalar(1.0, 0)),
        (_cotangent(f.shape, 21),),
    )


def _periodic_packed() -> Problem:
    f, tau = _base_field(10), _scalar(0.9, 0)
    return Problem(
        "periodic_bgk_packed",
        "periodic BGK packed form; state and tau directions",
        lambda state, rate: differentiable_step_gemm(state, rate, form="packed"),
        (f, tau),
        (_randn(f.shape, 31), _scalar(1.0, 0)),
        (_cotangent(f.shape, 41),),
    )


def _mrt_rate() -> Problem:
    f, rate = _base_field(20), _scalar(1.19, 0)
    tau = _scalar(0.9, 0)
    return Problem(
        "periodic_mrt_rate",
        "periodic MRT; state and s_e directions",
        lambda state, value: differentiable_step_gemm(
            state, tau, collision="mrt", collision_rates={"s_e": value}
        ),
        (f, rate),
        (_randn(f.shape, 51), _scalar(1.0, 0)),
        (_cotangent(f.shape, 61),),
    )


def _cumulant_rate() -> Problem:
    f, rate = _base_field(30), _scalar(1.1, 0)
    tau = _scalar(0.9, 0)
    return Problem(
        "periodic_cumulant_rate",
        "periodic cumulant; state and omega_b directions",
        lambda state, value: differentiable_step_gemm(
            state, tau, collision="cumulant", collision_rates={"omega_b": value}
        ),
        (f, rate),
        (_randn(f.shape, 71), _scalar(1.0, 0)),
        (_cotangent(f.shape, 81),),
    )


def _soft_band_multioutput() -> Problem:
    f, weight = _base_field(40), _band_weight()
    tau = _scalar(0.9, 0)
    return Problem(
        "soft_band_multioutput",
        "interior soft band; state/weight directions; f_new and probe outputs",
        lambda state, value: differentiable_step_gemm(
            state, tau, weight=value, return_probe=True
        ),
        (f, weight),
        (_randn(f.shape, 91), 0.1 * _randn(weight.shape, 92) * (weight < 1.0)),
        (_cotangent(f.shape, 101), _cotangent(f.shape, 102)),
    )


def _soft_full_weight() -> Problem:
    f, weight = _base_field(50), _full_weight()
    tau = _scalar(0.9, 0)
    return Problem(
        "soft_full_weight",
        "boundary-touching soft solid; full-field mix; state/weight directions",
        lambda state, value: differentiable_step_gemm(state, tau, weight=value),
        (f, weight),
        (_randn(f.shape, 111), 0.1 * _randn(weight.shape, 112) * (weight < 1.0)),
        (_cotangent(f.shape, 121),),
    )


def _closures_inlet() -> Problem:
    f, ux = _base_field(60), _scalar(0.05, 0)
    tau = _scalar(0.9, 0)
    return Problem(
        "suboff_closures_inlet",
        "free-slip walls, equilibrium inlet and copy outlet; state/ux directions",
        lambda state, value: differentiable_step_gemm(
            state,
            tau,
            inlet=InletSpec(ux=value, method="equilibrium"),
            outlet=OutletSpec(method="copy"),
            walls=WallSpec(method="free-slip"),
        ),
        (f, ux),
        (_randn(f.shape, 131), _scalar(1.0, 0)),
        (_cotangent(f.shape, 141),),
    )


def _convective_history() -> Problem:
    f = _base_field(70)
    previous = f[..., -1:].detach().clone()
    u_conv = _scalar(0.04, 0)
    tau = _scalar(0.9, 0)
    inlet_ux = _scalar(0.05, 0)
    return Problem(
        "convective_outlet_history",
        "convective outlet with explicit previous face; state/history/u_conv directions",
        lambda state, history, value: differentiable_step_gemm(
            state,
            tau,
            inlet=InletSpec(ux=inlet_ux, method="equilibrium"),
            outlet=OutletSpec(method="convective", u_conv=value),
            walls=WallSpec(method="free-slip"),
            outlet_prev=history,
        ),
        (f, previous, u_conv),
        (_randn(f.shape, 151), _randn(previous.shape, 152), _scalar(1.0, 0)),
        (_cotangent(f.shape, 161),),
    )


def _rollout_problem(*, use_checkpoint: bool) -> Problem:
    f, tau = _base_field(80), _scalar(0.9, 0)

    def rollout(state: Tensor, rate: Tensor) -> Tensor:
        for _ in range(3):
            if use_checkpoint:
                state = checkpoint(
                    lambda value: differentiable_step_gemm(value, rate, form="split"),
                    state,
                    use_reentrant=False,
                )
            else:
                state = differentiable_step_gemm(state, rate, form="split")
        return state

    name = "rollout_checkpoint" if use_checkpoint else "rollout_plain"
    note = "three-step periodic rollout with activation checkpointing"
    if not use_checkpoint:
        note = "three-step periodic rollout without checkpointing"
    return Problem(
        name,
        note,
        rollout,
        (f, tau),
        (_randn(f.shape, 171), _scalar(1.0, 0)),
        (_cotangent(f.shape, 181),),
    )


def _case_builders() -> tuple[Callable[[], Problem], ...]:
    return (
        _periodic_split,
        _periodic_packed,
        _mrt_rate,
        _cumulant_rate,
        _soft_band_multioutput,
        _soft_full_weight,
        _closures_inlet,
        _convective_history,
        lambda: _rollout_problem(use_checkpoint=False),
        lambda: _rollout_problem(use_checkpoint=True),
    )


CASE_BUILDERS = _case_builders()
CASE_NAMES = tuple(builder().name for builder in CASE_BUILDERS)


def _outputs(value: Output) -> tuple[Tensor, ...]:
    return value if isinstance(value, tuple) else (value,)


def _objective(problem: Problem, inputs: tuple[Tensor, ...]) -> Tensor:
    outputs = _outputs(problem.fn(*inputs))
    if len(outputs) != len(problem.cotangents):
        raise AssertionError("cotangent count does not match output count")
    terms = []
    for output, cotangent in zip(outputs, problem.cotangents, strict=True):
        if output.shape != cotangent.shape:
            raise AssertionError("cotangent shape does not match output shape")
        terms.append((output * cotangent).sum())
    return torch.stack(terms).sum()


def _relative_error(left: float, right: float) -> float:
    return abs(left - right) / max(abs(left), abs(right), 1e-30)


def _hash_tensors(tensors: tuple[Tensor, ...]) -> str:
    digest = hashlib.sha256()
    for tensor in tensors:
        array = tensor.detach().cpu().contiguous().numpy()
        digest.update(str(array.dtype).encode("ascii"))
        digest.update(str(array.shape).encode("ascii"))
        digest.update(array.tobytes())
    return digest.hexdigest()


def _shape_spec(tensors: tuple[Tensor, ...]) -> list[dict[str, object]]:
    return [
        {"shape": list(tensor.shape), "dtype": str(tensor.dtype), "device": str(tensor.device)}
        for tensor in tensors
    ]


def evaluate_case(problem: Problem) -> dict[str, object]:
    """Evaluate one case and return raw scalars plus derived metrics."""
    primal, tangent = torch.autograd.functional.jvp(
        problem.fn,
        problem.inputs,
        problem.tangents,
        create_graph=False,
        strict=True,
    )
    tangent_outputs = _outputs(tangent)

    leaves = tuple(value.detach().clone().requires_grad_(True) for value in problem.inputs)
    outputs = _outputs(problem.fn(*leaves))
    gradients = torch.autograd.grad(
        outputs,
        leaves,
        grad_outputs=problem.cotangents,
        allow_unused=False,
    )

    lhs_terms = [
        (cotangent * value).sum()
        for cotangent, value in zip(problem.cotangents, tangent_outputs, strict=True)
    ]
    rhs_terms = [
        (gradient * direction).sum()
        for gradient, direction in zip(gradients, problem.tangents, strict=True)
    ]
    lhs = float(torch.stack(lhs_terms).sum().item())
    rhs = float(torch.stack(rhs_terms).sum().item())

    with torch.no_grad():
        plus_inputs = tuple(
            value + FD_STEP * direction
            for value, direction in zip(problem.inputs, problem.tangents, strict=True)
        )
        minus_inputs = tuple(
            value - FD_STEP * direction
            for value, direction in zip(problem.inputs, problem.tangents, strict=True)
        )
        loss_plus = float(_objective(problem, plus_inputs).item())
        loss_minus = float(_objective(problem, minus_inputs).item())
    fd = (loss_plus - loss_minus) / (2.0 * FD_STEP)

    jvp_norm = float(
        torch.stack([value.abs().max() for value in tangent_outputs]).max().item()
    )
    vjp_norm = float(torch.stack([value.abs().max() for value in gradients]).max().item())
    jvp_vjp_rel = _relative_error(lhs, rhs)
    jvp_fd_rel = _relative_error(lhs, fd)
    passed = (
        math.isfinite(jvp_vjp_rel)
        and math.isfinite(jvp_fd_rel)
        and jvp_vjp_rel <= JVP_VJP_LIMIT
        and jvp_fd_rel <= JVP_FD_LIMIT
        and jvp_norm > MIN_NORM
        and vjp_norm > MIN_NORM
    )
    return {
        "name": problem.name,
        "note": problem.note,
        "input_spec": _shape_spec(problem.inputs),
        "output_spec": _shape_spec(_outputs(primal)),
        "input_sha256": _hash_tensors(problem.inputs),
        "tangent_sha256": _hash_tensors(problem.tangents),
        "cotangent_sha256": _hash_tensors(problem.cotangents),
        "fd_step": FD_STEP,
        "loss_plus": loss_plus,
        "loss_minus": loss_minus,
        "fd": fd,
        "jvp_vjp_lhs": lhs,
        "jvp_vjp_rhs": rhs,
        "jvp_norm": jvp_norm,
        "vjp_norm": vjp_norm,
        "jvp_vjp_rel": jvp_vjp_rel,
        "jvp_fd_rel": jvp_fd_rel,
        "pass": passed,
    }


def run_harness() -> dict[str, object]:
    """Run all predeclared cases and assemble the evidence payload."""
    torch.set_num_threads(THREADS)
    rows = [evaluate_case(builder()) for builder in CASE_BUILDERS]
    passed = sum(bool(row["pass"]) for row in rows)
    summary = {
        "cases": len(rows),
        "passed": passed,
        "failed": len(rows) - passed,
        "max_jvp_vjp_rel": max(float(row["jvp_vjp_rel"]) for row in rows),
        "max_jvp_fd_rel": max(float(row["jvp_fd_rel"]) for row in rows),
        "all_pass": passed == len(rows),
        "exit_code": 0 if passed == len(rows) else 1,
    }
    return {
        "schema": SCHEMA,
        "task_key": TASK_KEY,
        "config": {
            "dtype": str(DTYPE),
            "device": "cpu",
            "grid": list(GRID),
            "seed": SEED,
            "threads": THREADS,
            "torch_version": torch.__version__,
            "python_version": sys.version.split()[0],
        },
        "thresholds": {
            "jvp_vjp_rel": JVP_VJP_LIMIT,
            "jvp_fd_rel": JVP_FD_LIMIT,
            "min_norm": MIN_NORM,
        },
        "rows": rows,
        "summary": summary,
        "verdict": {
            "pass": summary["all_pass"],
            "review_status": "pending_independent_review",
        },
    }


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _close(actual: float, expected: float, label: str) -> None:
    _require(
        math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-15),
        f"{label}: stored {actual!r}, recomputed {expected!r}",
    )


def verify_payload(payload: dict[str, object]) -> dict[str, object]:
    """Independently recompute metrics and fail closed on inconsistent evidence."""
    _require(payload.get("schema") == SCHEMA, "unexpected schema")
    _require(payload.get("task_key") == TASK_KEY, "unexpected task key")
    thresholds = payload.get("thresholds")
    _require(isinstance(thresholds, dict), "missing thresholds")
    _require(
        thresholds
        == {
            "jvp_vjp_rel": JVP_VJP_LIMIT,
            "jvp_fd_rel": JVP_FD_LIMIT,
            "min_norm": MIN_NORM,
        },
        "thresholds do not match",
    )
    config = payload.get("config")
    _require(isinstance(config, dict), "missing config")
    expected_config = {
        "dtype": str(DTYPE),
        "device": "cpu",
        "grid": list(GRID),
        "seed": SEED,
        "threads": THREADS,
    }
    for key, value in expected_config.items():
        _require(config.get(key) == value, f"config {key} mismatch")
    for key in ("torch_version", "python_version"):
        _require(isinstance(config.get(key), str) and bool(config[key]), f"config {key} missing")

    rows = payload.get("rows")
    _require(isinstance(rows, list) and len(rows) == len(CASE_NAMES), "row count mismatch")
    _require(all(isinstance(row, dict) for row in rows), "rows must be objects")
    _require(tuple(row.get("name") for row in rows) == CASE_NAMES, "row coverage or order")

    recomputed: list[dict[str, object]] = []
    for row, builder in zip(rows, CASE_BUILDERS, strict=True):
        problem = builder()
        _require(
            row.get("input_spec") == _shape_spec(problem.inputs),
            f"{row.get('name')}: input spec mismatch",
        )
        with torch.no_grad():
            expected_outputs = _outputs(problem.fn(*problem.inputs))
        _require(
            row.get("output_spec") == _shape_spec(expected_outputs),
            f"{row.get('name')}: output spec mismatch",
        )
        _require(row.get("fd_step") == FD_STEP, f"{row.get('name')}: fd step mismatch")
        for key in ("input_sha256", "tangent_sha256", "cotangent_sha256"):
            value = row.get(key)
            valid_hash = (
                isinstance(value, str)
                and len(value) == 64
                and all(c in "0123456789abcdef" for c in value)
            )
            _require(valid_hash, f"{row.get('name')}: invalid {key}")
        fd = (float(row["loss_plus"]) - float(row["loss_minus"])) / (2.0 * FD_STEP)
        lhs, rhs = float(row["jvp_vjp_lhs"]), float(row["jvp_vjp_rhs"])
        jvp_vjp_rel = _relative_error(lhs, rhs)
        jvp_fd_rel = _relative_error(lhs, fd)
        _close(float(row["fd"]), fd, f"{row.get('name')}: fd")
        _close(float(row["jvp_vjp_rel"]), jvp_vjp_rel, f"{row.get('name')}: jvp-vjp")
        _close(float(row["jvp_fd_rel"]), jvp_fd_rel, f"{row.get('name')}: jvp-fd")
        passed = (
            math.isfinite(jvp_vjp_rel)
            and math.isfinite(jvp_fd_rel)
            and jvp_vjp_rel <= JVP_VJP_LIMIT
            and jvp_fd_rel <= JVP_FD_LIMIT
            and float(row["jvp_norm"]) > MIN_NORM
            and float(row["vjp_norm"]) > MIN_NORM
        )
        _require(bool(row.get("pass")) is passed, f"{row.get('name')}: row verdict mismatch")
        recomputed.append(
            {
                "name": row["name"],
                "jvp_vjp_rel": jvp_vjp_rel,
                "jvp_fd_rel": jvp_fd_rel,
                "pass": passed,
            }
        )

    passed = sum(bool(row["pass"]) for row in recomputed)
    expected_summary = {
        "cases": len(recomputed),
        "passed": passed,
        "failed": len(recomputed) - passed,
        "max_jvp_vjp_rel": max(float(row["jvp_vjp_rel"]) for row in recomputed),
        "max_jvp_fd_rel": max(float(row["jvp_fd_rel"]) for row in recomputed),
        "all_pass": passed == len(recomputed),
        "exit_code": 0 if passed == len(recomputed) else 1,
    }
    summary = payload.get("summary")
    _require(isinstance(summary, dict), "missing summary")
    for key, value in expected_summary.items():
        if isinstance(value, float):
            _close(float(summary[key]), value, f"summary {key}")
        else:
            _require(summary.get(key) == value, f"summary {key} mismatch")
    verdict = payload.get("verdict")
    _require(isinstance(verdict, dict), "missing verdict")
    _require(verdict.get("pass") is expected_summary["all_pass"], "verdict does not match")
    _require(
        verdict.get("review_status") == "pending_independent_review",
        "review status mismatch",
    )
    return expected_summary


def render_markdown(payload: dict[str, object]) -> str:
    """Render a compact table directly from the evidence payload."""
    summary = verify_payload(payload)
    lines = [
        "# Forward/reverse AD duality results",
        "",
        f"Cases: {summary['cases']}; passed: {summary['passed']}; failed: {summary['failed']}.",
        "",
        "| case | JVP–VJP rel | JVP–FD rel | JVP norm | VJP norm | result |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for row in payload["rows"]:  # type: ignore[index]
        lines.append(
            f"| {row['name']} | {row['jvp_vjp_rel']:.3e} | {row['jvp_fd_rel']:.3e} | "
            f"{row['jvp_norm']:.3e} | {row['vjp_norm']:.3e} | {'PASS' if row['pass'] else 'FAIL'} |"
        )
    lines.extend(
        [
            "",
            "Limits: JVP–VJP relative error ≤ 1e-10; JVP–FD relative error ≤ 1e-6; "
            "both AD norms must exceed 1e-12.",
            "",
            "This is a software derivative-identity check, not a physical-flow validation. "
            "Independent review is pending.",
        ]
    )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, help="write the JSON evidence")
    parser.add_argument("--markdown-out", type=Path, help="write a Markdown table")
    parser.add_argument("--check", type=Path, help="verify an existing JSON evidence file")
    args = parser.parse_args(argv)
    if args.check is not None:
        payload = json.loads(args.check.read_text(encoding="utf-8"))
        summary = verify_payload(payload)
        print(json.dumps({"schema": SCHEMA, "summary": summary}, indent=2, sort_keys=True))
        return int(summary["exit_code"])
    payload = run_harness()
    text = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if args.output is not None:
        args.output.write_text(text, encoding="utf-8")
    if args.markdown_out is not None:
        args.markdown_out.write_text(render_markdown(payload), encoding="utf-8")
    print(text, end="")
    return int(payload["summary"]["exit_code"])  # type: ignore[index]


if __name__ == "__main__":
    raise SystemExit(main())
