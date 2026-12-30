"""Second-order AD regression gate for the local mixed-precision VJP.

The production ``mixed_mm(..., "float32")`` keeps an FP64 forward and evaluates the
first-order state VJP through FP32 matrix products.  This gate checks that the
approximate VJP remains differentiable: its Hessian-vector product (HVP) must
agree with a central difference of the approximate first-order gradient and with
the FP64 reference.  It also checks the complementary BF16 contract: a double
backward through the quantized VJP must fail explicitly rather than return a
missing or silently truncated Hessian.

Only small deterministic synthetic matrices and D3Q19 states are used.  Passing
this gate establishes numerical consistency of the declared AD paths; it does
not validate a physical flow solution.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import torch

try:  # pragma: no cover - direct-execution bootstrap
    from tensorlbm.gemm_step import differentiable_step_gemm, equilibrium_plane
    from tensorlbm.mixed_ad import _MixedMM, mixed_mm
except ModuleNotFoundError:  # pragma: no cover
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from tensorlbm.gemm_step import differentiable_step_gemm, equilibrium_plane
    from tensorlbm.mixed_ad import _MixedMM, mixed_mm

SCHEMA = "tensorlbm.ad.mixed_vjp_second_order/v1"
TASK_KEY = "theme-adapp-1229-2224-65"
DTYPE = torch.float64
SEED = 20261229
FD_STEP = 1e-5
HVP_FD_LIMIT = 1e-6
HVP_FP64_LIMIT = 1e-6
ROW_NAMES = (
    "direct_short_k4",
    "direct_tall_k7",
    "d3q19_split",
    "d3q19_packed",
    "bf16_double_backward_guard",
)


def _relative_l2(actual: torch.Tensor, reference: torch.Tensor) -> float:
    numerator = float(torch.linalg.vector_norm(actual - reference))
    denominator = max(float(torch.linalg.vector_norm(reference)), 1e-300)
    return numerator / denominator


def _gradient_hash(gradient: torch.Tensor) -> str:
    raw = gradient.detach().contiguous().cpu().numpy().tobytes()
    return hashlib.sha256(raw).hexdigest()


def _hvp_from_gradient(
    loss: torch.Tensor, leaves: tuple[torch.Tensor, ...], directions: tuple[torch.Tensor, ...]
) -> tuple[list[torch.Tensor], list[torch.Tensor | None]]:
    gradients = torch.autograd.grad(loss, leaves, create_graph=True)
    directional = sum((g * v).sum() for g, v in zip(gradients, directions, strict=True))
    hvp = torch.autograd.grad(directional, leaves, allow_unused=True)
    return list(gradients), list(hvp)


def _direct_evaluation(
    a: torch.Tensor,
    x0: torch.Tensor,
    direction: torch.Tensor,
    mode: str,
    *,
    create_graph: bool,
) -> tuple[torch.Tensor, list[torch.Tensor], list[torch.Tensor | None]]:
    x = x0.detach().clone().requires_grad_(True)
    y = mixed_mm(a, x, mode)
    loss = 0.5 * (y * y).sum()
    if create_graph:
        gradients, hvp = _hvp_from_gradient(loss, (x,), (direction,))
    else:
        gradients = list(torch.autograd.grad(loss, (x,)))
        hvp = [None]
    return loss.detach(), gradients, hvp


def _direct_case(name: str, shape: tuple[int, int, int], seed: int) -> dict[str, Any]:
    m, k, n = shape
    generator = torch.Generator().manual_seed(seed)
    a = torch.randn((m, k), generator=generator, dtype=DTYPE)
    x0 = torch.randn((k, n), generator=generator, dtype=DTYPE)
    direction = torch.randn((k, n), generator=generator, dtype=DTYPE)
    direction /= direction.norm()

    _, mixed_grad, mixed_hvp = _direct_evaluation(a, x0, direction, "float32", create_graph=True)
    _, exact_grad, exact_hvp = _direct_evaluation(a, x0, direction, "float64", create_graph=True)
    _, plus_grad, _ = _direct_evaluation(
        a, x0 + FD_STEP * direction, direction, "float64", create_graph=False
    )
    _, minus_grad, _ = _direct_evaluation(
        a, x0 - FD_STEP * direction, direction, "float64", create_graph=False
    )
    fd_hvp = (plus_grad[0] - minus_grad[0]) / (2.0 * FD_STEP)
    _, fp32_plus_grad, _ = _direct_evaluation(
        a, x0 + FD_STEP * direction, direction, "float32", create_graph=False
    )
    _, fp32_minus_grad, _ = _direct_evaluation(
        a, x0 - FD_STEP * direction, direction, "float32", create_graph=False
    )
    fp32_fd_hvp = (fp32_plus_grad[0] - fp32_minus_grad[0]) / (2.0 * FD_STEP)

    available = mixed_hvp[0] is not None and exact_hvp[0] is not None
    metrics: dict[str, float | None] = {
        "hvp_fd_rel_l2": None,
        "hvp_fp64_rel_l2": None,
        "hvp_fp32_fd_rel_l2": None,
        "first_order_fp32_vs_fp64_rel_l2": _relative_l2(mixed_grad[0], exact_grad[0]),
    }
    if available:
        metrics["hvp_fd_rel_l2"] = _relative_l2(mixed_hvp[0], fd_hvp)
        metrics["hvp_fp64_rel_l2"] = _relative_l2(mixed_hvp[0], exact_hvp[0])
        metrics["hvp_fp32_fd_rel_l2"] = _relative_l2(mixed_hvp[0], fp32_fd_hvp)
    passed = bool(
        available
        and metrics["hvp_fd_rel_l2"] <= HVP_FD_LIMIT
        and metrics["hvp_fp64_rel_l2"] <= HVP_FP64_LIMIT
    )
    return {
        "name": name,
        "kind": "direct_matrix",
        "shape": list(shape),
        "hvp_available": available,
        "metrics": metrics,
        "first_order_grad_sha256": _gradient_hash(mixed_grad[0]),
        "pass": passed,
    }


def _d3q19_case(name: str, form: str, seed: int) -> dict[str, Any]:
    grid = (4, 4, 4)
    generator = torch.Generator().manual_seed(seed)
    equilibrium = equilibrium_plane(1.0, 0.03, 0.0, 0.0, DTYPE, "cpu")
    state0 = equilibrium.expand(19, *grid).contiguous()
    state0 = state0 + 1e-3 * torch.randn(state0.shape, generator=generator, dtype=DTYPE)
    direction = torch.randn(state0.shape, generator=generator, dtype=DTYPE)
    direction /= direction.norm()

    def evaluate(mode: str, create_graph: bool, offset: float = 0.0):
        leaf = (state0 + offset * direction).detach().clone().requires_grad_(True)
        state = leaf
        for _ in range(2):
            state = differentiable_step_gemm(
                state,
                0.8,
                form=form,
                backward_precision=mode,
            )
        loss = 0.5 * (state * state).sum()
        if create_graph:
            gradients, hvp = _hvp_from_gradient(loss, (leaf,), (direction,))
        else:
            gradients = list(torch.autograd.grad(loss, (leaf,)))
            hvp = [None]
        return loss.detach(), gradients, hvp

    _, mixed_grad, mixed_hvp = evaluate("float32", True)
    _, exact_grad, exact_hvp = evaluate("float64", True)
    _, plus_grad, _ = evaluate("float64", False, FD_STEP)
    _, minus_grad, _ = evaluate("float64", False, -FD_STEP)
    fd_hvp = (plus_grad[0] - minus_grad[0]) / (2.0 * FD_STEP)
    _, fp32_plus_grad, _ = evaluate("float32", False, FD_STEP)
    _, fp32_minus_grad, _ = evaluate("float32", False, -FD_STEP)
    fp32_fd_hvp = (fp32_plus_grad[0] - fp32_minus_grad[0]) / (2.0 * FD_STEP)

    available = mixed_hvp[0] is not None and exact_hvp[0] is not None
    metrics: dict[str, float | None] = {
        "hvp_fd_rel_l2": None,
        "hvp_fp64_rel_l2": None,
        "hvp_fp32_fd_rel_l2": None,
        "first_order_fp32_vs_fp64_rel_l2": _relative_l2(mixed_grad[0], exact_grad[0]),
    }
    if available:
        metrics["hvp_fd_rel_l2"] = _relative_l2(mixed_hvp[0], fd_hvp)
        metrics["hvp_fp64_rel_l2"] = _relative_l2(mixed_hvp[0], exact_hvp[0])
        metrics["hvp_fp32_fd_rel_l2"] = _relative_l2(mixed_hvp[0], fp32_fd_hvp)
    passed = bool(
        available
        and metrics["hvp_fd_rel_l2"] <= HVP_FD_LIMIT
        and metrics["hvp_fp64_rel_l2"] <= HVP_FP64_LIMIT
    )
    return {
        "name": name,
        "kind": "d3q19_two_step",
        "grid": list(grid),
        "form": form,
        "hvp_available": available,
        "metrics": metrics,
        "first_order_grad_sha256": _gradient_hash(mixed_grad[0]),
        "pass": passed,
    }


def _bf16_guard_case(seed: int) -> dict[str, Any]:
    generator = torch.Generator().manual_seed(seed)
    a = torch.randn((5, 4), generator=generator, dtype=DTYPE)
    x0 = torch.randn((4, 6), generator=generator, dtype=DTYPE)
    x_first = x0.detach().clone().requires_grad_(True)
    y_first = _MixedMM.apply(a, x_first, "bfloat16")
    loss_first = 0.5 * (y_first * y_first).sum()
    first_order = torch.autograd.grad(loss_first, x_first)[0]

    x = x0.detach().clone().requires_grad_(True)
    y = _MixedMM.apply(a, x, "bfloat16")
    loss = 0.5 * (y * y).sum()
    error_type = None
    error_message = None
    try:
        torch.autograd.grad(loss, x, create_graph=True)
    except RuntimeError as exc:
        error_type = type(exc).__name__
        error_message = str(exc)
    passed = bool(
        torch.isfinite(first_order).all()
        and error_type == "RuntimeError"
        and error_message is not None
        and "double backward" in error_message.lower()
    )
    return {
        "name": ROW_NAMES[-1],
        "kind": "bf16_guard",
        "first_order_finite": bool(torch.isfinite(first_order).all()),
        "double_backward_error_type": error_type,
        "double_backward_error_message": error_message,
        "pass": passed,
    }


def run_all() -> dict[str, Any]:
    rows = [
        _direct_case(ROW_NAMES[0], (5, 4, 6), SEED + 1),
        _direct_case(ROW_NAMES[1], (6, 7, 5), SEED + 2),
        _d3q19_case(ROW_NAMES[2], "split", SEED + 3),
        _d3q19_case(ROW_NAMES[3], "packed", SEED + 4),
        _bf16_guard_case(SEED + 5),
    ]
    passed = sum(row["pass"] for row in rows)
    summary = {"cases": len(rows), "passed": passed, "failed": len(rows) - passed}
    return {
        "schema": SCHEMA,
        "task_key": TASK_KEY,
        "thresholds": {
            "fd_step": FD_STEP,
            "fd_reference": "float64_first_order_gradient",
            "hvp_fd_rel_l2": HVP_FD_LIMIT,
            "hvp_fp64_rel_l2": HVP_FP64_LIMIT,
        },
        "rows": rows,
        "summary": summary,
        "verdict": {
            "pass": summary["failed"] == 0,
            "review_status": "pending_independent_review",
        },
    }


def verify_payload(payload: dict[str, Any]) -> dict[str, Any]:
    if payload.get("schema") != SCHEMA:
        raise ValueError("unexpected schema")
    if payload.get("task_key") != TASK_KEY:
        raise ValueError("unexpected task key")
    expected_thresholds = {
        "fd_step": FD_STEP,
        "fd_reference": "float64_first_order_gradient",
        "hvp_fd_rel_l2": HVP_FD_LIMIT,
        "hvp_fp64_rel_l2": HVP_FP64_LIMIT,
    }
    if payload.get("thresholds") != expected_thresholds:
        raise ValueError("thresholds do not match")
    rows = payload.get("rows")
    if not isinstance(rows, list) or tuple(row.get("name") for row in rows) != ROW_NAMES:
        raise ValueError("row coverage or order mismatch")
    for row in rows:
        if row.get("kind") != "bf16_guard":
            metrics = row.get("metrics", {})
            available = row.get("hvp_available") is True
            expected = bool(
                available
                and metrics.get("hvp_fd_rel_l2") is not None
                and metrics.get("hvp_fp64_rel_l2") is not None
                and metrics["hvp_fd_rel_l2"] <= HVP_FD_LIMIT
                and metrics["hvp_fp64_rel_l2"] <= HVP_FP64_LIMIT
            )
            if row.get("pass") is not expected:
                raise ValueError("row verdict mismatch")
        else:
            expected = bool(
                row.get("first_order_finite") is True
                and row.get("double_backward_error_type") == "RuntimeError"
                and "double backward" in (row.get("double_backward_error_message") or "").lower()
            )
            if row.get("pass") is not expected:
                raise ValueError("row verdict mismatch")
    passed = sum(bool(row.get("pass")) for row in rows)
    expected_summary = {"cases": len(rows), "passed": passed, "failed": len(rows) - passed}
    if payload.get("summary") != expected_summary:
        raise ValueError("summary does not match rows")
    expected_verdict = {
        "pass": expected_summary["failed"] == 0,
        "review_status": "pending_independent_review",
    }
    if payload.get("verdict") != expected_verdict:
        raise ValueError("verdict does not match rows")
    return expected_summary


def render_markdown(payload: dict[str, Any]) -> str:
    lines = [
        "# Mixed-VJP second-order AD gate",
        "",
        f"Cases: {payload['summary']['cases']}; passed: {payload['summary']['passed']}; "
        f"failed: {payload['summary']['failed']}.",
        "",
        "| case | HVP available | HVP vs FD | HVP vs FP64 | verdict |",
        "|---|---:|---:|---:|---|",
    ]
    for row in payload["rows"]:
        if row["kind"] == "bf16_guard":
            lines.append(
                f"| {row['name']} | n/a | n/a | n/a | "
                f"{'PASS' if row['pass'] else 'FAIL'} ({row['double_backward_error_type']}) |"
            )
        else:
            fd = row["metrics"]["hvp_fd_rel_l2"]
            fp64 = row["metrics"]["hvp_fp64_rel_l2"]
            lines.append(
                f"| {row['name']} | {row['hvp_available']} | {fd} | {fp64} | "
                f"{'PASS' if row['pass'] else 'FAIL'} |"
            )
    lines.extend(
        [
            "",
            "Thresholds: HVP relative L2 versus an FP64 first-order-gradient central difference <=1e-6 "
            "and versus the FP64 HVP <=1e-6.",
            "The FP32-gradient finite-difference column is diagnostic only: differencing rounded FP32 "
            "gradients has O(eps32/h) noise, while double backward differentiates the smooth cast surrogate.",
            "The BF16 quantized VJP is first-order only; double backward must raise explicitly.",
            "This gate validates synthetic AD consistency, not physical flow accuracy.",
            "",
        ]
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path)
    parser.add_argument("--md", type=Path)
    parser.add_argument("--verify", type=Path)
    args = parser.parse_args(argv)
    if args.verify is not None:
        payload = json.loads(args.verify.read_text(encoding="utf-8"))
        summary = verify_payload(payload)
        print(json.dumps(summary, sort_keys=True))
        return 0 if summary["failed"] == 0 else 1
    payload = run_all()
    text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    else:
        print(text, end="")
    if args.md is not None:
        args.md.parent.mkdir(parents=True, exist_ok=True)
        args.md.write_text(render_markdown(payload), encoding="utf-8")
    print(json.dumps(payload["summary"], sort_keys=True))
    return 0 if payload["verdict"]["pass"] else 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
