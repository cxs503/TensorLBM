"""Adversarial contract for immutable differentiable-streaming table caches.

The cached slice metadata is reused by independent autograd graphs.  This
probe verifies that callers cannot mutate it, that legitimate streaming remains
bitwise equal to a ``torch.roll`` reference, and that reverse/double-reverse
passes retain the same contract.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

import tensorlbm._lattice3d_primitives as primitives
from tensorlbm.gemm_step import SHIFTS, differentiable_step_gemm

SCHEMA = "tensorlbm.stream-cache-immutable/1"
FD_LIMIT = 1.0e-6
FD_STEP = 1.0e-6
SHIFT_KEY = tuple(tuple(int(v) for v in shift) for shift in SHIFTS)
INV_SHIFT_KEY = tuple(tuple(-int(v) for v in shift) for shift in SHIFTS)
ALL_27_SHIFTS = tuple((a, b, c) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1))
VALID_CASES = tuple(
    (shape, name, shifts)
    for shape in ((1, 1, 1), (2, 3, 4), (3, 4, 5), (4, 5, 6))
    for name, shifts in (("d3q19", SHIFT_KEY), ("inverse", INV_SHIFT_KEY), ("all27", ALL_27_SHIFTS))
)
MUTATION_NAMES = (
    "forward_direction_swap",
    "forward_direction_reverse",
    "forward_source_shift",
    "inverse_direction_swap",
    "inverse_direction_reverse",
    "inverse_source_shift",
)


def _roll_reference(f: torch.Tensor, shifts) -> torch.Tensor:
    return torch.stack(
        [torch.roll(f[q], tuple(int(v) for v in shift), (0, 1, 2)) for q, shift in enumerate(shifts)]
    )


def _mutable_inverse(tables):
    return [[(src, dst) for dst, src in pieces] for pieces in tables]


def _shift_one_source(pieces) -> None:
    for index, (dst, src) in enumerate(pieces):
        for axis, size in enumerate((4, 5, 6)):
            sl = src[axis]
            start = 0 if sl.start is None else sl.start
            stop = size if sl.stop is None else sl.stop
            if start > 0:
                changed = list(src)
                changed[axis] = slice(start - 1, stop - 1)
                pieces[index] = (dst, tuple(changed))
                return
    raise RuntimeError("no mutable source slice found")


def _apply_mutation(name: str, tables, inverse) -> None:
    if name == "forward_direction_swap":
        tables[0], tables[1] = tables[1], tables[0]
    elif name == "forward_direction_reverse":
        tables[:] = list(reversed(tables))
    elif name == "forward_source_shift":
        _shift_one_source(tables[1])
    elif name == "inverse_direction_swap":
        inverse[0], inverse[1] = inverse[1], inverse[0]
    elif name == "inverse_direction_reverse":
        inverse[:] = list(reversed(inverse))
    elif name == "inverse_source_shift":
        _shift_one_source(inverse[1])
    else:
        raise ValueError(f"unknown mutation {name!r}")


def _forward_backward(f: torch.Tensor, shifts, tables=None, inverse=None):
    if tables is None:
        out = primitives.stream_permute(f, shifts)
    else:
        out = primitives._StreamPermute.apply(f, tables, inverse)
    return out


def _vjp(f: torch.Tensor, shifts, cotangent: torch.Tensor, tables=None, inverse=None):
    x = f.clone().requires_grad_(True)
    out = _forward_backward(x, shifts, tables, inverse)
    (grad,) = torch.autograd.grad(out, x, cotangent)
    return grad


def _second_order(fn, f: torch.Tensor, cotangent: torch.Tensor) -> torch.Tensor:
    x = f.clone().requires_grad_(True)
    w = cotangent.clone().requires_grad_(True)
    gx, _ = torch.autograd.grad((fn(x) * w).sum(), (x, w), create_graph=True)
    (second,) = torch.autograd.grad((gx * f).sum(), (w,))
    return second


def _max_abs(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a - b).abs().max())


def _mutation_evidence(f: torch.Tensor, cotangent: torch.Tensor) -> list[dict]:
    primitives.stream_shift_pieces_cached.cache_clear()
    primitives._stream_tables_cached.cache_clear()
    shape = tuple(f.shape[1:])
    reference = _roll_reference(f, SHIFT_KEY)
    reference_grad = _roll_reference(cotangent, INV_SHIFT_KEY)
    rows = []
    for name in MUTATION_NAMES:
        tables, inverse = primitives._stream_tables_cached(shape, SHIFT_KEY)
        public_cache_identity = tables is primitives.stream_shift_pieces_cached(shape, SHIFT_KEY)
        before = (repr(tables), repr(inverse))
        rejected = False
        error_type = None
        try:
            _apply_mutation(name, tables, inverse)
        except TypeError as exc:
            rejected = True
            error_type = type(exc).__name__
        after = (repr(tables), repr(inverse))
        actual = primitives.stream_permute(f, SHIFT_KEY)
        actual_grad = _vjp(f, SHIFT_KEY, cotangent)
        cache_unchanged = before == after
        production_ok = torch.equal(actual, reference) and torch.equal(actual_grad, reference_grad)

        legacy_tables = primitives.stream_shift_pieces(shape, SHIFT_KEY)
        legacy_inverse = _mutable_inverse(legacy_tables)
        _apply_mutation(name, legacy_tables, legacy_inverse)
        if name.startswith("forward_"):
            contaminated = _forward_backward(f, SHIFT_KEY, legacy_tables, legacy_inverse)
            clean = reference
        else:
            contaminated = _vjp(f, SHIFT_KEY, cotangent, legacy_tables, legacy_inverse)
            clean = reference_grad
        legacy_changed = not torch.equal(contaminated, clean)
        rows.append(
            {
                "mutation": name,
                "rejected_type_error": rejected,
                "error_type": error_type,
                "cache_unchanged": cache_unchanged,
                "public_cache_identity": public_cache_identity,
                "production_forward_and_vjp_bitwise": production_ok,
                "legacy_mutable_control_changed": legacy_changed,
                "legacy_max_abs_diff": _max_abs(contaminated, clean),
                "legacy_nonzero_count": int(torch.count_nonzero(contaminated - clean)),
                "pass": rejected
                and cache_unchanged
                and public_cache_identity
                and production_ok
                and legacy_changed,
            }
        )
    return rows


def _valid_case_evidence(shape, name, shifts) -> dict:
    generator = torch.Generator().manual_seed(3200 + shape[0] * 31 + shape[1] * 7 + shape[2])
    q = len(shifts)
    f = torch.rand((q, *shape), generator=generator, dtype=torch.float64)
    cotangent = torch.randn(f.shape, generator=generator, dtype=torch.float64)
    reference = _roll_reference(f, shifts)
    inverse_key = tuple(tuple(-int(v) for v in shift) for shift in shifts)
    reference_grad = _roll_reference(cotangent, inverse_key)
    actual = primitives.stream_permute(f, shifts)
    actual_grad = _vjp(f, shifts, cotangent)
    actual_second = _second_order(lambda x: primitives.stream_permute(x, shifts), f, cotangent)
    reference_second = _second_order(lambda x: _roll_reference(x, shifts), f, cotangent)
    return {
        "shape": list(shape),
        "shift_set": name,
        "directions": q,
        "forward_bitwise": torch.equal(actual, reference),
        "vjp_bitwise": torch.equal(actual_grad, reference_grad),
        "double_backward_bitwise": torch.equal(actual_second, reference_second),
        "forward_max_abs_diff": _max_abs(actual, reference),
        "vjp_max_abs_diff": _max_abs(actual_grad, reference_grad),
        "double_backward_max_abs_diff": _max_abs(actual_second, reference_second),
        "pass": torch.equal(actual, reference)
        and torch.equal(actual_grad, reference_grad)
        and torch.equal(actual_second, reference_second),
    }


def _fd_evidence(shape) -> dict:
    generator = torch.Generator().manual_seed(3300 + shape[0])
    f = torch.rand((19, *shape), generator=generator, dtype=torch.float64)
    direction = torch.randn(f.shape, generator=generator, dtype=torch.float64)
    cotangent = torch.randn(f.shape, generator=generator, dtype=torch.float64)
    x = f.clone().requires_grad_(True)
    out = primitives.stream_permute(x, SHIFT_KEY)
    (grad,) = torch.autograd.grad(out, x, cotangent)
    ad = float((grad * direction).sum())
    with torch.no_grad():
        plus = primitives.stream_permute(f + FD_STEP * direction, SHIFT_KEY)
        minus = primitives.stream_permute(f - FD_STEP * direction, SHIFT_KEY)
        fd = float(((plus - minus) * cotangent).sum()) / (2.0 * FD_STEP)
    relative = abs(ad - fd) / max(abs(ad), abs(fd), 1.0e-30)
    return {
        "shape": list(shape),
        "step": FD_STEP,
        "ad_directional": ad,
        "fd_directional": fd,
        "relative_error": relative,
        "pass": relative <= FD_LIMIT,
    }


def _gemm_integration_evidence() -> dict:
    generator = torch.Generator().manual_seed(3401)
    f = torch.rand((19, 4, 4, 4), generator=generator, dtype=torch.float64) + 1.0
    weight = torch.ones((4, 4, 4), dtype=torch.float64)
    weight[1:3, 1:3, 1:3] = 0.65
    tau = torch.tensor(0.8, dtype=torch.float64, requires_grad=True)
    out, probe = differentiable_step_gemm(f, tau, weight=weight, return_probe=True)
    (grad,) = torch.autograd.grad((out * probe).sum(), tau)
    plus = differentiable_step_gemm(f, 0.8 + FD_STEP, weight=weight, return_probe=True)
    minus = differentiable_step_gemm(f, 0.8 - FD_STEP, weight=weight, return_probe=True)
    fd = float((((plus[0] * plus[1]).sum() - (minus[0] * minus[1]).sum()) / (2.0 * FD_STEP)))
    relative = abs(float(grad.detach()) - fd) / max(abs(float(grad.detach())), abs(fd), 1.0e-30)
    return {
        "shape": [4, 4, 4],
        "tau_gradient": float(grad.detach()),
        "tau_fd": fd,
        "relative_error": relative,
        "finite_output": bool(torch.isfinite(out).all() and torch.isfinite(probe).all()),
        "pass": relative <= FD_LIMIT and bool(torch.isfinite(out).all() and torch.isfinite(probe).all()),
    }


def run_check() -> dict:
    primitives.stream_shift_pieces_cached.cache_clear()
    primitives._stream_tables_cached.cache_clear()
    generator = torch.Generator().manual_seed(3101)
    f = torch.rand((19, 4, 5, 6), generator=generator, dtype=torch.float64)
    cotangent = torch.randn(f.shape, generator=generator, dtype=torch.float64)
    mutations = _mutation_evidence(f, cotangent)
    valid_cases = [_valid_case_evidence(*case) for case in VALID_CASES]
    fd_cases = [_fd_evidence(shape) for shape in ((2, 3, 4), (3, 4, 5), (4, 5, 6))]
    gemm = _gemm_integration_evidence()
    summary = {
        "mutations": len(mutations),
        "mutations_passed": sum(row["pass"] for row in mutations),
        "valid_cases": len(valid_cases),
        "valid_cases_passed": sum(row["pass"] for row in valid_cases),
        "fd_cases": len(fd_cases),
        "fd_cases_passed": sum(row["pass"] for row in fd_cases),
        "max_fd_relative_error": max(row["relative_error"] for row in fd_cases + [gemm]),
        "gemm_integration_pass": gemm["pass"],
    }
    summary["all_pass"] = all(
        (
            summary["mutations_passed"] == summary["mutations"],
            summary["valid_cases_passed"] == summary["valid_cases"],
            summary["fd_cases_passed"] == summary["fd_cases"],
            summary["gemm_integration_pass"],
        )
    )
    return {
        "schema": SCHEMA,
        "config": {
            "dtype": "float64",
            "device": "cpu",
            "fd_step": FD_STEP,
            "fd_limit": FD_LIMIT,
            "mutation_count": len(MUTATION_NAMES),
            "valid_case_count": len(VALID_CASES),
        },
        "environment": {"torch_version": torch.__version__, "threads": torch.get_num_threads()},
        "mutations": mutations,
        "valid_cases": valid_cases,
        "finite_difference": fd_cases,
        "gemm_integration": gemm,
        "summary": summary,
    }


def verify_payload(payload: dict) -> dict:
    if payload.get("schema") != SCHEMA:
        raise ValueError("unexpected schema")
    config = payload["config"]
    if config["fd_limit"] != FD_LIMIT or config["fd_step"] != FD_STEP:
        raise ValueError("unexpected finite-difference contract")
    if [row["mutation"] for row in payload["mutations"]] != list(MUTATION_NAMES):
        raise ValueError("unexpected mutation coverage")
    for row in payload["mutations"]:
        recomputed = (
            row["rejected_type_error"]
            and row["cache_unchanged"]
            and row["public_cache_identity"]
            and row["production_forward_and_vjp_bitwise"]
            and row["legacy_mutable_control_changed"]
        )
        if row["pass"] is not recomputed:
            raise ValueError("mutation gate mismatch")
        if not row["pass"]:
            raise ValueError("mutation contract failed")
    expected_cases = [[list(shape), name, len(shifts)] for shape, name, shifts in VALID_CASES]
    actual_cases = [[row["shape"], row["shift_set"], row["directions"]] for row in payload["valid_cases"]]
    if actual_cases != expected_cases:
        raise ValueError("unexpected valid-case coverage")
    for row in payload["valid_cases"]:
        recomputed = row["forward_bitwise"] and row["vjp_bitwise"] and row["double_backward_bitwise"]
        if row["pass"] is not recomputed or not recomputed:
            raise ValueError("valid-case gate mismatch")
    for row in payload["finite_difference"]:
        if row["pass"] is not (row["relative_error"] <= FD_LIMIT) or not row["pass"]:
            raise ValueError("finite-difference gate mismatch")
    gemm = payload["gemm_integration"]
    if gemm["pass"] is not (gemm["relative_error"] <= FD_LIMIT and gemm["finite_output"]):
        raise ValueError("GEMM integration gate mismatch")
    if not gemm["pass"]:
        raise ValueError("GEMM integration failed")
    summary = payload["summary"]
    expected = {
        "mutations": len(payload["mutations"]),
        "mutations_passed": sum(row["pass"] for row in payload["mutations"]),
        "valid_cases": len(payload["valid_cases"]),
        "valid_cases_passed": sum(row["pass"] for row in payload["valid_cases"]),
        "fd_cases": len(payload["finite_difference"]),
        "fd_cases_passed": sum(row["pass"] for row in payload["finite_difference"]),
        "max_fd_relative_error": max(
            row["relative_error"] for row in payload["finite_difference"] + [gemm]
        ),
        "gemm_integration_pass": gemm["pass"],
    }
    expected["all_pass"] = all(
        (
            expected["mutations_passed"] == expected["mutations"],
            expected["valid_cases_passed"] == expected["valid_cases"],
            expected["fd_cases_passed"] == expected["fd_cases"],
            expected["gemm_integration_pass"],
        )
    )
    if summary != expected:
        raise ValueError("summary mismatch")
    if not summary["all_pass"]:
        raise ValueError("overall contract failed")
    return summary


def render_markdown(payload: dict) -> str:
    summary = verify_payload(payload)
    lines = [
        "# Immutable differentiable-streaming cache contract",
        "",
        "## 1. Case",
        "",
        "The AD streaming primitive reuses Python slice metadata across independent graphs. "
        "The audit uses FP64 D3Q19 and 27-direction microcases; no physical-flow field is solved.",
        "",
        "## 2. Method",
        "",
        "Six predeclared mutations attack forward or inverse cached metadata. Each must raise "
        "`TypeError`, leave the cache unchanged, and preserve bitwise forward/VJP parity with "
        "`torch.roll`. The public cached object is asserted identical to the production object. "
        "A mutable-list control demonstrates that the same mutations changed a "
        "legacy table. Twelve shape/shift cases also check double backward; three directional "
        "derivatives and one differentiable GEMM step are compared with centered differences.",
        "",
        "## 3. Results",
        "",
        f"Mutation gates: {summary['mutations_passed']}/{summary['mutations']} passed. "
        f"Valid cases: {summary['valid_cases_passed']}/{summary['valid_cases']} passed. "
        f"Maximum AD/FD relative error: {summary['max_fd_relative_error']:.6e}.",
        "",
        "| mutation | rejected | cache unchanged | production bitwise | legacy changed | max abs diff |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in payload["mutations"]:
        lines.append(
            f"| {row['mutation']} | {row['rejected_type_error']} | {row['cache_unchanged']} | "
            f"{row['production_forward_and_vjp_bitwise']} | {row['legacy_mutable_control_changed']} | "
            f"{row['legacy_max_abs_diff']:.6e} |"
        )
    lines.extend(
        [
            "",
            "## 4. Figure",
            "",
            "No field cloud is applicable because this is a backend metadata-contract audit. "
            "The mutation table and raw JSON are the primary evidence.",
            "",
            "## 5. Notes and limitations",
            "",
            "- The fix changes cached metadata from nested lists to nested tuples; mutable callers "
            "should use `stream_shift_pieces` explicitly.",
            "- The mutable control reproduces the corruption mechanism but is not a benchmark of "
            "historical production code.",
            "- Timings and physical-flow accuracy are outside this contract.",
            "",
            "## 6. Error judgment",
            "",
            f"All {summary['valid_cases']} valid forward/VJP/double-backward comparisons are bitwise equal. "
            f"The maximum AD/FD relative error is {summary['max_fd_relative_error']:.6e} "
            f"(required <= {FD_LIMIT:.1e}). A physical-error `<3%` statement is not applicable "
            "because no experimental or analytical physical reference is used.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="run the complete contract")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--markdown", type=Path)
    args = parser.parse_args()
    if not args.check:
        parser.error("--check is required")
    payload = run_check()
    summary = verify_payload(payload)
    text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    if args.markdown:
        args.markdown.parent.mkdir(parents=True, exist_ok=True)
        args.markdown.write_text(render_markdown(payload), encoding="utf-8")
    print(json.dumps(summary, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
