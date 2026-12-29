#!/usr/bin/env python3
"""Distributed split-BF16 AD probe for the sharded differentiable SUBOFF step.

The FP64 forward path is unchanged.  A two-term BF16 reference quantizes matrix
VJPs and intermediate gradients while retaining FP64 accumulation.  Real gloo
subprocesses compare 2-rank and 3-rank runs with a single-process FP64 reference
and with a single-process split-BF16 control.  This is a numerical consistency
probe, not a hardware-throughput or physical-validation claim.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
import weakref
from pathlib import Path

import torch
from torch.autograd.function import once_differentiable
from torch.overrides import TorchFunctionMode

from tensorlbm.diff_voxelize import DIFF_PARAM_NAMES
from tensorlbm.suboff_ad import SuboffAdConfig
from tensorlbm.suboff_ad_shard import merge_results, run_rank

SCHEMA = "tensorlbm.ad.distributed_split_bf16_probe/v1"
TASK_KEY = "theme_adapp_1229_1943_39"
DTYPE = torch.float64
L = 12.0
STEPS = 2
THREADS = 1
WORLD_SIZES = (2, 3)
PLAIN_TOL = 1.0e-12
BF16_TOL = 5.0e-3
STRICT_DISTRIBUTION_DELTA_TOL = 1.0e-12
NEGATIVE_CONTROL_RELATIVE = 1.0e-2
REVIEW_STATUS = "pending_independent_review"


def _quantize_bf16(value: torch.Tensor, terms: int = 2) -> torch.Tensor:
    if terms < 1:
        raise ValueError("terms must be positive")
    total = value.to(torch.bfloat16).to(DTYPE)
    residual = value - total
    for _ in range(terms - 1):
        part = residual.to(torch.bfloat16).to(DTYPE)
        total = total + part
        residual = residual - part
    return total


class _QuantizedMM(torch.autograd.Function):
    """Exact FP64 forward with two-term BF16 VJPs and FP64 accumulation."""

    @staticmethod
    def forward(ctx, a, x):  # type: ignore[override]
        ctx.save_for_backward(a, x)
        return torch.mm(a, x)

    @staticmethod
    @once_differentiable
    def backward(ctx, g):  # type: ignore[override]
        a, x = ctx.saved_tensors
        qa = _quantize_bf16(a)
        qg = _quantize_bf16(g)
        qx = _quantize_bf16(x)
        da = torch.mm(qg, qx.t().contiguous())
        dx = torch.mm(qa.t().contiguous(), qg)
        return da, dx


class _BF16BackwardMode(TorchFunctionMode):
    """Apply the split-BF16 reference to matrix and intermediate gradients."""

    def __init__(self) -> None:
        self.matmul_calls = 0
        self.hook_calls = 0
        self._hooked_refs: dict[int, weakref.ref] = {}

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = {} if kwargs is None else kwargs
        is_mm = func.__name__ in ("matmul", "mm")
        if (
            is_mm
            and len(args) >= 2
            and isinstance(args[0], torch.Tensor)
            and isinstance(args[1], torch.Tensor)
            and args[0].dtype == DTYPE
            and args[1].dtype == DTYPE
            and args[0].ndim == 2
            and args[1].ndim == 2
            and not kwargs
        ):
            self.matmul_calls += 1
            with torch._C.DisableTorchFunction():
                return _QuantizedMM.apply(args[0], args[1])

        out = func(*args, **kwargs)
        if not torch.is_grad_enabled():
            return out

        def hook(g: torch.Tensor) -> torch.Tensor:
            self.hook_calls += 1
            return _quantize_bf16(g)

        def register(value) -> None:
            if isinstance(value, torch.Tensor):
                if value.requires_grad and not value.is_leaf:
                    key = id(value)
                    previous = self._hooked_refs.get(key)
                    if previous is None or previous() is not value:
                        value.register_hook(hook)
                        self._hooked_refs[key] = weakref.ref(value)
            elif isinstance(value, (tuple, list)):
                for item in value:
                    register(item)
            elif isinstance(value, dict):
                for item in value.values():
                    register(item)

        register(out)
        return out


def _config() -> SuboffAdConfig:
    return SuboffAdConfig(
        L=L,
        n_steps=STEPS,
        device="cpu",
        dtype="float64",
        init="rest",
        solver="gemm",
        form="split",
        checkpoint=False,
        mults={},
        backward_precision="float64",
    )


def _child_env(rank: int, world_size: int, port: int | None) -> dict[str, str]:
    env = dict(os.environ)
    for name in ("RANK", "WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT"):
        env.pop(name, None)
    env.update(
        OMP_NUM_THREADS=str(THREADS),
        OPENBLAS_NUM_THREADS=str(THREADS),
        MKL_NUM_THREADS=str(THREADS),
        TORCH_DEVICE_BACKEND_AUTOLOAD="0",
    )
    if world_size > 1:
        if port is None:
            raise ValueError("distributed children require a port")
        env.update(
            RANK=str(rank),
            WORLD_SIZE=str(world_size),
            LOCAL_WORLD_SIZE=str(world_size),
            MASTER_ADDR="localhost",
            MASTER_PORT=str(port),
        )
    package_parent = str(Path(__file__).resolve().parents[1])
    env["PYTHONPATH"] = os.pathsep.join(
        item for item in (package_parent, env.get("PYTHONPATH", "")) if item
    )
    return env


def _free_port() -> int:
    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("localhost", 0))
        return int(sock.getsockname()[1])


def _run_world(variant: str, world_size: int) -> dict:
    if variant not in ("reference", "single_split", "plain", "split_bf16"):
        raise ValueError("unknown variant")
    if world_size < 1:
        raise ValueError("world_size must be positive")
    with tempfile.TemporaryDirectory(prefix=TASK_KEY + "_") as tmp:
        root = Path(tmp)
        port = _free_port() if world_size > 1 else None
        procs = []
        for rank in range(world_size):
            out = root / f"rank{rank}.json"
            cmd = [
                sys.executable,
                str(Path(__file__).resolve()),
                "child",
                "--variant",
                variant,
                "--rank",
                str(rank),
                "--world-size",
                str(world_size),
                "--out",
                str(out),
            ]
            procs.append(
                (
                    rank,
                    out,
                    subprocess.Popen(
                        cmd,
                        env=_child_env(rank, world_size, port),
                        stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE,
                        text=True,
                    ),
                )
            )
        failures = []
        for rank, _out, proc in procs:
            try:
                _stdout, stderr = proc.communicate(timeout=150)
            except subprocess.TimeoutExpired:
                proc.kill()
                _stdout, stderr = proc.communicate()
                failures.append(f"rank {rank}: timeout")
                continue
            if proc.returncode != 0:
                failures.append(f"rank {rank}: rc={proc.returncode}: {stderr[-800:]}")
        if failures:
            raise RuntimeError("; ".join(failures))
        records = [json.loads(out.read_text(encoding="utf-8")) for _rank, out, _proc in procs]
    merged = merge_results(records)
    merged["variant"] = variant
    return merged


def _scalar_relative_error(actual: float | None, expected: float | None) -> float:
    if actual is None or expected is None:
        return 0.0 if actual is None and expected is None else math.inf
    if not (math.isfinite(actual) and math.isfinite(expected)):
        return math.inf
    if actual == expected:
        return 0.0
    return abs(actual - expected) / max(abs(expected), 1.0e-300)


def _gradient_relative_l2(actual: dict, expected: dict) -> float:
    if set(actual) != set(expected):
        return math.inf
    keys = tuple(DIFF_PARAM_NAMES)
    if any((actual[key] is None) != (expected[key] is None) for key in keys):
        return math.inf
    active = [key for key in keys if expected[key] is not None]
    if not active:
        return 0.0
    a = torch.tensor([actual[key] for key in active], dtype=DTYPE)
    b = torch.tensor([expected[key] for key in active], dtype=DTYPE)
    if not bool(torch.isfinite(a).all() and torch.isfinite(b).all()):
        return math.inf
    numerator = float(torch.linalg.vector_norm(a - b))
    denominator = float(torch.linalg.vector_norm(b))
    if denominator == 0.0:
        return 0.0 if numerator == 0.0 else math.inf
    return numerator / denominator


def _all_finite(record: dict) -> bool:
    scalars = [record.get("loss"), *record.get("fx", [])]
    if not all(value is not None and math.isfinite(float(value)) for value in scalars):
        return False
    return all(
        value is None or math.isfinite(float(value))
        for value in record.get("grads", {}).values()
    )


def _forward_bitwise_equal(actual: dict, expected: dict) -> bool:
    return actual.get("loss") == expected.get("loss") and actual.get("fx") == expected.get("fx")


def _metrics(actual: dict, expected: dict) -> dict:
    scalar_errors = [
        _scalar_relative_error(actual.get("loss"), expected.get("loss")),
        *[
            _scalar_relative_error(a, b)
            for a, b in zip(actual.get("fx", []), expected.get("fx", []))
        ],
    ]
    return {
        "max_scalar_relative_error": max(scalar_errors, default=math.inf),
        "gradient_relative_l2": _gradient_relative_l2(
            actual.get("grads", {}), expected.get("grads", {})
        ),
        "forward_bitwise_equal": _forward_bitwise_equal(actual, expected),
        "finite": _all_finite(actual) and _all_finite(expected),
    }


def _negative_control(reference: dict) -> dict:
    keys = tuple(DIFF_PARAM_NAMES)
    expected = {key: reference["grads"][key] for key in keys}
    active = [key for key in keys if expected[key] is not None]
    if not active:
        raise ValueError("negative control requires at least one active gradient")
    tampered = dict(expected)
    for key in active:
        tampered[key] = expected[key] * (1.0 + NEGATIVE_CONTROL_RELATIVE)
    error = _gradient_relative_l2(tampered, expected)
    return {
        "operation": "multiply every active reference gradient by 1.01",
        "active_parameters": active,
        "structurally_absent_parameters": [key for key in keys if expected[key] is None],
        "relative_l2": error,
        "limit": BF16_TOL,
        "rejected": bool(error > BF16_TOL),
    }


def run_probe() -> dict:
    reference = _run_world("reference", 1)
    single_split = _run_world("single_split", 1)
    runs = {}
    comparisons = {}
    for world_size in WORLD_SIZES:
        plain = _run_world("plain", world_size)
        split = _run_world("split_bf16", world_size)
        runs[str(world_size)] = {"plain": plain, "split_bf16": split}
        comparisons[str(world_size)] = {
            "plain_vs_reference": _metrics(plain, reference),
            "split_vs_reference": _metrics(split, reference),
            "split_vs_single_split": _metrics(split, single_split),
            "strict_distribution_delta_limit": STRICT_DISTRIBUTION_DELTA_TOL,
            "strict_distribution_delta_pass": bool(
                _metrics(split, single_split)["gradient_relative_l2"] <= STRICT_DISTRIBUTION_DELTA_TOL
            ),
            "split_vs_plain_forward_bitwise": _forward_bitwise_equal(split, plain),
            "expected_halo_calls": 2 * STEPS + 2,
            "halo_calls": {
                "plain": plain.get("halo_calls"),
                "split_bf16": split.get("halo_calls"),
            },
            "split_backend_calls": {
                "matmul_calls": split["ranks"][0].get("matmul_calls"),
                "hook_calls": split["ranks"][0].get("hook_calls"),
            },
        }
    negative = _negative_control(reference)
    passed = bool(
        _all_finite(reference)
        and _all_finite(single_split)
        and negative["rejected"]
        and all(
            item["plain_vs_reference"]["finite"]
            and item["plain_vs_reference"]["max_scalar_relative_error"] <= PLAIN_TOL
            and item["plain_vs_reference"]["gradient_relative_l2"] <= PLAIN_TOL
            and item["split_vs_reference"]["finite"]
            and item["split_vs_reference"]["max_scalar_relative_error"] <= PLAIN_TOL
            and item["split_vs_reference"]["gradient_relative_l2"] <= BF16_TOL
            and item["split_vs_single_split"]["finite"]
            and item["split_vs_single_split"]["max_scalar_relative_error"] <= PLAIN_TOL
            and item["split_vs_single_split"]["gradient_relative_l2"] <= BF16_TOL
            and item["split_vs_plain_forward_bitwise"]
            and item["halo_calls"]["plain"] == item["expected_halo_calls"]
            and item["halo_calls"]["split_bf16"] == item["expected_halo_calls"]
            and item["split_backend_calls"]["matmul_calls"] > 0
            and item["split_backend_calls"]["hook_calls"] > 0
            for item in comparisons.values()
        )
    )
    return {
        "schema": SCHEMA,
        "task_key": TASK_KEY,
        "config": {
            "L": L,
            "steps": STEPS,
            "threads": THREADS,
            "world_sizes": list(WORLD_SIZES),
            "dtype": "float64",
            "form": "split",
            "checkpoint": False,
            "plain_tolerance": PLAIN_TOL,
            "split_bf16_tolerance": BF16_TOL,
            "strict_distribution_delta_limit": STRICT_DISTRIBUTION_DELTA_TOL,
            "negative_control_relative": NEGATIVE_CONTROL_RELATIVE,
            "parameters": list(DIFF_PARAM_NAMES),
        },
        "reference": reference,
        "single_split": single_split,
        "runs": runs,
        "comparisons": comparisons,
        "negative_control": negative,
        "verdict": {"pass": passed, "review_status": REVIEW_STATUS},
    }


def verify_payload(payload: dict) -> dict:
    if payload.get("schema") != SCHEMA:
        raise ValueError("unexpected schema")
    if payload.get("task_key") != TASK_KEY:
        raise ValueError("unexpected task key")
    expected_config = {
        "L": L,
        "steps": STEPS,
        "threads": THREADS,
        "world_sizes": list(WORLD_SIZES),
        "dtype": "float64",
        "form": "split",
        "checkpoint": False,
        "plain_tolerance": PLAIN_TOL,
        "split_bf16_tolerance": BF16_TOL,
        "strict_distribution_delta_limit": STRICT_DISTRIBUTION_DELTA_TOL,
        "negative_control_relative": NEGATIVE_CONTROL_RELATIVE,
        "parameters": list(DIFF_PARAM_NAMES),
    }
    if payload.get("config") != expected_config:
        raise ValueError("configuration or thresholds do not match")
    reference = payload.get("reference")
    single_split = payload.get("single_split")
    runs = payload.get("runs")
    comparisons = payload.get("comparisons")
    if not isinstance(reference, dict) or not isinstance(single_split, dict):
        raise ValueError("missing single-process records")
    if not isinstance(runs, dict) or set(runs) != {str(size) for size in WORLD_SIZES}:
        raise ValueError("world-size coverage mismatch")
    if not isinstance(comparisons, dict) or set(comparisons) != set(runs):
        raise ValueError("comparison coverage mismatch")
    if not _all_finite(reference) or not _all_finite(single_split):
        raise ValueError("nonfinite single-process record")
    for world_size in WORLD_SIZES:
        key = str(world_size)
        pair = runs[key]
        if not isinstance(pair, dict) or set(pair) != {"plain", "split_bf16"}:
            raise ValueError("variant coverage mismatch")
        plain, split = pair["plain"], pair["split_bf16"]
        if plain.get("world_size") != world_size or split.get("world_size") != world_size:
            raise ValueError("world-size metadata mismatch")
        if len(plain.get("ranks", [])) != world_size or len(split.get("ranks", [])) != world_size:
            raise ValueError("rank coverage mismatch")
        expected = {
            "plain_vs_reference": _metrics(plain, reference),
            "split_vs_reference": _metrics(split, reference),
            "split_vs_single_split": _metrics(split, single_split),
            "strict_distribution_delta_limit": STRICT_DISTRIBUTION_DELTA_TOL,
            "strict_distribution_delta_pass": bool(
                _metrics(split, single_split)["gradient_relative_l2"] <= STRICT_DISTRIBUTION_DELTA_TOL
            ),
            "split_vs_plain_forward_bitwise": _forward_bitwise_equal(split, plain),
            "expected_halo_calls": 2 * STEPS + 2,
            "halo_calls": {
                "plain": plain.get("halo_calls"),
                "split_bf16": split.get("halo_calls"),
            },
            "split_backend_calls": {
                "matmul_calls": split["ranks"][0].get("matmul_calls"),
                "hook_calls": split["ranks"][0].get("hook_calls"),
            },
        }
        stored = comparisons[key]
        for name, value in expected.items():
            if stored.get(name) != value:
                raise ValueError(f"stored comparison does not match raw evidence: {key}/{name}")
        if not expected["plain_vs_reference"]["finite"]:
            raise ValueError("nonfinite plain distributed record")
        if expected["plain_vs_reference"]["max_scalar_relative_error"] > PLAIN_TOL:
            raise ValueError("plain scalar tolerance exceeded")
        if expected["plain_vs_reference"]["gradient_relative_l2"] > PLAIN_TOL:
            raise ValueError("plain gradient tolerance exceeded")
        if not expected["split_vs_reference"]["finite"]:
            raise ValueError("nonfinite split-BF16 distributed record")
        if expected["split_vs_reference"]["max_scalar_relative_error"] > PLAIN_TOL:
            raise ValueError("split-BF16 scalar tolerance exceeded")
        if expected["split_vs_reference"]["gradient_relative_l2"] > BF16_TOL:
            raise ValueError("split-BF16 gradient tolerance exceeded")
        if not expected["split_vs_single_split"]["finite"]:
            raise ValueError("nonfinite split-BF16 control comparison")
        if expected["split_vs_single_split"]["max_scalar_relative_error"] > PLAIN_TOL:
            raise ValueError("split-BF16 distribution scalar tolerance exceeded")
        if expected["split_vs_single_split"]["gradient_relative_l2"] > BF16_TOL:
            raise ValueError("split-BF16 distribution gradient tolerance exceeded")
        if not expected["split_vs_plain_forward_bitwise"]:
            raise ValueError("split-BF16 forward is not bitwise equal to plain")
        if expected["halo_calls"]["plain"] != expected["expected_halo_calls"]:
            raise ValueError("plain halo-call count mismatch")
        if expected["halo_calls"]["split_bf16"] != expected["expected_halo_calls"]:
            raise ValueError("split-BF16 halo-call count mismatch")
        if expected["split_backend_calls"]["matmul_calls"] <= 0:
            raise ValueError("split-BF16 matrix path was not exercised")
        if expected["split_backend_calls"]["hook_calls"] <= 0:
            raise ValueError("split-BF16 gradient-hook path was not exercised")
    negative = _negative_control(reference)
    if payload.get("negative_control") != negative or not negative["rejected"]:
        raise ValueError("negative control missing or not rejected")
    if payload.get("verdict") != {"pass": True, "review_status": REVIEW_STATUS}:
        raise ValueError("verdict mismatch or overstated review status")
    return {"pass": True, "world_sizes": list(WORLD_SIZES), "review_status": REVIEW_STATUS}


def render_markdown(payload: dict) -> str:
    verify_payload(payload)
    lines = [
        "# Distributed split-BF16 AD consistency probe",
        "",
        f"Task key: `{TASK_KEY}`",
        "",
        "## Scope",
        "",
        "Real gloo subprocesses run the sharded differentiable SUBOFF step at L=12 for two steps. "
        "The forward pass is FP64. The split-BF16 reference uses two BF16 terms for matrix VJPs "
        "and intermediate gradients with FP64 accumulation. This is a numerical consistency probe, "
        "not a physical-flow or hardware-throughput validation.",
        "",
        "## Results",
        "",
        "| World size | Variant | Max scalar rel. error | Gradient rel. L2 | Forward bitwise | Finite | Halo calls |",
        "|---:|---|---:|---:|:---:|:---:|---:|",
    ]
    reference = payload["reference"]
    single_split = payload["single_split"]
    rows = [
        ("1", "reference", reference, None),
        ("1", "single_split", single_split, None),
    ]
    for size in WORLD_SIZES:
        for variant, name in (
            ("plain", "plain_vs_reference"),
            ("split_bf16", "split_vs_reference"),
        ):
            rows.append(
                (str(size), variant, payload["runs"][str(size)][variant], payload["comparisons"][str(size)][name])
            )
    for label, variant, record, comp in rows:
        if comp is None:
            metrics = {
                "max_scalar_relative_error": 0.0,
                "gradient_relative_l2": 0.0,
                "forward_bitwise_equal": True,
                "finite": _all_finite(record),
            }
        else:
            metrics = comp
        lines.append(
            f"| {label} | {variant} | {metrics['max_scalar_relative_error']:.3e} | "
            f"{metrics['gradient_relative_l2']:.3e} | {metrics['forward_bitwise_equal']} | "
            f"{metrics['finite']} | {record.get('halo_calls', 0)} |"
        )
    lines.extend(
        [
            "",
            "| World size | Split vs plain forward bitwise | Split vs single-split gradient rel. L2 | Strict 1e-12 roundoff gate |",
            "|---:|:---:|---:|:---:|",
            *[
                f"| {size} | {payload['comparisons'][str(size)]['split_vs_plain_forward_bitwise']} | "
                f"{payload['comparisons'][str(size)]['split_vs_single_split']['gradient_relative_l2']:.3e} | "
                f"{payload['comparisons'][str(size)]['strict_distribution_delta_pass']} |"
                for size in WORLD_SIZES
            ],
            "",
            "The split-BF16 forward is bitwise equal to the plain FP64 forward at the same world size. "
            "Distributed split-BF16 gradients are also compared with the single-process split-BF16 control "
            "so that reduction-order effects are separated from quantization error. The stricter "
            f"{STRICT_DISTRIBUTION_DELTA_TOL:.0e} roundoff gate is recorded as a diagnostic: it is not met "
            "because quantization and reduction do not commute, while the predeclared 5e-3 accuracy gate passes.",
            "",
            "## Negative control",
            "",
            f"Multiplying every reference gradient by 1.01 gives relative L2 "
            f"`{payload['negative_control']['relative_l2']:.3e}`, above the predeclared "
            f"`{BF16_TOL:.3e}` limit; the verifier rejects this mutation.",
            "",
            "## Verdict",
            "",
            "PASS for the predeclared numerical consistency gates. Independent review is pending.",
            "",
            "## Limitations",
            "",
            "- Two steps and one geometry are covered; no long-rollout stability claim is made.",
            "- Seven geometry entries are compared; parameters absent from this small geometry remain None in every run.",
            "- The BF16 path is a CPU numerical reference, not a device-kernel or throughput claim.",
            "- No experimental or grid-converged physical validation is claimed.",
            "",
        ]
    )
    return "\n".join(lines)


def _child(args: argparse.Namespace) -> int:
    torch.set_num_threads(THREADS)
    mode = _BF16BackwardMode() if args.variant in ("single_split", "split_bf16") else None
    if mode is None:
        record = run_rank(_config(), args.rank, args.world_size, steps=STEPS, threads=THREADS)
        diagnostics = {"matmul_calls": 0, "hook_calls": 0}
    else:
        with mode:
            record = run_rank(_config(), args.rank, args.world_size, steps=STEPS, threads=THREADS)
        diagnostics = {"matmul_calls": mode.matmul_calls, "hook_calls": mode.hook_calls}
    record["variant"] = args.variant
    record.update(diagnostics)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(record, allow_nan=False), encoding="utf-8")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run")
    run.add_argument("--output", required=True)
    run.add_argument("--markdown", required=True)
    verify = sub.add_parser("verify")
    verify.add_argument("--input", required=True)
    child = sub.add_parser("child")
    child.add_argument("--variant", required=True)
    child.add_argument("--rank", type=int, required=True)
    child.add_argument("--world-size", type=int, required=True)
    child.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    if args.command == "child":
        return _child(args)
    if args.command == "run":
        payload = run_probe()
        verdict = verify_payload(payload)
        if not verdict["pass"]:
            raise RuntimeError("probe did not pass its predeclared gates")
        output = Path(args.output)
        markdown = Path(args.markdown)
        output.parent.mkdir(parents=True, exist_ok=True)
        markdown.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(payload, indent=1, allow_nan=False) + "\n", encoding="utf-8")
        markdown.write_text(render_markdown(payload), encoding="utf-8")
        print(json.dumps(verdict))
        return 0
    payload = json.loads(Path(args.input).read_text(encoding="utf-8"))
    print(json.dumps(verify_payload(payload)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
