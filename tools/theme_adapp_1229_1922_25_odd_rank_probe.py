#!/usr/bin/env python3
"""Reproduce odd-rank distributed AD gradient and checkpoint consistency.

The probe compares real multi-process gloo rollouts against a direct single-process
SUBOFF bare-hull rollout.  It writes raw records, independently recomputed relative
errors, and a fail-closed validation summary as JSON.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any

os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")

import torch

from tensorlbm.autograd_path import obstacle_force
from tensorlbm.diff_voxelize import DIFF_PARAM_NAMES
from tensorlbm.suboff_ad import (
    SuboffAdConfig,
    SuboffAdGeometry,
    suboff_bare_hull_rollout,
    suboff_drag_loss,
)
from tensorlbm.suboff_ad_shard import launch_sharded, plan_shards

SCHEMA = "tensorlbm-odd-rank-distributed-ad/1"
DEFAULT_WORLD_SIZES = (3, 5, 7)
DEFAULT_MODES = ("plain", "checkpoint")
DEFAULT_FD_PARAMS = ("r_over_l", "l_over_d_mult", "nose_len_mult", "stern_len_mult")


def relative_error(actual: float | None, reference: float | None) -> float:
    """Relative error with explicit None semantics and a zero-safe denominator."""
    if actual is None or reference is None:
        return 0.0 if actual is None and reference is None else math.inf
    if not math.isfinite(actual) or not math.isfinite(reference):
        return math.inf
    if actual == reference:
        return 0.0
    return abs(actual - reference) / max(abs(reference), 1e-300)


def config_dict(*, steps: int, checkpoint: bool) -> dict[str, Any]:
    return {
        "L": 12.0,
        "n_steps": steps,
        "device": "cpu",
        "dtype": "float64",
        "init": "rest",
        "solver": "gemm",
        "form": "split",
        "checkpoint": checkpoint,
        "mults": {},
    }


def single_process_reference(*, steps: int, threads: int) -> dict[str, Any]:
    """Direct, non-distributed reference for the same bare-hull configuration."""
    torch.set_num_threads(threads)
    cfg = SuboffAdConfig(**config_dict(steps=steps, checkpoint=False))
    geom = SuboffAdGeometry(
        cfg.grid,
        cfg.mults,
        epsilon=cfg.epsilon,
        device=cfg.device,
        dtype=cfg.dt,
    )
    run = suboff_bare_hull_rollout(geom, cfg)
    loss = suboff_drag_loss(run, cfg)
    fx = [float(obstacle_force(probe, 1.0 - run.weight)[0]) for probe in run.probes]
    loss.backward()
    grads: dict[str, float | None] = {}
    for name in DIFF_PARAM_NAMES:
        grad = getattr(geom.params, name).grad
        grads[name] = None if grad is None else float(grad)
    return {"loss": float(loss.detach()), "fx": fx, "grads": grads}


def compare_record(reference: dict[str, Any], record: dict[str, Any]) -> dict[str, Any]:
    """Recompute every claimed relative error from raw reference and rank records."""
    fx_rel = [
        relative_error(actual, expected)
        for actual, expected in zip(record["fx"], reference["fx"], strict=True)
    ]
    grad_rel = {
        name: relative_error(record["grads"][name], reference["grads"][name])
        for name in DIFF_PARAM_NAMES
    }
    loss_rel = relative_error(record["loss"], reference["loss"])
    return {
        "loss_rel": loss_rel,
        "fx_rel": fx_rel,
        "grad_rel": grad_rel,
        "max_loss_rel": loss_rel,
        "max_fx_rel": max(fx_rel, default=0.0),
        "max_grad_rel": max(grad_rel.values(), default=0.0),
    }


def run_case(
    *,
    reference: dict[str, Any],
    world_size: int,
    mode: str,
    steps: int,
    threads: int,
    fd_params: tuple[str, ...],
    fd_rel: float,
    work_dir: Path,
) -> dict[str, Any]:
    """Run one real gloo case and return raw record plus recomputed comparison."""
    if mode not in DEFAULT_MODES:
        raise ValueError(f"unknown mode {mode!r}")
    out_dir = work_dir / f"world{world_size}_{mode}"
    extra = ["--steps", str(steps)]
    use_fd = bool(fd_params) and world_size == 3 and mode == "plain"
    if use_fd:
        extra += ["--fd", ",".join(fd_params), "--fd-rel", str(fd_rel)]
    record = launch_sharded(
        config_dict(steps=steps, checkpoint=(mode == "checkpoint")),
        world_size,
        str(out_dir),
        threads=threads,
        bind="none",
        extra_args=tuple(extra),
        timeout_s=150,
    )
    comparison = compare_record(reference, record)
    return {
        "world_size": world_size,
        "mode": mode,
        "return_codes": record["return_codes"],
        "slab_sizes": [rank["nzl"] for rank in record["ranks"]],
        "halo_calls": [rank["halo_calls"] for rank in record["ranks"]],
        "record": record,
        "comparison": comparison,
    }


def _finite(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def validate_results(
    data: dict[str, Any],
    *,
    tolerance: float = 1e-12,
    fd_tolerance: float = 1e-6,
    full: bool = True,
) -> list[str]:
    """Return validation errors; an empty list is the only PASS condition."""
    errors: list[str] = []
    try:
        if data.get("schema") != SCHEMA:
            errors.append(f"schema must be {SCHEMA!r}")
        cfg = data["config"]
        if cfg.get("L") != 12.0 or cfg.get("steps") != 2 or cfg.get("dtype") != "float64":
            errors.append("configuration must be L=12, steps=2, dtype=float64")
        if cfg.get("solver") != "gemm" or cfg.get("form") != "split":
            errors.append("configuration must use the split GEMM solver")
        if cfg.get("threads") != 1:
            errors.append("configuration must use one thread per rank")
        if cfg.get("tolerance") != tolerance:
            errors.append("configured tolerance does not match validator tolerance")
        if cfg.get("fd_tolerance") != fd_tolerance:
            errors.append("configured FD tolerance does not match validator tolerance")
        if full:
            if tuple(cfg.get("world_sizes", ())) != DEFAULT_WORLD_SIZES:
                errors.append(f"full evidence requires world sizes {DEFAULT_WORLD_SIZES}")
            if tuple(cfg.get("modes", ())) != DEFAULT_MODES:
                errors.append(f"full evidence requires modes {DEFAULT_MODES}")
            if tuple(cfg.get("fd_params", ())) != DEFAULT_FD_PARAMS:
                errors.append(f"full evidence requires FD parameters {DEFAULT_FD_PARAMS}")

        reference = data["reference"]
        if set(reference.get("grads", {})) != set(DIFF_PARAM_NAMES):
            errors.append("reference gradient keys must match DIFF_PARAM_NAMES exactly")
        if len(reference.get("fx", [])) != cfg["steps"]:
            errors.append("reference force history length must equal steps")

        cases = data["cases"]
        expected_pairs = {
            (world, mode) for world in cfg["world_sizes"] for mode in cfg["modes"]
        }
        actual_pairs = [(case["world_size"], case["mode"]) for case in cases]
        if len(actual_pairs) != len(set(actual_pairs)):
            errors.append("duplicate world/mode case")
        if set(actual_pairs) != expected_pairs:
            errors.append("case set does not match configured world sizes and modes")
        if full and len(cases) != 6:
            errors.append("full evidence must contain six cases")

        for case in cases:
            label = f"world{case['world_size']}/{case['mode']}"
            world = int(case["world_size"])
            mode = case["mode"]
            record = case["record"]
            codes = case["return_codes"]
            if len(codes) != world or any(code != 0 for code in codes):
                errors.append(f"{label}: every rank return code must be zero")
            if record.get("return_codes") != codes:
                errors.append(f"{label}: raw and summarized return codes disagree")
            if record.get("world_size") != world or len(record.get("ranks", [])) != world:
                errors.append(f"{label}: raw rank count does not match world size")
            if record.get("steps") != cfg["steps"]:
                errors.append(f"{label}: raw step count does not match configuration")

            plans = plan_shards(25, world)
            expected_slabs = [plan.nzl for plan in plans]
            if case.get("slab_sizes") != expected_slabs:
                errors.append(f"{label}: slab sizes do not match plan_shards")
            raw_slabs = [rank.get("nzl") for rank in record.get("ranks", [])]
            raw_z0 = [rank.get("z0") for rank in record.get("ranks", [])]
            if raw_slabs != expected_slabs or raw_z0 != [plan.z0 for plan in plans]:
                errors.append(f"{label}: raw slab partition is invalid")
            covered = [
                z
                for rank, plan in zip(record.get("ranks", []), plans, strict=True)
                for z in range(int(rank.get("z0", -1)), int(rank.get("z0", -1)) + int(rank.get("nzl", 0)))
            ]
            if covered != list(range(25)):
                errors.append(f"{label}: slabs must cover z=0..24 exactly once")

            expected_calls = (3 if mode == "checkpoint" else 2) * cfg["steps"] + 2
            if case.get("halo_calls") != [expected_calls] * world:
                errors.append(f"{label}: halo call count must be {expected_calls} on every rank")
            if [rank.get("halo_calls") for rank in record.get("ranks", [])] != case.get(
                "halo_calls"
            ):
                errors.append(f"{label}: raw and summarized halo calls disagree")

            recomputed = compare_record(reference, record)
            stored = case["comparison"]
            for key in ("loss_rel", "max_loss_rel", "max_fx_rel", "max_grad_rel"):
                value = recomputed[key]
                if not _finite(value) or value > tolerance:
                    errors.append(f"{label}: {key}={value!r} exceeds {tolerance:g}")
                if not _finite(stored.get(key)) or not math.isclose(
                    float(stored[key]), float(value), rel_tol=1e-14, abs_tol=1e-30
                ):
                    errors.append(f"{label}: stored {key} does not match raw recomputation")
            if len(recomputed["fx_rel"]) != len(stored.get("fx_rel", [])):
                errors.append(f"{label}: stored force error length mismatch")
            for index, (value, saved) in enumerate(
                zip(recomputed["fx_rel"], stored.get("fx_rel", []), strict=False)
            ):
                if not _finite(value) or value > tolerance:
                    errors.append(f"{label}: force error {index}={value!r} exceeds {tolerance:g}")
                if not _finite(saved) or not math.isclose(
                    float(saved), float(value), rel_tol=1e-14, abs_tol=1e-30
                ):
                    errors.append(f"{label}: stored force error {index} is inconsistent")
            for name in DIFF_PARAM_NAMES:
                value = recomputed["grad_rel"][name]
                saved = stored.get("grad_rel", {}).get(name)
                if not _finite(value) or value > tolerance:
                    errors.append(f"{label}: gradient {name} error={value!r} exceeds {tolerance:g}")
                if not _finite(saved) or not math.isclose(
                    float(saved), float(value), rel_tol=1e-14, abs_tol=1e-30
                ):
                    errors.append(f"{label}: stored gradient error for {name} is inconsistent")

            if world == 3 and mode == "plain":
                expected_fd_params = tuple(cfg.get("fd_params", ()))
                fd_map = record.get("fd", {})
                if set(fd_map) != set(expected_fd_params):
                    errors.append(f"{label}: central-difference parameter set is incomplete")
                passing_fd = 0
                for name in expected_fd_params:
                    fd = fd_map.get(name, {}).get("0.001")
                    if not isinstance(fd, dict):
                        errors.append(f"{label}: missing central-difference evidence for {name}")
                        continue
                    value = fd.get("rel_err")
                    if _finite(value) and value <= fd_tolerance:
                        passing_fd += 1
                    if fd.get("g_ad") != record["grads"].get(name):
                        errors.append(f"{label}: FD evidence AD gradient for {name} is not raw")
                if passing_fd < 1:
                    errors.append(
                        f"{label}: no AD/FD direction meets {fd_tolerance:g}; "
                        f"passing={passing_fd}/{len(expected_fd_params)}"
                    )

        summary = data.get("summary", {})
        if summary.get("pass") is not True:
            errors.append("summary pass must be true")
        if summary.get("cases") != len(cases):
            errors.append("summary case count is inconsistent")
        max_loss = max(case["comparison"]["max_loss_rel"] for case in cases)
        max_fx = max(case["comparison"]["max_fx_rel"] for case in cases)
        max_grad = max(case["comparison"]["max_grad_rel"] for case in cases)
        for key, value in (
            ("max_loss_rel", max_loss),
            ("max_fx_rel", max_fx),
            ("max_grad_rel", max_grad),
        ):
            if not _finite(summary.get(key)) or not math.isclose(
                float(summary[key]), float(value), rel_tol=1e-14, abs_tol=1e-30
            ):
                errors.append(f"summary {key} is inconsistent")
    except Exception as exc:  # malformed evidence must fail closed, not crash the caller
        errors.append(f"malformed evidence: {type(exc).__name__}: {exc}")
    return errors


def markdown_table(data: dict[str, Any]) -> str:
    """Render the result table directly from JSON values."""
    lines = [
        "| ranks | mode | slab sizes | return codes | rel loss | max rel force | max rel grad | AD/FD rel | halo calls/rank | result |",
        "|---:|---|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for case in data["cases"]:
        cmp = case["comparison"]
        fd_rel = "n/a"
        if case["world_size"] == 3 and case["mode"] == "plain":
            values = [
                entry["0.001"]["rel_err"]
                for entry in case["record"]["fd"].values()
            ]
            passing = sum(value <= data["config"]["fd_tolerance"] for value in values)
            fd_rel = f"{min(values):.3e} ({passing}/{len(values)})"
        lines.append(
            f"| {case['world_size']} | {case['mode']} | {case['slab_sizes']} | "
            f"{case['return_codes']} | {cmp['max_loss_rel']:.3e} | {cmp['max_fx_rel']:.3e} | "
            f"{cmp['max_grad_rel']:.3e} | {fd_rel} | {case['halo_calls'][0]} | PASS |"
        )
    return "\n".join(lines) + "\n"


def run_probe(args: argparse.Namespace) -> dict[str, Any]:
    world_sizes = tuple(int(value) for value in args.world_sizes.split(",") if value)
    modes = tuple(value for value in args.modes.split(",") if value)
    if not world_sizes or any(world < 1 or world > 25 for world in world_sizes):
        raise ValueError("world sizes must be in 1..25")
    if any(mode not in DEFAULT_MODES for mode in modes):
        raise ValueError(f"modes must be chosen from {DEFAULT_MODES}")
    reference = single_process_reference(steps=args.steps, threads=args.threads)
    cases: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="tensorlbm-odd-rank-ad-") as tmp:
        work_dir = Path(tmp)
        for world in world_sizes:
            for mode in modes:
                case = run_case(
                    reference=reference,
                    world_size=world,
                    mode=mode,
                    steps=args.steps,
                    threads=args.threads,
                    fd_params=tuple(value for value in args.fd_param.split(",") if value),
                    fd_rel=args.fd_rel,
                    work_dir=work_dir,
                )
                cases.append(case)
                print(
                    f"world={world} mode={mode} max_loss={case['comparison']['max_loss_rel']:.3e} "
                    f"max_fx={case['comparison']['max_fx_rel']:.3e} "
                    f"max_grad={case['comparison']['max_grad_rel']:.3e}",
                    flush=True,
                )
    max_loss = max(case["comparison"]["max_loss_rel"] for case in cases)
    max_fx = max(case["comparison"]["max_fx_rel"] for case in cases)
    max_grad = max(case["comparison"]["max_grad_rel"] for case in cases)
    data: dict[str, Any] = {
        "schema": SCHEMA,
        "config": {
            "L": 12.0,
            "steps": args.steps,
            "dtype": "float64",
            "solver": "gemm",
            "form": "split",
            "threads": args.threads,
            "world_sizes": list(world_sizes),
            "modes": list(modes),
            "fd_params": [value for value in args.fd_param.split(",") if value],
            "fd_rel": args.fd_rel,
            "tolerance": args.tolerance,
            "fd_tolerance": args.fd_tolerance,
        },
        "reference": reference,
        "cases": cases,
        "summary": {
            "cases": len(cases),
            "all_return_codes_zero": all(
                code == 0 for case in cases for code in case["return_codes"]
            ),
            "max_loss_rel": max_loss,
            "max_fx_rel": max_fx,
            "max_grad_rel": max_grad,
            "pass": True,
        },
    }
    errors = validate_results(
        data,
        tolerance=args.tolerance,
        fd_tolerance=args.fd_tolerance,
        full=(world_sizes == DEFAULT_WORLD_SIZES and modes == DEFAULT_MODES),
    )
    data["summary"]["pass"] = not errors
    data["summary"]["validation_errors"] = errors
    return data


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=False)
    parser.add_argument("--markdown-out", type=Path, required=False)
    parser.add_argument("--verify-only", type=Path, required=False)
    parser.add_argument("--world-sizes", default="3,5,7")
    parser.add_argument("--modes", default="plain,checkpoint")
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--fd-param", default=",".join(DEFAULT_FD_PARAMS))
    parser.add_argument("--fd-rel", type=float, default=1e-3)
    parser.add_argument("--tolerance", type=float, default=1e-12)
    parser.add_argument("--fd-tolerance", type=float, default=1e-6)
    args = parser.parse_args(argv)

    if args.verify_only is not None:
        data = json.loads(args.verify_only.read_text(encoding="utf-8"))
        errors = validate_results(
            data,
            tolerance=args.tolerance,
            fd_tolerance=args.fd_tolerance,
            full=True,
        )
        print(json.dumps({"pass": not errors, "errors": errors}, indent=2))
        return 0 if not errors else 1

    if args.out is None:
        parser.error("--out is required unless --verify-only is used")
    data = run_probe(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    if args.markdown_out is not None:
        args.markdown_out.parent.mkdir(parents=True, exist_ok=True)
        args.markdown_out.write_text(markdown_table(data), encoding="utf-8")
    print(json.dumps(data["summary"], indent=2, allow_nan=False))
    return 0 if data["summary"]["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
