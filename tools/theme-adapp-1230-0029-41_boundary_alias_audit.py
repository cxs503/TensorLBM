#!/usr/bin/env python3
"""Audit alias-aware finite-scalar validation for differentiable boundaries.

The audit exercises the public boundary API with real tensors.  ``--check``
requires every adversarial value to fail closed with ``ValueError`` and every
legal control to remain bitwise/gradient equivalent.  ``--expect-vulnerable``
is only for recording the pre-fix counterexample bundle.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Callable

import torch

from tensorlbm.autograd_path import InletSpec, OutletSpec, WallSpec, apply_boundaries

TASK_KEY = "theme-adapp-1230-0029-41"
FD_STEP = 1e-5
FD_TOLERANCE = 1e-6


def _tensors() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(41)
    f = torch.randn(19, 2, 3, 4, generator=generator, dtype=torch.float64)
    outlet_prev = torch.randn(19, 2, 3, 1, generator=generator, dtype=torch.float64)
    weights = torch.randn(f.shape, generator=generator, dtype=torch.float64)
    return f, outlet_prev, weights


def _adversarial_cases() -> list[dict[str, object]]:
    huge = 10**10000
    return [
        {"name": "inlet.data.nan", "target": "inlet", "field": "ux", "alias": "data", "value": math.nan},
        {"name": "inlet.data.posinf", "target": "inlet", "field": "ux", "alias": "data", "value": math.inf},
        {"name": "inlet.data.zouhe_one", "target": "inlet", "field": "ux", "alias": "data", "value": 1.0},
        {"name": "inlet.numpy.nan", "target": "inlet", "field": "ux", "alias": "numpy", "value": math.nan},
        {"name": "inlet.numpy.posinf", "target": "inlet", "field": "ux", "alias": "numpy", "value": math.inf},
        {"name": "inlet.data_assign.nan", "target": "inlet", "field": "ux", "alias": "data_assign", "value": math.nan},
        {"name": "outlet.data.one", "target": "outlet", "field": "u_conv", "alias": "data", "value": 1.0},
        {"name": "outlet.data.nan", "target": "outlet", "field": "u_conv", "alias": "data", "value": math.nan},
        {"name": "outlet.numpy.negative", "target": "outlet", "field": "u_conv", "alias": "numpy", "value": -0.1},
        {"name": "wall_rho.data.zero", "target": "wall", "field": "rho0", "alias": "data", "value": 0.0},
        {"name": "wall_ux.data.nan", "target": "wall", "field": "ux", "alias": "data", "value": math.nan},
        {"name": "wall_override.data.inf", "target": "override", "field": "ux", "alias": "data", "value": math.inf},
        {"name": "wall_override.numpy.negative_rho", "target": "override", "field": "rho0", "alias": "numpy", "value": -1.0},
        {"name": "inlet.huge_int", "target": "inlet", "field": "ux", "alias": "huge_int", "value": huge},
        {"name": "outlet.huge_negative_int", "target": "outlet", "field": "u_conv", "alias": "huge_int", "value": -huge},
        {"name": "wall.huge_int", "target": "wall", "field": "rho0", "alias": "huge_int", "value": huge},
    ]


def _initial_for(target: str, field: str) -> float:
    if field == "rho0":
        return 1.0
    if target == "outlet":
        return 0.06
    return 0.05


def _make_spec(target: str, field: str, value: float | torch.Tensor):
    if target == "inlet":
        return InletSpec(method="zouhe", ux=value) if field == "ux" else InletSpec(ux=value)
    if target == "outlet":
        return OutletSpec(method="convective", u_conv=value)
    if target == "wall":
        return WallSpec(method="freestream", **{field: value})
    if target == "override":
        return WallSpec(
            method="free-slip",
            overrides={"+z": WallSpec(method="freestream", **{field: value})},
        )
    raise AssertionError(target)


def _kwargs_for(target: str, spec) -> dict[str, object]:
    if target == "inlet":
        return {"inlet": spec}
    if target == "outlet":
        return {"outlet": spec}
    return {"walls": spec}


def _run_adversarial(case: dict[str, object], f: torch.Tensor, prev: torch.Tensor) -> dict[str, object]:
    target = str(case["target"])
    field = str(case["field"])
    alias = str(case["alias"])
    value = case["value"]
    stage = "construct"
    try:
        if alias == "huge_int":
            spec = _make_spec(target, field, value)  # type: ignore[arg-type]
        else:
            tensor = torch.tensor(_initial_for(target, field), dtype=torch.float64)
            spec = _make_spec(target, field, tensor)
            stage = "mutate"
            if alias == "data":
                tensor.data.fill_(float(value))
            elif alias == "data_assign":
                tensor.data = torch.tensor(float(value), dtype=torch.float64)
            elif alias == "numpy":
                tensor.numpy()[...] = float(value)
            else:
                raise AssertionError(alias)
        stage = "use"
        out = apply_boundaries(f, outlet_prev=prev, **_kwargs_for(target, spec))
        return {
            "case": case["name"],
            "stage": stage,
            "accepted": True,
            "finite_output": bool(torch.isfinite(out).all()),
            "exception": None,
        }
    except Exception as error:  # evidence records the exact public failure class
        return {
            "case": case["name"],
            "stage": stage,
            "accepted": False,
            "finite_output": None,
            "exception": type(error).__name__,
            "message": str(error),
        }


def _legal_pairs() -> list[tuple[str, dict[str, object], dict[str, object]]]:
    return [
        (
            "inlet.equilibrium",
            {"inlet": InletSpec(ux=0.05, uy=0.01, uz=-0.02, rho0=1.02)},
            {"inlet": InletSpec(ux=torch.tensor(0.05, dtype=torch.float64), uy=torch.tensor(0.01, dtype=torch.float64), uz=torch.tensor(-0.02, dtype=torch.float64), rho0=torch.tensor(1.02, dtype=torch.float64))},
        ),
        (
            "inlet.zouhe",
            {"inlet": InletSpec(method="zouhe", ux=0.05, rho0=1.02)},
            {"inlet": InletSpec(method="zouhe", ux=torch.tensor(0.05, dtype=torch.float64), rho0=torch.tensor(1.02, dtype=torch.float64))},
        ),
        (
            "outlet.convective",
            {"outlet": OutletSpec(method="convective", u_conv=0.06)},
            {"outlet": OutletSpec(method="convective", u_conv=torch.tensor(0.06, dtype=torch.float64))},
        ),
        (
            "wall.freestream",
            {"walls": WallSpec(method="freestream", rho0=1.02, ux=0.05, uy=0.01, uz=-0.02)},
            {"walls": WallSpec(method="freestream", rho0=torch.tensor(1.02, dtype=torch.float64), ux=torch.tensor(0.05, dtype=torch.float64), uy=torch.tensor(0.01, dtype=torch.float64), uz=torch.tensor(-0.02, dtype=torch.float64))},
        ),
        (
            "wall.per_face",
            {"walls": WallSpec(method="free-slip", overrides={"+z": WallSpec(method="freestream", ux=0.05)})},
            {"walls": WallSpec(method="free-slip", overrides={"+z": WallSpec(method="freestream", ux=torch.tensor(0.05, dtype=torch.float64))})},
        ),
        (
            "combined",
            {"inlet": InletSpec(method="zouhe", ux=0.05), "outlet": OutletSpec(method="convective", u_conv=0.06), "walls": WallSpec(method="freestream", rho0=1.02, ux=0.04)},
            {"inlet": InletSpec(method="zouhe", ux=torch.tensor(0.05, dtype=torch.float64)), "outlet": OutletSpec(method="convective", u_conv=torch.tensor(0.06, dtype=torch.float64)), "walls": WallSpec(method="freestream", rho0=torch.tensor(1.02, dtype=torch.float64), ux=torch.tensor(0.04, dtype=torch.float64))},
        ),
        (
            "wall.free_slip_explicit",
            {"walls": WallSpec(method="free-slip", rho0=1.02, ux=0.05, uy=0.01, uz=-0.02)},
            {"walls": WallSpec(method="free-slip", rho0=torch.tensor(1.02, dtype=torch.float64), ux=torch.tensor(0.05, dtype=torch.float64), uy=torch.tensor(0.01, dtype=torch.float64), uz=torch.tensor(-0.02, dtype=torch.float64))},
        ),
        (
            "inlet.equilibrium_rho",
            {"inlet": InletSpec(ux=0.03, rho0=1.01)},
            {"inlet": InletSpec(ux=torch.tensor(0.03, dtype=torch.float64), rho0=torch.tensor(1.01, dtype=torch.float64))},
        ),
    ]


def _gradient_cases() -> list[tuple[str, float, Callable[[torch.Tensor], object]]]:
    return [
        ("inlet.equilibrium.ux", 0.05, lambda value: InletSpec(ux=value)),
        ("inlet.zouhe.ux", 0.05, lambda value: InletSpec(method="zouhe", ux=value)),
        ("inlet.equilibrium.rho0", 1.02, lambda value: InletSpec(rho0=value)),
        ("outlet.convective.u_conv", 0.06, lambda value: OutletSpec(method="convective", u_conv=value)),
        ("wall.freestream.ux", 0.05, lambda value: WallSpec(method="freestream", ux=value)),
        ("wall.override.ux", 0.05, lambda value: WallSpec(method="free-slip", overrides={"+z": WallSpec(method="freestream", ux=value)})),
    ]


def _gradient_row(
    name: str,
    initial: float,
    factory: Callable[[torch.Tensor], object],
    f: torch.Tensor,
    prev: torch.Tensor,
    weights: torch.Tensor,
) -> dict[str, object]:
    leaf = torch.tensor(initial, dtype=torch.float64, requires_grad=True)

    def objective(value: torch.Tensor) -> torch.Tensor:
        spec = factory(value)
        if isinstance(spec, InletSpec):
            kwargs = {"inlet": spec}
        elif isinstance(spec, OutletSpec):
            kwargs = {"outlet": spec}
        else:
            kwargs = {"walls": spec}
        return (apply_boundaries(f, outlet_prev=prev, **kwargs) * weights).sum()

    ad = torch.autograd.grad(objective(leaf), leaf)[0]
    with torch.no_grad():
        fd = (objective(leaf + FD_STEP) - objective(leaf - FD_STEP)) / (2.0 * FD_STEP)
    ad_value = float(ad.detach())
    fd_value = float(fd.detach())
    error = abs(ad_value - fd_value) / max(abs(ad_value), abs(fd_value), 1e-300)
    return {
        "case": name,
        "ad": ad_value,
        "fd": fd_value,
        "relative_error": error,
        "finite": math.isfinite(error) and math.isfinite(ad_value) and math.isfinite(fd_value),
        "nonzero": ad_value != 0.0 and fd_value != 0.0,
        "tolerance": FD_TOLERANCE,
        "pass": math.isfinite(error) and ad_value != 0.0 and fd_value != 0.0 and error <= FD_TOLERANCE,
    }


def run_audit() -> dict[str, object]:
    f, prev, weights = _tensors()
    adversarial = [_run_adversarial(case, f, prev) for case in _adversarial_cases()]
    for row in adversarial:
        row["vulnerable"] = row["accepted"] or row["exception"] != "ValueError"
        row["fixed"] = row["exception"] == "ValueError"

    bitwise = []
    for name, scalar_kwargs, tensor_kwargs in _legal_pairs():
        scalar_out = apply_boundaries(f, outlet_prev=prev, **scalar_kwargs)
        tensor_out = apply_boundaries(f, outlet_prev=prev, **tensor_kwargs)
        bitwise.append(
            {
                "case": name,
                "equal": torch.equal(scalar_out, tensor_out),
                "max_abs_difference": float((scalar_out - tensor_out).abs().max()),
            }
        )

    gradients = [
        _gradient_row(name, initial, factory, f, prev, weights)
        for name, initial, factory in _gradient_cases()
    ]
    fixed_pass = all(row["fixed"] for row in adversarial)
    vulnerable_pass = sum(bool(row["vulnerable"]) for row in adversarial) >= 12
    controls_pass = all(row["equal"] for row in bitwise) and all(row["pass"] for row in gradients)
    return {
        "schema_version": 1,
        "task_key": TASK_KEY,
        "summary": {
            "fixed_pass": fixed_pass,
            "vulnerable_pass": vulnerable_pass,
            "controls_pass": controls_pass,
            "adversarial_total": len(adversarial),
            "adversarial_fixed": sum(bool(row["fixed"]) for row in adversarial),
            "adversarial_vulnerable": sum(bool(row["vulnerable"]) for row in adversarial),
            "false_accepts": sum(bool(row["accepted"]) for row in adversarial),
            "unexpected_exceptions": sum(row["exception"] not in (None, "ValueError") for row in adversarial),
            "bitwise_pairs": len(bitwise),
            "bitwise_pairs_equal": sum(bool(row["equal"]) for row in bitwise),
            "gradient_cases": len(gradients),
            "gradient_cases_pass": sum(bool(row["pass"]) for row in gradients),
            "gradient_tolerance": FD_TOLERANCE,
            "fd_step": FD_STEP,
        },
        "adversarial": adversarial,
        "bitwise_pairs": bitwise,
        "gradients": gradients,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--expect-vulnerable", action="store_true")
    args = parser.parse_args()
    result = run_audit()
    text = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    print(json.dumps(result["summary"], sort_keys=True))
    if args.expect_vulnerable:
        return 0 if result["summary"]["vulnerable_pass"] else 1
    if args.check:
        return 0 if result["summary"]["fixed_pass"] and result["summary"]["controls_pass"] else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
