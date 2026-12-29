#!/usr/bin/env python3
"""Reproduce and gate the precomputed BandPlan compatibility contract."""

from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import subprocess

import torch

from tensorlbm.gemm_step import BandPlan, band_plan, differentiable_step_gemm

TASK_KEY = "theme-adapp-1229-2041-84"
GRID = (4, 5, 6)
TAU = 0.9
INVALID_CASES = (
    "cross_grid_same_box",
    "empty_with_stale_weights",
    "w_bb_broadcast",
    "s_bb_broadcast",
    "dtype_mismatch",
    "negative_bb",
    "w_bb_scalar",
    "s_bb_scalar",
    "s_shift_dtype",
    "dst_relocated",
    "bb4_relocated",
    "w_bb_dtype",
)


def _case():
    generator = torch.Generator().manual_seed(2041)
    f = torch.rand(19, *GRID, generator=generator, dtype=torch.float64) + 0.1
    solid = torch.zeros(GRID, dtype=torch.float64)
    solid[1:3, 1:3, 1:3] = 0.4
    weight = 1.0 - solid
    return f, solid, weight, band_plan(solid)


def _invalid_plan(name, plan, weight):
    if name == "cross_grid_same_box":
        solid = torch.zeros((8, 9, 10), dtype=torch.float64)
        solid[1:3, 1:3, 1:3] = 0.8
        return band_plan(solid)
    if name == "empty_with_stale_weights":
        return BandPlan(
            None,
            None,
            torch.ones(1, 1, 1, 1, dtype=torch.float64),
            torch.ones(1, 1, 1, dtype=torch.float64),
            (None,) * 19,
            (None,) * 19,
        )
    if name == "w_bb_broadcast":
        return replace(plan, w_bb=torch.ones(1, 1, 1, 1, dtype=torch.float64))
    if name == "s_bb_broadcast":
        return replace(plan, s_bb=torch.ones(1, 1, dtype=torch.float64))
    if name == "dtype_mismatch":
        return band_plan((1.0 - weight).float())
    if name == "negative_bb":
        bb = (slice(-3, 3), slice(1, 3), slice(1, 3))
        return replace(plan, bb=bb, bb4=(slice(None),) + bb)
    if name == "w_bb_scalar":
        return replace(plan, w_bb=torch.tensor(1.0, dtype=torch.float64))
    if name == "s_bb_scalar":
        return replace(plan, s_bb=torch.tensor(0.4, dtype=torch.float64))
    if name == "s_shift_dtype":
        shifted = list(plan.s_shift)
        shifted[0] = shifted[0].float()
        return replace(plan, s_shift=tuple(shifted))
    if name == "dst_relocated":
        dst = list(plan.dst)
        dst[0] = (slice(2, 4), slice(1, 3), slice(1, 3))
        return replace(plan, dst=tuple(dst))
    if name == "bb4_relocated":
        return replace(plan, bb4=(slice(None), slice(2, 4), slice(1, 3), slice(1, 3)))
    if name == "w_bb_dtype":
        return replace(plan, w_bb=plan.w_bb.float())
    raise KeyError(name)


def _gradient(f, weight, mode):
    w = weight.detach().clone().requires_grad_(True)
    plan = "auto" if mode == "auto" else band_plan(1.0 - w)
    probe = torch.linspace(0.1, 1.0, f.numel(), dtype=torch.float64).reshape_as(f)
    out, sampled = differentiable_step_gemm(f, TAU, weight=w, band=plan, return_probe=True)
    (out * probe + sampled * (1.0 - probe)).sum().backward()
    return w.grad


def run_audit():
    f, solid, weight, plan = _case()
    invalid = []
    for name in INVALID_CASES:
        try:
            differentiable_step_gemm(
                f, TAU, weight=weight, band=_invalid_plan(name, plan, weight)
            )
        except (TypeError, ValueError) as exc:
            invalid.append({"case": name, "rejected": True, "error_type": type(exc).__name__})
        except Exception as exc:  # a wrong exception type is still a failed gate
            invalid.append({"case": name, "rejected": False, "error_type": type(exc).__name__})
        else:
            invalid.append({"case": name, "rejected": False, "error_type": None})

    auto = differentiable_step_gemm(f, TAU, weight=weight, band="auto")
    precomputed = differentiable_step_gemm(f, TAU, weight=weight, band=plan)
    valid_bitwise = torch.equal(auto, precomputed)

    auto_grad = _gradient(f, weight, "auto")
    plan_grad = _gradient(f, weight, "precomputed")
    gradient_bitwise = torch.equal(auto_grad, plan_grad)

    probe = torch.linspace(0.2, 1.2, f.numel(), dtype=torch.float64).reshape_as(f)

    def loss(scale):
        w = 1.0 - 0.4 * solid * scale
        out, sampled = differentiable_step_gemm(
            f, TAU, weight=w, band=band_plan(1.0 - w), return_probe=True
        )
        return (out * probe + 0.3 * sampled).sum()

    scale = torch.tensor(1.0, dtype=torch.float64, requires_grad=True)
    loss(scale).backward()
    ad = float(scale.grad)
    h = 1e-6
    fd = float((loss(1.0 + h) - loss(1.0 - h)) / (2.0 * h))
    gradient_rel_error = abs(ad - fd) / max(abs(fd), 1e-300)

    manual = BandPlan(plan.bb, plan.bb4, plan.w_bb, plan.s_bb, plan.dst, plan.s_shift)
    manual_bitwise = torch.equal(
        differentiable_step_gemm(f, TAU, weight=weight, band=manual), auto
    )
    empty_full_bitwise = True
    solid_cases = (
        torch.zeros(GRID, dtype=torch.float64),
        torch.ones(GRID, dtype=torch.float64),
    )
    for solid_case in solid_cases:
        w = 1.0 - solid_case
        expected = differentiable_step_gemm(f, TAU, weight=w, band="auto")
        got = differentiable_step_gemm(f, TAU, weight=w, band=band_plan(solid_case))
        empty_full_bitwise = empty_full_bitwise and torch.equal(got, expected)

    root = Path(__file__).resolve().parents[1]
    pre_fix_path = root / "docs" / "theme_adapp_1229_2041_84" / "pre_fix.json"
    pre_fix = json.loads(pre_fix_path.read_text()) if pre_fix_path.exists() else {}
    base_commit = subprocess.check_output(
        ["git", "merge-base", "HEAD", "origin/main"], text=True
    ).strip()
    source_commit = base_commit[:12]
    source_file_sha256 = hashlib.sha256(
        (root / "src" / "tensorlbm" / "gemm_step.py").read_bytes()
    ).hexdigest()
    rejected = sum(row["rejected"] for row in invalid)
    return {
        "task_key": TASK_KEY,
        "source_commit": source_commit,
        "source_file_sha256": source_file_sha256,
        "grid": list(GRID),
        "dtype": "float64",
        "pre_fix_accepted_count": pre_fix.get("accepted_count"),
        "pre_fix_max_diff_auto": max(
            (row.get("diff_auto", 0.0) for row in pre_fix.get("cases", [])), default=None
        ),
        "invalid_cases": invalid,
        "valid_precomputed_bitwise": valid_bitwise,
        "valid_gradient_bitwise": gradient_bitwise,
        "manual_plan_bitwise": manual_bitwise,
        "empty_full_plans_bitwise": empty_full_bitwise,
        "gradient_ad": ad,
        "gradient_fd": fd,
        "gradient_rel_error": gradient_rel_error,
        "summary": {
            "invalid_rejected": rejected,
            "invalid_total": len(invalid),
            "all_valid_bitwise": bool(
                valid_bitwise and gradient_bitwise and manual_bitwise and empty_full_bitwise
            ),
            "gradient_within_1e_6": bool(gradient_rel_error <= 1e-6),
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = run_audit()
    text = json.dumps(result, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text)
    if args.check:
        summary = result["summary"]
        ok = (
            summary["invalid_rejected"] == summary["invalid_total"] == 12
            and summary["all_valid_bitwise"]
            and summary["gradient_within_1e_6"]
            and result["pre_fix_accepted_count"] == 12
        )
        print(json.dumps({"check_passed": ok, **summary}, indent=2))
        return 0 if ok else 1
    print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
