#!/usr/bin/env python3
"""Reproduce and verify the hard-mask contract of ``differentiable_step_gemm``.

The same script can be run against the pre-fix revision (``--mode baseline``)
or the fixed revision (``--mode fixed``).  It executes the real solver; no
solver outputs are hard-coded.  All summary numbers in the Markdown report are
rendered from the JSON record.
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import warnings
from pathlib import Path

import torch

from tensorlbm.d3q19 import equilibrium3d
from tensorlbm.gemm_step import differentiable_step_gemm

TASK_KEY = "theme-adapp-1229-2020-70"
SCHEMA = "tensorlbm.hard_mask_contract.v1"
SHAPE = (4, 4, 4)
COLLISIONS = ("bgk", "mrt", "cumulant")
CONFIGS = (("bgk", "split"), ("bgk", "packed"), ("mrt", "split"), ("cumulant", "split"))
AD_FD_LIMIT = 1.0e-6


def _state() -> torch.Tensor:
    gen = torch.Generator().manual_seed(202070)
    rho = torch.ones(SHAPE, dtype=torch.float64)
    ux = 0.02 * torch.rand(SHAPE, generator=gen, dtype=torch.float64)
    uy = 0.01 * torch.rand(SHAPE, generator=gen, dtype=torch.float64)
    uz = 0.005 * torch.rand(SHAPE, generator=gen, dtype=torch.float64)
    f = equilibrium3d(rho, ux, uy, uz)
    noise = torch.rand((19, *SHAPE), generator=gen, dtype=torch.float64) - 0.5
    return f + 1.0e-2 * noise


def _mask() -> torch.Tensor:
    mask = torch.zeros(SHAPE, dtype=torch.bool)
    mask[1:3, 1:3, 1:3] = True
    return mask


def _invalid_masks(mask: torch.Tensor) -> list[tuple[str, object]]:
    return [
        ("float_binary", mask.to(torch.float64)),
        ("float_soft", torch.full(SHAPE, 0.5, dtype=torch.float64)),
        ("float_nan", torch.full(SHAPE, float("nan"), dtype=torch.float64)),
        ("float_pos_inf", torch.full(SHAPE, float("inf"), dtype=torch.float64)),
        ("float_neg_inf", torch.full(SHAPE, float("-inf"), dtype=torch.float64)),
        ("float_negative", -torch.ones(SHAPE, dtype=torch.float64)),
        ("float_above_one", 2.0 * torch.ones(SHAPE, dtype=torch.float64)),
        ("integer_binary", mask.to(torch.int64)),
        ("complex_binary", mask.to(torch.complex128)),
        ("wrong_rank_2d", mask[0]),
        ("wrong_rank_4d", mask.unsqueeze(0)),
        ("scalar", torch.tensor(True)),
        ("wrong_shape_larger", torch.zeros((4, 4, 5), dtype=torch.bool)),
        ("broadcast_z", mask[:1]),
        ("broadcast_y", mask[:, :1]),
        ("broadcast_x", mask[:, :, :1]),
        ("cross_device_meta", torch.empty(SHAPE, dtype=torch.bool, device="meta")),
        ("non_tensor_list", mask.tolist()),
    ]


def _relative_error(ad: torch.Tensor, fd: torch.Tensor) -> float:
    if ad.numel() == 1:
        denominator = max(abs(float(fd.detach())), 1.0e-30)
        return abs(float(ad.detach()) - float(fd.detach())) / denominator
    denominator = max(float(torch.linalg.vector_norm(fd.detach())), 1.0e-30)
    return float(torch.linalg.vector_norm(ad.detach() - fd.detach())) / denominator


def _invalid_records(mode: str) -> list[dict]:
    f = _state()
    mask = _mask()
    records = []
    for collision in COLLISIONS:
        periodic = differentiable_step_gemm(f, 0.8, collision=collision)
        for name, bad_mask in _invalid_masks(mask):
            record = {"collision": collision, "name": name}
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    out = differentiable_step_gemm(f, 0.8, bad_mask, collision=collision)
            except Exception as exc:  # evidence records the real failure mode
                record.update(
                    rejected=True,
                    error_type=type(exc).__name__,
                    message=str(exc),
                    contract_error=isinstance(exc, ValueError) and "mask" in str(exc),
                )
            else:
                record.update(
                    rejected=False,
                    output_shape=list(out.shape),
                    finite=bool(torch.isfinite(out).all()),
                    matches_empty_geometry=bool(torch.equal(out, periodic)),
                )
            records.append(record)
    return records


def _parity_records() -> list[dict]:
    f0 = _state()
    mask = _mask()
    weight = (~mask).to(torch.float64)
    records = []
    for collision, form in CONFIGS:
        f_mask, f_weight = f0.clone(), f0.clone()
        bitwise = True
        max_abs = 0.0
        for _ in range(2):
            f_mask = differentiable_step_gemm(
                f_mask, 0.8, mask, collision=collision, form=form
            )
            f_weight = differentiable_step_gemm(
                f_weight, 0.8, weight=weight, collision=collision, form=form
            )
            bitwise = bitwise and torch.equal(f_mask, f_weight)
            max_abs = max(max_abs, float((f_mask - f_weight).abs().max()))
        records.append(
            {
                "collision": collision,
                "form": form,
                "steps": 2,
                "bitwise_equal": bool(bitwise),
                "max_abs": max_abs,
            }
        )
    return records


def _gradient_records() -> list[dict]:
    f = _state()
    mask = _mask()
    gen = torch.Generator().manual_seed(202071)
    probe = torch.randn(f.shape, generator=gen, dtype=torch.float64)
    coords = torch.linspace(-1.0, 1.0, SHAPE[0], dtype=torch.float64)
    smooth = 0.5 + 0.2 * torch.sin(coords[:, None, None] + coords[None, :, None] + coords[None, None, :])
    records = []
    for collision, form in CONFIGS:
        tau = torch.tensor(0.8, dtype=torch.float64, requires_grad=True)
        out = differentiable_step_gemm(f, tau, mask, collision=collision, form=form)
        (ad_tau,) = torch.autograd.grad((out * probe).sum(), tau)
        eps = 1.0e-5
        plus = differentiable_step_gemm(f, 0.8 + eps, mask, collision=collision, form=form)
        minus = differentiable_step_gemm(f, 0.8 - eps, mask, collision=collision, form=form)
        fd_tau = ((plus * probe).sum() - (minus * probe).sum()) / (2.0 * eps)
        tau_rel = _relative_error(ad_tau, fd_tau)

        weight = smooth.clone().requires_grad_()
        out_w = differentiable_step_gemm(f, 0.8, weight=weight, collision=collision, form=form)
        (ad_weight,) = torch.autograd.grad((out_w * probe).sum(), weight)
        direction = torch.randn(
            weight.shape, generator=torch.Generator().manual_seed(202072), dtype=torch.float64
        )
        direction = direction / torch.linalg.vector_norm(direction)
        ad_direction = (ad_weight * direction).sum()
        plus_w = differentiable_step_gemm(
            f, 0.8, weight=weight.detach() + eps * direction, collision=collision, form=form
        )
        minus_w = differentiable_step_gemm(
            f, 0.8, weight=weight.detach() - eps * direction, collision=collision, form=form
        )
        fd_direction = ((plus_w * probe).sum() - (minus_w * probe).sum()) / (2.0 * eps)
        weight_rel = _relative_error(ad_direction, fd_direction)
        records.append(
            {
                "collision": collision,
                "form": form,
                "tau_ad_fd_rel": tau_rel,
                "weight_ad_fd_rel": weight_rel,
                "weight_direction": "fixed normalized random field; seed 202072",
                "tau_grad_finite": bool(torch.isfinite(ad_tau)),
                "weight_grad_finite": bool(torch.isfinite(ad_weight).all()),
            }
        )
    return records


def _markdown(payload: dict) -> str:
    summary = payload["summary"]
    lines = [
        f"# {TASK_KEY}: hard-mask contract evidence",
        "",
        f"- Mode: `{payload['mode']}`",
        f"- Schema: `{payload['schema']}`",
        f"- Invalid-mask cases: {summary['invalid_total']}",
        f"- Rejected: {summary['invalid_rejected']}",
        f"- Accepted: {summary['invalid_accepted']}",
        f"- Contract errors: {summary['invalid_contract_errors']}",
        f"- Bitwise valid-mask parity: {summary['parity_passed']}/{summary['parity_total']}",
        f"- Maximum AD/FD relative error: {summary['max_ad_fd_rel']:.17g}",
        "",
        "## Invalid masks",
        "",
        "| Collision | Mask | Rejected | Contract error | Detail |",
        "|---|---|---:|---:|---|",
    ]
    for row in payload["invalid_masks"]:
        detail = row.get("message", "accepted")
        detail = detail.replace("|", "\\|")
        lines.append(
            f"| {row['collision']} | {row['name']} | {row['rejected']} | "
            f"{row.get('contract_error', False)} | {detail} |"
        )
    lines.extend(
        [
            "",
            "## Valid-mask parity",
            "",
            "| Collision | Form | Steps | Bitwise equal | Max abs |",
            "|---|---|---:|---:|---:|",
        ]
    )
    for row in payload["valid_mask_parity"]:
        lines.append(
            f"| {row['collision']} | {row['form']} | {row['steps']} | "
            f"{row['bitwise_equal']} | {row['max_abs']:.17g} |"
        )
    lines.extend(
        [
            "",
            "## AD versus centered finite difference",
            "",
            "| Collision | Form | tau rel | weight rel | tau finite | weight finite |",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    for row in payload["gradients"]:
        lines.append(
            f"| {row['collision']} | {row['form']} | {row['tau_ad_fd_rel']:.17g} | "
            f"{row['weight_ad_fd_rel']:.17g} | {row['tau_grad_finite']} | "
            f"{row['weight_grad_finite']} |"
        )
    lines.append("")
    return "\n".join(lines)


def verify_payload(payload: dict, mode: str) -> bool:
    """Recompute the evidence gate from raw rows; never trust summary/pass fields."""
    try:
        if payload.get("schema") != SCHEMA or payload.get("task_key") != TASK_KEY:
            return False
        if payload.get("mode") != mode:
            return False
        invalid = payload["invalid_masks"]
        parity = payload["valid_mask_parity"]
        gradients = payload["gradients"]
        summary = payload["summary"]
        recomputed = {
            "invalid_total": len(invalid),
            "invalid_rejected": sum(row.get("rejected") is True for row in invalid),
            "invalid_accepted": sum(row.get("rejected") is False for row in invalid),
            "invalid_contract_errors": sum(row.get("contract_error") is True for row in invalid),
            "parity_total": len(parity),
            "parity_passed": sum(row.get("bitwise_equal") is True for row in parity),
            "max_ad_fd_rel": max(
                max(float(row["tau_ad_fd_rel"]), float(row["weight_ad_fd_rel"]))
                for row in gradients
            ),
            "gradients_finite": all(
                row.get("tau_grad_finite") is True and row.get("weight_grad_finite") is True
                for row in gradients
            ),
        }
        if any(summary.get(key) != value for key, value in recomputed.items()):
            return False
        if mode == "fixed":
            return bool(
                payload.get("passed") is True
                and recomputed["invalid_rejected"] == recomputed["invalid_total"]
                and recomputed["invalid_contract_errors"] == recomputed["invalid_total"]
                and recomputed["parity_passed"] == recomputed["parity_total"]
                and recomputed["gradients_finite"]
                and recomputed["max_ad_fd_rel"] <= AD_FD_LIMIT
            )
        return bool(
            payload.get("defect_reproduced") is True
            and recomputed["invalid_accepted"] >= 10
            and recomputed["invalid_contract_errors"] == 0
        )
    except (KeyError, TypeError, ValueError):
        return False


def build_payload(mode: str) -> dict:
    invalid = _invalid_records(mode)
    parity = _parity_records()
    gradients = _gradient_records()
    max_ad_fd = max(
        max(row["tau_ad_fd_rel"], row["weight_ad_fd_rel"]) for row in gradients
    )
    payload = {
        "schema": SCHEMA,
        "task_key": TASK_KEY,
        "mode": mode,
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "device": "cpu",
            "dtype": "float64",
        },
        "thresholds": {"ad_fd_rel_max": AD_FD_LIMIT, "bitwise_parity": True},
        "invalid_masks": invalid,
        "valid_mask_parity": parity,
        "gradients": gradients,
        "summary": {
            "invalid_total": len(invalid),
            "invalid_rejected": sum(row["rejected"] for row in invalid),
            "invalid_accepted": sum(not row["rejected"] for row in invalid),
            "invalid_contract_errors": sum(row.get("contract_error", False) for row in invalid),
            "parity_total": len(parity),
            "parity_passed": sum(row["bitwise_equal"] for row in parity),
            "max_ad_fd_rel": max_ad_fd,
            "gradients_finite": all(
                row["tau_grad_finite"] and row["weight_grad_finite"] for row in gradients
            ),
        },
    }
    if mode == "fixed":
        payload["passed"] = True
    else:
        payload["defect_reproduced"] = payload["summary"]["invalid_accepted"] >= 10
    if not verify_payload(payload, mode):
        if mode == "fixed":
            payload["passed"] = False
        else:
            payload["defect_reproduced"] = False
    return payload


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("baseline", "fixed"), required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    payload = build_payload(args.mode)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.output_dir / f"{TASK_KEY}_{args.mode}.json"
    md_path = args.output_dir / f"{TASK_KEY}_{args.mode}.md"
    json_path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    md_path.write_text(_markdown(payload), encoding="utf-8")
    print(json.dumps({"mode": args.mode, "summary": payload["summary"], "json": str(json_path)}, ensure_ascii=False))
    return 0 if verify_payload(payload, args.mode) else 1


if __name__ == "__main__":
    raise SystemExit(main())
