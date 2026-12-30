"""Reproduce and guard the numerical payload contract of precomputed band plans."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from dataclasses import replace
from pathlib import Path
from typing import Any

import torch

from tensorlbm.gemm_step import BandPlan, band_plan, differentiable_step_gemm

TASK_KEY = "theme-adapp-1229-2327-10"
ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "docs" / TASK_KEY / "results.json"
DEFAULT_MARKDOWN = ROOT / "docs" / TASK_KEY / "results.table.md"
TAU = 0.8
FD_EPS = 1.0e-6
FD_LIMIT = 1.0e-6
RANGE_TOLERANCE = 1.0e-3
SHAPE = (4, 4, 4)


def _state() -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(232710)
    f = torch.rand((19, *SHAPE), generator=generator, dtype=torch.float64)
    f = f / f.sum(dim=0, keepdim=True)
    probe = torch.randn(f.shape, generator=generator, dtype=torch.float64)
    return f, probe


def _geometry(kind: str) -> tuple[torch.Tensor, torch.Tensor, BandPlan]:
    if kind not in ("mix", "full"):
        raise ValueError("kind must be 'mix' or 'full'")
    solid = torch.zeros(SHAPE, dtype=torch.float64)
    if kind == "mix":
        solid[1:3, 1:3, 1:3] = 0.4
    else:
        solid[0, 0, 0] = 1.0
    weight = 1.0 - solid
    return solid, weight, band_plan(solid)


def _filled_like(value: torch.Tensor, fill: float) -> torch.Tensor:
    return torch.full_like(value, fill)


def _with_shift(plan: BandPlan, fill: float) -> BandPlan:
    shifted = list(plan.s_shift)
    index = next(i for i, value in enumerate(shifted) if value is not None)
    shifted[index] = _filled_like(shifted[index], fill)
    return replace(plan, s_shift=tuple(shifted))


def invalid_cases() -> list[tuple[str, BandPlan, str]]:
    """Return the predeclared invalid payloads and their expected error fragment."""
    _, weight, mix = _geometry("mix")
    _, _, full = _geometry("full")
    cases: list[tuple[str, BandPlan, str]] = []
    for field in ("w_bb", "s_bb"):
        for token, value in (("nan", math.nan), ("posinf", math.inf), ("neginf", -math.inf)):
            cases.append(
                (
                    f"{field}_{token}",
                    replace(mix, **{field: _filled_like(getattr(mix, field), value)}),
                    "finite",
                )
            )
        for token, value in (("below", -0.01), ("above", 1.01)):
            cases.append(
                (
                    f"{field}_{token}",
                    replace(mix, **{field: _filled_like(getattr(mix, field), value)}),
                    "[0, 1]",
                )
            )
    for token, value in (("nan", math.nan), ("posinf", math.inf), ("neginf", -math.inf)):
        cases.append((f"s_shift_{token}", _with_shift(mix, value), "finite"))
    for token, value in (("below", -0.01), ("above", 1.01)):
        cases.append((f"s_shift_{token}", _with_shift(mix, value), "[0, 1]"))
    cases.extend(
        (
            (
                "w_s_noncomplement_low",
                replace(mix, w_bb=mix.w_bb - 0.1),
                "complement",
            ),
            (
                "w_s_noncomplement_high",
                replace(mix, s_bb=mix.s_bb + 0.1),
                "complement",
            ),
            (
                "full_w_bb_nan",
                replace(full, w_bb=_filled_like(full.w_bb, math.nan)),
                "finite",
            ),
        )
    )
    if len(cases) != 18:
        raise AssertionError(f"expected 18 invalid cases, got {len(cases)}")
    return cases


def _tensor_hash(tensor: torch.Tensor) -> dict[str, Any]:
    array = tensor.detach().cpu().contiguous().numpy()
    return {
        "shape": list(array.shape),
        "dtype": str(array.dtype),
        "sha256": hashlib.sha256(array.tobytes()).hexdigest(),
    }


def _loss(
    f: torch.Tensor,
    probe: torch.Tensor,
    weight: torch.Tensor,
    *,
    precomputed: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    plan = band_plan(1.0 - weight) if precomputed else "auto"
    out, sampled = differentiable_step_gemm(
        f,
        TAU,
        weight=weight,
        band=plan,
        return_probe=True,
    )
    objective = (out * probe + 0.3 * sampled * (1.0 - probe)).sum()
    return objective, out, sampled


def _valid_case(kind: str) -> dict[str, Any]:
    f, probe = _state()
    _, weight, _ = _geometry(kind)
    auto_objective, auto_out, auto_sampled = _loss(f, probe, weight, precomputed=False)
    pre_objective, pre_out, pre_sampled = _loss(f, probe, weight, precomputed=True)
    forward_bitwise = torch.equal(auto_out, pre_out) and torch.equal(auto_sampled, pre_sampled)
    objective_bitwise = torch.equal(auto_objective, pre_objective)

    gradients = []
    for precomputed in (False, True):
        variable = weight.detach().clone().requires_grad_(True)
        objective, _, _ = _loss(f, probe, variable, precomputed=precomputed)
        (gradient,) = torch.autograd.grad(objective, variable)
        gradients.append(gradient)
    gradient_bitwise = torch.equal(gradients[0], gradients[1])

    solid, _, _ = _geometry(kind)

    def scale_loss(scale: torch.Tensor | float) -> torch.Tensor:
        scaled_weight = 1.0 - solid * scale
        return _loss(f, probe, scaled_weight, precomputed=True)[0]

    scale = torch.tensor(1.0, dtype=torch.float64, requires_grad=True)
    objective = scale_loss(scale)
    (scale_gradient,) = torch.autograd.grad(objective, scale)
    ad = float(scale_gradient.detach())
    plus = scale_loss(1.0 + FD_EPS)
    minus = scale_loss(1.0 - FD_EPS)
    fd = float(((plus - minus) / (2.0 * FD_EPS)).detach())
    relative_error = abs(ad - fd) / max(abs(fd), 1.0e-300)
    return {
        "kind": kind,
        "plan_full": _geometry(kind)[2].full,
        "forward_bitwise": forward_bitwise,
        "objective_bitwise": objective_bitwise,
        "gradient_bitwise": gradient_bitwise,
        "output_sha256": _tensor_hash(auto_out)["sha256"],
        "gradient_sha256": _tensor_hash(gradients[0])["sha256"],
        "ad": ad,
        "fd": fd,
        "ad_fd_relative_error": relative_error,
        "finite": bool(
            torch.isfinite(auto_out).all()
            and torch.isfinite(auto_sampled).all()
            and torch.isfinite(gradients[0]).all()
            and math.isfinite(ad)
            and math.isfinite(fd)
        ),
    }


def _run_invalid() -> list[dict[str, Any]]:
    f, _ = _state()
    _, weight, _ = _geometry("mix")
    rows = []
    for name, plan, fragment in invalid_cases():
        try:
            differentiable_step_gemm(f, TAU, weight=weight, band=plan)
        except Exception as exc:  # noqa: BLE001 - record the public failure mode
            rows.append(
                {
                    "name": name,
                    "accepted": False,
                    "error_type": type(exc).__name__,
                    "message": str(exc).splitlines()[0],
                    "expected_fragment": fragment,
                    "contract_pass": type(exc) is ValueError and fragment in str(exc),
                }
            )
        else:
            rows.append(
                {
                    "name": name,
                    "accepted": True,
                    "error_type": None,
                    "message": None,
                    "expected_fragment": fragment,
                    "contract_pass": False,
                }
            )
    return rows


def collect() -> dict[str, Any]:
    return {
        "config": {
            "tau": TAU,
            "fd_eps": FD_EPS,
            "fd_limit": FD_LIMIT,
            "range_tolerance": RANGE_TOLERANCE,
            "shape": list(SHAPE),
            "dtype": "float64",
        },
        "invalid": _run_invalid(),
        "valid": {kind: _valid_case(kind) for kind in ("mix", "full")},
    }


def summarize(payload: dict[str, Any]) -> dict[str, Any]:
    invalid = payload["invalid"]
    valid = payload["valid"]
    fd_errors = [case["ad_fd_relative_error"] for case in valid.values()]
    invalid_contract_pass = sum(bool(row["contract_pass"]) for row in invalid)
    valid_forward_bitwise = all(case["forward_bitwise"] for case in valid.values())
    valid_gradient_bitwise = all(case["gradient_bitwise"] for case in valid.values())
    valid_finite = all(case["finite"] for case in valid.values())
    max_fd_error = max(fd_errors)
    return {
        "invalid_total": len(invalid),
        "invalid_accepted": sum(bool(row["accepted"]) for row in invalid),
        "invalid_contract_pass": invalid_contract_pass,
        "valid_cases": len(valid),
        "valid_forward_bitwise": valid_forward_bitwise,
        "valid_gradient_bitwise": valid_gradient_bitwise,
        "valid_finite": valid_finite,
        "max_ad_fd_relative_error": max_fd_error,
        "ad_fd_limit": FD_LIMIT,
        "pass": (
            invalid_contract_pass == len(invalid)
            and valid_forward_bitwise
            and valid_gradient_bitwise
            and valid_finite
            and max_fd_error <= FD_LIMIT
        ),
    }


def verify_payload(payload: dict[str, Any]) -> list[str]:
    problems: list[str] = []
    if payload.get("phase") != "fixed":
        problems.append("phase must be fixed")
    expected_config = {
        "tau": TAU,
        "fd_eps": FD_EPS,
        "fd_limit": FD_LIMIT,
        "range_tolerance": RANGE_TOLERANCE,
        "shape": list(SHAPE),
        "dtype": "float64",
    }
    if payload.get("config") != expected_config:
        problems.append("configuration or thresholds changed")
    invalid = payload.get("invalid", [])
    if len(invalid) != 18:
        problems.append("invalid-case coverage must be 18")
    for row in invalid:
        if row.get("accepted") is not False:
            problems.append(f"accepted an invalid payload: {row.get('name')}")
        if row.get("contract_pass") is not True:
            problems.append(f"invalid payload did not fail with the expected contract: {row.get('name')}")
    valid = payload.get("valid", {})
    if set(valid) != {"mix", "full"}:
        problems.append("valid-case coverage must be mix and full")
    for kind, case in valid.items():
        if case.get("forward_bitwise") is not True:
            problems.append(f"{kind} forward is not bitwise auto/precomputed")
        if case.get("gradient_bitwise") is not True:
            problems.append(f"{kind} gradient is not bitwise auto/precomputed")
        if case.get("finite") is not True:
            problems.append(f"{kind} valid control is not finite")
        error = case.get("ad_fd_relative_error", math.inf)
        if not isinstance(error, (int, float)) or not math.isfinite(error) or error > FD_LIMIT:
            problems.append(f"{kind} finite-difference gate failed")
    summary = summarize(payload)
    if payload.get("summary") != summary:
        problems.append("summary does not match raw evidence")
    if summary["pass"] is not True:
        problems.append("fixed payload does not pass")
    return problems


def render_markdown(payload: dict[str, Any]) -> str:
    summary = payload["summary"]
    lines = [
        "# Precomputed BandPlan numerical payload contract",
        "",
        "## Invalid payload reproduction",
        "",
        f"- Invalid cases: {summary['invalid_total']}",
        f"- Accepted before/after according to phase `{payload['phase']}`: {summary['invalid_accepted']}",
        f"- Expected fail-closed contracts: {summary['invalid_contract_pass']}/{summary['invalid_total']}",
        "",
        "## Valid controls",
        "",
        "| plan | full | forward bitwise | gradient bitwise | AD/FD relative error |",
        "|---|---:|---:|---:|---:|",
    ]
    for kind, case in payload["valid"].items():
        lines.append(
            f"| {kind} | {case['plan_full']} | {case['forward_bitwise']} | "
            f"{case['gradient_bitwise']} | {case['ad_fd_relative_error']:.6e} |"
        )
    lines.extend(
        [
            "",
            f"Maximum AD/FD relative error: {summary['max_ad_fd_relative_error']:.6e} "
            f"(limit {FD_LIMIT:.1e}).",
            "",
            "No field map is included because this is a numerical-contract audit; the relevant "
            "evidence is the accepted/rejected payload table and bitwise valid controls.",
            "",
            "Independent review is pending.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--markdown", type=Path, default=DEFAULT_MARKDOWN)
    parser.add_argument("--phase", choices=("pre-fix", "fixed"), default="fixed")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()

    payload = collect()
    payload["phase"] = args.phase
    payload["summary"] = summarize(payload)
    if args.check:
        problems = verify_payload(payload)
        print(
            json.dumps(
                {"pass": not problems, "problems": problems, "summary": payload["summary"]},
                sort_keys=True,
            )
        )
        return 0 if not problems else 1

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    args.markdown.parent.mkdir(parents=True, exist_ok=True)
    args.markdown.write_text(render_markdown(payload), encoding="utf-8")
    print(
        json.dumps(
            {
                "phase": args.phase,
                "output": str(args.output),
                "markdown": str(args.markdown),
                "summary": payload["summary"],
            },
            sort_keys=True,
        )
    )
    if args.phase == "fixed" and not payload["summary"]["pass"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
