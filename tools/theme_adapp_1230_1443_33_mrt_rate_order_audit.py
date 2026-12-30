"""Audit the D3Q19 MRT GEMM relaxation-rate order against the eager kernel.

The public ``collide_mrt_gemm`` kernel originally placed ``s_pi`` on moment
indices 9-10 and ``s_nu`` on indices 14-18.  The eager D3Q19 MRT definition uses
``s_nu`` on shear moments 9-13, ``s_pi`` on third-order moments 14-15, and one on
16-18.  This audit keeps a local copy of the legacy ordering so the defect is
reproducible after the production fix.

All numbers are computed on deterministic, physically perturbed equilibrium
states.  The weighted objective is deliberately not ``sum(f_col)``: mass
conservation makes that objective's state gradient blind to rate ordering.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
from pathlib import Path
from typing import Any

import torch

from tensorlbm.d3q19 import equilibrium3d, macroscopic3d
from tensorlbm.gemm_collision import _matmul, _mrt_matrices_d3q19, collide_mrt_gemm
from tensorlbm.solver3d import collide_mrt3d

SCHEMA = "tensorlbm.mrt_gemm_rate_order_audit/v1"
DTYPES = (torch.float32, torch.float64)
TAUS = (0.55, 0.8, 1.3)
S_PI_VALUES = (None, 1.7)
SHAPE = (4, 5, 6)
STATE_SEED = 17
WEIGHT_SEED = 99
PARAMETER_NAMES = ("f", "tau", "s_e", "s_eps", "s_q", "s_pi")
THRESHOLDS = {
    torch.float32: {"forward_rel": 1.0e-5, "gradient_rel": 1.0e-4},
    torch.float64: {"forward_rel": 1.0e-12, "gradient_rel": 1.0e-9},
}
LEGACY_FORWARD_DETECTION_FLOOR = 1.0e-4


def _comparison(actual: torch.Tensor, reference: torch.Tensor) -> dict[str, Any]:
    """Compact, replay-checkable comparison record without serialising tensors."""
    actual = actual.detach().cpu()
    reference = reference.detach().cpu()
    max_abs_diff = float((actual - reference).abs().max().item())
    reference_max_abs = float(reference.abs().max().item())
    return {
        "actual_sha256": _tensor_sha256(actual),
        "reference_sha256": _tensor_sha256(reference),
        "max_abs_diff": max_abs_diff,
        "reference_max_abs": reference_max_abs,
        "relative_error": max_abs_diff / max(reference_max_abs, 1.0e-30),
    }


def _relative_error(actual: torch.Tensor, reference: torch.Tensor) -> float:
    return _comparison(actual, reference)["relative_error"]


def _tensor_sha256(tensor: torch.Tensor) -> str:
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def _state(dtype: torch.dtype) -> torch.Tensor:
    generator = torch.Generator().manual_seed(STATE_SEED)
    ones = torch.ones(SHAPE, dtype=dtype)
    zeros = torch.zeros_like(ones)
    equilibrium = equilibrium3d(ones, 0.05 * ones, 0.01 * ones, zeros)
    perturbation = 1.0e-3 * (
        torch.rand((19, *SHAPE), generator=generator, dtype=dtype) - 0.5
    )
    return equilibrium + perturbation


def _weights(dtype: torch.dtype) -> torch.Tensor:
    generator = torch.Generator().manual_seed(WEIGHT_SEED)
    return torch.randn((19, *SHAPE), generator=generator, dtype=dtype)


def _legacy_collide_mrt_gemm(
    f: torch.Tensor,
    tau: float | torch.Tensor,
    s_e: float | torch.Tensor = 1.19,
    s_eps: float | torch.Tensor = 1.4,
    s_q: float | torch.Tensor = 1.2,
    s_pi: float | torch.Tensor | None = None,
) -> torch.Tensor:
    """Local reproduction of the pre-fix public kernel, including its wrong order."""
    if s_pi is None:
        s_pi = s_e
    device = str(f.device)
    matrix, matrix_inv = _mrt_matrices_d3q19(device, f.dtype)
    rho, ux, uy, uz = macroscopic3d(f)
    feq = equilibrium3d(rho, ux, uy, uz)
    f_flat = f.reshape(19, -1)
    feq_flat = feq.reshape(19, -1)
    moments = _matmul(matrix, f_flat)
    moments_eq = _matmul(matrix, feq_flat)

    def rate(value: float | torch.Tensor) -> torch.Tensor:
        return torch.as_tensor(value, dtype=f.dtype, device=f.device)

    s_nu = 1.0 / tau
    # Wrong pre-fix order: s_pi on 9-10, ones on 11-13, s_nu on 14-18.
    rates = torch.stack(
        [
            rate(0.0),
            rate(s_e),
            rate(s_eps),
            rate(0.0),
            rate(s_q),
            rate(0.0),
            rate(s_q),
            rate(0.0),
            rate(s_q),
            rate(s_pi),
            rate(s_pi),
            rate(1.0),
            rate(1.0),
            rate(1.0),
            rate(s_nu),
            rate(s_nu),
            rate(s_nu),
            rate(s_nu),
            rate(s_nu),
        ]
    )
    moments_star = moments - rates.unsqueeze(1) * (moments - moments_eq)
    return _matmul(matrix_inv, moments_star).reshape_as(f)


def _run_kernel(
    kernel,
    f0: torch.Tensor,
    weights: torch.Tensor,
    tau_value: float,
    s_pi_value: float | None,
) -> dict[str, Any]:
    f = f0.clone().requires_grad_(True)
    tau = torch.tensor(tau_value, dtype=f0.dtype, requires_grad=True)
    rate_values = {
        "s_e": torch.tensor(1.19, dtype=f0.dtype, requires_grad=True),
        "s_eps": torch.tensor(1.4, dtype=f0.dtype, requires_grad=True),
        "s_q": torch.tensor(1.2, dtype=f0.dtype, requires_grad=True),
    }
    if s_pi_value is not None:
        rate_values["s_pi"] = torch.tensor(
            s_pi_value, dtype=f0.dtype, requires_grad=True
        )
    parameters = [f, tau, *rate_values.values()]
    output = kernel(f, tau, **rate_values)
    weighted_gradients = torch.autograd.grad(
        (output * weights).sum(), parameters, retain_graph=True
    )
    sum_gradient = torch.autograd.grad(output.sum(), f, retain_graph=True)[0]
    return {
        "output": output.detach(),
        "weighted_gradients": [gradient.detach() for gradient in weighted_gradients],
        "sum_gradient": sum_gradient.detach(),
    }


def _gradient_records(
    eager: dict[str, Any], fixed: dict[str, Any], legacy: dict[str, Any]
) -> list[dict[str, Any]]:
    names = list(PARAMETER_NAMES)
    if len(eager["weighted_gradients"]) == len(names) - 1:
        names = names[:-1]
    records = []
    for index, name in enumerate(names):
        reference = eager["weighted_gradients"][index]
        fixed_comparison = _comparison(fixed["weighted_gradients"][index], reference)
        legacy_comparison = _comparison(legacy["weighted_gradients"][index], reference)
        records.append(
            {
                "parameter": name,
                "fixed": fixed_comparison,
                "legacy": legacy_comparison,
                "fixed_relative_error": fixed_comparison["relative_error"],
                "legacy_relative_error": legacy_comparison["relative_error"],
            }
        )
    return records


def run_audit() -> dict[str, Any]:
    rows = []
    for dtype in DTYPES:
        f0 = _state(dtype)
        weights = _weights(dtype)
        for tau_value in TAUS:
            for s_pi_value in S_PI_VALUES:
                eager = _run_kernel(collide_mrt3d, f0, weights, tau_value, s_pi_value)
                fixed = _run_kernel(collide_mrt_gemm, f0, weights, tau_value, s_pi_value)
                legacy = _run_kernel(
                    _legacy_collide_mrt_gemm, f0, weights, tau_value, s_pi_value
                )
                thresholds = THRESHOLDS[dtype]
                gradients = _gradient_records(eager, fixed, legacy)
                row = {
                    "dtype": str(dtype).removeprefix("torch."),
                    "tau": tau_value,
                    "s_pi": s_pi_value,
                    "input_sha256": _tensor_sha256(f0),
                    "weight_sha256": _tensor_sha256(weights),
                    "forward": {
                        "fixed": _comparison(fixed["output"], eager["output"]),
                        "legacy": _comparison(legacy["output"], eager["output"]),
                        "fixed_relative_error": _relative_error(
                            fixed["output"], eager["output"]
                        ),
                        "legacy_relative_error": _relative_error(
                            legacy["output"], eager["output"]
                        ),
                    },
                    "gradients": gradients,
                    "sum_loss_gradient": {
                        "fixed": _comparison(
                            fixed["sum_gradient"], eager["sum_gradient"]
                        ),
                        "legacy": _comparison(
                            legacy["sum_gradient"], eager["sum_gradient"]
                        ),
                        "fixed_relative_error": _relative_error(
                            fixed["sum_gradient"], eager["sum_gradient"]
                        ),
                        "legacy_relative_error": _relative_error(
                            legacy["sum_gradient"], eager["sum_gradient"]
                        ),
                    },
                    "thresholds": thresholds,
                }
                row["fixed_forward_pass"] = (
                    row["forward"]["fixed_relative_error"] <= thresholds["forward_rel"]
                )
                row["fixed_gradients_pass"] = all(
                    record["fixed_relative_error"] <= thresholds["gradient_rel"]
                    for record in gradients
                )
                row["legacy_forward_detected"] = (
                    row["forward"]["legacy_relative_error"]
                    > LEGACY_FORWARD_DETECTION_FLOOR
                )
                row["legacy_gradients_detected"] = any(
                    record["legacy_relative_error"] > thresholds["gradient_rel"]
                    for record in gradients
                )
                row["legacy_sum_loss_false_accept"] = (
                    row["sum_loss_gradient"]["legacy_relative_error"]
                    <= thresholds["gradient_rel"]
                )
                rows.append(row)

    summary = {
        "case_count": len(rows),
        "fixed_forward_pass_count": sum(row["fixed_forward_pass"] for row in rows),
        "fixed_gradients_pass_count": sum(row["fixed_gradients_pass"] for row in rows),
        "legacy_forward_detected_count": sum(
            row["legacy_forward_detected"] for row in rows
        ),
        "legacy_gradients_detected_count": sum(
            row["legacy_gradients_detected"] for row in rows
        ),
        "legacy_sum_loss_false_accept_count": sum(
            row["legacy_sum_loss_false_accept"] for row in rows
        ),
        "max_fixed_forward_relative_error": max(
            row["forward"]["fixed_relative_error"] for row in rows
        ),
        "max_fixed_gradient_relative_error": max(
            record["fixed_relative_error"]
            for row in rows
            for record in row["gradients"]
        ),
        "max_legacy_forward_relative_error": max(
            row["forward"]["legacy_relative_error"] for row in rows
        ),
        "min_legacy_forward_relative_error": min(
            row["forward"]["legacy_relative_error"] for row in rows
        ),
        "max_legacy_gradient_relative_error": max(
            record["legacy_relative_error"]
            for row in rows
            for record in row["gradients"]
        ),
        "max_legacy_sum_loss_relative_error": max(
            row["sum_loss_gradient"]["legacy_relative_error"] for row in rows
        ),
    }
    summary["pass"] = bool(
        summary["case_count"] == 12
        and summary["fixed_forward_pass_count"] == 12
        and summary["fixed_gradients_pass_count"] == 12
        and summary["legacy_forward_detected_count"] == 12
        and summary["legacy_gradients_detected_count"] == 12
        and summary["legacy_sum_loss_false_accept_count"] == 12
    )
    try:
        source_commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        source_commit = "unknown"
    return {
        "schema": SCHEMA,
        "source_commit": source_commit,
        "config": {
            "shape": list(SHAPE),
            "state_seed": STATE_SEED,
            "weight_seed": WEIGHT_SEED,
            "taus": list(TAUS),
            "s_pi_values": list(S_PI_VALUES),
            "thresholds": {
                str(dtype).removeprefix("torch."): value
                for dtype, value in THRESHOLDS.items()
            },
            "legacy_forward_detection_floor": LEGACY_FORWARD_DETECTION_FLOOR,
        },
        "rows": rows,
        "summary": summary,
        "verdict": {
            "pass": summary["pass"],
            "interpretation": (
                "Numerical consistency with the eager D3Q19 MRT kernel; "
                "independent engineering review remains pending."
            ),
        },
    }


def _finite_tree(value: Any) -> bool:
    if isinstance(value, dict):
        return all(_finite_tree(item) for item in value.values())
    if isinstance(value, list):
        return all(_finite_tree(item) for item in value)
    if isinstance(value, float):
        return math.isfinite(value)
    return True


def _verify_comparison(record: dict[str, Any], label: str) -> float:
    required = {
        "actual_sha256",
        "reference_sha256",
        "max_abs_diff",
        "reference_max_abs",
        "relative_error",
    }
    if set(record) != required:
        raise ValueError(f"comparison schema mismatch: {label}")
    recomputed = record["max_abs_diff"] / max(record["reference_max_abs"], 1.0e-30)
    if not math.isclose(record["relative_error"], recomputed, rel_tol=0.0, abs_tol=1.0e-30):
        raise ValueError(f"comparison metric mismatch: {label}")
    return record["relative_error"]


def verify_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Recompute summary fields and reject mutated or incomplete evidence."""
    if payload.get("schema") != SCHEMA:
        raise ValueError("unexpected schema")
    rows = payload.get("rows")
    if not isinstance(rows, list) or len(rows) != 12:
        raise ValueError("row coverage must contain exactly 12 cases")
    expected = [
        (str(dtype).removeprefix("torch."), tau, s_pi)
        for dtype in DTYPES
        for tau in TAUS
        for s_pi in S_PI_VALUES
    ]
    actual = [(row.get("dtype"), row.get("tau"), row.get("s_pi")) for row in rows]
    if actual != expected:
        raise ValueError("row coverage or order mismatch")
    if not _finite_tree(payload):
        raise ValueError("evidence contains non-finite values")

    recomputed: dict[str, Any] = {}
    for row in rows:
        key = (row["dtype"], row["tau"], row["s_pi"])
        thresholds = THRESHOLDS[getattr(torch, row["dtype"])]
        if row.get("thresholds") != thresholds:
            raise ValueError(f"threshold mismatch for {key}")
        forward = row["forward"]
        gradients = row["gradients"]
        sum_gradient = row["sum_loss_gradient"]
        fixed_forward_error = _verify_comparison(forward["fixed"], f"{key}/forward/fixed")
        legacy_forward_error = _verify_comparison(forward["legacy"], f"{key}/forward/legacy")
        if forward["fixed_relative_error"] != fixed_forward_error:
            raise ValueError(f"forward fixed metric mismatch for {key}")
        if forward["legacy_relative_error"] != legacy_forward_error:
            raise ValueError(f"forward legacy metric mismatch for {key}")
        fixed_sum_error = _verify_comparison(
            sum_gradient["fixed"], f"{key}/sum/fixed"
        )
        legacy_sum_error = _verify_comparison(
            sum_gradient["legacy"], f"{key}/sum/legacy"
        )
        if sum_gradient["fixed_relative_error"] != fixed_sum_error:
            raise ValueError(f"sum fixed metric mismatch for {key}")
        if sum_gradient["legacy_relative_error"] != legacy_sum_error:
            raise ValueError(f"sum legacy metric mismatch for {key}")
        expected_names = list(PARAMETER_NAMES)
        if row["s_pi"] is None:
            expected_names = expected_names[:-1]
        if [record.get("parameter") for record in gradients] != expected_names:
            raise ValueError(f"gradient coverage mismatch for {key}")
        for record in gradients:
            fixed_error = _verify_comparison(
                record["fixed"], f"{key}/gradient/{record['parameter']}/fixed"
            )
            legacy_error = _verify_comparison(
                record["legacy"], f"{key}/gradient/{record['parameter']}/legacy"
            )
            if record["fixed_relative_error"] != fixed_error:
                raise ValueError(f"gradient fixed metric mismatch for {key}")
            if record["legacy_relative_error"] != legacy_error:
                raise ValueError(f"gradient legacy metric mismatch for {key}")
        fixed_forward_pass = fixed_forward_error <= thresholds["forward_rel"]
        fixed_gradients_pass = all(
            record["fixed_relative_error"] <= thresholds["gradient_rel"]
            for record in gradients
        )
        legacy_forward_detected = legacy_forward_error > LEGACY_FORWARD_DETECTION_FLOOR
        legacy_gradients_detected = any(
            record["legacy_relative_error"] > thresholds["gradient_rel"]
            for record in gradients
        )
        legacy_sum_false_accept = legacy_sum_error <= thresholds["gradient_rel"]
        flags = {
            "fixed_forward_pass": fixed_forward_pass,
            "fixed_gradients_pass": fixed_gradients_pass,
            "legacy_forward_detected": legacy_forward_detected,
            "legacy_gradients_detected": legacy_gradients_detected,
            "legacy_sum_loss_false_accept": legacy_sum_false_accept,
        }
        for name, value in flags.items():
            if row.get(name) is not value:
                raise ValueError(f"row flag {name} mismatch for {key}")
        recomputed[key] = flags

    summary = {
        "case_count": len(rows),
        "fixed_forward_pass_count": sum(
            flags["fixed_forward_pass"] for flags in recomputed.values()
        ),
        "fixed_gradients_pass_count": sum(
            flags["fixed_gradients_pass"] for flags in recomputed.values()
        ),
        "legacy_forward_detected_count": sum(
            flags["legacy_forward_detected"] for flags in recomputed.values()
        ),
        "legacy_gradients_detected_count": sum(
            flags["legacy_gradients_detected"] for flags in recomputed.values()
        ),
        "legacy_sum_loss_false_accept_count": sum(
            flags["legacy_sum_loss_false_accept"] for flags in recomputed.values()
        ),
        "max_fixed_forward_relative_error": max(
            row["forward"]["fixed_relative_error"] for row in rows
        ),
        "max_fixed_gradient_relative_error": max(
            record["fixed_relative_error"]
            for row in rows
            for record in row["gradients"]
        ),
        "max_legacy_forward_relative_error": max(
            row["forward"]["legacy_relative_error"] for row in rows
        ),
        "min_legacy_forward_relative_error": min(
            row["forward"]["legacy_relative_error"] for row in rows
        ),
        "max_legacy_gradient_relative_error": max(
            record["legacy_relative_error"]
            for row in rows
            for record in row["gradients"]
        ),
        "max_legacy_sum_loss_relative_error": max(
            row["sum_loss_gradient"]["legacy_relative_error"] for row in rows
        ),
    }
    summary["pass"] = bool(
        summary["case_count"] == 12
        and summary["fixed_forward_pass_count"] == 12
        and summary["fixed_gradients_pass_count"] == 12
        and summary["legacy_forward_detected_count"] == 12
        and summary["legacy_gradients_detected_count"] == 12
        and summary["legacy_sum_loss_false_accept_count"] == 12
    )
    if payload.get("summary") != summary:
        raise ValueError("summary does not match row evidence")
    if payload.get("verdict", {}).get("pass") is not summary["pass"]:
        raise ValueError("verdict does not match summary")
    return {"ok": summary["pass"], "problems": [] if summary["pass"] else ["gate failed"]}


def render_markdown(payload: dict[str, Any]) -> str:
    summary = payload["summary"]
    lines = [
        "# MRT GEMM relaxation-rate order audit",
        "",
        f"- cases: {summary['case_count']}",
        f"- fixed forward passes: {summary['fixed_forward_pass_count']}/12",
        f"- fixed weighted-gradient passes: {summary['fixed_gradients_pass_count']}/12",
        f"- legacy forward detections: {summary['legacy_forward_detected_count']}/12",
        f"- legacy weighted-gradient detections: {summary['legacy_gradients_detected_count']}/12",
        f"- legacy sum-loss false accepts: {summary['legacy_sum_loss_false_accept_count']}/12",
        f"- max fixed forward relative error: {summary['max_fixed_forward_relative_error']:.3e}",
        f"- max fixed gradient relative error: {summary['max_fixed_gradient_relative_error']:.3e}",
        f"- legacy forward relative-error range: {summary['min_legacy_forward_relative_error']:.3e} to {summary['max_legacy_forward_relative_error']:.3e}",
        "",
        "Independent engineering review remains pending.",
    ]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--markdown", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    if args.check:
        payload = json.loads(args.output.read_text(encoding="utf-8"))
        try:
            result = verify_payload(payload)
        except ValueError as exc:
            print(json.dumps({"ok": False, "problems": [str(exc)]}))
            return 1
        print(json.dumps(result))
        return 0 if result["ok"] else 1
    payload = run_audit()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    if args.markdown is not None:
        args.markdown.parent.mkdir(parents=True, exist_ok=True)
        args.markdown.write_text(render_markdown(payload), encoding="utf-8")
    print(json.dumps({"ok": payload["summary"]["pass"], "summary": payload["summary"]}))
    return 0 if payload["summary"]["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
