"""Audit the differentiable GEMM relaxation-time materialization contract.

The baseline reproduces backend exceptions for four scalar tensor layouts/dtypes.
The fixed payload requires contract-level ``ValueError`` rejection at all five public
entry points and bitwise-stable valid controls relative to the committed baseline.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch

from tensorlbm.d3q19 import equilibrium3d
from tensorlbm.gemm_step import (
    differentiable_step_gemm,
    kernels,
    moment_matrices,
)

TASK_KEY = "theme-adapp-1230-2146-03"
SCHEMA_VERSION = 1
ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "src" / "tensorlbm" / "gemm_step.py"
TAU = 0.8
FD_STEP = 1.0e-4
FD_LIMIT = 1.0e-6
ENTRYPOINTS = ("step_bgk", "step_mrt", "step_cumulant", "kernels", "moment_matrices")
VALID_DTYPES = (
    torch.float64,
    torch.float32,
    torch.float16,
    torch.bfloat16,
    torch.int64,
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _tensor_hash(tensor: torch.Tensor) -> str:
    value = tensor.detach().cpu().contiguous()
    raw = value.reshape(-1).view(torch.uint8).numpy().tobytes()
    digest = hashlib.sha256(raw).hexdigest()
    return f"{value.dtype}:{tuple(value.shape)}:{digest}"


def _state() -> torch.Tensor:
    generator = torch.Generator().manual_seed(214603)
    rho = torch.ones(3, 3, 3, dtype=torch.float64)
    velocity = 0.01 * torch.randn(3, 3, 3, 3, generator=generator, dtype=torch.float64)
    equilibrium = equilibrium3d(rho, velocity[0], velocity[1], velocity[2])
    noise = 1.0e-5 * torch.randn(19, 3, 3, 3, generator=generator, dtype=torch.float64)
    return equilibrium + noise


def _probe() -> torch.Tensor:
    return torch.randn(19, 3, 3, 3, generator=torch.Generator().manual_seed(214604), dtype=torch.float64)


def _invalid_cases() -> dict[str, torch.Tensor]:
    return {
        "meta": torch.tensor(TAU, dtype=torch.float64, device="meta"),
        "sparse_coo": torch.tensor(TAU, dtype=torch.float64).to_sparse(),
        "quantized": torch.quantize_per_tensor(
            torch.tensor(TAU, dtype=torch.float32), 0.01, 0, torch.qint8
        ),
        "float8": torch.tensor(TAU, dtype=torch.float8_e4m3fn),
    }


def _call(entry: str, tau: float | torch.Tensor) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    if entry == "step_bgk":
        return differentiable_step_gemm(_state(), tau=tau, collision="bgk")
    if entry == "step_mrt":
        return differentiable_step_gemm(_state(), tau=tau, collision="mrt")
    if entry == "step_cumulant":
        return differentiable_step_gemm(_state(), tau=tau, collision="cumulant")
    if entry == "kernels":
        value = kernels(tau, dtype=torch.float64, device="cpu")
        return value.P, value.M
    if entry == "moment_matrices":
        return moment_matrices(tau, dtype=torch.float64, device="cpu")
    raise KeyError(entry)


def _output_hashes(value: torch.Tensor | tuple[torch.Tensor, torch.Tensor]) -> list[str]:
    if isinstance(value, tuple):
        return [_tensor_hash(item) for item in value]
    return [_tensor_hash(value)]


def _loss(entry: str, value: torch.Tensor | tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
    if entry.startswith("step_"):
        assert isinstance(value, torch.Tensor)
        return (value * _probe()).sum()
    assert isinstance(value, tuple)
    return value[1].sum()


def _gradient(entry: str, tau: torch.Tensor) -> torch.Tensor:
    value = _call(entry, tau)
    (gradient,) = torch.autograd.grad(_loss(entry, value), tau)
    return gradient


def _finite_difference(entry: str, tau: float) -> float:
    plus = _loss(entry, _call(entry, tau + FD_STEP))
    minus = _loss(entry, _call(entry, tau - FD_STEP))
    return float(((plus - minus) / (2.0 * FD_STEP)).detach())


def _relative_error(actual: float, expected: float) -> float:
    return abs(actual - expected) / max(abs(expected), 1.0e-300)


def collect() -> dict:
    invalid: list[dict] = []
    for name, tau in _invalid_cases().items():
        for entry in ENTRYPOINTS:
            row = {
                "name": name,
                "entry": entry,
                "accepted": False,
                "error_type": None,
                "error_class": None,
            }
            try:
                _call(entry, tau)
            except Exception as error:  # audit records the public failure class
                row["accepted"] = False
                row["error_type"] = type(error).__name__
                row["error_class"] = "contract" if isinstance(error, ValueError) else "backend"
            else:
                row["accepted"] = True
            invalid.append(row)

    valid: list[dict] = []
    gradients: list[dict] = []
    for dtype in VALID_DTYPES:
        tau_value = 1 if dtype == torch.int64 else TAU
        tau = torch.tensor(tau_value, dtype=dtype)
        for entry in ENTRYPOINTS:
            value = _call(entry, tau)
            hashes = _output_hashes(value)
            finite = all(bool(torch.isfinite(item).all()) for item in (value if isinstance(value, tuple) else (value,)))
            valid.append(
                {
                    "dtype": str(dtype).split(".")[-1],
                    "entry": entry,
                    "output_sha256": hashes,
                    "finite": finite,
                }
            )
            if dtype.is_floating_point:
                learnable = tau.detach().clone().requires_grad_(True)
                gradient = _gradient(entry, learnable)
                gradients.append(
                    {
                        "dtype": str(dtype).split(".")[-1],
                        "entry": entry,
                        "gradient_sha256": _tensor_hash(gradient),
                        "finite": bool(torch.isfinite(gradient).all()),
                    }
                )

    ad_fd: list[dict] = []
    for entry in ENTRYPOINTS:
        tau = torch.tensor(TAU, dtype=torch.float64, requires_grad=True)
        gradient = _gradient(entry, tau)
        ad = float(gradient.detach())
        fd = _finite_difference(entry, TAU)
        error = _relative_error(ad, fd)
        ad_fd.append(
            {
                "entry": entry,
                "ad": ad,
                "fd": fd,
                "relative_error": error,
                "pass": error <= FD_LIMIT,
            }
        )

    invalid_contract = sum(row["error_class"] == "contract" for row in invalid)
    invalid_backend = sum(row["error_class"] == "backend" for row in invalid)
    invalid_accepted = sum(row["accepted"] for row in invalid)
    valid_ok = all(row["finite"] for row in valid)
    gradients_ok = all(row["finite"] for row in gradients)
    ad_fd_ok = all(row["pass"] for row in ad_fd)
    summary = {
        "invalid_total": len(invalid),
        "invalid_contract_rejected": invalid_contract,
        "invalid_backend_errors": invalid_backend,
        "invalid_accepted": invalid_accepted,
        "valid_total": len(valid),
        "valid_finite": valid_ok,
        "gradient_total": len(gradients),
        "gradients_finite": gradients_ok,
        "ad_fd_total": len(ad_fd),
        "ad_fd_pass": ad_fd_ok,
        "max_ad_fd_relative_error": max(row["relative_error"] for row in ad_fd),
        "pass": (
            invalid_contract == len(invalid)
            and invalid_backend == 0
            and invalid_accepted == 0
            and valid_ok
            and gradients_ok
            and ad_fd_ok
        ),
    }
    return {
        "schema_version": SCHEMA_VERSION,
        "task_key": TASK_KEY,
        "source_sha256": _sha256(SOURCE),
        "invalid": invalid,
        "valid": valid,
        "gradients": gradients,
        "ad_fd": ad_fd,
        "summary": summary,
    }


def verify_payload(payload: dict, mode: str) -> list[str]:
    errors: list[str] = []
    if payload.get("schema_version") != SCHEMA_VERSION:
        errors.append("schema_version")
    if payload.get("task_key") != TASK_KEY:
        errors.append("task_key")
    source_hash = payload.get("source_sha256")
    if mode == "fixed" and source_hash != _sha256(SOURCE):
        errors.append("source_sha256")
    if mode == "baseline" and (not isinstance(source_hash, str) or len(source_hash) != 64):
        errors.append("source_sha256")
    if len(payload.get("invalid", [])) != 20:
        errors.append("invalid_count")
    if len(payload.get("valid", [])) != 25:
        errors.append("valid_count")
    if len(payload.get("gradients", [])) != 20:
        errors.append("gradient_count")
    if len(payload.get("ad_fd", [])) != 5:
        errors.append("ad_fd_count")
    invalid_rows = payload.get("invalid", [])
    valid_rows = payload.get("valid", [])
    gradient_rows = payload.get("gradients", [])
    ad_fd_rows = payload.get("ad_fd", [])
    if mode == "baseline":
        if any(row.get("error_class") != "backend" for row in invalid_rows):
            errors.append("baseline_invalid_rows")
        if any(row.get("accepted") is not False for row in invalid_rows):
            errors.append("baseline_invalid_accepted_rows")
    elif mode == "fixed":
        if any(row.get("error_class") != "contract" for row in invalid_rows):
            errors.append("fixed_invalid_rows")
        if any(row.get("error_type") != "ValueError" for row in invalid_rows):
            errors.append("fixed_invalid_error_type")
        if any(row.get("accepted") is not False for row in invalid_rows):
            errors.append("fixed_invalid_accepted_rows")
        if any(row.get("finite") is not True for row in valid_rows):
            errors.append("fixed_valid_rows")
        if any(row.get("finite") is not True for row in gradient_rows):
            errors.append("fixed_gradient_rows")
        if any(row.get("pass") is not True for row in ad_fd_rows):
            errors.append("fixed_ad_fd_rows")
        if any(row.get("relative_error", float("inf")) > FD_LIMIT for row in ad_fd_rows):
            errors.append("fixed_ad_fd_error")
    summary = payload.get("summary", {})
    if mode == "baseline":
        if summary.get("invalid_contract_rejected") != 0:
            errors.append("baseline_contract_rejected")
        if summary.get("invalid_backend_errors") != 20:
            errors.append("baseline_backend_errors")
        if summary.get("invalid_accepted") != 0:
            errors.append("baseline_invalid_accepted")
        if summary.get("pass") is not False:
            errors.append("baseline_pass")
    elif mode == "fixed":
        expected = {
            "invalid_total": 20,
            "invalid_contract_rejected": 20,
            "invalid_backend_errors": 0,
            "invalid_accepted": 0,
            "valid_total": 25,
            "valid_finite": True,
            "gradient_total": 20,
            "gradients_finite": True,
            "ad_fd_total": 5,
            "ad_fd_pass": True,
            "pass": True,
        }
        for key, value in expected.items():
            if summary.get(key) != value:
                errors.append(f"summary_{key}")
        if summary.get("max_ad_fd_relative_error", float("inf")) > FD_LIMIT:
            errors.append("max_ad_fd_relative_error")
    else:
        errors.append("mode")
    json.dumps(payload, allow_nan=False)
    return errors


def _write(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--output", type=Path)
    group.add_argument("--check", type=Path)
    group.add_argument("--check-baseline", type=Path)
    args = parser.parse_args()
    if args.output:
        payload = collect()
        _write(args.output, payload)
        print(json.dumps(payload["summary"], ensure_ascii=False, sort_keys=True))
        return 0 if payload["summary"]["pass"] else 1
    payload = json.loads((args.check or args.check_baseline).read_text(encoding="utf-8"))
    mode = "fixed" if args.check else "baseline"
    errors = verify_payload(payload, mode)
    print(json.dumps({"mode": mode, "errors": errors, "summary": payload.get("summary", {})}, ensure_ascii=False, sort_keys=True))
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
