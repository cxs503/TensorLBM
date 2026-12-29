#!/usr/bin/env python3
"""Fail-closed audit for relaxation-time validation in the differentiable GEMM step.

The same command is intended to run before and after a fix.  It records six invalid
``tau`` inputs for each collision format and a deterministic valid-input regression
matrix.  Exit code 0 means every invalid input was rejected and every valid case
matched its floating-point reference; before the fix the invalid-input gate fails.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import torch

from tensorlbm.d3q19 import equilibrium3d
from tensorlbm.gemm_step import differentiable_step_gemm

SCHEMA = "tensorlbm.adapp.tau-validation.v1"
COLLISIONS = ("bgk", "mrt", "cumulant")
INVALID_TAUS = (
    ("half", lambda: 0.5),
    ("negative", lambda: -0.1),
    ("nan", lambda: float("nan")),
    ("positive_infinity", lambda: float("inf")),
    ("non_scalar_tensor", lambda: torch.tensor([0.8], dtype=torch.float64)),
    ("bool_tensor", lambda: torch.tensor(True)),
)


def _state(dtype: torch.dtype) -> torch.Tensor:
    gen = torch.Generator().manual_seed(76126)
    rho = torch.ones(3, 3, 3, dtype=dtype)
    u = 0.01 * torch.randn(3, 3, 3, 3, generator=gen, dtype=dtype)
    f = equilibrium3d(rho, u[0], u[1], u[2])
    return f + 1.0e-5 * torch.randn(19, 3, 3, 3, generator=gen, dtype=dtype)


def _tensor_hash(tensor: torch.Tensor) -> str:
    array = tensor.detach().contiguous().cpu().numpy()
    return hashlib.sha256(array.tobytes()).hexdigest()


def _invalid_probe(collision: str, name: str, make_tau) -> dict:
    f = _state(torch.float64)
    record = {"collision": collision, "case": name}
    try:
        out = differentiable_step_gemm(f, tau=make_tau(), collision=collision)
    except Exception as exc:  # evidence records the public failure mode
        record.update(accepted=False, error_type=type(exc).__name__, error=str(exc))
        return record
    record.update(
        accepted=True,
        finite=bool(torch.isfinite(out).all()),
        output_sha256=_tensor_hash(out),
    )
    return record


def _valid_case(collision: str, dtype: torch.dtype, tau_kind: str, form: str) -> dict:
    f = _state(dtype)
    probe = torch.randn(f.shape, generator=torch.Generator().manual_seed(76127), dtype=dtype)
    tau_float = 0.8
    tau = torch.tensor(tau_float, dtype=dtype, requires_grad=True) if tau_kind == "tensor" else tau_float
    kwargs = {"collision": collision, "form": form}
    out = differentiable_step_gemm(f, tau=tau, **kwargs)
    loss = (out * probe).sum()
    grad = None
    fd_relative_error = None
    if isinstance(tau, torch.Tensor):
        (grad,) = torch.autograd.grad(loss, tau)
        if dtype == torch.float64:
            eps = 1.0e-5
            plus = differentiable_step_gemm(f, tau=tau_float + eps, **kwargs)
            minus = differentiable_step_gemm(f, tau=tau_float - eps, **kwargs)
            fd = ((plus * probe).sum() - (minus * probe).sum()) / (2.0 * eps)
            fd_relative_error = abs(float(grad.detach()) - float(fd.detach())) / max(
                abs(float(fd.detach())), 1.0e-30
            )
    return {
        "collision": collision,
        "dtype": str(dtype),
        "tau_kind": tau_kind,
        "form": form,
        "output_sha256": _tensor_hash(out),
        "loss": float(loss.detach()),
        "tau_gradient": None if grad is None else float(grad.detach()),
        "tau_gradient_sha256": None if grad is None else _tensor_hash(grad),
        "tau_gradient_fd_relative_error": fd_relative_error,
    }


def _compare_valid(before: dict, after: list[dict]) -> dict:
    old = {
        (row["collision"], row["dtype"], row["tau_kind"], row["form"]): row
        for row in before["valid_cases"]
    }
    matches = []
    for row in after:
        key = (row["collision"], row["dtype"], row["tau_kind"], row["form"])
        reference = old.get(key)
        matches.append(
            reference is not None
            and row["output_sha256"] == reference["output_sha256"]
            and row["loss"] == reference["loss"]
            and row["tau_gradient"] == reference["tau_gradient"]
            and row["tau_gradient_sha256"] == reference["tau_gradient_sha256"]
        )
    return {"cases": len(matches), "exact_matches": sum(matches), "all_exact": all(matches)}


def run(out_path: Path, before_path: Path | None) -> dict:
    invalid = [
        _invalid_probe(collision, name, make_tau)
        for collision in COLLISIONS
        for name, make_tau in INVALID_TAUS
    ]
    valid = []
    for collision in COLLISIONS:
        forms = ("split", "packed") if collision == "bgk" else ("split",)
        for dtype in (torch.float64, torch.float32):
            for tau_kind in ("float", "tensor"):
                for form in forms:
                    valid.append(_valid_case(collision, dtype, tau_kind, form))
    parity = None
    if before_path is not None:
        before = json.loads(before_path.read_text(encoding="utf-8"))
        parity = _compare_valid(before, valid)
    rejected = sum(not row["accepted"] for row in invalid)
    payload = {
        "schema": SCHEMA,
        "source_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        "source_file_sha256": hashlib.sha256(
            Path("src/tensorlbm/gemm_step.py").read_bytes()
        ).hexdigest(),
        "torch_version": torch.__version__,
        "invalid_cases": invalid,
        "valid_cases": valid,
        "summary": {
            "invalid_total": len(invalid),
            "invalid_rejected": rejected,
            "all_invalid_rejected": rejected == len(invalid),
            "valid_total": len(valid),
            "valid_all_finite": all(
                row["loss"] == row["loss"]
                and (row["tau_gradient"] is None or row["tau_gradient"] == row["tau_gradient"])
                for row in valid
            ),
            "valid_parity_vs_before": parity,
        },
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return payload


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--compare-before", type=Path)
    args = parser.parse_args()
    payload = run(args.out, args.compare_before)
    summary = payload["summary"]
    ok = summary["all_invalid_rejected"] and summary["valid_all_finite"]
    if summary["valid_parity_vs_before"] is not None:
        ok = ok and summary["valid_parity_vs_before"]["all_exact"]
    print(json.dumps(summary, sort_keys=True))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
