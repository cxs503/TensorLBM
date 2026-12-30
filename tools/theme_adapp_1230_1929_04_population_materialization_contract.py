"""Audit the differentiable GEMM population materialization contract.

The public step must reject non-materialized and non-dense population tensors
before collision.  Valid dense strided tensors, including non-contiguous views,
must keep their forward values and gradients bitwise unchanged.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from tensorlbm.gemm_step import differentiable_step_gemm  # noqa: E402

TASK_KEY = "theme-adapp-1230-1929-04"
SCHEMA_VERSION = "tensorlbm.adapp.population_materialization.v1"
TAU = 0.8
FD_EPS = 1.0e-6
FD_LIMIT = 1.0e-6
DTYPES = (torch.float32, torch.float64)
FORMS = ("split", "packed")
LAYOUTS = ("contiguous", "noncontiguous")


def _state(dtype: torch.dtype) -> torch.Tensor:
    generator = torch.Generator().manual_seed(192904)
    f = torch.rand((19, 3, 4, 5), generator=generator, dtype=dtype)
    return f / f.sum(dim=0, keepdim=True)


def _probe(dtype: torch.dtype) -> torch.Tensor:
    generator = torch.Generator().manual_seed(192905)
    return torch.randn((19, 3, 4, 5), generator=generator, dtype=dtype)


def _tensor_hash(tensor: torch.Tensor) -> dict[str, Any]:
    array = tensor.detach().cpu().contiguous().numpy()
    return {
        "shape": list(array.shape),
        "dtype": str(array.dtype),
        "sha256": hashlib.sha256(array.tobytes()).hexdigest(),
    }


def _nested_population() -> torch.Tensor:
    pieces = [torch.ones(2, 2, 2, dtype=torch.float64) for _ in range(19)]
    return torch.nested.nested_tensor(pieces, layout=torch.jagged)


def invalid_cases() -> list[tuple[str, torch.Tensor, str]]:
    """Return constructible invalid populations and the expected message fragment."""

    dense = torch.ones(19, 2, 2, 2, dtype=torch.float64)
    return [
        ("meta", torch.empty_like(dense, device="meta"), "concrete device"),
        ("sparse_coo", dense.to_sparse(), "dense strided"),
        ("sparse_csr", dense.to_sparse_csr(), "dense strided"),
        ("sparse_bsr", dense.to_sparse_bsr((1, 1)), "dense strided"),
        ("nested_jagged", _nested_population(), "dense strided"),
    ]


def _run_invalid() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for name, value, message_fragment in invalid_cases():
        try:
            differentiable_step_gemm(value, tau=TAU)
        except Exception as exc:  # noqa: BLE001 - record the public failure mode
            message = str(exc).splitlines()[0] if str(exc) else ""
            rows.append(
                {
                    "name": name,
                    "layout": str(value.layout),
                    "device_type": value.device.type,
                    "accepted": False,
                    "error_type": type(exc).__name__,
                    "message": message,
                    "expected_error": "ValueError",
                    "message_fragment": message_fragment,
                    "contract_pass": type(exc) is ValueError
                    and message_fragment in str(exc),
                }
            )
        else:
            rows.append(
                {
                    "name": name,
                    "layout": str(value.layout),
                    "device_type": value.device.type,
                    "accepted": True,
                    "error_type": None,
                    "message": None,
                    "expected_error": "ValueError",
                    "message_fragment": message_fragment,
                    "contract_pass": False,
                }
            )
    return rows


def _valid_case(dtype: torch.dtype, form: str, layout: str) -> dict[str, Any]:
    f = _state(dtype)
    if layout == "noncontiguous":
        f = f.transpose(2, 3)
    assert f.is_contiguous() is (layout == "contiguous")
    f.requires_grad_()
    probe = _probe(dtype)
    if layout == "noncontiguous":
        probe = probe.transpose(2, 3)
    tau = torch.tensor(TAU, dtype=dtype, requires_grad=True)
    out = differentiable_step_gemm(f, tau=tau, form=form)
    grad_f, grad_tau = torch.autograd.grad((out * probe).sum(), (f, tau))
    result: dict[str, Any] = {
        "output": _tensor_hash(out),
        "grad_f": _tensor_hash(grad_f),
        "grad_tau": _tensor_hash(grad_tau),
        "finite": bool(
            torch.isfinite(out).all()
            and torch.isfinite(grad_f).all()
            and torch.isfinite(grad_tau).all()
        ),
    }
    if dtype == torch.float64:
        plus = differentiable_step_gemm(f.detach(), tau=TAU + FD_EPS, form=form)
        minus = differentiable_step_gemm(f.detach(), tau=TAU - FD_EPS, form=form)
        fd = float((((plus - minus) * probe).sum() / (2.0 * FD_EPS)).detach())
        ad = float(grad_tau.detach())
        result["tau_ad"] = ad
        result["tau_fd"] = fd
        result["tau_ad_fd_rel_error"] = abs(ad - fd) / max(abs(fd), 1.0e-30)
    return result


def collect() -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "kind": "differentiable_gemm_population_materialization_contract",
        "task_key": TASK_KEY,
        "config": {
            "tau": TAU,
            "fd_eps": FD_EPS,
            "fd_limit": FD_LIMIT,
            "dtypes": [str(dtype) for dtype in DTYPES],
            "forms": list(FORMS),
            "layouts": list(LAYOUTS),
        },
        "unavailable_cases": [
            {
                "name": "mkldnn",
                "status": "not_run",
                "reason": "MKLDNN tensor construction is unavailable in this build",
            }
        ],
        "invalid": _run_invalid(),
        "valid": {
            f"{str(dtype).split('.')[-1]}/{form}/{layout}": _valid_case(
                dtype, form, layout
            )
            for dtype in DTYPES
            for form in FORMS
            for layout in LAYOUTS
        },
    }


def summarize(payload: dict[str, Any]) -> dict[str, Any]:
    invalid = payload["invalid"]
    valid = payload["valid"]
    fd_errors = [
        case["tau_ad_fd_rel_error"]
        for case in valid.values()
        if "tau_ad_fd_rel_error" in case
    ]
    return {
        "invalid_total": len(invalid),
        "invalid_accepted": sum(row["accepted"] for row in invalid),
        "invalid_contract_pass": sum(row["contract_pass"] for row in invalid),
        "valid_cases": len(valid),
        "valid_all_finite": all(case["finite"] for case in valid.values()),
        "max_tau_ad_fd_rel_error": max(fd_errors),
        "tau_ad_fd_limit": FD_LIMIT,
        "unavailable_cases": len(payload.get("unavailable_cases", [])),
    }


def _check_against_baseline(
    payload: dict[str, Any], baseline: dict[str, Any]
) -> dict[str, Any]:
    valid_rows: list[dict[str, Any]] = []
    for key, case in payload["valid"].items():
        expected = baseline["valid"].get(key)
        matches = expected is not None and all(
            case[field] == expected[field] for field in ("output", "grad_f", "grad_tau")
        )
        valid_rows.append({"case": key, "bitwise_match": matches})
    return {
        "invalid_all_contract_pass": all(row["contract_pass"] for row in payload["invalid"]),
        "valid_all_bitwise_match": all(row["bitwise_match"] for row in valid_rows),
        "valid_rows": valid_rows,
        "fd_all_within_limit": all(
            case.get("tau_ad_fd_rel_error", 0.0) <= FD_LIMIT
            for case in payload["valid"].values()
        ),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--record-baseline", action="store_true")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)

    payload = collect()
    payload["summary"] = summarize(payload)
    if args.record_baseline:
        payload["phase"] = "baseline"
    elif args.check:
        if args.baseline is None:
            parser.error("--check requires --baseline")
        baseline = json.loads(args.baseline.read_text(encoding="utf-8"))
        payload["phase"] = "current"
        payload["baseline_comparison"] = _check_against_baseline(payload, baseline)
        comparison = payload["baseline_comparison"]
        passed = (
            payload["summary"]["invalid_contract_pass"] == payload["summary"]["invalid_total"]
            and payload["summary"]["valid_all_finite"]
            and comparison["invalid_all_contract_pass"]
            and comparison["valid_all_bitwise_match"]
            and comparison["fd_all_within_limit"]
        )
        payload["passed"] = bool(passed)
    else:
        payload["phase"] = "observation"

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    print(json.dumps(payload.get("summary", {}), ensure_ascii=False, sort_keys=True))
    if args.check:
        print(json.dumps(payload["baseline_comparison"], ensure_ascii=False, sort_keys=True))
        print("PASS" if payload["passed"] else "FAIL")
        return 0 if payload["passed"] else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
