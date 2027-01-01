#!/usr/bin/env python3
"""T16 GEMM fast-path path selection contract audit.

Audits ``tensorlbm.gemm_step`` (``differentiable_step_gemm`` / ``collide_gemm``)
for fail-closed behavior against invalid grid/tau/dtype/form combinations.

Usage:
    python3 tools/siteadapt_t16_gemm_path_audit.py [--check] [--json]
"""
from __future__ import annotations

import json
import sys
import traceback
from pathlib import Path

import torch

# Ensure the local src is importable
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from tensorlbm.gemm_step import (
    BandPlan,
    collide_gemm,
    differentiable_step_gemm,
    build_mats,
)


# --------------------------------------------------------------------------- #
# Pre-declared mutation set (15 cases)
# --------------------------------------------------------------------------- #
MUTATIONS = [
    # (name, kwargs, expected_error_type)
    ("tau_zero", {"tau": 0.0}, ValueError),
    ("tau_negative", {"tau": -1.0}, ValueError),
    ("tau_half", {"tau": 0.5}, ValueError),
    ("tau_inf", {"tau": float("inf")}, ValueError),
    ("tau_nan", {"tau": float("nan")}, ValueError),
    ("tau_bool", {"tau": True}, ValueError),
    ("tau_tensor_ndim1", {"tau": torch.tensor([1.0])}, ValueError),
    ("tau_tensor_complex", {"tau": torch.tensor(1.0 + 0j)}, ValueError),
    ("tau_tensor_meta", {"tau": torch.tensor(1.0, device="meta")}, ValueError),
    ("f_wrong_ndim", {"f": torch.randn(19, 4, 4)}, ValueError),
    ("f_wrong_dirs", {"f": torch.randn(18, 4, 4, 4)}, ValueError),
    ("f_integer", {"f": torch.randint(0, 10, (19, 4, 4, 4))}, ValueError),
    ("form_invalid", {"form": "invalid"}, ValueError),
    ("collision_invalid", {"collision": "invalid"}, ValueError),
    ("backward_precision_invalid", {"backward_precision": "invalid"}, ValueError),
]


def _make_f(shape: tuple[int, ...], dtype: torch.dtype = torch.float64) -> torch.Tensor:
    """Create a valid D3Q19 population tensor."""
    return torch.randn(19, *shape, dtype=dtype)


def _run_audit() -> dict:
    """Run the full audit and return results."""
    results = []
    passed = 0
    failed = 0
    crashed = 0

    for name, kwargs, expected_type in MUTATIONS:
        try:
            # Default valid kwargs
            valid_kwargs = {
                "f": _make_f((4, 4, 4)),
                "tau": 1.0,
                "collide": None,
                "collision": "bgk",
                "form": "split",
                "backward_precision": "float64",
                "mask": None,
                "soft": None,
                "weight": None,
                "band": "auto",
                "inlet": None,
                "outlet": None,
                "walls": None,
                "return_probe": False,
            }
            valid_kwargs.update(kwargs)
            differentiable_step_gemm(**valid_kwargs)
            # If we reach here, the mutation was accepted (should have raised)
            results.append({
                "name": name,
                "status": "ACCEPTED",
                "expected": expected_type.__name__,
                "actual": "None",
            })
            failed += 1
        except expected_type:
            results.append({
                "name": name,
                "status": "REJECTED",
                "expected": expected_type.__name__,
                "actual": expected_type.__name__,
            })
            passed += 1
        except Exception as exc:
            results.append({
                "name": name,
                "status": "CRASH",
                "expected": expected_type.__name__,
                "actual": type(exc).__name__,
                "traceback": traceback.format_exc(),
            })
            crashed += 1

    return {
        "total": len(MUTATIONS),
        "passed": passed,
        "failed": failed,
        "crashed": crashed,
        "results": results,
    }


def main():
    import argparse
    parser = argparse.ArgumentParser(description="T16 GEMM path selection audit")
    parser.add_argument("--check", action="store_true", help="Fail if any mutation accepted/crashed")
    parser.add_argument("--json", action="store_true", help="Output JSON")
    args = parser.parse_args()

    audit_result = _run_audit()

    if args.json:
        print(json.dumps(audit_result, indent=2, ensure_ascii=False))
    else:
        print(f"T16 GEMM Path Selection Audit")
        print(f"Total: {audit_result['total']}")
        print(f"Passed (fail-closed): {audit_result['passed']}")
        print(f"Failed (accepted): {audit_result['failed']}")
        print(f"Crashed: {audit_result['crashed']}")
        for r in audit_result["results"]:
            status = "PASS" if r["status"] == "REJECTED" else "FAIL"
            print(f"  [{status}] {r['name']}: expected {r['expected']}, got {r['actual']}")

    if args.check:
        if audit_result["failed"] > 0 or audit_result["crashed"] > 0:
            print("AUDIT FAILED: mutations accepted or crashed")
            sys.exit(1)
        else:
            print("AUDIT PASSED: all mutations fail-closed")
            sys.exit(0)


if __name__ == "__main__":
    main()
