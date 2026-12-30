"""Strict evidence audit for segment-checked differentiable LBM rollouts.

The historical segment-checkpoint driver compared only the norm of the initial-state
gradient.  That comparator cannot detect a wrong gradient direction when the norm is
preserved.  This benchmark binds the claim to full float64 gradient vectors, checks the
per-segment probe replay closure, and emits machine-checkable JSON evidence.

The reference is the same discrete objective evaluated with plain autograd (K=0).  It is
an internal numerical control, not an experimental or engineering reference.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import math
from pathlib import Path
from typing import Any

import torch

from tensorlbm.gemm_step import differentiable_step_gemm

_REPO_ROOT = Path(__file__).resolve().parents[1]
_EXAMPLE = _REPO_ROOT / "examples" / "theme-adapp-1229-1538-45_ckpt_segment.py"
_EVIDENCE_DIR = _REPO_ROOT / "docs" / "evidence" / "theme_adapp_1230_2032_49"
_SCHEMA = "segment-checkpoint-strict-evidence/1"
_SHAPE = (19, 3, 4, 5)
_STEPS = 7
_KS = (1, 2, 3, 4)
_PROBE_STARTS = (0, 1, 4)
_RTOL = 1.0e-12


def _load_example():
    spec = importlib.util.spec_from_file_location("theme_adapp_1230_2032_49_example", _EXAMPLE)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _relative_l2(actual: torch.Tensor, reference: torch.Tensor) -> float:
    if actual.shape != reference.shape:
        raise ValueError(f"shape mismatch: {tuple(actual.shape)} != {tuple(reference.shape)}")
    if actual.dtype != reference.dtype:
        raise ValueError(f"dtype mismatch: {actual.dtype} != {reference.dtype}")
    if not bool(torch.isfinite(actual).all()) or not bool(torch.isfinite(reference).all()):
        raise ValueError("non-finite gradient")
    denominator = max(float(reference.norm()), 1.0e-300)
    return float((actual - reference).norm() / denominator)


def _relative_scalar(actual: torch.Tensor, reference: torch.Tensor) -> float:
    if actual.ndim != 0 or reference.ndim != 0:
        raise ValueError("scalar gradient required")
    if not bool(torch.isfinite(actual)) or not bool(torch.isfinite(reference)):
        raise ValueError("non-finite scalar gradient")
    return float(abs(actual - reference) / max(float(abs(reference)), 1.0e-300))


def _loss_and_gradients(
    module, *, seed: int, steps: int, interval: int, probe_start: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    generator = torch.Generator().manual_seed(seed)
    f0 = torch.randn(_SHAPE, dtype=torch.float64, generator=generator, requires_grad=True)
    tau = torch.tensor(0.8, dtype=torch.float64, requires_grad=True)
    f_final, probes = module.segment_checkpoint_rollout(
        f0,
        steps,
        tau,
        None,
        checkpoint_interval=interval,
        return_probes=True,
        probe_start=probe_start,
        step_fn=differentiable_step_gemm,
    )
    zero = torch.tensor(0.0, dtype=torch.float64)
    loss = f_final.square().mean() + sum((probe.square().mean() for probe in probes), zero)
    grad_f0, grad_tau = torch.autograd.grad(loss, (f0, tau))
    return loss.detach(), grad_f0.detach(), grad_tau.detach(), len(probes)


def run_gradient_matrix(module=None) -> list[dict[str, Any]]:
    module = module or _load_example()
    rows: list[dict[str, Any]] = []
    for probe_start in _PROBE_STARTS:
        reference = _loss_and_gradients(
            module, seed=1729, steps=_STEPS, interval=0, probe_start=probe_start
        )
        for interval in _KS:
            candidate = _loss_and_gradients(
                module, seed=1729, steps=_STEPS, interval=interval, probe_start=probe_start
            )
            rows.append(
                {
                    "steps": _STEPS,
                    "K": interval,
                    "probe_start": probe_start,
                    "probe_count": candidate[3],
                    "expected_probe_count": _STEPS - probe_start,
                    "loss_relative_error": _relative_scalar(candidate[0], reference[0]),
                    "grad_f0_relative_l2": _relative_l2(candidate[1], reference[1]),
                    "grad_tau_relative_error": _relative_scalar(candidate[2], reference[2]),
                    "grad_f0_sha256": hashlib.sha256(
                        candidate[1].contiguous().numpy().tobytes()
                    ).hexdigest(),
                    "reference_grad_f0_sha256": hashlib.sha256(
                        reference[1].contiguous().numpy().tobytes()
                    ).hexdigest(),
                }
            )
    return rows


def _norm_only_accepts(candidate: torch.Tensor, reference: torch.Tensor, rtol: float) -> bool:
    candidate_norm = float(candidate.norm())
    reference_norm = float(reference.norm())
    return abs(candidate_norm - reference_norm) <= rtol * max(reference_norm, 1.0e-300)


def _strict_accepts(candidate: torch.Tensor, reference: torch.Tensor, rtol: float) -> bool:
    try:
        return _relative_l2(candidate, reference) <= rtol
    except ValueError:
        return False


def _norm_preserving_mutations(reference: torch.Tensor) -> list[tuple[str, torch.Tensor]]:
    flat = reference.reshape(-1)
    if flat.numel() < 4:
        raise ValueError("mutation audit requires at least four gradient entries")

    rotated = flat.clone()
    first, second = flat[0].clone(), flat[1].clone()
    rotated[0], rotated[1] = -second, first

    reflected = flat.clone()
    reflected[0] = -flat[0]

    return [
        ("global-sign", -flat),
        ("cyclic-shift", flat.roll(1)),
        ("adjacent-swap", flat.reshape(-1)[torch.tensor([1, 0, *range(2, flat.numel())])]),
        ("quarter-turn", rotated),
        ("reverse", flat.flip(0)),
        ("householder", reflected),
    ]


def run_mutation_audit(module=None) -> dict[str, Any]:
    module = module or _load_example()
    reference = _loss_and_gradients(
        module, seed=1729, steps=_STEPS, interval=0, probe_start=0
    )[1]
    rows = []
    for name, mutated in _norm_preserving_mutations(reference):
        mutated = mutated.reshape(reference.shape)
        rows.append(
            {
                "mutation": name,
                "norm_relative_error": abs(float(mutated.norm() - reference.norm()))
                / max(float(reference.norm()), 1.0e-300),
                "old_norm_only_accepted": _norm_only_accepts(mutated, reference, 1.0e-6),
                "strict_full_vector_accepted": _strict_accepts(mutated, reference, _RTOL),
            }
        )
    return {
        "reference": "plain-autograd K=0 initial-state gradient",
        "old_rtol": 1.0e-6,
        "strict_rtol": _RTOL,
        "rows": rows,
        "old_false_accepts": sum(row["old_norm_only_accepted"] for row in rows),
        "strict_false_accepts": sum(row["strict_full_vector_accepted"] for row in rows),
    }


def capture_segment_probe_counts(module=None) -> list[int]:
    """Capture each checkpoint segment and replay it after the rollout.

    A fake checkpoint executes the segment normally during the forward, then retains the
    function and inputs.  Replaying those functions after the loop exposes Python
    late-binding: every retained function sees the final ``seg_start`` unless it is bound
    as a default argument.
    """

    module = module or _load_example()
    captured: list[tuple[Any, tuple[Any, ...]]] = []
    original = torch.utils.checkpoint.checkpoint

    def capture(function, *args, **kwargs):
        captured.append((function, args))
        return function(*args)

    torch.utils.checkpoint.checkpoint = capture
    try:
        generator = torch.Generator().manual_seed(7)
        f0 = torch.randn(_SHAPE, dtype=torch.float64, generator=generator)
        tau = torch.tensor(0.8, dtype=torch.float64)
        module.segment_checkpoint_rollout(
            f0,
            6,
            tau,
            None,
            checkpoint_interval=2,
            return_probes=True,
            probe_start=4,
            step_fn=differentiable_step_gemm,
        )
    finally:
        torch.utils.checkpoint.checkpoint = original

    counts: list[int] = []
    with torch.no_grad():
        for function, args in captured:
            _f_final, probes, _outlet = function(*args)
            counts.append(len(probes))
    return counts


def run_baseline() -> dict[str, Any]:
    module = _load_example()
    closure_counts = capture_segment_probe_counts(module)
    mutation_audit = run_mutation_audit(module)
    if closure_counts != [2, 2, 2]:
        raise RuntimeError(f"pre-fix closure baseline not reproduced: {closure_counts}")
    if mutation_audit["old_false_accepts"] != 6 or mutation_audit["strict_false_accepts"] != 0:
        raise RuntimeError("pre-fix mutation baseline not reproduced")
    return {
        "schema": _SCHEMA,
        "phase": "pre-fix",
        "implementation_path": "examples/theme-adapp-1229-1538-45_ckpt_segment.py",
        "implementation_sha256": _sha256(_EXAMPLE),
        "closure": {
            "steps": 6,
            "K": 2,
            "probe_start": 4,
            "expected_probe_counts": [0, 0, 2],
            "observed_probe_counts": closure_counts,
        },
        "mutation_audit": mutation_audit,
        "reference_qualification": "internal plain-autograd control; not an experimental reference",
    }


def run_results() -> dict[str, Any]:
    module = _load_example()
    closure_counts = capture_segment_probe_counts(module)
    expected = [0, 0, 2]
    rows = run_gradient_matrix(module)
    mutation_audit = run_mutation_audit(module)
    drift_count = sum(
        observed != wanted for observed, wanted in zip(closure_counts[:2], expected[:2])
    )
    return {
        "schema": _SCHEMA,
        "phase": "post-fix",
        "implementation_path": "examples/theme-adapp-1229-1538-45_ckpt_segment.py",
        "implementation_sha256": _sha256(_EXAMPLE),
        "shape": list(_SHAPE),
        "dtype": "float64",
        "steps": _STEPS,
        "gradient_rtol": _RTOL,
        "reference_qualification": "internal plain-autograd K=0 control; not an experimental or engineering reference",
        "closure": {
            "steps": 6,
            "K": 2,
            "probe_start": 4,
            "expected_probe_counts": expected,
            "observed_probe_counts": closure_counts,
            "early_segment_drift_count": drift_count,
        },
        "gradient_rows": rows,
        "mutation_audit": mutation_audit,
        "summary": {
            "gradient_cases": len(rows),
            "max_loss_relative_error": max(row["loss_relative_error"] for row in rows),
            "max_grad_f0_relative_l2": max(row["grad_f0_relative_l2"] for row in rows),
            "max_grad_tau_relative_error": max(row["grad_tau_relative_error"] for row in rows),
            "old_false_accepts": mutation_audit["old_false_accepts"],
            "strict_false_accepts": mutation_audit["strict_false_accepts"],
            "early_segment_drift_count": drift_count,
        },
    }


def verify(payload: dict[str, Any], *, current_source_sha256: str | None = None) -> list[str]:
    errors: list[str] = []
    if payload.get("schema") != _SCHEMA:
        errors.append("schema")
    if payload.get("phase") != "post-fix":
        errors.append("phase")
    current_source_sha256 = current_source_sha256 or _sha256(_EXAMPLE)
    if payload.get("implementation_sha256") != current_source_sha256:
        errors.append("implementation_sha256")

    closure = payload.get("closure", {})
    if closure.get("expected_probe_counts") != [0, 0, 2]:
        errors.append("closure.expected_probe_counts")
    if closure.get("observed_probe_counts") != [0, 0, 2]:
        errors.append("closure.observed_probe_counts")
    if closure.get("early_segment_drift_count") != 0:
        errors.append("closure.early_segment_drift_count")

    rows = payload.get("gradient_rows", [])
    expected_keys = {(k, p) for k in _KS for p in _PROBE_STARTS}
    observed_keys = {(row.get("K"), row.get("probe_start")) for row in rows}
    if len(rows) != 12 or observed_keys != expected_keys:
        errors.append("gradient_rows.keys")
    for row in rows:
        key = (row.get("K"), row.get("probe_start"))
        if row.get("steps") != _STEPS:
            errors.append(f"steps:{key}")
        if row.get("probe_count") != row.get("expected_probe_count"):
            errors.append(f"probe_count:{key}")
        for field in ("loss_relative_error", "grad_f0_relative_l2", "grad_tau_relative_error"):
            value = row.get(field)
            if not isinstance(value, (int, float)) or not math.isfinite(value) or value > _RTOL:
                errors.append(f"{field}:{key}")

    audit = payload.get("mutation_audit", {})
    mutation_rows = audit.get("rows", [])
    if len(mutation_rows) != 6:
        errors.append("mutation_audit.rows")
    if audit.get("old_false_accepts") != 6:
        errors.append("mutation_audit.old_false_accepts")
    if audit.get("strict_false_accepts") != 0:
        errors.append("mutation_audit.strict_false_accepts")
    mutation_names = [row.get("mutation") for row in mutation_rows]
    if len(set(mutation_names)) != 6:
        errors.append("mutation_audit.names")
    for row in mutation_rows:
        norm_error = row.get("norm_relative_error")
        if not isinstance(norm_error, (int, float)) or not math.isfinite(norm_error) or norm_error > 1.0e-12:
            errors.append(f"mutation.norm:{row.get('mutation')}")
        if row.get("old_norm_only_accepted") is not True:
            errors.append(f"mutation.old:{row.get('mutation')}")
        if row.get("strict_full_vector_accepted") is not False:
            errors.append(f"mutation.strict:{row.get('mutation')}")

    summary = payload.get("summary", {})
    expected_summary = {
        "gradient_cases": 12,
        "old_false_accepts": 6,
        "strict_false_accepts": 0,
        "early_segment_drift_count": 0,
    }
    for key, value in expected_summary.items():
        if summary.get(key) != value:
            errors.append(f"summary.{key}")
    maxima = {
        "max_loss_relative_error": "loss_relative_error",
        "max_grad_f0_relative_l2": "grad_f0_relative_l2",
        "max_grad_tau_relative_error": "grad_tau_relative_error",
    }
    for summary_key, row_key in maxima.items():
        value = summary.get(summary_key)
        if not isinstance(value, (int, float)) or not math.isfinite(value) or value > _RTOL:
            errors.append(f"summary.{summary_key}")
        elif rows and value != max(row[row_key] for row in rows):
            errors.append(f"summary.{summary_key}.not_max")
    return errors


def verify_baseline(payload: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    if payload.get("schema") != _SCHEMA or payload.get("phase") != "pre-fix":
        errors.append("baseline.identity")
    closure = payload.get("closure", {})
    if closure.get("expected_probe_counts") != [0, 0, 2]:
        errors.append("baseline.closure.expected")
    if closure.get("observed_probe_counts") != [2, 2, 2]:
        errors.append("baseline.closure.observed")
    audit = payload.get("mutation_audit", {})
    if audit.get("old_false_accepts") != 6 or audit.get("strict_false_accepts") != 0:
        errors.append("baseline.mutation_audit")
    mutation_rows = audit.get("rows", [])
    if len(mutation_rows) != 6:
        errors.append("baseline.mutation_audit.rows")
    for row in mutation_rows:
        if row.get("old_norm_only_accepted") is not True or row.get("strict_full_vector_accepted") is not False:
            errors.append(f"baseline.mutation.row:{row.get('mutation')}")
    if payload.get("implementation_sha256") == _sha256(_EXAMPLE):
        errors.append("baseline.source_must_differ_from_fixed_source")
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=_EVIDENCE_DIR)
    parser.add_argument("--baseline", action="store_true", help="record pre-fix evidence")
    parser.add_argument("--check", action="store_true", help="verify committed evidence")
    args = parser.parse_args()

    if args.baseline:
        payload = run_baseline()
        args.output_dir.mkdir(parents=True, exist_ok=True)
        path = args.output_dir / "baseline.json"
        path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(json.dumps({"written": str(path), "closure": payload["closure"]}, sort_keys=True))
        return 0

    if args.check:
        result_path = args.output_dir / "results.json"
        baseline_path = args.output_dir / "baseline.json"
        result = json.loads(result_path.read_text(encoding="utf-8"))
        baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
        errors = verify(result) + verify_baseline(baseline)
        print(json.dumps({"status": "evidence-consistent" if not errors else "FAIL", "errors": errors}, sort_keys=True))
        return 0 if not errors else 1

    payload = run_results()
    errors = verify(payload)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    path = args.output_dir / "results.json"
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"written": str(path), "summary": payload["summary"], "errors": errors}, sort_keys=True))
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
