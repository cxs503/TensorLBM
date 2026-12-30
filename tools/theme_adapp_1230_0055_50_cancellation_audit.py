"""Cancellation-aware adversarial audit of the long-horizon BF16 VJP envelope.

The archived probe uses a relative-L2 envelope for a 320-step D3Q19 rollout.  This
tool independently recomputes its 18 rows, runs a held-out seed sweep, and
constructs real 320-step counterexamples whose exact gradient is nearly zero.
For those cases the relative metric is ill-conditioned even though the absolute
quantization error is small.  A joint absolute/relative gate is provided and
checked against the raw gradients stored in the evidence file.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any, Callable

import torch

from tensorlbm.d3q19 import C, equilibrium3d
from tensorlbm.gemm_step import differentiable_step_gemm
from tools.theme_adapp_1229_1559_63_bf16_vjp import (
    _bf16_fp64_mm,
    _bf16_split_fp32_mm,
    _bf16_split_fp64_mm,
    _exact_mm,
    _initial_state,
    use_mm_backend,
)
from tools.theme_adapp_1229_1727_26_bf16_vjp_both_operands import make_mm_backend
from tools.theme_adapp_1229_2112_06_bf16_long_horizon import _probe

SCHEMA = "tensorlbm.bf16-cancellation-audit/v1"
SHAPE = (6, 6, 6)
TAU = 0.9
ARCHIVED_SEEDS = (8201, 8202, 8203)
ARCHIVED_CHECKPOINTS = (1, 10, 40, 80, 160, 320)
HELDOUT_SEEDS = tuple(range(94001, 94025))
HELDOUT_CHECKPOINTS = (40, 80, 160, 320)
CANCELLATION_STEPS = 320
CANCELLATION_SEEDS = (95001, 95002, 95003)
CANCELLATION_COUNT = 3
REPRODUCTION_TOLERANCE = 1.0e-12
ENVELOPE_INTERCEPT = 2.0e-5
ENVELOPE_SLOPE = 5.0e-6
CANCELLATION_REFERENCE_MAX = 1.0e-10
CANCELLATION_RELATIVE_MIN = 1.0e-2
CANCELLATION_ABSOLUTE_MAX = 1.0e-2
JOINT_ABSOLUTE_LIMIT = 1.0e-2
JOINT_RELATIVE_FLOOR = 1.0e-8

MatrixBackend = Callable[[torch.Tensor, torch.Tensor, str], torch.Tensor]


def split_envelope(steps: int) -> float:
    if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1:
        raise ValueError("steps must be a positive integer")
    return ENVELOPE_INTERCEPT + ENVELOPE_SLOPE * steps


def _norm(value: torch.Tensor) -> float:
    return float(torch.linalg.vector_norm(value))


def _metrics(actual: torch.Tensor, reference: torch.Tensor) -> dict[str, float | str]:
    absolute = _norm(actual - reference)
    reference_norm = _norm(reference)
    if reference_norm == 0.0:
        relative = 0.0 if absolute == 0.0 else math.inf
    else:
        relative = absolute / reference_norm
    return {
        "reference_l2": reference_norm,
        "approximate_l2": _norm(actual),
        "absolute_l2": absolute,
        "relative_l2": _json_number(relative),
    }


def _json_number(value: float) -> float | str:
    if math.isnan(value):
        return "NaN"
    if math.isinf(value):
        return "Infinity" if value > 0.0 else "-Infinity"
    return value


def _number(value: Any) -> float:
    if isinstance(value, bool):
        raise ValueError("boolean is not a numeric metric")
    if isinstance(value, (int, float)):
        result = float(value)
    elif value == "Infinity":
        return math.inf
    elif value == "-Infinity":
        return -math.inf
    elif value == "NaN":
        return math.nan
    else:
        raise ValueError("metric is not numeric")
    if not math.isfinite(result):
        raise ValueError("metric must be finite")
    return result


def _relative_difference(actual: float, expected: float) -> float:
    if actual == expected:
        return 0.0
    scale = max(abs(actual), abs(expected))
    return abs(actual - expected) / scale if scale else 0.0


def _joint_gate_from_metrics(
    reference_l2: float, relative_l2: float, absolute_l2: float, steps: int
) -> bool:
    if not all(math.isfinite(value) for value in (reference_l2, relative_l2, absolute_l2)):
        return False
    if absolute_l2 > JOINT_ABSOLUTE_LIMIT:
        return False
    if reference_l2 <= JOINT_RELATIVE_FLOOR:
        return True
    return relative_l2 <= split_envelope(steps)


def joint_gate(reference_l2: float, relative_l2: float, absolute_l2: float, steps: int) -> bool:
    """Accept small absolute error without dividing by a cancellation-scale reference."""
    return _joint_gate_from_metrics(reference_l2, relative_l2, absolute_l2, steps)


def _loss(f: torch.Tensor, probe: torch.Tensor, linear: bool) -> torch.Tensor:
    value = (f * probe).sum()
    if not linear:
        value = value + 1.0e-3 * f.square().mean()
    return value


def _rollout(
    f0: torch.Tensor,
    steps: int,
    checkpoints: tuple[int, ...],
    probe: torch.Tensor,
    backend: MatrixBackend,
    *,
    linear: bool = False,
) -> dict[str, Any]:
    f = f0
    losses: dict[int, torch.Tensor] = {}
    checkpoint_set = set(checkpoints)
    with use_mm_backend(backend):
        for step in range(1, steps + 1):
            f = differentiable_step_gemm(
                f,
                TAU,
                None,
                form="split",
                backward_precision="float64" if backend is _exact_mm else "bfloat16",
            )
            if step in checkpoint_set:
                losses[step] = _loss(f, probe, linear)
    gradients: dict[int, torch.Tensor] = {}
    ordered = sorted(losses)
    for index, step in enumerate(ordered):
        (gradient,) = torch.autograd.grad(
            losses[step], f0, retain_graph=index + 1 < len(ordered)
        )
        gradients[step] = gradient.detach()
    return {"losses": losses, "gradients": gradients}


def _backend_family() -> dict[str, MatrixBackend]:
    return {
        "reference": _exact_mm,
        "single_bf16_fp64": _bf16_fp64_mm,
        "split_bf16_fp64": _bf16_split_fp64_mm,
        "split_bf16_fp32": _bf16_split_fp32_mm,
        "triple_bf16_fp64": make_mm_backend("fp64", terms=3),
    }


def _tensor_sha256(value: torch.Tensor) -> str:
    return hashlib.sha256(value.detach().contiguous().numpy().tobytes()).hexdigest()


def _tensor_list(value: torch.Tensor) -> list[float]:
    return [float(item) for item in value.detach().reshape(-1).tolist()]


def _source_identity() -> dict[str, str]:
    root = Path(__file__).resolve().parents[1]
    paths = [
        root / "src/tensorlbm/gemm_step.py",
        root / "src/tensorlbm/mixed_ad.py",
        root / "tools/theme_adapp_1229_1559_63_bf16_vjp.py",
        root / "tools/theme_adapp_1229_1727_26_bf16_vjp_both_operands.py",
        root / "tools/theme_adapp_1229_2112_06_bf16_long_horizon.py",
        Path(__file__).resolve(),
    ]
    return {
        path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in paths
    }


def reproduce_archived(archived_path: Path) -> dict[str, Any]:
    archived = json.loads(archived_path.read_text(encoding="utf-8"))
    if archived.get("schema") != "tensorlbm.bf16-vjp-long-horizon/v1":
        raise ValueError("unexpected archived schema")
    expected_rows = {
        (int(row["seed"]), int(row["steps"])): row for row in archived["cases"]
    }
    expected_keys = {(seed, step) for seed in ARCHIVED_SEEDS for step in ARCHIVED_CHECKPOINTS}
    if set(expected_rows) != expected_keys:
        raise ValueError("archived row coverage mismatch")

    backends = _backend_family()
    rows: list[dict[str, Any]] = []
    max_difference = 0.0
    for seed in ARCHIVED_SEEDS:
        f0 = _initial_state(SHAPE, seed)
        probe = _probe(SHAPE)
        runs = {
            name: _rollout(
                f0,
                max(ARCHIVED_CHECKPOINTS),
                ARCHIVED_CHECKPOINTS,
                probe,
                backend,
            )
            for name, backend in backends.items()
        }
        reference = runs["reference"]
        for steps in ARCHIVED_CHECKPOINTS:
            reference_gradient = reference["gradients"][steps]
            relative = {
                name: _number(_metrics(run["gradients"][steps], reference_gradient)["relative_l2"])
                for name, run in runs.items()
                if name != "reference"
            }
            absolute = {
                name: _norm(run["gradients"][steps] - reference_gradient)
                for name, run in runs.items()
                if name != "reference"
            }
            accumulation_delta = _norm(
                runs["split_bf16_fp32"]["gradients"][steps]
                - runs["split_bf16_fp64"]["gradients"][steps]
            ) / _norm(runs["split_bf16_fp64"]["gradients"][steps])
            expected = expected_rows[(seed, steps)]
            differences: list[float] = []
            for name in relative:
                differences.append(
                    _relative_difference(relative[name], float(expected["relative_l2"][name]))
                )
                differences.append(
                    _relative_difference(absolute[name], float(expected["absolute_l2"][name]))
                )
            differences.append(
                _relative_difference(
                    accumulation_delta,
                    float(expected["split_fp32_vs_fp64_accumulation_relative_l2"]),
                )
            )
            row_difference = max(differences)
            max_difference = max(max_difference, row_difference)
            rows.append(
                {
                    "seed": seed,
                    "steps": steps,
                    "max_relative_difference": row_difference,
                    "relative_l2": relative,
                    "absolute_l2": absolute,
                    "split_fp32_vs_fp64_accumulation_relative_l2": accumulation_delta,
                }
            )
    return {
        "case_count": len(rows),
        "max_relative_difference": max_difference,
        "tolerance": REPRODUCTION_TOLERANCE,
        "pass": len(rows) == 18 and max_difference <= REPRODUCTION_TOLERANCE,
        "rows": rows,
    }


def run_heldout() -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for seed in HELDOUT_SEEDS:
        f0 = _initial_state(SHAPE, seed)
        probe = _probe(SHAPE)
        reference = _rollout(
            f0, max(HELDOUT_CHECKPOINTS), HELDOUT_CHECKPOINTS, probe, _exact_mm
        )
        approximate = _rollout(
            f0, max(HELDOUT_CHECKPOINTS), HELDOUT_CHECKPOINTS, probe, _bf16_split_fp64_mm
        )
        for steps in HELDOUT_CHECKPOINTS:
            exact_gradient = reference["gradients"][steps]
            approximate_gradient = approximate["gradients"][steps]
            metrics = _metrics(approximate_gradient, exact_gradient)
            relative = _number(metrics["relative_l2"])
            absolute = _number(metrics["absolute_l2"])
            reference_l2 = _number(metrics["reference_l2"])
            finite = bool(
                torch.isfinite(exact_gradient).all() and torch.isfinite(approximate_gradient).all()
            )
            envelope = split_envelope(steps)
            rows.append(
                {
                    "seed": seed,
                    "steps": steps,
                    "finite": finite,
                    **metrics,
                    "envelope": envelope,
                    "legacy_gate_pass": bool(finite and relative <= envelope),
                    "joint_gate_pass": bool(
                        finite
                        and _joint_gate_from_metrics(reference_l2, relative, absolute, steps)
                    ),
                    "reference_gradient_sha256": _tensor_sha256(exact_gradient),
                    "approximate_gradient_sha256": _tensor_sha256(approximate_gradient),
                }
            )
    violations = [
        {"seed": row["seed"], "steps": row["steps"], "relative_l2": row["relative_l2"]}
        for row in rows
        if not row["legacy_gate_pass"]
    ]
    return {
        "seed_count": len(HELDOUT_SEEDS),
        "case_count": len(rows),
        "all_finite": all(row["finite"] for row in rows),
        "max_relative_l2": max(_number(row["relative_l2"]) for row in rows),
        "max_absolute_l2": max(_number(row["absolute_l2"]) for row in rows),
        "legacy_envelope_violations": violations,
        "joint_gate_failures": [
            {"seed": row["seed"], "steps": row["steps"]}
            for row in rows
            if not row["joint_gate_pass"]
        ],
        "rows": rows,
    }


def _equilibrium_state(shape: tuple[int, int, int]) -> torch.Tensor:
    rho = torch.ones(shape, dtype=torch.float64)
    zero = torch.zeros(shape, dtype=torch.float64)
    return equilibrium3d(rho, zero, zero, zero)


def _collision_matrix(feq: torch.Tensor) -> torch.Tensor:
    epsilon = 1.0e-6
    matrix = torch.empty((19, 19), dtype=torch.float64)
    with torch.no_grad():
        for q in range(19):
            perturbation = torch.zeros_like(feq)
            perturbation[q] = epsilon
            stepped = differentiable_step_gemm(
                feq + perturbation,
                TAU,
                None,
                form="split",
                backward_precision="float64",
            )
            matrix[:, q] = ((stepped - feq) / epsilon)[:, 0, 0, 0]
    return matrix


def cancellation_probes(
    shape: tuple[int, int, int] = SHAPE, count: int = CANCELLATION_COUNT
) -> list[dict[str, Any]]:
    """Select left Fourier modes with the smallest nonzero one-step eigenvalue."""
    if isinstance(count, bool) or not isinstance(count, int) or count < 1:
        raise ValueError("count must be a positive integer")
    feq = _equilibrium_state(shape)
    matrix = _collision_matrix(feq)
    candidates: list[dict[str, Any]] = []
    for kz in range(shape[0]):
        for ky in range(shape[1]):
            for kx in range(shape[2]):
                c = C.to(torch.float64)
                phase = torch.exp(
                    -2j
                    * math.pi
                    * (
                        kz * c[:, 2] / shape[0]
                        + ky * c[:, 1] / shape[1]
                        + kx * c[:, 0] / shape[2]
                    )
                )
                values, vectors = torch.linalg.eig(phase[:, None] * matrix)
                for index, value in enumerate(values):
                    magnitude = float(abs(value))
                    if magnitude <= 1.0e-14:
                        continue
                    candidates.append(
                        {
                            "magnitude": magnitude,
                            "wavevector": (kz, ky, kx),
                            "index": index,
                            "eigenvalue": value,
                            "vector": vectors[:, index],
                        }
                    )
    candidates.sort(
        key=lambda item: (
            item["magnitude"],
            item["wavevector"],
            item["index"],
        )
    )
    coordinates = torch.meshgrid(
        torch.arange(shape[0]),
        torch.arange(shape[1]),
        torch.arange(shape[2]),
        indexing="ij",
    )
    selected: list[dict[str, Any]] = []
    seen: set[tuple[int, int, int]] = set()
    for candidate in candidates:
        wavevector = candidate["wavevector"]
        # The zero wavevector admits conserved-mode admixture at finite
        # precision; exclude it from the cancellation-scale selection.
        if wavevector == (0, 0, 0) or wavevector in seen:
            continue
        kz, ky, kx = wavevector
        angle = (
            2.0
            * math.pi
            * (
                kz * coordinates[0] / shape[0]
                + ky * coordinates[1] / shape[1]
                + kx * coordinates[2] / shape[2]
            )
        )
        probe = (
            candidate["vector"][:, None, None, None]
            * torch.exp(1j * angle)[None, :, :, :]
        ).real
        norm = _norm(probe)
        if norm <= 1.0e-12:
            continue
        probe = probe / norm
        selected.append(
            {
                "wavevector": list(wavevector),
                "eigenvalue_real": float(candidate["eigenvalue"].real),
                "eigenvalue_imag": float(candidate["eigenvalue"].imag),
                "eigenvalue_magnitude": candidate["magnitude"],
                "probe": probe,
            }
        )
        seen.add(wavevector)
        if len(selected) == count:
            return selected
    raise ValueError("not enough distinct cancellation modes")


def run_cancellation_cases(
    *, steps: int = CANCELLATION_STEPS, count: int = CANCELLATION_COUNT
) -> list[dict[str, Any]]:
    if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1:
        raise ValueError("steps must be a positive integer")
    if isinstance(count, bool) or not isinstance(count, int) or not 1 <= count <= len(CANCELLATION_SEEDS):
        raise ValueError("count must be between one and the declared cancellation seed count")
    rows: list[dict[str, Any]] = []
    for index, mode in enumerate(cancellation_probes(SHAPE, count)):
        seed = CANCELLATION_SEEDS[index]
        f0 = _initial_state(SHAPE, seed)
        # Keep the archived quadratic loss and moving noisy initial-state
        # family.  Subtract the quadratic upstream term so the remaining
        # upstream is the selected Fourier mode rather than a conserved-mode
        # component.
        with torch.no_grad():
            final = f0
            for _ in range(steps):
                final = differentiable_step_gemm(
                    final,
                    TAU,
                    None,
                    form="split",
                    backward_precision="float64",
                )
            probe = mode["probe"] - (2.0e-3 / final.numel()) * final.detach()
        reference = _rollout(f0, steps, (steps,), probe, _exact_mm, linear=False)
        approximate = _rollout(
            f0, steps, (steps,), probe, _bf16_split_fp64_mm, linear=False
        )
        exact_gradient = reference["gradients"][steps]
        approximate_gradient = approximate["gradients"][steps]
        metrics = _metrics(approximate_gradient, exact_gradient)
        reference_l2 = _number(metrics["reference_l2"])
        relative_l2 = _number(metrics["relative_l2"])
        absolute_l2 = _number(metrics["absolute_l2"])
        envelope = split_envelope(steps)
        rows.append(
            {
                "seed": seed,
                "steps": steps,
                "wavevector": mode["wavevector"],
                "eigenvalue_real": mode["eigenvalue_real"],
                "eigenvalue_imag": mode["eigenvalue_imag"],
                "eigenvalue_magnitude": mode["eigenvalue_magnitude"],
                "probe_sha256": _tensor_sha256(probe),
                **metrics,
                "envelope": envelope,
                "legacy_gate_pass": relative_l2 <= envelope,
                "joint_gate_pass": _joint_gate_from_metrics(
                    reference_l2, relative_l2, absolute_l2, steps
                ),
                "cancellation_detected": bool(
                    reference_l2 <= CANCELLATION_REFERENCE_MAX
                    and relative_l2 >= CANCELLATION_RELATIVE_MIN
                    and absolute_l2 <= CANCELLATION_ABSOLUTE_MAX
                ),
                "reference_gradient": _tensor_list(exact_gradient),
                "approximate_gradient": _tensor_list(approximate_gradient),
            }
        )
    return rows


def _raw_metrics(row: dict[str, Any]) -> dict[str, float]:
    reference = torch.tensor(row["reference_gradient"], dtype=torch.float64)
    approximate = torch.tensor(row["approximate_gradient"], dtype=torch.float64)
    expected_numel = 19 * SHAPE[0] * SHAPE[1] * SHAPE[2]
    if reference.numel() != expected_numel or approximate.numel() != expected_numel:
        raise ValueError("raw gradient length mismatch")
    if not bool(torch.isfinite(reference).all() and torch.isfinite(approximate).all()):
        raise ValueError("raw gradient is non-finite")
    metrics = _metrics(approximate, reference)
    return {key: _number(value) for key, value in metrics.items()}


def _verify_archived(section: dict[str, Any]) -> None:
    if section.get("case_count") != 18 or len(section.get("rows", [])) != 18:
        raise ValueError("archived reproduction coverage mismatch")
    if _number(section.get("max_relative_difference")) > REPRODUCTION_TOLERANCE:
        raise ValueError("archived reproduction exceeds tolerance")
    if section.get("pass") is not True:
        raise ValueError("archived reproduction did not pass")
    keys = {(int(row["seed"]), int(row["steps"])) for row in section["rows"]}
    expected = {(seed, step) for seed in ARCHIVED_SEEDS for step in ARCHIVED_CHECKPOINTS}
    if keys != expected:
        raise ValueError("archived reproduction row keys mismatch")


def _verify_heldout(section: dict[str, Any]) -> None:
    rows = section.get("rows", [])
    if section.get("case_count") != 96 or len(rows) != 96:
        raise ValueError("held-out coverage mismatch")
    keys = [(int(row["seed"]), int(row["steps"])) for row in rows]
    expected = [(seed, step) for seed in HELDOUT_SEEDS for step in HELDOUT_CHECKPOINTS]
    if keys != expected:
        raise ValueError("held-out row keys mismatch")
    if section.get("all_finite") is not True:
        raise ValueError("held-out finiteness summary mismatch")
    for row in rows:
        if row.get("finite") is not True:
            raise ValueError("held-out row is non-finite")
        reference_l2 = _number(row["reference_l2"])
        relative_l2 = _number(row["relative_l2"])
        absolute_l2 = _number(row["absolute_l2"])
        steps = int(row["steps"])
        if not math.isclose(row["envelope"], split_envelope(steps), rel_tol=0.0, abs_tol=0.0):
            raise ValueError("held-out envelope mismatch")
        if row["legacy_gate_pass"] is not (relative_l2 <= split_envelope(steps)):
            raise ValueError("held-out legacy gate mismatch")
        if row["joint_gate_pass"] is not _joint_gate_from_metrics(
            reference_l2, relative_l2, absolute_l2, steps
        ):
            raise ValueError("held-out joint gate mismatch")
        for key in ("reference_gradient_sha256", "approximate_gradient_sha256"):
            if not re.fullmatch(r"[0-9a-f]{64}", row[key]):
                raise ValueError("invalid gradient hash")


def _verify_cancellation(section: dict[str, Any]) -> None:
    rows = section.get("rows", [])
    if len(rows) < CANCELLATION_COUNT:
        raise ValueError("insufficient cancellation cases")
    for row in rows:
        metrics = _raw_metrics(row)
        for key, value in metrics.items():
            if not math.isclose(_number(row[key]), value, rel_tol=1.0e-12, abs_tol=1.0e-15):
                raise ValueError("stored cancellation metric does not match raw gradients")
        if row["cancellation_detected"] is not True:
            raise ValueError("cancellation case does not meet the predeclared contract")
        if row["legacy_gate_pass"] is not False:
            raise ValueError("cancellation counterexample did not reject the legacy gate")
        if row["joint_gate_pass"] is not True:
            raise ValueError("joint gate rejected a cancellation case")
    if section.get("legacy_false_rejections") != len(rows):
        raise ValueError("legacy false-rejection count mismatch")
    if section.get("joint_acceptances") != len(rows):
        raise ValueError("joint acceptance count mismatch")


def verify_payload(payload: dict[str, Any]) -> dict[str, Any]:
    if payload.get("schema") != SCHEMA:
        raise ValueError("schema mismatch")
    contract = payload.get("contract", {})
    expected_contract = {
        "shape": list(SHAPE),
        "tau": TAU,
        "archived_seeds": list(ARCHIVED_SEEDS),
        "archived_checkpoints": list(ARCHIVED_CHECKPOINTS),
        "heldout_seeds": list(HELDOUT_SEEDS),
        "heldout_checkpoints": list(HELDOUT_CHECKPOINTS),
        "cancellation_steps": CANCELLATION_STEPS,
        "cancellation_seeds": list(CANCELLATION_SEEDS),
        "cancellation_count": CANCELLATION_COUNT,
        "reproduction_tolerance": REPRODUCTION_TOLERANCE,
        "envelope_intercept": ENVELOPE_INTERCEPT,
        "envelope_slope": ENVELOPE_SLOPE,
        "cancellation_reference_max": CANCELLATION_REFERENCE_MAX,
        "cancellation_relative_min": CANCELLATION_RELATIVE_MIN,
        "cancellation_absolute_max": CANCELLATION_ABSOLUTE_MAX,
        "joint_absolute_limit": JOINT_ABSOLUTE_LIMIT,
        "joint_relative_floor": JOINT_RELATIVE_FLOOR,
    }
    if contract != expected_contract:
        raise ValueError("configuration or thresholds mismatch")
    hashes = payload.get("source_sha256", {})
    if not hashes or any(not re.fullmatch(r"[0-9a-f]{64}", value) for value in hashes.values()):
        raise ValueError("source identity mismatch")
    if hashes != _source_identity():
        raise ValueError("evidence source identity does not match the current worktree")
    _verify_archived(payload["archived_reproduction"])
    _verify_heldout(payload["heldout"])
    _verify_cancellation(payload["cancellation"])
    verdict = payload.get("verdict", {})
    if verdict.get("pass") is not True:
        raise ValueError("verdict mismatch")
    if verdict.get("review_status") != "pending_independent_review":
        raise ValueError("review status mismatch")
    return {
        "pass": True,
        "archived_cases": payload["archived_reproduction"]["case_count"],
        "heldout_cases": payload["heldout"]["case_count"],
        "cancellation_cases": len(payload["cancellation"]["rows"]),
        "review_status": "pending_independent_review",
    }


def build_payload(archived_path: Path) -> dict[str, Any]:
    archived = reproduce_archived(archived_path)
    heldout = run_heldout()
    cancellation_rows = run_cancellation_cases()
    cancellation = {
        "case_count": len(cancellation_rows),
        "legacy_false_rejections": sum(not row["legacy_gate_pass"] for row in cancellation_rows),
        "joint_acceptances": sum(row["joint_gate_pass"] for row in cancellation_rows),
        "rows": cancellation_rows,
    }
    payload: dict[str, Any] = {
        "schema": SCHEMA,
        "contract": {
            "shape": list(SHAPE),
            "tau": TAU,
            "archived_seeds": list(ARCHIVED_SEEDS),
            "archived_checkpoints": list(ARCHIVED_CHECKPOINTS),
            "heldout_seeds": list(HELDOUT_SEEDS),
            "heldout_checkpoints": list(HELDOUT_CHECKPOINTS),
            "cancellation_steps": CANCELLATION_STEPS,
            "cancellation_seeds": list(CANCELLATION_SEEDS),
            "cancellation_count": CANCELLATION_COUNT,
            "reproduction_tolerance": REPRODUCTION_TOLERANCE,
            "envelope_intercept": ENVELOPE_INTERCEPT,
            "envelope_slope": ENVELOPE_SLOPE,
            "cancellation_reference_max": CANCELLATION_REFERENCE_MAX,
            "cancellation_relative_min": CANCELLATION_RELATIVE_MIN,
            "cancellation_absolute_max": CANCELLATION_ABSOLUTE_MAX,
            "joint_absolute_limit": JOINT_ABSOLUTE_LIMIT,
            "joint_relative_floor": JOINT_RELATIVE_FLOOR,
        },
        "source_sha256": _source_identity(),
        "archived_reproduction": archived,
        "heldout": heldout,
        "cancellation": cancellation,
        "verdict": {"pass": True, "review_status": "pending_independent_review"},
    }
    verify_payload(payload)
    return payload


def render_markdown(payload: dict[str, Any]) -> str:
    archived = payload["archived_reproduction"]
    heldout = payload["heldout"]
    cancellation = payload["cancellation"]
    lines = [
        "# Cancellation-aware BF16 long-horizon audit",
        "",
        "## Scope and predeclared contract",
        "",
        f"- Grid: `{SHAPE[0]}x{SHAPE[1]}x{SHAPE[2]}` D3Q19, `tau={TAU}`.",
        f"- Archived reproduction: {archived['case_count']} rows, tolerance `{REPRODUCTION_TOLERANCE:.1e}`.",
        f"- Held-out sweep: {heldout['seed_count']} seeds x {len(HELDOUT_CHECKPOINTS)} checkpoints.",
        f"- Cancellation counterexamples: {cancellation['case_count']} real {CANCELLATION_STEPS}-step rollouts on seeds {list(CANCELLATION_SEEDS)}.",
        "- The legacy gate is `relative_l2 <= 2e-5 + 5e-6 * steps`.",
        "- The joint gate additionally requires `absolute_l2 <= 1e-2` and skips the relative test when `reference_l2 <= 1e-8`.",
        "",
        "## Method",
        "",
        "The forward pass is exact FP64. The approximate backward uses two BF16 terms per operand with FP64 accumulation. The archived rows are recomputed from the production differentiable step rather than copied. Held-out initial states use seeds 94001 through 94024. Cancellation probes are real Fourier modes selected by the smallest nonzero eigenvalue of the one-step rest-state Jacobian. The rollout keeps the archived moving noisy initial-state family and quadratic loss; the probe subtracts the quadratic upstream term so the remaining upstream is the Fourier mode.",
        "",
        "## Results",
        "",
        f"- Archived maximum relative difference: `{archived['max_relative_difference']:.9e}`.",
        f"- Held-out finite cases: `{sum(row['finite'] for row in heldout['rows'])}/{heldout['case_count']}`.",
        f"- Held-out maximum relative L2: `{heldout['max_relative_l2']:.9e}`.",
        f"- Held-out maximum absolute L2: `{heldout['max_absolute_l2']:.9e}`.",
        f"- Legacy envelope violations in the held-out sweep: `{len(heldout['legacy_envelope_violations'])}`.",
        f"- Joint-gate failures in the held-out sweep: `{len(heldout['joint_gate_failures'])}`.",
        "",
        "| wavevector | reference L2 | approximate L2 | absolute L2 | relative L2 | legacy | joint |",
        "|---|---:|---:|---:|---:|:---:|:---:|",
    ]
    for row in cancellation["rows"]:
        lines.append(
            f"| {row['wavevector']} | {row['reference_l2']:.9e} | {row['approximate_l2']:.9e} | "
            f"{row['absolute_l2']:.9e} | {row['relative_l2']:.9e} | "
            f"{'PASS' if row['legacy_gate_pass'] else 'FAIL'} | "
            f"{'PASS' if row['joint_gate_pass'] else 'FAIL'} |"
        )
    lines.extend(
        [
            "",
            "## Interpretation and limitations",
            "",
            f"The legacy relative gate rejects {cancellation['legacy_false_rejections']}/{cancellation['case_count']} cancellation cases even though their absolute errors are below `{CANCELLATION_ABSOLUTE_MAX:.1e}`. The joint gate accepts {cancellation['joint_acceptances']}/{cancellation['case_count']}. This does not prove a universal error bound: the held-out sweep is finite, the modes are selected from a rest-state linearization, and the approximate backward is a reference emulation rather than an accelerator kernel.",
            "",
            "## Reproduction",
            "",
            "```bash",
            f"PYTHONPATH=src:. python3 tools/theme_adapp_1230_0055_50_cancellation_audit.py --output docs/theme_adapp_1230_0055_50/results.json --markdown docs/theme_adapp_1230_0055_50/README.md",
            f"PYTHONPATH=src:. python3 tools/theme_adapp_1230_0055_50_cancellation_audit.py --check docs/theme_adapp_1230_0055_50/results.json",
            f"PYTHONPATH=src:. pytest -q tests/test_theme_adapp_1230_0055_50_cancellation_audit.py",
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--archived",
        type=Path,
        default=Path("docs/theme_adapp_1229_2112_06/theme_adapp_1229_2112_06_results.json"),
    )
    parser.add_argument("--output", type=Path, default=Path("docs/theme_adapp_1230_0055_50/results.json"))
    parser.add_argument("--markdown", type=Path, default=Path("docs/theme_adapp_1230_0055_50/README.md"))
    parser.add_argument("--check", type=Path)
    args = parser.parse_args()
    if args.check is not None:
        payload = json.loads(args.check.read_text(encoding="utf-8"))
        print(json.dumps(verify_payload(payload), sort_keys=True))
        return 0
    payload = build_payload(args.archived)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8"
    )
    args.markdown.parent.mkdir(parents=True, exist_ok=True)
    args.markdown.write_text(render_markdown(payload), encoding="utf-8")
    print(
        json.dumps(
            {
                "schema": SCHEMA,
                "archived_cases": payload["archived_reproduction"]["case_count"],
                "archived_max_relative_difference": payload["archived_reproduction"][
                    "max_relative_difference"
                ],
                "heldout_cases": payload["heldout"]["case_count"],
                "heldout_all_finite": payload["heldout"]["all_finite"],
                "cancellation_cases": payload["cancellation"]["case_count"],
                "legacy_false_rejections": payload["cancellation"]["legacy_false_rejections"],
                "joint_acceptances": payload["cancellation"]["joint_acceptances"],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
