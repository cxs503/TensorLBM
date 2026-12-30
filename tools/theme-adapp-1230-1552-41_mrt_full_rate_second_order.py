"""Second-order AD gate for every independent D3Q19 MRT relaxation rate.

The pre-fix GEMM kernel placed ``s_pi``, the conserved rates, and ``s_nu`` in
the wrong moment slots.  Existing first-order audits cover that defect, while
the older second-order gate only perturbs ``s_e`` and ``s_eps``.  This gate
closes the remaining debt for ``s_q``, ``s_pi``, ``tau`` (hence ``s_nu``), and
a mixed ``tau``/``s_q`` direction on periodic, soft-geometry, and boundary
closures.  It compares double backward with both the eager chain and central
differences of first-order gradients, and keeps the legacy ordering as a
non-vacuous negative control.
"""

from __future__ import annotations

import argparse
import functools
import hashlib
import json
import math
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tensorlbm.autograd_path import (  # noqa: E402
    InletSpec,
    OutletSpec,
    WallSpec,
    differentiable_step,
)
from tensorlbm.gemm_step import differentiable_step_gemm  # noqa: E402
from tensorlbm.solver3d import collide_mrt3d_fused  # noqa: E402
from tensorlbm.soft_geometry import SoftGeometry  # noqa: E402
from tools.theme_adapp_1230_1443_33_mrt_rate_order_audit import (  # noqa: E402
    _legacy_collide_mrt_gemm,
)

SCHEMA = "tensorlbm.ad.mrt_full_rate_second_order/v1"
TASK_KEY = "theme-adapp-1230-1552-41"
SEED = 155241
DTYPE = torch.float64
SHAPE = (4, 5, 6)
STEPS = 2
FD_H = 1.0e-5
D2_H = 1.0e-3
THRESHOLDS = {
    "forward_relative_error": 1.0e-12,
    "gradient_relative_error": 1.0e-9,
    "hvp_eager_relative_error": 1.0e-9,
    "hvp_fd_relative_error": 1.0e-6,
    "scalar_second_relative_error": 1.0e-4,
}
SCOPES = ("periodic", "soft-geometry", "boundaries")
DIRECTIONS = ("s_q", "s_pi", "tau", "tau+s_q")
BASE_RATES = {
    "tau": 0.8,
    "s_e": 1.19,
    "s_eps": 1.4,
    "s_q": 1.2,
    "s_pi": 1.7,
}


@dataclass(frozen=True)
class Scope:
    name: str
    steps: int = STEPS
    solid: str = "none"
    closures: bool = False

    @property
    def extra_parameters(self) -> tuple[str, ...]:
        if self.solid == "geometry":
            return ("geometry",)
        if self.closures:
            return ("inlet",)
        return ()


SCOPE_SPECS = (
    Scope("periodic"),
    Scope("soft-geometry", solid="geometry"),
    Scope("boundaries", closures=True),
)


@dataclass(frozen=True)
class ProblemData:
    state: torch.Tensor
    probe: torch.Tensor
    radius: float


@functools.lru_cache(maxsize=4)
def _problem_data() -> ProblemData:
    # Python's Mersenne Twister gives identical raw floats across supported
    # Python versions, unlike backend-specific normal-distribution kernels.
    # This keeps the archived input identities portable without weakening the
    # checker's hash comparison.
    generator = random.Random(SEED)
    count = 19 * math.prod(SHAPE)
    perturbation = torch.tensor(
        [generator.uniform(-0.5, 0.5) for _ in range(count)], dtype=DTYPE
    ).reshape(19, *SHAPE)
    state = 1.0 / 19.0 + 1.0e-3 * perturbation
    probe = torch.tensor(
        [generator.uniform(-1.0, 1.0) for _ in range(count)], dtype=DTYPE
    ).reshape(19, *SHAPE)
    return ProblemData(state=state, probe=probe, radius=0.22 * min(SHAPE))


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _tensor_sha256(tensor: torch.Tensor) -> str:
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def _parameter_names(scope: Scope) -> tuple[str, ...]:
    return ("tau", "s_e", "s_eps", "s_q", "s_pi", "state", *scope.extra_parameters)


def _make_leaves(
    scope: Scope, deltas: dict[str, torch.Tensor] | None = None
) -> tuple[dict[str, torch.Tensor], list[torch.Tensor]]:
    data = _problem_data()
    deltas = {} if deltas is None else deltas
    leaves: dict[str, torch.Tensor] = {}
    for name in _parameter_names(scope):
        if name == "state":
            base = data.state
        elif name == "geometry":
            base = torch.tensor(data.radius, dtype=DTYPE)
        elif name == "inlet":
            base = torch.tensor(0.03, dtype=DTYPE)
        else:
            base = torch.tensor(BASE_RATES[name], dtype=DTYPE)
        value = base + deltas.get(name, 0.0)
        leaves[name] = value.detach().clone().requires_grad_(True)
    return leaves, [leaves[name] for name in _parameter_names(scope)]


def _direction(scope: Scope, name: str) -> dict[str, torch.Tensor]:
    if name not in DIRECTIONS:
        raise ValueError(f"unknown direction {name!r}")
    components = name.split("+")
    scale = 1.0 / math.sqrt(len(components))
    return {
        parameter: torch.tensor(
            scale if parameter in components else 0.0, dtype=DTYPE
        )
        for parameter in _parameter_names(scope)
    }


def _run_chain(
    scope: Scope, chain: str, leaves: dict[str, torch.Tensor]
) -> torch.Tensor:
    rates = {name: leaves[name] for name in ("s_e", "s_eps", "s_q", "s_pi")}
    if chain == "gemm":
        step = differentiable_step_gemm
        kwargs: dict[str, Any] = {
            "collision": "mrt",
            "collision_rates": rates,
            "form": "split",
        }
    elif chain in {"eager", "legacy"}:
        step = differentiable_step
        if chain == "eager":
            def collide(f, tau):
                return collide_mrt3d_fused(f, tau, **rates)
        else:
            def collide(f, tau):
                return _legacy_collide_mrt_gemm(f, tau, **rates)
        kwargs = {"collide": collide}
    else:
        raise ValueError(f"unknown chain {chain!r}")

    if scope.solid == "geometry":
        center = tuple((n - 1.0) / 2.0 for n in SHAPE)
        kwargs["soft"] = SoftGeometry(
            center=center,
            size=(leaves["geometry"],),
            epsilon=0.5,
        )
    if scope.closures:
        kwargs["inlet"] = InletSpec(ux=leaves["inlet"], method="equilibrium")
        kwargs["outlet"] = OutletSpec(method="convective")
        kwargs["walls"] = WallSpec(method="free-slip")

    state = leaves["state"]
    outlet_prev = None
    for _ in range(scope.steps):
        state, probe = step(
            state,
            leaves["tau"],
            return_probe=True,
            outlet_prev=outlet_prev,
            **kwargs,
        )
        if scope.closures:
            outlet_prev = probe[..., -1:]
    return state


def _derivatives(
    scope: Scope,
    chain: str,
    deltas: dict[str, torch.Tensor] | None = None,
    *,
    create_graph: bool = False,
    need_grad: bool = True,
) -> dict[str, Any]:
    leaves, ordered = _make_leaves(scope, deltas)
    output = _run_chain(scope, chain, leaves)
    probe = _problem_data().probe
    loss = (probe * output).sum() / output.numel()
    grads = None
    if need_grad:
        raw = torch.autograd.grad(
            loss, ordered, create_graph=create_graph, allow_unused=True
        )
        grads = [
            torch.zeros_like(leaf) if block is None else block
            for leaf, block in zip(ordered, raw, strict=True)
        ]
    return {
        "loss": loss,
        "output": output,
        "leaves": leaves,
        "ordered": ordered,
        "grads": grads,
    }


def _norm(blocks: Iterable[torch.Tensor]) -> float:
    return math.sqrt(sum(float(block.detach().pow(2).sum()) for block in blocks))


def _relative_l2_record(
    left: Iterable[torch.Tensor], right: Iterable[torch.Tensor]
) -> dict[str, float]:
    left = list(left)
    right = list(right)
    diff = _norm(a - b for a, b in zip(left, right, strict=True))
    scale = max(_norm(left), _norm(right), 1.0e-300)
    return {"difference_l2": diff, "scale_l2": scale, "relative_error": diff / scale}


def _ratio(record: dict[str, float]) -> float:
    return record["difference_l2"] / record["scale_l2"]


def _hvp(scope: Scope, chain: str, direction: dict[str, torch.Tensor]) -> dict[str, Any]:
    base = _derivatives(scope, chain, create_graph=True)
    ordered = base["ordered"]
    directional_gradient = sum(
        (grad * direction[name]).sum()
        for name, grad in zip(_parameter_names(scope), base["grads"], strict=True)
    )
    raw = torch.autograd.grad(directional_gradient, ordered, allow_unused=True)
    hvp = [
        torch.zeros_like(leaf) if block is None else block
        for leaf, block in zip(ordered, raw, strict=True)
    ]
    base["hvp"] = hvp
    return base


def _fd_hvp(
    scope: Scope, direction: dict[str, torch.Tensor]
) -> list[torch.Tensor]:
    plus = _derivatives(
        scope, "gemm", {name: FD_H * value for name, value in direction.items()}
    )["grads"]
    minus = _derivatives(
        scope, "gemm", {name: -FD_H * value for name, value in direction.items()}
    )["grads"]
    return [
        (a - b) / (2.0 * FD_H)
        for a, b in zip(plus, minus, strict=True)
    ]


def _scalar_second(
    scope: Scope, direction: dict[str, torch.Tensor], loss0: torch.Tensor
) -> dict[str, float]:
    def shifted(multiplier: float) -> torch.Tensor:
        deltas = {name: multiplier * value for name, value in direction.items()}
        return _derivatives(scope, "gemm", deltas, need_grad=False)["loss"]

    plus = shifted(D2_H)
    minus = shifted(-D2_H)
    half = D2_H / 2.0
    plus_half = shifted(half)
    minus_half = shifted(-half)
    d2_h = (plus - 2.0 * loss0 + minus) / (D2_H * D2_H)
    d2_half = (plus_half - 2.0 * loss0 + minus_half) / (half * half)
    richardson = (4.0 * d2_half - d2_h) / 3.0
    return {
        "d2_h": float(d2_h.detach()),
        "d2_half": float(d2_half.detach()),
        "d2_richardson": float(richardson.detach()),
    }


def _evaluate(scope: Scope, direction_name: str) -> dict[str, Any]:
    direction = _direction(scope, direction_name)
    fixed = _hvp(scope, "gemm", direction)
    eager = _hvp(scope, "eager", direction)
    legacy = _hvp(scope, "legacy", direction)
    fd_hvp = _fd_hvp(scope, direction)
    scalar = _scalar_second(scope, direction, fixed["loss"])

    forward = _relative_l2_record([fixed["output"]], [eager["output"]])
    gradient = _relative_l2_record(fixed["grads"], eager["grads"])
    hvp_eager = _relative_l2_record(fixed["hvp"], eager["hvp"])
    hvp_fd = _relative_l2_record(fixed["hvp"], fd_hvp)
    v_dot_hv = sum(
        float((direction[name] * block).sum().detach())
        for name, block in zip(_parameter_names(scope), fixed["hvp"], strict=True)
    )
    scalar_scale = max(
        abs(v_dot_hv), abs(scalar["d2_richardson"]), 1.0e-300
    )
    scalar_record = {
        "difference_l2": abs(v_dot_hv - scalar["d2_richardson"]),
        "scale_l2": scalar_scale,
        "relative_error": abs(v_dot_hv - scalar["d2_richardson"]) / scalar_scale,
    }

    legacy_forward = _relative_l2_record([legacy["output"]], [eager["output"]])
    legacy_gradient = _relative_l2_record(legacy["grads"], eager["grads"])
    legacy_hvp_eager = _relative_l2_record(legacy["hvp"], eager["hvp"])
    legacy_hvp_fd = _relative_l2_record(legacy["hvp"], fd_hvp)

    metrics = {
        "forward_relative_error": _ratio(forward),
        "gradient_relative_error": _ratio(gradient),
        "hvp_eager_relative_error": _ratio(hvp_eager),
        "hvp_fd_relative_error": _ratio(hvp_fd),
        "scalar_second_relative_error": _ratio(scalar_record),
    }
    legacy_metrics = {
        "forward_relative_error": _ratio(legacy_forward),
        "gradient_relative_error": _ratio(legacy_gradient),
        "hvp_eager_relative_error": _ratio(legacy_hvp_eager),
        "hvp_fd_relative_error": _ratio(legacy_hvp_fd),
    }
    finite = all(math.isfinite(value) for value in metrics.values()) and all(
        math.isfinite(value) for value in legacy_metrics.values()
    )
    passed = bool(
        finite
        and metrics["forward_relative_error"] <= THRESHOLDS["forward_relative_error"]
        and metrics["gradient_relative_error"] <= THRESHOLDS["gradient_relative_error"]
        and metrics["hvp_eager_relative_error"] <= THRESHOLDS["hvp_eager_relative_error"]
        and metrics["hvp_fd_relative_error"] <= THRESHOLDS["hvp_fd_relative_error"]
        and metrics["scalar_second_relative_error"]
        <= THRESHOLDS["scalar_second_relative_error"]
    )
    legacy_detected = bool(
        legacy_metrics["forward_relative_error"] > THRESHOLDS["forward_relative_error"]
        or legacy_metrics["gradient_relative_error"] > THRESHOLDS["gradient_relative_error"]
        or legacy_metrics["hvp_eager_relative_error"]
        > THRESHOLDS["hvp_eager_relative_error"]
        or legacy_metrics["hvp_fd_relative_error"] > THRESHOLDS["hvp_fd_relative_error"]
    )
    return {
        "scope": scope.name,
        "direction": direction_name,
        "steps": scope.steps,
        "solid": scope.solid,
        "closures": scope.closures,
        "parameter_values": {
            name: float(leaves_value.detach())
            for name, leaves_value in fixed["leaves"].items()
            if name != "state"
        },
        "loss": float(fixed["loss"].detach()),
        "eager_loss": float(eager["loss"].detach()),
        "legacy_loss": float(legacy["loss"].detach()),
        "v_dot_hv": v_dot_hv,
        "scalar_second": scalar,
        "raw": {
            "forward": forward,
            "gradient": gradient,
            "hvp_eager": hvp_eager,
            "hvp_fd": hvp_fd,
            "scalar_second": scalar_record,
            "legacy_forward": legacy_forward,
            "legacy_gradient": legacy_gradient,
            "legacy_hvp_eager": legacy_hvp_eager,
            "legacy_hvp_fd": legacy_hvp_fd,
        },
        "metrics": metrics,
        "legacy_metrics": legacy_metrics,
        "finite": finite,
        "pass": passed,
        "legacy_detected": legacy_detected,
        "fixed_output_sha256": _tensor_sha256(fixed["output"]),
        "eager_output_sha256": _tensor_sha256(eager["output"]),
        "legacy_output_sha256": _tensor_sha256(legacy["output"]),
    }


def _summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "case_count": len(rows),
        "passed": sum(bool(row["pass"]) for row in rows),
        "failed": sum(not bool(row["pass"]) for row in rows),
        "legacy_detected": sum(bool(row["legacy_detected"]) for row in rows),
        "max_forward_relative_error": max(
            row["metrics"]["forward_relative_error"] for row in rows
        ),
        "max_gradient_relative_error": max(
            row["metrics"]["gradient_relative_error"] for row in rows
        ),
        "max_hvp_eager_relative_error": max(
            row["metrics"]["hvp_eager_relative_error"] for row in rows
        ),
        "max_hvp_fd_relative_error": max(
            row["metrics"]["hvp_fd_relative_error"] for row in rows
        ),
        "max_scalar_second_relative_error": max(
            row["metrics"]["scalar_second_relative_error"] for row in rows
        ),
        "all_passed": all(bool(row["pass"]) for row in rows),
        "negative_control_passed": sum(bool(row["legacy_detected"]) for row in rows)
        >= 8,
    }


def run_all() -> dict[str, Any]:
    torch.set_num_threads(1)
    rows = [_evaluate(scope, direction) for scope in SCOPE_SPECS for direction in DIRECTIONS]
    summary = _summary(rows)
    data = _problem_data()
    source_paths = (
        ROOT / "src" / "tensorlbm" / "autograd_path.py",
        ROOT / "src" / "tensorlbm" / "gemm_step.py",
        ROOT / "src" / "tensorlbm" / "gemm_collision.py",
        ROOT / "src" / "tensorlbm" / "solver3d.py",
        ROOT / "src" / "tensorlbm" / "soft_geometry.py",
        ROOT / "tools" / "theme_adapp_1230_1443_33_mrt_rate_order_audit.py",
    )
    return {
        "schema": SCHEMA,
        "task_key": TASK_KEY,
        "provenance": {
            "harness_sha256": _sha256(Path(__file__)),
            "device": "cpu",
            "dtype": "float64",
            "torch_version": torch.__version__,
            "input_state_sha256": _tensor_sha256(data.state),
            "probe_sha256": _tensor_sha256(data.probe),
            "source_sha256": {path.name: _sha256(path) for path in source_paths},
        },
        "config": {
            "shape_nzyx": list(SHAPE),
            "steps": STEPS,
            "seed": SEED,
            "fd_h": FD_H,
            "d2_h": D2_H,
            "scopes": list(SCOPES),
            "directions": list(DIRECTIONS),
            "base_rates": BASE_RATES,
        },
        "thresholds": THRESHOLDS,
        "rows": rows,
        "summary": summary,
        "verdict": {
            "pass": bool(summary["all_passed"] and summary["negative_control_passed"]),
            "review_status": "pending_independent_review",
            "interpretation": (
                "Numerical second-order consistency for the declared small synthetic "
                "cases only; not an engineering acceptance or physical-flow validation."
            ),
        },
    }


def _require_number(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a real number")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{label} must be finite")
    return number


def _require_sha256(value: Any, label: str) -> str:
    if not isinstance(value, str) or len(value) != 64:
        raise ValueError(f"{label} must be a SHA-256 hex string")
    try:
        int(value, 16)
    except ValueError as exc:
        raise ValueError(f"{label} must be a SHA-256 hex string") from exc
    return value


def _verify_raw_record(record: Any, label: str) -> float:
    if not isinstance(record, dict) or set(record) != {
        "difference_l2",
        "scale_l2",
        "relative_error",
    }:
        raise ValueError(f"{label} has an invalid raw-record schema")
    difference = _require_number(record["difference_l2"], f"{label}.difference_l2")
    scale = _require_number(record["scale_l2"], f"{label}.scale_l2")
    relative = _require_number(record["relative_error"], f"{label}.relative_error")
    if difference < 0.0 or scale <= 0.0 or relative < 0.0:
        raise ValueError(f"{label} contains invalid raw values")
    expected = difference / scale
    if not math.isclose(relative, expected, rel_tol=1.0e-12, abs_tol=1.0e-15):
        raise ValueError(f"{label} does not match its raw sufficient statistics")
    return expected


def verify_payload(payload: dict[str, Any]) -> dict[str, Any]:
    if payload.get("schema") != SCHEMA:
        raise ValueError("unexpected schema")
    if payload.get("task_key") != TASK_KEY:
        raise ValueError("unexpected task key")
    if payload.get("config") != {
        "shape_nzyx": list(SHAPE),
        "steps": STEPS,
        "seed": SEED,
        "fd_h": FD_H,
        "d2_h": D2_H,
        "scopes": list(SCOPES),
        "directions": list(DIRECTIONS),
        "base_rates": BASE_RATES,
    }:
        raise ValueError("configuration does not match the predeclared contract")
    if payload.get("thresholds") != THRESHOLDS:
        raise ValueError("thresholds do not match the predeclared contract")

    provenance = payload.get("provenance", {})
    data = _problem_data()
    if provenance.get("device") != "cpu" or provenance.get("dtype") != "float64":
        raise ValueError("provenance dtype/device mismatch")
    if not isinstance(provenance.get("torch_version"), str) or not provenance["torch_version"]:
        raise ValueError("torch version missing from provenance")
    _require_sha256(provenance.get("harness_sha256"), "harness_sha256")
    _require_sha256(provenance.get("input_state_sha256"), "input_state_sha256")
    _require_sha256(provenance.get("probe_sha256"), "probe_sha256")
    if provenance.get("input_state_sha256") != _tensor_sha256(data.state):
        raise ValueError("input state identity mismatch")
    if provenance.get("probe_sha256") != _tensor_sha256(data.probe):
        raise ValueError("probe identity mismatch")
    source_paths = (
        ROOT / "src" / "tensorlbm" / "autograd_path.py",
        ROOT / "src" / "tensorlbm" / "gemm_step.py",
        ROOT / "src" / "tensorlbm" / "gemm_collision.py",
        ROOT / "src" / "tensorlbm" / "solver3d.py",
        ROOT / "src" / "tensorlbm" / "soft_geometry.py",
        ROOT / "tools" / "theme_adapp_1230_1443_33_mrt_rate_order_audit.py",
    )
    expected_sources = {path.name: _sha256(path) for path in source_paths}
    if provenance.get("source_sha256") != expected_sources:
        raise ValueError("source identity mismatch")
    if provenance.get("harness_sha256") != _sha256(Path(__file__)):
        raise ValueError("harness identity mismatch")

    rows = payload.get("rows")
    expected_keys = [(scope, direction) for scope in SCOPES for direction in DIRECTIONS]
    if not isinstance(rows, list) or len(rows) != len(expected_keys):
        raise ValueError("row coverage does not match the predeclared contract")
    actual_keys = [(row.get("scope"), row.get("direction")) for row in rows]
    if actual_keys != expected_keys:
        raise ValueError("row coverage or order mismatch")
    scope_map = {scope.name: scope for scope in SCOPE_SPECS}
    raw_to_metric = {
        "forward": "forward_relative_error",
        "gradient": "gradient_relative_error",
        "hvp_eager": "hvp_eager_relative_error",
        "hvp_fd": "hvp_fd_relative_error",
        "scalar_second": "scalar_second_relative_error",
    }
    legacy_raw_to_metric = {
        "legacy_forward": "forward_relative_error",
        "legacy_gradient": "gradient_relative_error",
        "legacy_hvp_eager": "hvp_eager_relative_error",
        "legacy_hvp_fd": "hvp_fd_relative_error",
    }
    for row, (scope_name, direction_name) in zip(rows, expected_keys, strict=True):
        scope = scope_map[scope_name]
        if row.get("steps") != scope.steps or row.get("solid") != scope.solid:
            raise ValueError(f"scope metadata mismatch: {scope_name}")
        if row.get("closures") is not scope.closures:
            raise ValueError(f"closure metadata mismatch: {scope_name}")
        expected_parameters = dict(BASE_RATES)
        if scope.extra_parameters:
            expected_parameters[scope.extra_parameters[0]] = (
                _problem_data().radius if scope.solid == "geometry" else 0.03
            )
        if row.get("parameter_values") != expected_parameters:
            raise ValueError(f"parameter values mismatch: {scope_name}/{direction_name}")
        for name in ("loss", "eager_loss", "legacy_loss", "v_dot_hv"):
            _require_number(row.get(name), f"{scope_name}/{direction_name}/{name}")
        scalar = row.get("scalar_second")
        if not isinstance(scalar, dict) or set(scalar) != {
            "d2_h",
            "d2_half",
            "d2_richardson",
        }:
            raise ValueError(f"scalar-second schema mismatch: {scope_name}/{direction_name}")
        for name, value in scalar.items():
            _require_number(value, f"{scope_name}/{direction_name}/scalar_second/{name}")
        if not isinstance(row.get("raw"), dict):
            raise ValueError(f"missing raw records: {scope_name}/{direction_name}")
        expected_raw_keys = {
            "forward",
            "gradient",
            "hvp_eager",
            "hvp_fd",
            "scalar_second",
            "legacy_forward",
            "legacy_gradient",
            "legacy_hvp_eager",
            "legacy_hvp_fd",
        }
        if set(row["raw"]) != expected_raw_keys:
            raise ValueError(f"raw-record coverage mismatch: {scope_name}/{direction_name}")
        recomputed: dict[str, float] = {}
        for raw_name, metric_name in raw_to_metric.items():
            recomputed[metric_name] = _verify_raw_record(
                row["raw"][raw_name], f"{scope_name}/{direction_name}/{raw_name}"
            )
        scalar_diff = abs(float(row["v_dot_hv"]) - float(scalar["d2_richardson"]))
        scalar_scale = max(
            abs(float(row["v_dot_hv"])),
            abs(float(scalar["d2_richardson"])),
            1.0e-300,
        )
        scalar_raw = row["raw"]["scalar_second"]
        if not math.isclose(
            scalar_raw["difference_l2"], scalar_diff, rel_tol=1.0e-12, abs_tol=1.0e-15
        ) or not math.isclose(
            scalar_raw["scale_l2"], scalar_scale, rel_tol=1.0e-12, abs_tol=1.0e-15
        ):
            raise ValueError(
                f"scalar raw record does not match v.Hv and Richardson D2: "
                f"{scope_name}/{direction_name}"
            )
        for raw_name, metric_name in legacy_raw_to_metric.items():
            _verify_raw_record(
                row["raw"][raw_name], f"{scope_name}/{direction_name}/{raw_name}"
            )
        metrics = row.get("metrics")
        if not isinstance(metrics, dict) or set(metrics) != set(recomputed):
            raise ValueError(f"metric schema mismatch: {scope_name}/{direction_name}")
        for metric_name, expected in recomputed.items():
            actual = _require_number(
                metrics[metric_name], f"{scope_name}/{direction_name}/{metric_name}"
            )
            if not math.isclose(actual, expected, rel_tol=1.0e-12, abs_tol=1.0e-15):
                raise ValueError(f"metric mismatch: {scope_name}/{direction_name}/{metric_name}")
        expected_pass = all(
            recomputed[name] <= THRESHOLDS[name] for name in recomputed
        )
        if row.get("finite") is not True or row.get("pass") is not expected_pass:
            raise ValueError(f"row verdict mismatch: {scope_name}/{direction_name}")
        legacy_metrics = row.get("legacy_metrics")
        if not isinstance(legacy_metrics, dict) or set(legacy_metrics) != set(
            legacy_raw_to_metric.values()
        ):
            raise ValueError(f"legacy metric schema mismatch: {scope_name}/{direction_name}")
        for raw_name, metric_name in legacy_raw_to_metric.items():
            expected = _verify_raw_record(
                row["raw"][raw_name], f"{scope_name}/{direction_name}/{raw_name}"
            )
            actual = _require_number(
                legacy_metrics[metric_name],
                f"{scope_name}/{direction_name}/legacy_{metric_name}",
            )
            if not math.isclose(actual, expected, rel_tol=1.0e-12, abs_tol=1.0e-15):
                raise ValueError(
                    f"legacy metric mismatch: {scope_name}/{direction_name}/{metric_name}"
                )
        expected_detected = any(
            legacy_metrics[name] > THRESHOLDS[name] for name in legacy_metrics
        )
        if row.get("legacy_detected") is not expected_detected:
            raise ValueError(
                f"legacy verdict mismatch: {scope_name}/{direction_name}"
            )
        for name in ("fixed_output_sha256", "eager_output_sha256", "legacy_output_sha256"):
            _require_sha256(row.get(name), f"{scope_name}/{direction_name}/{name}")

    summary = _summary(rows)
    if payload.get("summary") != summary:
        raise ValueError("summary does not match rows")
    expected_verdict = bool(summary["all_passed"] and summary["negative_control_passed"])
    verdict = payload.get("verdict", {})
    if verdict.get("pass") is not expected_verdict:
        raise ValueError("verdict does not match rows")
    if verdict.get("review_status") != "pending_independent_review":
        raise ValueError("review status must remain pending independent review")
    return summary


def render_markdown(payload: dict[str, Any]) -> str:
    summary = payload["summary"]
    lines = [
        "# Full-rate MRT GEMM second-order AD gate",
        "",
        "## Scope and method",
        "",
        f"- Schema: `{payload['schema']}`",
        f"- Cases: {summary['case_count']}; passed: {summary['passed']}; failed: {summary['failed']}",
        f"- Legacy negative control detected: {summary['legacy_detected']}/{summary['case_count']}",
        "- Precision: FP64; deterministic small D3Q19 states; two steps per case.",
        "- Directions: `s_q`, `s_pi`, `tau` (therefore `s_nu`), and normalized `tau+s_q`.",
        "- HVP sources: double backward, eager-chain double backward, and central differences of first-order AD gradients.",
        "- The scalar directional second derivative is also compared with a Richardson-extrapolated central difference of the loss.",
        "",
        "## Results",
        "",
        "| scope | direction | forward | grad vs eager | HVP vs eager | HVP vs FD | scalar D2 | legacy detected |",
        "|---|---|---:|---:|---:|---:|---:|:---:|",
    ]
    for row in payload["rows"]:
        metrics = row["metrics"]
        lines.append(
            f"| {row['scope']} | {row['direction']} | "
            f"{metrics['forward_relative_error']:.3e} | "
            f"{metrics['gradient_relative_error']:.3e} | "
            f"{metrics['hvp_eager_relative_error']:.3e} | "
            f"{metrics['hvp_fd_relative_error']:.3e} | "
            f"{metrics['scalar_second_relative_error']:.3e} | "
            f"{'yes' if row['legacy_detected'] else 'no'} |"
        )
    lines.extend(
        [
            "",
            "## Interpretation and limits",
            "",
            "The gate establishes numerical second-order consistency only for the declared synthetic cases. "
            "It does not validate a physical flow, grid convergence, long-time stability, or SUBOFF engineering accuracy. "
            "The legacy ordering is a deliberate negative control and is not a production path. "
            "Independent engineering review remains pending.",
            "",
            "## Reproduction",
            "",
            "```bash",
            "PYTHONPATH=src python3 tools/theme-adapp-1230-1552-41_mrt_full_rate_second_order.py --output docs/theme-adapp-1230-1552-41/results.json --markdown docs/theme-adapp-1230-1552-41/report.md",
            "PYTHONPATH=src python3 tools/theme-adapp-1230-1552-41_mrt_full_rate_second_order.py --check docs/theme-adapp-1230-1552-41/results.json",
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    parser.add_argument("--markdown", type=Path)
    parser.add_argument("--check", type=Path)
    args = parser.parse_args(argv)
    if args.check is not None:
        try:
            payload = json.loads(args.check.read_text(encoding="utf-8"))
            summary = verify_payload(payload)
        except (ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
            print(json.dumps({"verified": str(args.check), "error": str(exc)}, indent=2))
            return 1
        print(json.dumps({"verified": str(args.check), "summary": summary}, indent=2))
        return 0 if summary["all_passed"] and summary["negative_control_passed"] else 1
    payload = run_all()
    text = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    if args.markdown is not None:
        args.markdown.parent.mkdir(parents=True, exist_ok=True)
        args.markdown.write_text(render_markdown(payload), encoding="utf-8")
    print(json.dumps({"summary": payload["summary"], "verdict": payload["verdict"]}, indent=2))
    return 0 if payload["verdict"]["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
