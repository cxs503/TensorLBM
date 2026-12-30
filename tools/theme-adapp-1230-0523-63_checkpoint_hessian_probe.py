"""Independent second-order audit of checkpointed SUBOFF soft-geometry AD.

The production AD configuration checkpoints every solver step by default.  Existing
second-order SUBOFF evidence used ``checkpoint=False``, so this probe closes the
crossed gap: soft geometry, second derivatives, and the default memory path.

For each case the scalar Hessian-vector product (HVP) is computed by reverse-mode
AD.  The independent reference is a Richardson extrapolation of three-point second
differences of the *loss value* with checkpointing disabled.  Checkpointed and plain
runs must agree bit for bit in the final state, probes, first derivative, and HVP.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import tempfile
from pathlib import Path
from typing import Any

import torch

from tensorlbm.suboff_ad import (
    SuboffAdConfig,
    SuboffAdGeometry,
    suboff_bare_hull_rollout,
    suboff_drag_loss,
)

TASK_KEY = "theme-adapp-1230-0523-63"
SCHEMA_VERSION = 1
L_VALUES = (4.0, 8.0)
SOLVERS = ("gemm", "eager")
PARAMETERS = ("epsilon", "l_over_d_mult")
CHECKPOINTS = (False, True)
STEPS = 2
DTYPE = "float64"
FD_STEPS: dict[str, tuple[float, ...]] = {
    "epsilon": (1.0e-3, 3.0e-4, 1.0e-4),
    "l_over_d_mult": (3.0e-4, 2.0e-4, 1.5e-4),
}
REL_TOL = 1.0e-4
MIN_ABS_HVP = 1.0e-6


def _relative_error(actual: float, reference: float) -> float:
    return abs(actual - reference) / max(abs(actual), abs(reference), 1.0e-300)


def _tensor_sha256(tensor: torch.Tensor) -> str:
    array = tensor.detach().cpu().contiguous().numpy()
    return hashlib.sha256(array.tobytes()).hexdigest()


def _probes_sha256(probes: list[torch.Tensor]) -> str:
    digest = hashlib.sha256()
    for probe in probes:
        digest.update(_tensor_sha256(probe).encode("ascii"))
    return digest.hexdigest()


def _config(L: float, solver: str, checkpoint: bool) -> SuboffAdConfig:
    return SuboffAdConfig(
        L=L,
        n_steps=STEPS,
        re=100.0,
        u_in=0.06,
        rho0=1.0,
        epsilon=0.5,
        solver=solver,
        form="split",
        weight_mode="sdf",
        checkpoint=checkpoint,
        device="cpu",
        dtype=DTYPE,
    )


def _ad_case(
    L: float, solver: str, parameter: str, checkpoint: bool
) -> dict[str, Any]:
    """Return loss, first derivative, HVP, and state hashes for one AD case."""
    cfg = _config(L, solver, checkpoint)
    if parameter == "epsilon":
        value = torch.tensor(0.5, dtype=torch.float64, requires_grad=True)
        geom = SuboffAdGeometry(
            cfg.grid, {}, epsilon=value, device="cpu", dtype=torch.float64
        )
    elif parameter == "l_over_d_mult":
        geom = SuboffAdGeometry(
            cfg.grid,
            {"l_over_d_mult": 1.0},
            epsilon=0.5,
            device="cpu",
            dtype=torch.float64,
        )
        value = geom.params.l_over_d_mult
    else:  # pragma: no cover - inventory is fixed by PARAMETERS
        raise ValueError(f"unknown parameter {parameter!r}")

    run = suboff_bare_hull_rollout(geom, cfg, n_steps=STEPS)
    loss = suboff_drag_loss(run, cfg)
    gradient = torch.autograd.grad(loss, value, create_graph=True)[0]
    hvp = torch.autograd.grad(gradient, value)[0]
    return {
        "loss": float(loss.detach()),
        "gradient": float(gradient.detach()),
        "hvp": float(hvp.detach()),
        "state_sha256": _tensor_sha256(run.f),
        "probes_sha256": _probes_sha256(run.probes),
    }


def _loss_at(L: float, solver: str, parameter: str, value: float) -> float:
    """Evaluate the discrete objective without AD and without checkpointing."""
    cfg = _config(L, solver, False)
    if parameter == "epsilon":
        geom = SuboffAdGeometry(
            cfg.grid, {}, epsilon=value, device="cpu", dtype=torch.float64
        )
    elif parameter == "l_over_d_mult":
        geom = SuboffAdGeometry(
            cfg.grid,
            {"l_over_d_mult": value},
            epsilon=0.5,
            device="cpu",
            dtype=torch.float64,
        )
    else:  # pragma: no cover - inventory is fixed by PARAMETERS
        raise ValueError(f"unknown parameter {parameter!r}")
    with torch.no_grad():
        run = suboff_bare_hull_rollout(geom, cfg, n_steps=STEPS)
        return float(suboff_drag_loss(run, cfg))


def _fd_reference(
    L: float, solver: str, parameter: str, base: float
) -> dict[str, Any]:
    """Richardson second differences of loss values at three predeclared steps."""
    center = _loss_at(L, solver, parameter, base)
    rows: list[dict[str, Any]] = []
    for h in FD_STEPS[parameter]:
        second = (
            _loss_at(L, solver, parameter, base + h)
            - 2.0 * center
            + _loss_at(L, solver, parameter, base - h)
        ) / (h * h)
        second_2h = (
            _loss_at(L, solver, parameter, base + 2.0 * h)
            - 2.0 * center
            + _loss_at(L, solver, parameter, base - 2.0 * h)
        ) / (4.0 * h * h)
        richardson = (4.0 * second - second_2h) / 3.0
        rows.append(
            {
                "h": h,
                "second_difference": second,
                "second_difference_2h": second_2h,
                "richardson": richardson,
            }
        )
    return {"center": center, "steps": rows}


def _probe_sha256() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def run_probe() -> dict[str, Any]:
    """Run all 16 crossed cases and return a strict, self-describing evidence object."""
    old_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        reference_cache: dict[tuple[float, str, str], dict[str, Any]] = {}
        rows: list[dict[str, Any]] = []
        for L in L_VALUES:
            for solver in SOLVERS:
                for parameter in PARAMETERS:
                    base = 0.5 if parameter == "epsilon" else 1.0
                    cache_key = (L, solver, parameter)
                    if cache_key not in reference_cache:
                        reference_cache[cache_key] = _fd_reference(
                            L, solver, parameter, base
                        )
                    reference = reference_cache[cache_key]
                    for checkpoint in CHECKPOINTS:
                        ad = _ad_case(L, solver, parameter, checkpoint)
                        fd_rows: list[dict[str, Any]] = []
                        for raw in reference["steps"]:
                            error = _relative_error(ad["hvp"], raw["richardson"])
                            fd_rows.append(
                                {
                                    **raw,
                                    "relative_error": error,
                                    "passed": bool(
                                        math.isfinite(error) and error <= REL_TOL
                                    ),
                                }
                            )
                        primary = fd_rows[0]
                        rows.append(
                            {
                                "L": L,
                                "solver": solver,
                                "parameter": parameter,
                                "checkpoint": checkpoint,
                                **ad,
                                "fd_reference": primary["richardson"],
                                "fd_relative_error": primary["relative_error"],
                                "fd_passed": primary["passed"],
                                "fd_steps": fd_rows,
                            }
                        )

        parity: list[dict[str, Any]] = []
        for L in L_VALUES:
            for solver in SOLVERS:
                for parameter in PARAMETERS:
                    group = [
                        row
                        for row in rows
                        if row["L"] == L
                        and row["solver"] == solver
                        and row["parameter"] == parameter
                    ]
                    plain = next(row for row in group if row["checkpoint"] is False)
                    checked = next(row for row in group if row["checkpoint"] is True)
                    checks = {
                        "loss_bitwise_equal": plain["loss"] == checked["loss"],
                        "gradient_bitwise_equal": plain["gradient"]
                        == checked["gradient"],
                        "hvp_bitwise_equal": plain["hvp"] == checked["hvp"],
                        "state_sha256_equal": plain["state_sha256"]
                        == checked["state_sha256"],
                        "probes_sha256_equal": plain["probes_sha256"]
                        == checked["probes_sha256"],
                    }
                    parity.append(
                        {
                            "L": L,
                            "solver": solver,
                            "parameter": parameter,
                            **checks,
                            "passed": all(checks.values()),
                        }
                    )

        hvp_fd_passed = sum(row["fd_passed"] for row in rows)
        checkpoint_pairs_passed = sum(row["passed"] for row in parity)
        payload: dict[str, Any] = {
            "task_key": TASK_KEY,
            "schema_version": SCHEMA_VERSION,
            "probe_sha256": _probe_sha256(),
            "torch_version": str(torch.__version__),
            "python_version": platform.python_version(),
            "config": {
                "l_values": list(L_VALUES),
                "solvers": list(SOLVERS),
                "parameters": list(PARAMETERS),
                "checkpoints": list(CHECKPOINTS),
                "steps": STEPS,
                "dtype": DTYPE,
                "fd_steps": {name: list(values) for name, values in FD_STEPS.items()},
                "relative_tolerance": REL_TOL,
                "min_abs_hvp": MIN_ABS_HVP,
            },
            "rows": rows,
            "checkpoint_parity": parity,
            "summary": {
                "total_cases": len(rows),
                "hvp_fd_passed": hvp_fd_passed,
                "checkpoint_pairs": len(parity),
                "checkpoint_pairs_passed": checkpoint_pairs_passed,
                "all_passed": bool(
                    hvp_fd_passed == len(rows)
                    and checkpoint_pairs_passed == len(parity)
                ),
            },
        }
        verify(payload)
        return payload
    finally:
        torch.set_num_threads(old_threads)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _is_sha256(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(char in "0123456789abcdef" for char in value)
    )


def _finite(value: Any, name: str) -> float:
    _require(isinstance(value, (int, float)) and not isinstance(value, bool), f"{name} must be numeric")
    number = float(value)
    _require(math.isfinite(number), f"{name} must be finite")
    return number


def verify(payload: dict[str, Any]) -> None:
    """Fail closed on inventory, numerical, continuity, provenance, or summary defects."""
    _require(isinstance(payload, dict), "evidence must be an object")
    _require(payload.get("task_key") == TASK_KEY, "wrong task key")
    _require(payload.get("schema_version") == SCHEMA_VERSION, "wrong schema version")
    _require(payload.get("probe_sha256") == _probe_sha256(), "probe hash mismatch")
    _require(isinstance(payload.get("torch_version"), str), "missing torch version")
    _require(isinstance(payload.get("python_version"), str), "missing python version")

    expected_config = {
        "l_values": list(L_VALUES),
        "solvers": list(SOLVERS),
        "parameters": list(PARAMETERS),
        "checkpoints": list(CHECKPOINTS),
        "steps": STEPS,
        "dtype": DTYPE,
        "fd_steps": {name: list(values) for name, values in FD_STEPS.items()},
        "relative_tolerance": REL_TOL,
        "min_abs_hvp": MIN_ABS_HVP,
    }
    _require(payload.get("config") == expected_config, "configuration mismatch")

    rows = payload.get("rows")
    parity = payload.get("checkpoint_parity")
    _require(isinstance(rows, list) and len(rows) == 16, "expected 16 case rows")
    _require(isinstance(parity, list) and len(parity) == 8, "expected 8 parity rows")

    expected_cases = {
        (L, solver, parameter, checkpoint)
        for L in L_VALUES
        for solver in SOLVERS
        for parameter in PARAMETERS
        for checkpoint in CHECKPOINTS
    }
    seen: set[tuple[float, str, str, bool]] = set()
    row_by_case: dict[tuple[float, str, str, bool], dict[str, Any]] = {}
    for row in rows:
        _require(isinstance(row, dict), "case row must be an object")
        key = (row.get("L"), row.get("solver"), row.get("parameter"), row.get("checkpoint"))
        _require(key in expected_cases, f"unexpected case {key!r}")
        _require(key not in seen, f"duplicate case {key!r}")
        seen.add(key)
        row_by_case[key] = row
        _require(_is_sha256(row.get("state_sha256")), "bad state hash")
        _require(_is_sha256(row.get("probes_sha256")), "bad probes hash")
        loss = _finite(row.get("loss"), "loss")
        gradient = _finite(row.get("gradient"), "gradient")
        hvp = _finite(row.get("hvp"), "hvp")
        _require(abs(hvp) >= MIN_ABS_HVP, "HVP is below the nonzero gate")
        fd_reference = _finite(row.get("fd_reference"), "fd_reference")
        error = _relative_error(hvp, fd_reference)
        _require(
            _finite(row.get("fd_relative_error"), "fd_relative_error") == error,
            "reported FD error is inconsistent",
        )
        _require(row.get("fd_passed") is True and error <= REL_TOL, "HVP/FD gate failed")
        fd_steps = row.get("fd_steps")
        _require(isinstance(fd_steps, list) and len(fd_steps) == 3, "expected three FD steps")
        for index, step in enumerate(fd_steps):
            _require(isinstance(step, dict), "FD step must be an object")
            _require(step.get("h") == FD_STEPS[row["parameter"]][index], "FD step mismatch")
            second = _finite(step.get("second_difference"), "second_difference")
            second_2h = _finite(step.get("second_difference_2h"), "second_difference_2h")
            richardson = _finite(step.get("richardson"), "richardson")
            _require(
                richardson == (4.0 * second - second_2h) / 3.0,
                "Richardson value is inconsistent",
            )
            step_error = _relative_error(hvp, richardson)
            _require(
                _finite(step.get("relative_error"), "relative_error") == step_error,
                "FD step error is inconsistent",
            )
            _require(
                step.get("passed") is True and step_error <= REL_TOL,
                "FD step-sensitivity gate failed",
            )
        _require(fd_reference == fd_steps[0]["richardson"], "primary FD reference mismatch")
        _require(math.isfinite(loss) and math.isfinite(gradient), "non-finite AD result")
    _require(seen == expected_cases, "case inventory is incomplete")

    expected_parity = {
        (L, solver, parameter)
        for L in L_VALUES
        for solver in SOLVERS
        for parameter in PARAMETERS
    }
    seen_parity: set[tuple[float, str, str]] = set()
    for row in parity:
        _require(isinstance(row, dict), "parity row must be an object")
        key = (row.get("L"), row.get("solver"), row.get("parameter"))
        _require(key in expected_parity, f"unexpected parity case {key!r}")
        _require(key not in seen_parity, f"duplicate parity case {key!r}")
        seen_parity.add(key)
        plain = row_by_case[(*key, False)]
        checked = row_by_case[(*key, True)]
        expected_checks = {
            "loss_bitwise_equal": plain["loss"] == checked["loss"],
            "gradient_bitwise_equal": plain["gradient"] == checked["gradient"],
            "hvp_bitwise_equal": plain["hvp"] == checked["hvp"],
            "state_sha256_equal": plain["state_sha256"] == checked["state_sha256"],
            "probes_sha256_equal": plain["probes_sha256"] == checked["probes_sha256"],
        }
        for name, value in expected_checks.items():
            _require(row.get(name) is value, f"parity flag {name} is inconsistent")
        _require(row.get("passed") is True, "checkpoint parity failed")
    _require(seen_parity == expected_parity, "parity inventory is incomplete")

    expected_summary = {
        "total_cases": 16,
        "hvp_fd_passed": sum(row["fd_passed"] for row in rows),
        "checkpoint_pairs": 8,
        "checkpoint_pairs_passed": sum(row["passed"] for row in parity),
        "all_passed": True,
    }
    _require(payload.get("summary") == expected_summary, "summary mismatch")


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=path.parent, delete=False
    ) as handle:
        handle.write(text)
        temporary = Path(handle.name)
    temporary.replace(path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output", type=Path, help="run the probe and write JSON evidence")
    mode.add_argument("--check", type=Path, help="verify existing JSON evidence")
    args = parser.parse_args(argv)
    if args.check is not None:
        payload = json.loads(args.check.read_text(encoding="utf-8"))
        verify(payload)
        print(json.dumps(payload["summary"], sort_keys=True))
        return 0
    payload = run_probe()
    _write_json(args.output, payload)
    print(json.dumps(payload["summary"], sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
