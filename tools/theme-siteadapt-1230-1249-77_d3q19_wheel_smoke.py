#!/usr/bin/env python3
"""Extend the torch-wheel smoke suite with a production D3Q19 single step.

The base suite covers import, linear algebra, GEMM, and a D2Q9 step.  This
wrapper adds a deterministic FP64 D3Q19 BGK collision plus periodic streaming
check against an independent NumPy implementation.  It also compares the two
production streaming paths and can authenticate a saved report by replaying
the complete suite in a fresh process.

No package is installed or downloaded.  The default grid is deliberately tiny
so the check remains suitable for a candidate-interpreter smoke gate.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import math
import re
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Sequence

SCHEMA_VERSION = "1.0"
SUITE_NAME = "tensorlbm.torch_wheel_smoke.d3q19"
NUMERICAL_TOLERANCE = 1e-12
GRID = (6, 5, 4)  # (nz, ny, nx)
TAU = 0.8
D3Q19_NAME = "d3q19_step"

ROOT = Path(__file__).resolve().parents[1]
BASE_PATH = ROOT / "tools" / "theme_siteadapt_1229_1625_80_wheel_smoke.py"
STRICT_PATH = ROOT / "tools" / "theme_siteadapt_1229_1809_61_wheel_smoke_audit.py"

# Independent D3Q19 table.  The order matches the production lattice, but the
# reference calculation does not import production velocities or weights.
D3Q19_C = (
    (0, 0, 0),
    (1, 0, 0),
    (-1, 0, 0),
    (0, 1, 0),
    (0, -1, 0),
    (0, 0, 1),
    (0, 0, -1),
    (1, 1, 0),
    (-1, -1, 0),
    (1, -1, 0),
    (-1, 1, 0),
    (1, 0, 1),
    (-1, 0, -1),
    (1, 0, -1),
    (-1, 0, 1),
    (0, 1, 1),
    (0, -1, -1),
    (0, 1, -1),
    (0, -1, 1),
)
D3Q19_W = (1.0 / 3.0,) + (1.0 / 18.0,) * 6 + (1.0 / 36.0,) * 12

_HASH_RE = re.compile(r"^[0-9a-f]{64}$")


def _load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load required module: {path.name}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


BASE = _load_module("theme_siteadapt_1230_1249_77_base", BASE_PATH)
STRICT = _load_module("theme_siteadapt_1230_1249_77_strict", STRICT_PATH)


def _utc_now() -> str:
    return datetime.now().astimezone().isoformat()


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _sha256_array(array: Any) -> str:
    import numpy as np

    contiguous = np.ascontiguousarray(array, dtype=np.float64)
    return hashlib.sha256(contiguous.tobytes()).hexdigest()


def _source_identity() -> dict[str, str]:
    return {
        "tool_sha256": _sha256_file(Path(__file__).resolve()),
        "base_tool_sha256": _sha256_file(BASE_PATH),
        "strict_tool_sha256": _sha256_file(STRICT_PATH),
    }


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _number(value: Any) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def _float(value: Any) -> bool:
    return type(value) is float and math.isfinite(value)


def _integer(value: Any) -> bool:
    return type(value) is int


def _nonempty_string(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _parse_timestamp(value: Any, field: str) -> datetime:
    _require(_nonempty_string(value), f"{field} must be a non-empty string")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError(f"{field} must be an ISO-8601 timestamp") from exc
    _require(parsed.tzinfo is not None, f"{field} must include a timezone")
    return parsed


def _ensure_finite(value: Any, location: str = "$") -> None:
    if isinstance(value, dict):
        for key, item in value.items():
            _require(isinstance(key, str), f"{location} has a non-string key")
            _ensure_finite(item, f"{location}.{key}")
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _ensure_finite(item, f"{location}[{index}]")
    elif isinstance(value, float):
        _require(math.isfinite(value), f"{location} must be finite")


def _validate_error(error: Any, field: str) -> None:
    _require(isinstance(error, dict), f"{field} must be an object")
    _require(set(error) == {"type", "message"}, f"{field} fields")
    _require(_nonempty_string(error["type"]), f"{field}.type")
    message = error["message"]
    _require(_nonempty_string(message), f"{field}.message")
    _require(len(message) <= 300 and "\n" not in message and "\r" not in message, f"{field}.message shape")
    for marker in ("/root/", "/home/", "/tmp/", "/workspace/"):
        _require(marker not in message, f"{field}.message contains an unredacted path")


def _deterministic_fields():
    """Return the fixed density and velocity fields used by the smoke case."""

    import numpy as np

    z, y, x = np.indices(GRID, dtype=np.float64)
    rho = 1.0 + 0.01 * np.sin(0.31 * x + 0.17 * y + 0.13 * z) + 0.005 * np.cos(0.23 * y + 0.19 * z)
    ux = 0.03 * np.sin(0.27 * x - 0.11 * y + 0.07 * z)
    uy = 0.02 * np.cos(0.19 * y + 0.13 * x - 0.05 * z)
    uz = 0.015 * np.sin(0.23 * z + 0.17 * x - 0.09 * y)
    return rho, ux, uy, uz


def _initial_populations():
    """Return deterministic FP64 D3Q19 equilibrium populations."""

    return _equilibrium_numpy(*_deterministic_fields())


def _equilibrium_numpy(rho: Any, ux: Any, uy: Any, uz: Any):
    import numpy as np

    result = np.empty((len(D3Q19_C),) + rho.shape, dtype=np.float64)
    speed_squared = ux * ux + uy * uy + uz * uz
    for direction, (cx, cy, cz) in enumerate(D3Q19_C):
        cu = cx * ux + cy * uy + cz * uz
        result[direction] = (
            D3Q19_W[direction]
            * rho
            * (1.0 + 3.0 * cu + 4.5 * cu * cu - 1.5 * speed_squared)
        )
    return result


def _reference_step(populations: Any, tau: float):
    """Independent NumPy D3Q19 BGK collision and periodic pull streaming."""

    import numpy as np

    rho = populations.sum(axis=0)
    ux = sum(D3Q19_C[q][0] * populations[q] for q in range(19)) / rho
    uy = sum(D3Q19_C[q][1] * populations[q] for q in range(19)) / rho
    uz = sum(D3Q19_C[q][2] * populations[q] for q in range(19)) / rho
    equilibrium = _equilibrium_numpy(rho, ux, uy, uz)
    post_collision = populations - (populations - equilibrium) / tau
    streamed = np.empty_like(post_collision)
    for direction, (cx, cy, cz) in enumerate(D3Q19_C):
        streamed[direction] = np.roll(
            post_collision[direction], shift=(cz, cy, cx), axis=(0, 1, 2)
        )
    return streamed


def _production_step(populations: Any, tau: float):
    """Run the production BGK kernel and both production streaming paths."""

    import torch

    from tensorlbm.solver3d import collide_bgk3d, stream3d, stream3d_roll

    f = torch.tensor(populations, dtype=torch.float64)
    collided = collide_bgk3d(f, tau)
    gathered = stream3d(collided).detach().cpu().numpy()
    rolled = stream3d_roll(collided).detach().cpu().numpy()
    return gathered, rolled


def check_d3q19_step() -> dict[str, Any]:
    """Check one production D3Q19 step against independent references."""

    import numpy as np
    import torch

    from tensorlbm.d3q19 import equilibrium3d, macroscopic3d

    initial = _initial_populations()
    got, got_roll = _production_step(initial, TAU)
    reference = _reference_step(initial, TAU)
    if not bool(np.isfinite(got).all()) or not bool(np.isfinite(got_roll).all()):
        raise AssertionError("D3Q19 step produced non-finite values")

    f = torch.tensor(initial, dtype=torch.float64)
    rho, ux, uy, uz = macroscopic3d(f)
    expected_rho, expected_ux, expected_uy, expected_uz = _deterministic_fields()
    moment_error = max(
        float(np.max(np.abs(actual.detach().cpu().numpy() - expected)))
        for actual, expected in zip(
            (rho, ux, uy, uz),
            (expected_rho, expected_ux, expected_uy, expected_uz),
            strict=True,
        )
    )
    equilibrium_error = float(
        np.max(
            np.abs(
                equilibrium3d(rho, ux, uy, uz).detach().cpu().numpy() - initial
            )
        )
    )

    mass_before = float(initial.sum())
    mass_after = float(got.sum())
    mass_relative_drift = abs(mass_after - mass_before) / abs(mass_before)
    reference_error = float(np.max(np.abs(got - reference)))
    stream_roll_error = float(np.max(np.abs(got - got_roll)))
    min_population = float(got.min())
    for label, value in (
        ("moment", moment_error),
        ("equilibrium", equilibrium_error),
        ("mass drift", mass_relative_drift),
        ("reference", reference_error),
        ("stream roll", stream_roll_error),
    ):
        if value > NUMERICAL_TOLERANCE:
            raise AssertionError(f"D3Q19 {label} error {value:.3e} exceeds {NUMERICAL_TOLERANCE:.1e}")
    if min_population <= 0.0:
        raise AssertionError("D3Q19 step produced a non-positive population")

    return {
        "lattice": "D3Q19",
        "grid": list(GRID),
        "dtype": "float64",
        "tau": TAU,
        "directions": 19,
        "mass_before": mass_before,
        "mass_after": mass_after,
        "mass_relative_drift": mass_relative_drift,
        "moment_max_abs_error": moment_error,
        "equilibrium_max_abs_error": equilibrium_error,
        "reference_max_abs_error": reference_error,
        "stream_roll_max_abs_error": stream_roll_error,
        "min_population": min_population,
        "input_sha256": _sha256_array(initial),
        "output_sha256": _sha256_array(got),
        "finite": True,
        "tolerance": NUMERICAL_TOLERANCE,
    }


def _skipped_step() -> dict[str, Any]:
    return {
        "name": D3Q19_NAME,
        "status": "SKIP",
        "duration_s": 0.0,
        "reason": "import check failed",
    }


def _expected_summary(base: dict[str, Any], step: dict[str, Any]) -> dict[str, Any]:
    rows = [*base["checks"], step]
    passed = sum(row["status"] == "PASS" for row in rows)
    failed = sum(row["status"] == "FAIL" for row in rows)
    skipped = sum(row["status"] == "SKIP" for row in rows)
    return {
        "total": len(rows),
        "passed": passed,
        "failed": failed,
        "skipped": skipped,
        "overall": "PASS" if base["summary"]["overall"] == "PASS" and step["status"] == "PASS" else "FAIL",
        "base_overall": base["summary"]["overall"],
        "d3q19_overall": step["status"],
    }


def run_suite(threads: int = 1) -> dict[str, Any]:
    """Run the base suite and the D3Q19 extension, then validate the report."""

    if type(threads) is not int or threads < 1:
        raise ValueError("threads must be a positive integer")
    BASE.SMOKE_THREADS = threads
    started_at = _utc_now()
    started = time.perf_counter()
    base = BASE.run_suite()
    STRICT.validate_report_strict(base)
    if base["checks"][0]["status"] == "PASS":
        step = BASE.run_check(D3Q19_NAME, check_d3q19_step)
    else:
        step = _skipped_step()
    finished_at = _utc_now()
    duration_s = time.perf_counter() - started
    report = {
        "schema_version": SCHEMA_VERSION,
        "suite": SUITE_NAME,
        "started_at": started_at,
        "finished_at": finished_at,
        "duration_s": duration_s,
        "source": _source_identity(),
        "base": base,
        "d3q19_step": step,
        "summary": _expected_summary(base, step),
    }
    validate_report(report)
    return report


def _validate_step_metrics(metrics: dict[str, Any]) -> None:
    expected = {
        "lattice", "grid", "dtype", "tau", "directions", "mass_before",
        "mass_after", "mass_relative_drift", "moment_max_abs_error",
        "equilibrium_max_abs_error", "reference_max_abs_error",
        "stream_roll_max_abs_error", "min_population", "input_sha256",
        "output_sha256", "finite", "tolerance",
    }
    _require(set(metrics) == expected, "d3q19_step metrics fields")
    _require(metrics["lattice"] == "D3Q19", "d3q19_step.lattice")
    _require(metrics["grid"] == list(GRID), "d3q19_step.grid")
    _require(all(_integer(item) for item in metrics["grid"]), "d3q19_step.grid types")
    _require(metrics["dtype"] == "float64", "d3q19_step.dtype")
    _require(_float(metrics["tau"]) and metrics["tau"] == TAU, "d3q19_step.tau")
    _require(_integer(metrics["directions"]) and metrics["directions"] == 19, "d3q19_step.directions")
    for key in ("mass_before", "mass_after"):
        _require(_float(metrics[key]) and metrics[key] > 0.0, f"d3q19_step.{key}")
    drift = metrics["mass_relative_drift"]
    _require(
        _float(drift) and 0.0 <= drift <= NUMERICAL_TOLERANCE,
        "d3q19_step.mass_relative_drift",
    )
    expected_drift = abs(metrics["mass_after"] - metrics["mass_before"]) / abs(metrics["mass_before"])
    _require(
        abs(drift - expected_drift) <= 1e-15,
        "d3q19_step.mass_relative_drift consistency",
    )
    for key in (
        "moment_max_abs_error",
        "equilibrium_max_abs_error",
        "reference_max_abs_error",
        "stream_roll_max_abs_error",
    ):
        _require(
            _float(metrics[key]) and 0.0 <= metrics[key] <= NUMERICAL_TOLERANCE,
            f"d3q19_step.{key}",
        )
    _require(
        _float(metrics["min_population"]) and metrics["min_population"] > 0.0,
        "d3q19_step.min_population",
    )
    for key in ("input_sha256", "output_sha256"):
        _require(isinstance(metrics[key], str) and _HASH_RE.fullmatch(metrics[key]), f"d3q19_step.{key}")
    _require(metrics["finite"] is True, "d3q19_step.finite")
    _require(
        _float(metrics["tolerance"]) and metrics["tolerance"] == NUMERICAL_TOLERANCE,
        "d3q19_step.tolerance",
    )


def validate_report(report: dict[str, Any]) -> None:
    """Validate the complete report contract and all numerical PASS gates."""

    _require(isinstance(report, dict), "report must be an object")
    required_top = {
        "schema_version", "suite", "started_at", "finished_at", "duration_s",
        "source", "base", "d3q19_step", "summary",
    }
    _require(set(report) == required_top, "top-level fields")
    _require(report["schema_version"] == SCHEMA_VERSION, "schema_version")
    _require(report["suite"] == SUITE_NAME, "suite")
    started = _parse_timestamp(report["started_at"], "started_at")
    finished = _parse_timestamp(report["finished_at"], "finished_at")
    _require(finished >= started, "finished_at must not precede started_at")
    _require(
        _number(report["duration_s"]) and report["duration_s"] >= 0.0,
        "duration_s",
    )
    _ensure_finite(report)
    _require(isinstance(report["source"], dict), "source")
    _require(set(report["source"]) == {"tool_sha256", "base_tool_sha256", "strict_tool_sha256"}, "source fields")
    _require(report["source"] == _source_identity(), "source identity")

    base = report["base"]
    STRICT.validate_report_strict(base)
    step = report["d3q19_step"]
    _require(isinstance(step, dict), "d3q19_step row")
    _require(step.get("name") == D3Q19_NAME, "d3q19_step name")
    _require(step.get("status") in {"PASS", "FAIL", "SKIP"}, "d3q19_step status")
    _require(
        _number(step.get("duration_s")) and step["duration_s"] >= 0.0,
        "d3q19_step.duration_s",
    )
    import_passed = base["checks"][0]["status"] == "PASS"
    if not import_passed:
        _require(step["status"] == "SKIP", "d3q19_step must skip after import failure")
    else:
        _require(step["status"] != "SKIP", "d3q19_step cannot skip after successful import")
    if step["status"] == "PASS":
        _require(set(step) == {"name", "status", "duration_s", "metrics"}, "d3q19_step PASS fields")
        _require(isinstance(step["metrics"], dict), "d3q19_step.metrics")
        _validate_step_metrics(step["metrics"])
    elif step["status"] == "FAIL":
        _require(set(step) == {"name", "status", "duration_s", "error"}, "d3q19_step FAIL fields")
        _validate_error(step["error"], "d3q19_step.error")
    else:
        _require(set(step) == {"name", "status", "duration_s", "reason"}, "d3q19_step SKIP fields")
        _require(step["duration_s"] == 0.0, "d3q19_step SKIP duration")
        _require(step["reason"] == "import check failed", "d3q19_step SKIP reason")

    _require(
        report["duration_s"] + 1e-12 >= base["duration_s"] + step["duration_s"],
        "duration_s must cover base and D3Q19 durations",
    )
    _require(report["summary"] == _expected_summary(base, step), "summary")


def _stable_report(report: dict[str, Any]) -> dict[str, Any]:
    """Return every semantic field except wall-clock timestamps and durations."""

    stable = copy.deepcopy(report)
    for key in ("started_at", "finished_at", "duration_s"):
        stable.pop(key)
    for key in ("started_at", "finished_at", "duration_s"):
        stable["base"].pop(key)
    for row in stable["base"]["checks"]:
        row.pop("duration_s")
    stable["d3q19_step"].pop("duration_s")
    return stable


def _diff(expected: Any, actual: Any, path: str = "$") -> list[str]:
    if type(expected) is not type(actual):
        return [f"{path}: type {type(expected).__name__} != {type(actual).__name__}"]
    if isinstance(expected, dict):
        mismatches: list[str] = []
        expected_keys = set(expected)
        actual_keys = set(actual)
        for key in sorted(expected_keys - actual_keys):
            mismatches.append(f"{path}.{key}: missing")
        for key in sorted(actual_keys - expected_keys):
            mismatches.append(f"{path}.{key}: unexpected")
        for key in sorted(expected_keys & actual_keys):
            mismatches.extend(_diff(expected[key], actual[key], f"{path}.{key}"))
        return mismatches
    if isinstance(expected, (list, tuple)):
        mismatches = []
        if len(expected) != len(actual):
            mismatches.append(f"{path}: length {len(expected)} != {len(actual)}")
        for index, (left, right) in enumerate(zip(expected, actual, strict=True)):
            mismatches.extend(_diff(left, right, f"{path}[{index}]"))
        return mismatches
    if expected != actual:
        return [f"{path}: {expected!r} != {actual!r}"]
    return []


def check_evidence(path: Path, threads: int = 1) -> dict[str, Any]:
    """Validate a saved report and compare it with a fresh complete replay."""

    saved = json.loads(path.read_text(encoding="utf-8"))
    validate_report(saved)
    fresh = run_suite(threads=threads)
    mismatches = _diff(_stable_report(fresh), _stable_report(saved))
    return {
        "ok": not mismatches,
        "evidence": path.name,
        "mismatches": mismatches,
        "checked_checks": fresh["summary"]["total"],
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="also write the JSON report to this path")
    parser.add_argument("--threads", type=int, default=1, help="positive thread count (default: 1)")
    parser.add_argument("--check", type=Path, help="validate and replay a saved JSON report")
    args = parser.parse_args(argv)
    if args.threads < 1:
        parser.error("--threads must be positive")
    if args.check is not None:
        if args.output is not None:
            parser.error("--output cannot be combined with --check")
        result = check_evidence(args.check, threads=args.threads)
        sys.stdout.write(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n")
        return 0 if result["ok"] else 1

    report = run_suite(threads=args.threads)
    payload = json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        temporary = args.output.with_name(args.output.name + ".tmp")
        temporary.write_text(payload, encoding="utf-8")
        temporary.replace(args.output)
    sys.stdout.write(payload)
    return 0 if report["summary"]["overall"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
