"""Cumulative torch-wheel smoke with a production D3Q27 BGK single step.

The suite runs the existing import/linalg/GEMM/D2Q9 checks, the existing D3Q19
production-step extension, and a new D3Q27 BGK collision plus streaming check.
Both a control worker and a fresh worker with public LAPACK entry points
disabled must pass.  The D3Q27 reference is an independent NumPy calculation;
no physical validation or performance claim is made.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import math
import os
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

SCHEMA_VERSION = "1.0"
SUITE_NAME = "tensorlbm.torch_wheel_smoke.d3q27"
NUMERICAL_TOLERANCE = 1e-12
GRID = (6, 5, 4)  # (nz, ny, nx)
TAU = 0.8
D3Q27_NAME = "d3q27_step"
MODES = ("control", "no_lapack")

ROOT = Path(__file__).resolve().parents[1]
BASE_PATH = ROOT / "tools" / "theme_siteadapt_1229_1625_80_wheel_smoke.py"
D3Q19_PATH = ROOT / "tools" / "theme-siteadapt-1230-1249-77_d3q19_wheel_smoke.py"
NO_LAPACK_PATH = ROOT / "tools" / "theme_siteadapt_1229_2214_54_no_lapack_smoke.py"

# Independent D3Q27 table in production order.  The reference calculation does
# not import production velocities or weights.
D3Q27_C = (
    (0, 0, 0),
    (1, 0, 0),
    (-1, 0, 0),
    (0, 1, 0),
    (0, -1, 0),
    (0, 0, 1),
    (0, 0, -1),
    (1, 1, 0),
    (-1, 1, 0),
    (1, -1, 0),
    (-1, -1, 0),
    (1, 0, 1),
    (-1, 0, 1),
    (1, 0, -1),
    (-1, 0, -1),
    (0, 1, 1),
    (0, -1, 1),
    (0, 1, -1),
    (0, -1, -1),
    (1, 1, 1),
    (-1, 1, 1),
    (1, -1, 1),
    (-1, -1, 1),
    (1, 1, -1),
    (-1, 1, -1),
    (1, -1, -1),
    (-1, -1, -1),
)
D3Q27_W = (8.0 / 27.0,) + (2.0 / 27.0,) * 6 + (1.0 / 54.0,) * 12 + (1.0 / 216.0,) * 8

_HASH_RE = re.compile(r"^[0-9a-f]{64}$")
_SOURCE_PATHS = (
    "tools/theme-siteadapt-1230-2114-83_d3q27_wheel_smoke.py",
    "tools/theme_siteadapt_1229_1625_80_wheel_smoke.py",
    "tools/theme-siteadapt-1230-1249-77_d3q19_wheel_smoke.py",
    "tools/theme_siteadapt_1229_2214_54_no_lapack_smoke.py",
    "src/tensorlbm/__init__.py",
    "src/tensorlbm/d3q27.py",
    "src/tensorlbm/d3q19.py",
    "src/tensorlbm/solver3d.py",
    "src/tensorlbm/linalg_safe.py",
    "src/tensorlbm/theme_siteadapt_1230_0753_29_rank.py",
    "src/tensorlbm/_lattice3d_primitives.py",
    "src/tensorlbm/_collision_primitives.py",
    "src/tensorlbm/perf_solver.py",
    "src/tensorlbm/perf_buffers.py",
)


def _load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load required module: {path.name}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


BASE = _load_module("theme_siteadapt_1230_2114_83_base", BASE_PATH)
D3Q19 = _load_module("theme_siteadapt_1230_2114_83_d3q19", D3Q19_PATH)
NO_LAPACK = _load_module("theme_siteadapt_1230_2114_83_no_lapack", NO_LAPACK_PATH)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _number(value: Any) -> bool:
    return type(value) in (int, float) and math.isfinite(float(value))


def _integer(value: Any) -> bool:
    return type(value) is int


def _sha256_array(array: Any) -> str:
    import numpy as np

    contiguous = np.ascontiguousarray(array, dtype=np.float64)
    return hashlib.sha256(contiguous.tobytes()).hexdigest()


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _source_identity() -> dict[str, str]:
    paths = set(_SOURCE_PATHS)
    paths.update(
        str(path.relative_to(ROOT))
        for path in (ROOT / "src" / "tensorlbm").rglob("*.py")
    )
    return {path: _sha256_file(ROOT / path) for path in sorted(paths)}


def _relative_difference(left: Any, right: Any) -> float:
    import numpy as np

    a = np.asarray(left, dtype=np.float64)
    b = np.asarray(right, dtype=np.float64)
    _require(a.shape == b.shape, "comparison shape mismatch")
    numerator = math.sqrt(float(np.sum((a - b) ** 2)))
    denominator = max(math.sqrt(float(np.sum(a**2))), math.sqrt(float(np.sum(b**2))), 1e-300)
    return numerator / denominator


def _ensure_finite(value: Any, path: str = "$") -> None:
    if isinstance(value, dict):
        for key, item in value.items():
            _require(isinstance(key, str), f"{path}: non-string key")
            _ensure_finite(item, f"{path}.{key}")
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _ensure_finite(item, f"{path}[{index}]")
    elif isinstance(value, float):
        _require(math.isfinite(value), f"{path}: non-finite number")
    else:
        _require(value is None or isinstance(value, (str, int, bool)), f"{path}: unsupported JSON value")


def _strict_json_loads(text: str) -> Any:
    def object_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"duplicate JSON key: {key}")
            result[key] = value
        return result

    def invalid_constant(value: str) -> Any:
        raise ValueError(f"non-finite JSON constant: {value}")

    return json.loads(text, object_pairs_hook=object_pairs, parse_constant=invalid_constant)


def _deterministic_fields() -> tuple[Any, Any, Any, Any]:
    import numpy as np

    z, y, x = np.indices(GRID, dtype=np.float64)
    rho = 1.0 + 0.01 * np.sin(0.31 * x + 0.17 * y + 0.13 * z) + 0.005 * np.cos(0.23 * y + 0.19 * z)
    ux = 0.03 * np.sin(0.27 * x - 0.11 * y + 0.07 * z)
    uy = 0.02 * np.cos(0.19 * y + 0.13 * x - 0.05 * z)
    uz = 0.015 * np.sin(0.23 * z + 0.17 * x - 0.09 * y)
    return rho, ux, uy, uz


def _equilibrium_numpy(rho: Any, ux: Any, uy: Any, uz: Any) -> Any:
    import numpy as np

    result = np.empty((len(D3Q27_C),) + rho.shape, dtype=np.float64)
    speed_squared = ux * ux + uy * uy + uz * uz
    for direction, (cx, cy, cz) in enumerate(D3Q27_C):
        cu = cx * ux + cy * uy + cz * uz
        result[direction] = D3Q27_W[direction] * rho * (
            1.0 + 3.0 * cu + 4.5 * cu * cu - 1.5 * speed_squared
        )
    return result


def _initial_populations() -> Any:
    import numpy as np

    initial = _equilibrium_numpy(*_deterministic_fields())
    index = np.arange(initial.size, dtype=np.float64).reshape(initial.shape)
    return initial + 1e-4 * np.sin(0.17 * (index + 1.0))


def _reference_macroscopic(populations: Any) -> tuple[Any, Any, Any, Any]:
    rho = populations.sum(axis=0)
    ux = sum(D3Q27_C[q][0] * populations[q] for q in range(27)) / rho
    uy = sum(D3Q27_C[q][1] * populations[q] for q in range(27)) / rho
    uz = sum(D3Q27_C[q][2] * populations[q] for q in range(27)) / rho
    return rho, ux, uy, uz


def _reference_step(populations: Any, tau: float) -> Any:
    import numpy as np

    equilibrium = _equilibrium_numpy(*_reference_macroscopic(populations))
    post_collision = populations - (populations - equilibrium) / tau
    streamed = np.empty_like(post_collision)
    for direction, (cx, cy, cz) in enumerate(D3Q27_C):
        streamed[direction] = np.roll(
            post_collision[direction], shift=(cz, cy, cx), axis=(0, 1, 2)
        )
    return streamed


def _production_steps(initial: Any) -> tuple[Any, Any, Any]:
    import torch

    from tensorlbm.d3q27 import collide_bgk27, stream27_roll
    from tensorlbm.perf_buffers import LBMStepBuffer
    from tensorlbm.perf_solver import collide_bgk27_inplace, stream27_inplace

    populations = torch.tensor(initial, dtype=torch.float64)
    collided = collide_bgk27(populations, TAU)
    streamed = stream27_roll(collided)

    buffer = LBMStepBuffer.for_lattice(
        "D3Q27", *GRID, device="cpu", dtype=torch.float64
    )
    inplace = torch.tensor(initial, dtype=torch.float64)
    collide_bgk27_inplace(inplace, TAU, buffer)
    streamed_inplace = stream27_inplace(inplace, buffer)
    return (
        streamed.detach().cpu().numpy(),
        streamed_inplace.detach().cpu().numpy(),
        collided.detach().cpu().numpy(),
    )


def check_d3q27_step() -> dict[str, Any]:
    """Check one production D3Q27 BGK step against independent references."""

    import numpy as np
    import torch

    from tensorlbm.d3q27 import equilibrium27, macroscopic27

    initial = _initial_populations()
    got, got_inplace, collided = _production_steps(initial)
    reference = _reference_step(initial, TAU)
    if not bool(np.isfinite(got).all()) or not bool(np.isfinite(got_inplace).all()):
        raise AssertionError("D3Q27 step produced non-finite values")

    populations = torch.tensor(initial, dtype=torch.float64)
    rho, ux, uy, uz = macroscopic27(populations)
    reference_moments = _reference_macroscopic(initial)
    moment_error = max(
        float(np.max(np.abs(actual.detach().cpu().numpy() - expected)))
        for actual, expected in zip((rho, ux, uy, uz), reference_moments, strict=True)
    )
    reference_equilibrium = _equilibrium_numpy(*reference_moments)
    equilibrium_error = float(
        np.max(
            np.abs(
                equilibrium27(rho, ux, uy, uz).detach().cpu().numpy()
                - reference_equilibrium
            )
        )
    )

    mass_before = float(initial.sum())
    mass_after = float(got.sum())
    mass_relative_drift = abs(mass_after - mass_before) / abs(mass_before)
    momentum_before = np.stack(
        [sum(D3Q27_C[q][axis] * initial[q] for q in range(27)) for axis in range(3)]
    ).sum(axis=(1, 2, 3))
    momentum_after = np.stack(
        [sum(D3Q27_C[q][axis] * got[q] for q in range(27)) for axis in range(3)]
    ).sum(axis=(1, 2, 3))
    momentum_scale = max(
        float(np.sqrt(np.sum(momentum_before**2))),
        float(np.sqrt(np.sum(momentum_after**2))),
        1e-300,
    )
    momentum_relative_drift = float(
        np.sqrt(np.sum((momentum_after - momentum_before) ** 2)) / momentum_scale
    )
    collision_mass_relative_drift = abs(float(collided.sum()) - mass_before) / abs(mass_before)
    reference_error = float(np.max(np.abs(got - reference)))
    stream_inplace_error = float(np.max(np.abs(got - got_inplace)))
    min_population = float(got.min())
    for label, value in (
        ("moment", moment_error),
        ("equilibrium", equilibrium_error),
        ("mass drift", mass_relative_drift),
        ("momentum drift", momentum_relative_drift),
        ("collision mass drift", collision_mass_relative_drift),
        ("reference", reference_error),
        ("stream inplace", stream_inplace_error),
    ):
        if value > NUMERICAL_TOLERANCE:
            raise AssertionError(
                f"D3Q27 {label} error {value:.3e} exceeds {NUMERICAL_TOLERANCE:.1e}"
            )
    if min_population <= 0.0:
        raise AssertionError("D3Q27 step produced a non-positive population")

    return {
        "lattice": "D3Q27",
        "grid": list(GRID),
        "dtype": "float64",
        "tau": TAU,
        "directions": 27,
        "mass_before": mass_before,
        "mass_after": mass_after,
        "mass_relative_drift": mass_relative_drift,
        "momentum_relative_drift": momentum_relative_drift,
        "collision_mass_relative_drift": collision_mass_relative_drift,
        "moment_max_abs_error": moment_error,
        "equilibrium_max_abs_error": equilibrium_error,
        "reference_max_abs_error": reference_error,
        "stream_inplace_max_abs_error": stream_inplace_error,
        "min_population": min_population,
        "input_sha256": _sha256_array(initial),
        "output_sha256": _sha256_array(got),
        "output_values": got.reshape(-1).tolist(),
        "finite": True,
        "tolerance": NUMERICAL_TOLERANCE,
    }


def _skipped_step() -> dict[str, Any]:
    return {
        "name": D3Q27_NAME,
        "status": "SKIP",
        "duration_s": 0.0,
        "reason": "import check failed",
    }


def _worker_summary(d3q19: dict[str, Any], step: dict[str, Any]) -> dict[str, Any]:
    rows = [*d3q19["base"]["checks"], d3q19["d3q19_step"], step]
    return BASE.summarize(rows)


def run_worker(mode: str, threads: int = 1) -> dict[str, Any]:
    """Run one fresh worker; ``no_lapack`` must be started before imports."""

    _require(mode in MODES, "mode must be 'control' or 'no_lapack'")
    _require(type(threads) is int and threads >= 1, "threads must be a positive integer")
    D3Q19.BASE.SMOKE_THREADS = threads
    blocker: Any = None
    injection: dict[str, Any] = {
        "enabled": mode == "no_lapack",
        "patched_functions": [],
        "probe_calls": {},
        "probe_passed": None,
        "runtime_calls": {},
        "d3q27_runtime_calls": {},
    }
    if mode == "no_lapack":
        blocker = NO_LAPACK.LapackBlocker.install()
        injection["patched_functions"] = list(NO_LAPACK.LAPACK_LABELS)
        injection["probe_calls"] = blocker.probe()
        injection["probe_passed"] = True
        blocker.reset_runtime_calls()

    try:
        d3q19 = D3Q19.run_suite(threads=threads)
        if blocker is not None:
            injection["runtime_calls"] = blocker.snapshot()
            blocker.reset_runtime_calls()
        if d3q19["base"]["checks"][0]["status"] == "PASS":
            step = BASE.run_check(D3Q27_NAME, check_d3q27_step)
        else:
            step = _skipped_step()
        if blocker is not None:
            injection["d3q27_runtime_calls"] = blocker.snapshot()
    finally:
        if blocker is not None:
            blocker.restore()

    report = {
        "mode": mode,
        "injection": injection,
        "d3q19": d3q19,
        "d3q27_step": step,
        "summary": _worker_summary(d3q19, step),
    }
    _validate_worker(report, mode)
    return report


def _run_worker_subprocess(mode: str, threads: int) -> dict[str, Any]:
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(ROOT / "src")
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        environment[name] = "1"
    completed = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), "--worker", mode, "--threads", str(threads)],
        cwd=ROOT,
        env=environment,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    if completed.returncode != 0:
        raise RuntimeError(
            f"{mode} worker failed with rc={completed.returncode}: "
            f"{completed.stderr[-500:]}"
        )
    return _strict_json_loads(completed.stdout)


def _comparison(control: dict[str, Any], no_lapack: dict[str, Any]) -> dict[str, Any]:
    control_metrics = control["d3q27_step"]["metrics"]
    no_lapack_metrics = no_lapack["d3q27_step"]["metrics"]
    relative = _relative_difference(
        control_metrics["output_values"], no_lapack_metrics["output_values"]
    )
    control_d3q19 = control["d3q19"]["d3q19_step"]["metrics"]
    no_lapack_d3q19 = no_lapack["d3q19"]["d3q19_step"]["metrics"]
    base_statuses_equal = [row["status"] for row in control["d3q19"]["base"]["checks"]] == [
        row["status"] for row in no_lapack["d3q19"]["base"]["checks"]
    ]
    result = {
        "d3q27_output_relative_difference": relative,
        "d3q27_input_sha256_equal": control_metrics["input_sha256"] == no_lapack_metrics["input_sha256"],
        "d3q27_output_sha256_equal": control_metrics["output_sha256"] == no_lapack_metrics["output_sha256"],
        "d3q19_output_sha256_equal": control_d3q19["output_sha256"] == no_lapack_d3q19["output_sha256"],
        "base_statuses_equal": base_statuses_equal,
        "tolerance": NUMERICAL_TOLERANCE,
    }
    result["passed"] = bool(
        relative <= NUMERICAL_TOLERANCE
        and result["d3q27_input_sha256_equal"]
        and result["d3q27_output_sha256_equal"]
        and result["d3q19_output_sha256_equal"]
        and base_statuses_equal
    )
    return result


def _summary(control: dict[str, Any], no_lapack: dict[str, Any], comparison: dict[str, Any]) -> dict[str, Any]:
    overall = (
        control["summary"]["overall"] == "PASS"
        and no_lapack["summary"]["overall"] == "PASS"
        and comparison["passed"]
    )
    return {
        "total": 6,
        "passed": 6 if overall else min(control["summary"]["passed"], no_lapack["summary"]["passed"]),
        "failed": 0 if overall else 1,
        "skipped": 0 if overall else min(control["summary"]["skipped"], no_lapack["summary"]["skipped"]),
        "overall": "PASS" if overall else "FAIL",
        "control_overall": control["summary"]["overall"],
        "no_lapack_overall": no_lapack["summary"]["overall"],
        "comparison_overall": "PASS" if comparison["passed"] else "FAIL",
    }


def run_suite(threads: int = 1) -> dict[str, Any]:
    """Run isolated control and no-LAPACK workers and compare their outputs."""

    _require(type(threads) is int and threads >= 1, "threads must be a positive integer")
    started_at = _utc_now()
    started = time.perf_counter()
    control = _run_worker_subprocess("control", threads)
    no_lapack = _run_worker_subprocess("no_lapack", threads)
    comparison = _comparison(control, no_lapack)
    report = {
        "schema_version": SCHEMA_VERSION,
        "suite": SUITE_NAME,
        "started_at": started_at,
        "finished_at": _utc_now(),
        "duration_s": time.perf_counter() - started,
        "source": _source_identity(),
        "control": control,
        "no_lapack": no_lapack,
        "comparison": comparison,
        "summary": _summary(control, no_lapack, comparison),
    }
    validate_report(report)
    return report


def _validate_error(error: Any, field: str) -> None:
    _require(isinstance(error, dict), f"{field} must be an object")
    _require(set(error) == {"type", "message"}, f"{field} fields")
    _require(isinstance(error["type"], str) and error["type"], f"{field}.type")
    message = error["message"]
    _require(isinstance(message, str) and message, f"{field}.message")
    _require(len(message) <= 500 and "\n" not in message and "\r" not in message, f"{field}.message shape")
    for marker in ("/root/", "/home/", "/tmp/", "/workspace/"):
        _require(marker not in message, f"{field}.message contains an unredacted path")


def _validate_step_metrics(metrics: dict[str, Any]) -> None:
    expected = {
        "lattice", "grid", "dtype", "tau", "directions", "mass_before",
        "mass_after", "mass_relative_drift", "momentum_relative_drift",
        "collision_mass_relative_drift", "moment_max_abs_error",
        "equilibrium_max_abs_error", "reference_max_abs_error",
        "stream_inplace_max_abs_error", "min_population", "input_sha256",
        "output_sha256", "output_values", "finite", "tolerance",
    }
    _require(set(metrics) == expected, "d3q27_step metrics fields")
    _require(metrics["lattice"] == "D3Q27", "d3q27_step.lattice")
    _require(metrics["grid"] == list(GRID), "d3q27_step.grid")
    _require(all(_integer(item) for item in metrics["grid"]), "d3q27_step.grid types")
    _require(metrics["dtype"] == "float64", "d3q27_step.dtype")
    _require(_number(metrics["tau"]) and metrics["tau"] == TAU, "d3q27_step.tau")
    _require(_integer(metrics["directions"]) and metrics["directions"] == 27, "d3q27_step.directions")
    for key in ("mass_before", "mass_after"):
        _require(_number(metrics[key]) and metrics[key] > 0.0, f"d3q27_step.{key}")
    drift = metrics["mass_relative_drift"]
    _require(_number(drift) and 0.0 <= drift <= NUMERICAL_TOLERANCE, "d3q27_step.mass_relative_drift")
    expected_drift = abs(metrics["mass_after"] - metrics["mass_before"]) / abs(metrics["mass_before"])
    _require(abs(drift - expected_drift) <= 1e-15, "d3q27_step.mass_relative_drift consistency")
    for key in (
        "momentum_relative_drift",
        "collision_mass_relative_drift",
        "moment_max_abs_error",
        "equilibrium_max_abs_error",
        "reference_max_abs_error",
        "stream_inplace_max_abs_error",
    ):
        _require(
            _number(metrics[key]) and 0.0 <= metrics[key] <= NUMERICAL_TOLERANCE,
            f"d3q27_step.{key}",
        )
    _require(_number(metrics["min_population"]) and metrics["min_population"] > 0.0, "d3q27_step.min_population")
    for key in ("input_sha256", "output_sha256"):
        _require(isinstance(metrics[key], str) and _HASH_RE.fullmatch(metrics[key]), f"d3q27_step.{key}")
    values = metrics["output_values"]
    _require(isinstance(values, list) and len(values) == 27 * math.prod(GRID), "d3q27_step.output_values shape")
    _require(all(_number(item) for item in values), "d3q27_step.output_values types")
    _require(_sha256_array(values) == metrics["output_sha256"], "d3q27_step.output_sha256 consistency")
    _require(metrics["finite"] is True, "d3q27_step.finite")
    _require(_number(metrics["tolerance"]) and metrics["tolerance"] == NUMERICAL_TOLERANCE, "d3q27_step.tolerance")


def _validate_injection(injection: Any, mode: str) -> None:
    _require(isinstance(injection, dict), "injection object")
    _require(
        set(injection) == {
            "enabled", "patched_functions", "probe_calls", "probe_passed",
            "runtime_calls", "d3q27_runtime_calls",
        },
        "injection fields",
    )
    _require(injection["enabled"] is (mode == "no_lapack"), "injection.enabled")
    if mode == "control":
        _require(injection["patched_functions"] == [], "control injection patched_functions")
        _require(injection["probe_calls"] == {}, "control injection probe_calls")
        _require(injection["probe_passed"] is None, "control injection probe_passed")
        _require(injection["runtime_calls"] == {}, "control injection runtime_calls")
        _require(injection["d3q27_runtime_calls"] == {}, "control injection d3q27_runtime_calls")
        return

    _require(injection["patched_functions"] == list(NO_LAPACK.LAPACK_LABELS), "no_lapack injection patched_functions")
    _require(injection["probe_passed"] is True, "no_lapack injection probe_passed")
    probe_calls = injection["probe_calls"]
    _require(isinstance(probe_calls, dict) and set(probe_calls) == set(NO_LAPACK.LAPACK_LABELS), "no_lapack probe_calls keys")
    _require(all(_integer(value) and value == 1 for value in probe_calls.values()), "no_lapack probe_calls values")
    for key in ("runtime_calls", "d3q27_runtime_calls"):
        calls = injection[key]
        _require(isinstance(calls, dict) and set(calls) == set(NO_LAPACK.LAPACK_LABELS), f"no_lapack {key} keys")
        _require(all(_integer(value) and value >= 0 for value in calls.values()), f"no_lapack {key} values")
    runtime_calls = injection["runtime_calls"]
    _require(runtime_calls.get("torch.linalg.matrix_rank", 0) >= 1, "no_lapack fallback torch rank")
    _require(runtime_calls.get("torch.linalg.inv", 0) >= 1, "no_lapack fallback torch inverse")
    _require(runtime_calls.get("numpy.linalg.matrix_rank", 0) == 0, "no_lapack numpy rank")
    d3q27_calls = injection["d3q27_runtime_calls"]
    _require(d3q27_calls.get("torch.linalg.svdvals", 0) >= 1, "no_lapack D3Q27 rank fallback")
    _require(
        all(value == 0 for key, value in d3q27_calls.items() if key != "torch.linalg.svdvals"),
        "no_lapack D3Q27 unexpected runtime LAPACK calls",
    )


def _validate_worker(worker: Any, mode: str) -> None:
    _require(isinstance(worker, dict), "worker object")
    _require(set(worker) == {"mode", "injection", "d3q19", "d3q27_step", "summary"}, "worker fields")
    _require(worker["mode"] == mode, "worker mode")
    _ensure_finite(worker, "worker")
    _validate_injection(worker["injection"], mode)
    d3q19 = worker["d3q19"]
    D3Q19.validate_report(d3q19)
    step = worker["d3q27_step"]
    _require(isinstance(step, dict), "d3q27_step row")
    _require(step.get("name") == D3Q27_NAME, "d3q27_step name")
    _require(step.get("status") in {"PASS", "FAIL", "SKIP"}, "d3q27_step status")
    _require(_number(step.get("duration_s")) and step["duration_s"] >= 0.0, "d3q27_step.duration_s")
    import_passed = d3q19["base"]["checks"][0]["status"] == "PASS"
    if not import_passed:
        _require(step["status"] == "SKIP", "d3q27_step must skip after import failure")
    else:
        _require(step["status"] != "SKIP", "d3q27_step cannot skip after successful import")
    if step["status"] == "PASS":
        _require(set(step) == {"name", "status", "duration_s", "metrics"}, "d3q27_step PASS fields")
        _validate_step_metrics(step["metrics"])
    elif step["status"] == "FAIL":
        _require(set(step) == {"name", "status", "duration_s", "error"}, "d3q27_step FAIL fields")
        _validate_error(step["error"], "d3q27_step.error")
    else:
        _require(set(step) == {"name", "status", "duration_s", "reason"}, "d3q27_step SKIP fields")
        _require(step["duration_s"] == 0.0, "d3q27_step SKIP duration")
        _require(step["reason"] == "import check failed", "d3q27_step SKIP reason")
    _require(worker["summary"] == _worker_summary(d3q19, step), "worker summary")


def _parse_timestamp(value: Any, field: str) -> datetime:
    _require(isinstance(value, str) and value.strip(), f"{field} must be a string")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError(f"{field} must be ISO-8601") from exc
    _require(parsed.tzinfo is not None, f"{field} must include a timezone")
    return parsed


def validate_report(report: dict[str, Any]) -> None:
    """Validate the cumulative report and recompute all comparison gates."""

    _require(isinstance(report, dict), "report object")
    _require(
        set(report) == {
            "schema_version", "suite", "started_at", "finished_at", "duration_s",
            "source", "control", "no_lapack", "comparison", "summary",
        },
        "top-level fields",
    )
    _require(report["schema_version"] == SCHEMA_VERSION, "schema_version")
    _require(report["suite"] == SUITE_NAME, "suite")
    started = _parse_timestamp(report["started_at"], "started_at")
    finished = _parse_timestamp(report["finished_at"], "finished_at")
    _require(finished >= started, "finished_at must not precede started_at")
    _require(_number(report["duration_s"]) and report["duration_s"] >= 0.0, "duration_s")
    _ensure_finite(report)
    _require(report["source"] == _source_identity(), "source identity")
    _validate_worker(report["control"], "control")
    _validate_worker(report["no_lapack"], "no_lapack")
    comparison = _comparison(report["control"], report["no_lapack"])
    _require(report["comparison"] == comparison, "comparison")
    _require(report["summary"] == _summary(report["control"], report["no_lapack"], comparison), "summary")
    if report["summary"]["overall"] == "PASS":
        _require(report["summary"]["passed"] == report["summary"]["total"] == 6, "summary pass count")
        _require(report["summary"]["failed"] == report["summary"]["skipped"] == 0, "summary failure count")


def _stable_report(report: dict[str, Any]) -> Any:
    stable = copy.deepcopy(report)
    if isinstance(stable, dict):
        for key in ("started_at", "finished_at", "duration_s"):
            stable.pop(key, None)
        for key, value in list(stable.items()):
            stable[key] = _stable_report(value)
    elif isinstance(stable, list):
        stable = [_stable_report(item) for item in stable]
    return stable


def _diff(expected: Any, actual: Any, path: str = "$") -> list[str]:
    if type(expected) is not type(actual):
        return [f"{path}: type {type(expected).__name__} != {type(actual).__name__}"]
    if isinstance(expected, dict):
        mismatches: list[str] = []
        for key in sorted(set(expected) - set(actual)):
            mismatches.append(f"{path}.{key}: missing")
        for key in sorted(set(actual) - set(expected)):
            mismatches.append(f"{path}.{key}: unexpected")
        for key in sorted(set(expected) & set(actual)):
            mismatches.extend(_diff(expected[key], actual[key], f"{path}.{key}"))
        return mismatches
    if isinstance(expected, list):
        if len(expected) != len(actual):
            return [f"{path}: length {len(expected)} != {len(actual)}"]
        mismatches = []
        for index, (left, right) in enumerate(zip(expected, actual, strict=True)):
            mismatches.extend(_diff(left, right, f"{path}[{index}]"))
        return mismatches
    return [] if expected == actual else [f"{path}: {expected!r} != {actual!r}"]


def check_evidence(path: Path, threads: int = 1) -> dict[str, Any]:
    """Strictly validate a saved report and replay both isolated workers."""

    raw = path.read_bytes()
    saved = _strict_json_loads(raw.decode("utf-8"))
    validate_report(saved)
    fresh = run_suite(threads=threads)
    mismatches = _diff(_stable_report(fresh), _stable_report(saved))
    return {
        "ok": not mismatches,
        "evidence": path.name,
        "evidence_sha256": hashlib.sha256(raw).hexdigest(),
        "mismatches": mismatches,
        "checked_checks_per_mode": 6,
        "checked_worker_runs": 2,
        "saved_overall": saved["summary"]["overall"],
        "fresh_overall": fresh["summary"]["overall"],
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="also write the JSON report")
    parser.add_argument("--threads", type=int, default=1, help="positive thread count")
    parser.add_argument("--check", type=Path, help="validate and replay a saved report")
    parser.add_argument("--worker", choices=MODES, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.threads < 1:
        parser.error("--threads must be positive")
    if args.worker is not None:
        if args.output is not None or args.check is not None:
            parser.error("--worker cannot be combined with --output or --check")
        report = run_worker(args.worker, args.threads)
        sys.stdout.write(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n")
        return 0 if report["summary"]["overall"] == "PASS" else 1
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
