"""Fresh-process no-LAPACK smoke test for the D3Q27 cumulant import chain.

The control and fault-injected workers import :mod:`tensorlbm.cumulant` in
separate processes.  The fault-injected worker disables the public LAPACK
entry points before the import, then verifies the two D3Q27 moment bases and a
small deterministic cumulant collision.  Results are JSON-only so the same
artifact can be audited without rerunning the suite.
"""

from __future__ import annotations

import argparse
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
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
BASE_SMOKE_PATH = Path(__file__).with_name(
    "theme_siteadapt_1229_2214_54_no_lapack_smoke.py"
)
SCHEMA_VERSION = "1.0"
SUITE_NAME = "tensorlbm.d3q27_cumulant_no_lapack_smoke"
WORKER_SUITE_NAME = SUITE_NAME + ".worker"
CHECK_NAMES = ("import", "d3q27_mrt", "cumulant_moment", "collision")
TOLERANCE = 1e-12
GRID = [2, 3, 4]
TAU = 0.8
_HASH_RE = re.compile(r"^[0-9a-f]{64}$")


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _load_base_smoke() -> Any:
    spec = importlib.util.spec_from_file_location("_cumulant_no_lapack_base", BASE_SMOKE_PATH)
    _require(spec is not None and spec.loader is not None, "base smoke module unavailable")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _sha256_array(array: Any) -> str:
    import numpy as np

    contiguous = np.ascontiguousarray(array, dtype=np.float64)
    return hashlib.sha256(contiguous.tobytes()).hexdigest()


def _relative_difference(left: Any, right: Any) -> float:
    import numpy as np

    a = np.asarray(left, dtype=np.float64)
    b = np.asarray(right, dtype=np.float64)
    _require(a.shape == b.shape, "comparison shape mismatch")
    numerator = math.sqrt(float(np.sum((a - b) ** 2)))
    denominator = max(
        math.sqrt(float(np.sum(a**2))),
        math.sqrt(float(np.sum(b**2))),
        1e-300,
    )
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
        _require(
            value is None or isinstance(value, (str, int, bool)),
            f"{path}: unsupported JSON value",
        )


def _validate_hash(value: Any, name: str) -> None:
    _require(isinstance(value, str) and _HASH_RE.fullmatch(value) is not None, name)


def _validate_square_values(value: Any, size: int, name: str) -> None:
    _require(isinstance(value, list) and len(value) == size, f"{name}: row count")
    for row in value:
        _require(isinstance(row, list) and len(row) == size, f"{name}: column count")
        _require(all(type(item) in (int, float) for item in row), f"{name}: value type")
        _require(all(math.isfinite(float(item)) for item in row), f"{name}: finite values")


def _matrix_metrics(matrix: Any, inverse: Any) -> dict[str, Any]:
    import numpy as np

    from tensorlbm.linalg_safe import rank_f64

    array = np.asarray(matrix, dtype=np.float64)
    inverse_array = np.asarray(inverse, dtype=np.float64)
    _require(array.shape == (27, 27), "matrix shape")
    _require(inverse_array.shape == (27, 27), "inverse shape")
    identity = np.eye(27, dtype=np.float64)
    left = float(np.max(np.abs(array @ inverse_array - identity)))
    right = float(np.max(np.abs(inverse_array @ array - identity)))
    return {
        "shape": [27, 27],
        "rank": rank_f64(array),
        "two_sided_residual_max": max(left, right),
        "tolerance": TOLERANCE,
        "matrix_sha256": _sha256_array(array),
        "inverse_sha256": _sha256_array(inverse_array),
        "inverse_values": inverse_array.tolist(),
    }


def _collision_metrics() -> dict[str, Any]:
    import numpy as np
    import torch

    from tensorlbm.cumulant import collide_cumulant_geier_d3q27
    from tensorlbm.d3q27 import equilibrium27, macroscopic27

    torch.set_num_threads(1)
    nz, ny, nx = GRID
    z = torch.linspace(-0.5, 0.5, nz, dtype=torch.float64).reshape(nz, 1, 1)
    y = torch.linspace(-0.5, 0.5, ny, dtype=torch.float64).reshape(1, ny, 1)
    x = torch.linspace(-0.5, 0.5, nx, dtype=torch.float64).reshape(1, 1, nx)
    rho = 1.0 + 0.01 * (x + 2.0 * y - z)
    ux = 0.02 * torch.cos(2.0 * math.pi * y) * torch.ones_like(rho)
    uy = 0.01 * torch.sin(2.0 * math.pi * z) * torch.ones_like(rho)
    uz = -0.005 * torch.cos(2.0 * math.pi * x) * torch.ones_like(rho)
    populations = equilibrium27(rho, ux, uy, uz)
    index = torch.arange(populations.numel(), dtype=torch.float64).reshape_as(populations)
    populations = populations + 1e-4 * torch.sin(0.17 * (index + 1.0))

    before = macroscopic27(populations)
    output = collide_cumulant_geier_d3q27(populations, tau=TAU)
    after = macroscopic27(output)
    mass_before = before[0]
    mass_after = after[0]
    momentum_before = torch.stack([before[0] * before[i] for i in range(1, 4)])
    momentum_after = torch.stack([after[0] * after[i] for i in range(1, 4)])
    mass_drift = float(
        ((mass_after - mass_before).abs().max() / mass_before.abs().max().clamp_min(1e-300)).item()
    )
    momentum_drift = float(
        (
            (momentum_after - momentum_before).abs().max()
            / momentum_before.abs().max().clamp_min(1e-300)
        ).item()
    )
    array = output.detach().cpu().numpy().astype(np.float64, copy=False)
    return {
        "grid": list(GRID),
        "tau": TAU,
        "finite": bool(torch.isfinite(output).all().item()),
        "mass_relative_drift": mass_drift,
        "momentum_relative_drift": momentum_drift,
        "tolerance": TOLERANCE,
        "output_sha256": _sha256_array(array),
        "output_values": array.reshape(-1).tolist(),
    }


def _worker_report(mode: str) -> dict[str, Any]:
    _require(mode in ("control", "no_lapack"), "worker mode")
    base = _load_base_smoke()
    blocker = base.LapackBlocker.install() if mode == "no_lapack" else None
    try:
        if blocker is not None:
            blocker.probe()
            blocker.reset_runtime_calls()

        import tensorlbm.cumulant as cumulant
        import tensorlbm.d3q27 as d3q27

        import numpy as np

        mrt = _matrix_metrics(d3q27._M_D3Q27_DATA, d3q27._M_D3Q27_INV_DATA)
        moment = _matrix_metrics(cumulant._M_DATA, cumulant._M_INV_DATA)
        collision = _collision_metrics()
        checks = [
            {
                "name": "import",
                "status": "PASS",
                "metrics": {
                    "cumulant_imported": True,
                    "d3q27_imported": True,
                    "collision_symbol_present": callable(cumulant.collide_cumulant_geier_d3q27),
                },
            },
            {"name": "d3q27_mrt", "status": "PASS", "metrics": mrt},
            {"name": "cumulant_moment", "status": "PASS", "metrics": moment},
            {"name": "collision", "status": "PASS", "metrics": collision},
        ]
        return {
            "schema_version": SCHEMA_VERSION,
            "suite": WORKER_SUITE_NAME,
            "mode": mode,
            "checks": checks,
            "runtime_lapack_calls": blocker.snapshot() if blocker is not None else {},
            "environment": {
                "numpy_version": np.__version__,
                "torch_version": __import__("torch").__version__,
                "torch_num_threads": int(__import__("torch").get_num_threads()),
            },
        }
    finally:
        if blocker is not None:
            blocker.restore()


def _check_metrics(report: dict[str, Any], name: str) -> dict[str, Any]:
    for row in report["checks"]:
        if row["name"] == name:
            _require(row["status"] == "PASS", f"{name}: check status")
            return row["metrics"]
    raise ValueError(f"{name}: missing check")



def _validate_runtime_calls(calls: Any, expected_mode: str) -> None:
    _require(isinstance(calls, dict), "runtime_lapack_calls object")
    for key, value in calls.items():
        _require(isinstance(key, str), "runtime_lapack_calls key")
        _require(type(value) is int and value >= 0, "runtime_lapack_calls value")
    if expected_mode == "no_lapack":
        _require(calls.get("torch.linalg.matrix_rank", 0) >= 2, "fallback.torch_rank_calls")
        _require(calls.get("numpy.linalg.matrix_rank", 0) == 0, "fallback.numpy_rank_calls")
        _require(calls.get("torch.linalg.inv", 0) >= 1, "fallback.torch_inv_calls")
        _require(calls.get("numpy.linalg.inv", 0) >= 1, "fallback.numpy_inv_calls")
    else:
        _require(calls == {}, "control runtime_lapack_calls")

def _validate_worker_report(report: dict[str, Any], expected_mode: str) -> None:
    _require(isinstance(report, dict), "worker report object")
    _require(report.get("schema_version") == SCHEMA_VERSION, "worker schema_version")
    _require(report.get("suite") == WORKER_SUITE_NAME, "worker suite")
    _require(report.get("mode") == expected_mode, "worker mode")
    _ensure_finite(report, "worker")
    checks = report.get("checks")
    _require(isinstance(checks, list), "worker checks")
    _require(tuple(row.get("name") for row in checks) == CHECK_NAMES, "worker check names")
    _require(all(row.get("status") == "PASS" for row in checks), "worker check status")

    imported = _check_metrics(report, "import")
    _require(imported.get("cumulant_imported") is True, "import.cumulant_imported")
    _require(imported.get("d3q27_imported") is True, "import.d3q27_imported")
    _require(imported.get("collision_symbol_present") is True, "import.collision_symbol_present")

    for name in ("d3q27_mrt", "cumulant_moment"):
        metrics = _check_metrics(report, name)
        _require(metrics.get("shape") == [27, 27], f"{name}.shape")
        _require(metrics.get("rank") == 27, f"{name}.rank")
        _require(
            float(metrics.get("two_sided_residual_max", math.inf)) <= TOLERANCE,
            f"{name}.two_sided_residual_max",
        )
        _require(metrics.get("tolerance") == TOLERANCE, f"{name}.tolerance")
        _validate_hash(metrics.get("matrix_sha256"), f"{name}.matrix_sha256")
        _validate_hash(metrics.get("inverse_sha256"), f"{name}.inverse_sha256")
        _validate_square_values(metrics.get("inverse_values"), 27, f"{name}.inverse_values")

    collision = _check_metrics(report, "collision")
    _require(collision.get("grid") == GRID, "collision.grid")
    _require(collision.get("tau") == TAU, "collision.tau")
    _require(collision.get("finite") is True, "collision.finite")
    _require(
        float(collision.get("mass_relative_drift", math.inf)) <= TOLERANCE,
        "collision.mass_relative_drift",
    )
    _require(
        float(collision.get("momentum_relative_drift", math.inf)) <= TOLERANCE,
        "collision.momentum_relative_drift",
    )
    _require(collision.get("tolerance") == TOLERANCE, "collision.tolerance")
    _validate_hash(collision.get("output_sha256"), "collision.output_sha256")
    values = collision.get("output_values")
    _require(isinstance(values, list) and len(values) == 27 * math.prod(GRID), "collision.values")
    _require(all(type(item) in (int, float) and math.isfinite(item) for item in values), "collision.finite_values")

    _validate_runtime_calls(report.get("runtime_lapack_calls"), expected_mode)


def _redact_error(exc: BaseException) -> str:
    text = str(exc).splitlines()[0] if str(exc) else type(exc).__name__
    for marker in (str(ROOT), str(Path.home())):
        text = text.replace(marker, ".")
    return text[:500]


def _run_worker(mode: str) -> dict[str, Any]:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")
    env["TENSORLBM_CUMULANT_NO_LAPACK_MODE"] = mode
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        env[name] = "1"
    proc = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), "--worker"],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"{mode} worker rc={proc.returncode}: {_redact_error(RuntimeError(proc.stderr))}")
    lines = [line for line in proc.stdout.splitlines() if line.strip()]
    _require(bool(lines), f"{mode} worker produced no report")
    try:
        report = json.loads(lines[-1])
    except json.JSONDecodeError as exc:
        raise ValueError(f"{mode} worker returned invalid JSON") from exc
    _validate_worker_report(report, mode)
    return report


def _build_comparison(control: dict[str, Any], no_lapack: dict[str, Any]) -> dict[str, Any]:
    control_mrt = _check_metrics(control, "d3q27_mrt")
    no_lapack_mrt = _check_metrics(no_lapack, "d3q27_mrt")
    control_moment = _check_metrics(control, "cumulant_moment")
    no_lapack_moment = _check_metrics(no_lapack, "cumulant_moment")
    control_collision = _check_metrics(control, "collision")
    no_lapack_collision = _check_metrics(no_lapack, "collision")
    mrt_difference = _relative_difference(
        control_mrt["inverse_values"], no_lapack_mrt["inverse_values"]
    )
    moment_difference = _relative_difference(
        control_moment["inverse_values"], no_lapack_moment["inverse_values"]
    )
    collision_difference = _relative_difference(
        control_collision["output_values"], no_lapack_collision["output_values"]
    )
    passed = max(mrt_difference, moment_difference, collision_difference) <= TOLERANCE
    return {
        "d3q27_inverse_relative_difference": mrt_difference,
        "cumulant_inverse_relative_difference": moment_difference,
        "collision_output_relative_difference": collision_difference,
        "relative_tolerance": TOLERANCE,
        "passed": passed,
    }


def run_suite() -> dict[str, Any]:
    started = time.perf_counter()
    started_at = _utc_now()
    control = _run_worker("control")
    no_lapack = _run_worker("no_lapack")
    comparison = _build_comparison(control, no_lapack)
    checks = control["checks"] + no_lapack["checks"]
    passed = sum(row["status"] == "PASS" for row in checks)
    failed = sum(row["status"] == "FAIL" for row in checks)
    skipped = sum(row["status"] == "SKIP" for row in checks)
    overall = "PASS" if comparison["passed"] and failed == 0 and skipped == 0 else "FAIL"
    return {
        "schema_version": SCHEMA_VERSION,
        "suite": SUITE_NAME,
        "started_at": started_at,
        "finished_at": _utc_now(),
        "duration_s": time.perf_counter() - started,
        "checks": checks,
        "comparison": comparison,
        "runtime_lapack_calls": {
            "control": control["runtime_lapack_calls"],
            "no_lapack": no_lapack["runtime_lapack_calls"],
        },
        "summary": {
            "overall": overall,
            "passed": passed,
            "failed": failed,
            "skipped": skipped,
        },
    }


def validate_report(report: dict[str, Any]) -> None:
    _require(isinstance(report, dict), "report object")
    _require(report.get("schema_version") == SCHEMA_VERSION, "schema_version")
    _require(report.get("suite") == SUITE_NAME, "suite")
    _ensure_finite(report, "report")
    _require(isinstance(report.get("started_at"), str) and report["started_at"], "started_at")
    _require(isinstance(report.get("finished_at"), str) and report["finished_at"], "finished_at")
    _require(
        isinstance(report.get("duration_s"), (int, float)) and report["duration_s"] >= 0.0,
        "duration_s",
    )
    checks = report.get("checks")
    _require(isinstance(checks, list) and len(checks) == 8, "checks")
    _require(
        tuple(row.get("name") for row in checks) == CHECK_NAMES + CHECK_NAMES,
        "check names",
    )
    _require(all(row.get("status") == "PASS" for row in checks), "check status")
    calls = report.get("runtime_lapack_calls")
    _require(isinstance(calls, dict), "runtime_lapack_calls")
    _validate_runtime_calls(calls.get("control"), "control")
    _validate_runtime_calls(calls.get("no_lapack"), "no_lapack")
    comparison = report.get("comparison")
    _require(isinstance(comparison, dict), "comparison")
    _require(comparison.get("passed") is True, "comparison.passed")
    _require(comparison.get("relative_tolerance") == TOLERANCE, "comparison.tolerance")
    for key in (
        "d3q27_inverse_relative_difference",
        "cumulant_inverse_relative_difference",
        "collision_output_relative_difference",
    ):
        _require(float(comparison.get(key, math.inf)) <= TOLERANCE, f"comparison.{key}")
    summary = report.get("summary")
    _require(isinstance(summary, dict), "summary")
    _require(summary.get("overall") == "PASS", "summary.overall")
    _require(summary.get("passed") == 8, "summary.passed")
    _require(summary.get("failed") == 0, "summary.failed")
    _require(summary.get("skipped") == 0, "summary.skipped")


def _summary_view(report: dict[str, Any]) -> dict[str, Any]:
    return {
        "suite": report["suite"],
        "summary": report["summary"],
        "comparison": report["comparison"],
        "duration_s": report["duration_s"],
        "no_lapack_runtime_calls": report["runtime_lapack_calls"]["no_lapack"],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--pretty", action="store_true")
    args = parser.parse_args(argv)
    if args.worker:
        mode = os.environ.get("TENSORLBM_CUMULANT_NO_LAPACK_MODE", "")
        report = _worker_report(mode)
        _validate_worker_report(report, mode)
        print(json.dumps(report, ensure_ascii=False, separators=(",", ":")))
        return 0
    report = run_suite()
    validate_report(report)
    text = json.dumps(report, ensure_ascii=False, indent=2 if args.pretty else None)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    print(json.dumps(_summary_view(report), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
