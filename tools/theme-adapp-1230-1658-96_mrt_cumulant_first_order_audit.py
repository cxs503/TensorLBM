"""Strict audit for the first-order MRT/cumulant GEMM AD evidence bundle.

The original T03 harness records useful scalar comparisons, but its archived
JSON has no machine-enforced schema, no duplicate-key/non-finite rejection, and
no check that derived relative errors agree with the stored AD/FD scalars.  This
auditor reconstructs every derivable metric, optionally regenerates the bundle
from the current harness, and exercises a predeclared mutation set against both
the legacy summary-only gate and the strict gate.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import math
import platform
import sys
from pathlib import Path
from typing import Any, Callable

import torch

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT, ROOT / "src"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

TASK_KEY = "theme-adapp-1230-1658-96"
SCHEMA = "tensorlbm.adapp.mrt-cumulant-first-order/v1"
AUDIT_SCHEMA = "tensorlbm.adapp.mrt-cumulant-first-order-audit/v1"
DEFAULT_INPUT = ROOT / "docs" / "theme_adapp_1229_1635_90" / "results.json"
DEFAULT_OUTPUT = ROOT / "docs" / TASK_KEY
HARNESS = ROOT / "examples" / "theme_adapp_1229_1635_90_mrt_cumulant_ad.py"
SOURCE_PATHS = {
    "autograd_path.py": ROOT / "src" / "tensorlbm" / "autograd_path.py",
    "gemm_step.py": ROOT / "src" / "tensorlbm" / "gemm_step.py",
    "gemm_collision.py": ROOT / "src" / "tensorlbm" / "gemm_collision.py",
    "cumulant.py": ROOT / "src" / "tensorlbm" / "cumulant.py",
    "solver3d.py": ROOT / "src" / "tensorlbm" / "solver3d.py",
}

EXPECTED_CONFIG = {
    "lattice": "D3Q19",
    "grid": [4, 4, 4],
    "steps": 3,
    "dtype": "float64",
    "seed": 20261229,
    "tau": 0.8,
    "fd_steps": [1.0e-4, 1.0e-5],
    "loss": "sum(probe * f_final), seeded fixed probe weights",
}
EXPECTED_THRESHOLDS = {
    "forward_rel": 1.0e-12,
    "grad_rel_vs_eager": 1.0e-9,
    "ad_vs_fd_rel": 1.0e-6,
}
PARITY_CASES = {
    "mrt_periodic": False,
    "cumulant_periodic": False,
    "mrt_mask": True,
    "cumulant_mask": True,
}
AD_CASES = (
    ("mrt", "tau", 0.8),
    ("mrt", "s_e", 1.19),
    ("cumulant", "tau", 0.8),
    ("cumulant", "omega_b", 1.3),
    ("cumulant", "omega_even", 1.1),
)
RATE_CASES = ("mrt.s_e", "cumulant.omega_b", "cumulant.omega_even")
TOP_KEYS = {
    "task",
    "config",
    "thresholds",
    "forward_gradient_parity",
    "ad_vs_fd",
    "rate_gradient_parity_vs_eager",
    "omega_odd",
    "bgk_default",
    "verdict",
}
CONFIG_KEYS = set(EXPECTED_CONFIG)
THRESHOLD_KEYS = set(EXPECTED_THRESHOLDS)
PARITY_KEYS = {
    "forward_max_abs",
    "forward_max_rel",
    "grad_f_max_abs",
    "grad_f_max_rel",
    "grad_tau_gemm",
    "grad_tau_eager",
    "grad_tau_rel",
    "mask",
}
AD_KEYS = {
    "collision",
    "param",
    "value",
    "ad",
    "fd_h1e-04",
    "rel_h1e-04",
    "fd_h1e-05",
    "rel_h1e-05",
}
RATE_KEYS = {"gemm", "eager", "rel"}
OMEGA_KEYS = {"max_abs_diff_1.0_vs_1.4", "output_requires_grad", "note"}
BGK_KEYS = {"default_vs_explicit_bgk_max_abs", "default_vs_legacy_compose_max_abs"}
VERDICT_KEYS = {"checks", "passed", "pass"}
RECOMPUTE_ABS_TOL = 1.0e-12


class EvidenceError(ValueError):
    """Raised when an evidence record violates the predeclared contract."""


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _repo_rel(path: Path) -> str:
    try:
        return path.resolve().relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return path.name


def _reject_constant(value: str) -> None:
    raise EvidenceError(f"non-finite JSON constant: {value}")


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise EvidenceError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def load_evidence(path: Path) -> dict[str, Any]:
    """Load strict JSON, rejecting duplicate keys and non-finite constants."""

    try:
        payload = json.loads(
            path.read_text(encoding="utf-8"),
            parse_constant=_reject_constant,
            object_pairs_hook=_unique_object,
        )
    except EvidenceError:
        raise
    except Exception as exc:
        raise EvidenceError(f"cannot parse JSON: {type(exc).__name__}") from exc
    if not isinstance(payload, dict):
        raise EvidenceError("top-level JSON value must be an object")
    return payload


def _exact_keys(value: Any, expected: set[str], label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise EvidenceError(f"{label} must be an object")
    actual = set(value)
    if actual != expected:
        missing = sorted(expected - actual)
        extra = sorted(actual - expected)
        raise EvidenceError(f"{label} keys mismatch: missing={missing}, extra={extra}")
    return value


def _number(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise EvidenceError(f"{label} must be a real number")
    result = float(value)
    if not math.isfinite(result):
        raise EvidenceError(f"{label} must be finite")
    return result


def _integer(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise EvidenceError(f"{label} must be an integer")
    return value


def _bool(value: Any, label: str) -> bool:
    if not isinstance(value, bool):
        raise EvidenceError(f"{label} must be a JSON boolean")
    return value


def _string(value: Any, label: str) -> str:
    if not isinstance(value, str):
        raise EvidenceError(f"{label} must be a string")
    return value


def _close(got: Any, expected: float, label: str, *, abs_tol: float = RECOMPUTE_ABS_TOL) -> float:
    value = _number(got, label)
    if not math.isclose(value, expected, rel_tol=1.0e-12, abs_tol=abs_tol):
        raise EvidenceError(f"{label} mismatch: got={value!r}, expected={expected!r}")
    return value


def _exact_number(got: Any, expected: float, label: str) -> float:
    return _close(got, expected, label, abs_tol=0.0)


def _relative(got: float, reference: float) -> float:
    return abs(got - reference) / max(abs(reference), 1.0e-300)


def _nonnegative(value: float, label: str) -> float:
    if value < 0.0:
        raise EvidenceError(f"{label} must be non-negative")
    return value


def _validate_config(config: Any) -> None:
    cfg = _exact_keys(config, CONFIG_KEYS, "config")
    if _string(cfg["lattice"], "config.lattice") != EXPECTED_CONFIG["lattice"]:
        raise EvidenceError("config.lattice mismatch")
    grid = cfg["grid"]
    if not isinstance(grid, list) or len(grid) != 3:
        raise EvidenceError("config.grid must be a three-element list")
    if [_integer(v, f"config.grid[{i}]") for i, v in enumerate(grid)] != EXPECTED_CONFIG["grid"]:
        raise EvidenceError("config.grid mismatch")
    if _integer(cfg["steps"], "config.steps") != EXPECTED_CONFIG["steps"]:
        raise EvidenceError("config.steps mismatch")
    if _string(cfg["dtype"], "config.dtype") != EXPECTED_CONFIG["dtype"]:
        raise EvidenceError("config.dtype mismatch")
    if _integer(cfg["seed"], "config.seed") != EXPECTED_CONFIG["seed"]:
        raise EvidenceError("config.seed mismatch")
    _exact_number(cfg["tau"], EXPECTED_CONFIG["tau"], "config.tau")
    fd_steps = cfg["fd_steps"]
    if not isinstance(fd_steps, list) or len(fd_steps) != 2:
        raise EvidenceError("config.fd_steps must be a two-element list")
    for i, (got, expected) in enumerate(zip(fd_steps, EXPECTED_CONFIG["fd_steps"])):
        _exact_number(got, expected, f"config.fd_steps[{i}]")
    if _string(cfg["loss"], "config.loss") != EXPECTED_CONFIG["loss"]:
        raise EvidenceError("config.loss mismatch")


def _validate_thresholds(thresholds: Any) -> None:
    values = _exact_keys(thresholds, THRESHOLD_KEYS, "thresholds")
    for key, expected in EXPECTED_THRESHOLDS.items():
        _exact_number(values[key], expected, f"thresholds.{key}")


def _validate_parity(payload: dict[str, Any]) -> list[bool]:
    rows = _exact_keys(payload["forward_gradient_parity"], set(PARITY_CASES), "forward_gradient_parity")
    checks: list[bool] = []
    for name, expected_mask in PARITY_CASES.items():
        row = _exact_keys(rows[name], PARITY_KEYS, f"forward_gradient_parity.{name}")
        values = {key: _number(row[key], f"forward_gradient_parity.{name}.{key}") for key in PARITY_KEYS - {"mask"}}
        if _bool(row["mask"], f"forward_gradient_parity.{name}.mask") is not expected_mask:
            raise EvidenceError(f"forward_gradient_parity.{name}.mask mismatch")
        for key in ("forward_max_abs", "forward_max_rel", "grad_f_max_abs", "grad_f_max_rel", "grad_tau_rel"):
            _nonnegative(values[key], f"forward_gradient_parity.{name}.{key}")
        if values["forward_max_abs"] == 0.0 and values["forward_max_rel"] != 0.0:
            raise EvidenceError(f"forward_gradient_parity.{name}.forward_max_rel inconsistent with zero absolute error")
        if values["forward_max_abs"] > 0.0 and values["forward_max_rel"] == 0.0:
            raise EvidenceError(f"forward_gradient_parity.{name}.forward_max_rel inconsistent with non-zero absolute error")
        if values["grad_f_max_abs"] == 0.0 and values["grad_f_max_rel"] != 0.0:
            raise EvidenceError(f"forward_gradient_parity.{name}.grad_f_max_rel inconsistent with zero absolute error")
        if values["grad_f_max_abs"] > 0.0 and values["grad_f_max_rel"] == 0.0:
            raise EvidenceError(f"forward_gradient_parity.{name}.grad_f_max_rel inconsistent with non-zero absolute error")
        expected_tau_rel = _relative(values["grad_tau_gemm"], values["grad_tau_eager"])
        _close(values["grad_tau_rel"], expected_tau_rel, f"forward_gradient_parity.{name}.grad_tau_rel")
        checks.extend(
            [
                values["forward_max_rel"] <= EXPECTED_THRESHOLDS["forward_rel"],
                values["grad_f_max_rel"] <= EXPECTED_THRESHOLDS["grad_rel_vs_eager"],
                values["grad_tau_rel"] <= EXPECTED_THRESHOLDS["grad_rel_vs_eager"],
            ]
        )
    return checks


def _validate_ad_rows(payload: dict[str, Any]) -> list[bool]:
    rows = payload["ad_vs_fd"]
    if not isinstance(rows, list) or len(rows) != len(AD_CASES):
        raise EvidenceError("ad_vs_fd must contain exactly five rows")
    checks: list[bool] = []
    for index, (row, expected_case) in enumerate(zip(rows, AD_CASES)):
        label = f"ad_vs_fd[{index}]"
        item = _exact_keys(row, AD_KEYS, label)
        collision = _string(item["collision"], f"{label}.collision")
        param = _string(item["param"], f"{label}.param")
        value = _number(item["value"], f"{label}.value")
        if (collision, param) != expected_case[:2]:
            raise EvidenceError(f"{label} case mismatch")
        _exact_number(value, expected_case[2], f"{label}.value")
        ad = _number(item["ad"], f"{label}.ad")
        if ad == 0.0:
            raise EvidenceError(f"{label}.ad must be non-zero")
        for h in (1.0e-4, 1.0e-5):
            suffix = f"h{h:.0e}"
            fd = _number(item[f"fd_{suffix}"], f"{label}.fd_{suffix}")
            rel = _nonnegative(_number(item[f"rel_{suffix}"], f"{label}.rel_{suffix}"), f"{label}.rel_{suffix}")
            if fd == 0.0:
                raise EvidenceError(f"{label}.fd_{suffix} must be non-zero")
            expected_rel = _relative(ad, fd)
            _close(rel, expected_rel, f"{label}.rel_{suffix}")
            checks.append(rel <= EXPECTED_THRESHOLDS["ad_vs_fd_rel"])
    return checks


def _validate_rate_rows(payload: dict[str, Any]) -> list[bool]:
    rows = _exact_keys(payload["rate_gradient_parity_vs_eager"], set(RATE_CASES), "rate_gradient_parity_vs_eager")
    checks: list[bool] = []
    for name in RATE_CASES:
        label = f"rate_gradient_parity_vs_eager.{name}"
        row = _exact_keys(rows[name], RATE_KEYS, label)
        gemm = _number(row["gemm"], f"{label}.gemm")
        eager = _number(row["eager"], f"{label}.eager")
        rel = _nonnegative(_number(row["rel"], f"{label}.rel"), f"{label}.rel")
        expected_rel = _relative(gemm, eager)
        _close(rel, expected_rel, f"{label}.rel")
        checks.append(rel <= EXPECTED_THRESHOLDS["grad_rel_vs_eager"])
    return checks


def _validate_omega(payload: dict[str, Any]) -> list[bool]:
    row = _exact_keys(payload["omega_odd"], OMEGA_KEYS, "omega_odd")
    max_abs = _number(row["max_abs_diff_1.0_vs_1.4"], "omega_odd.max_abs_diff_1.0_vs_1.4")
    requires_grad = _bool(row["output_requires_grad"], "omega_odd.output_requires_grad")
    note = _string(row["note"], "omega_odd.note")
    if note != "omega_odd is accepted by collide_cumulant_d3q19 but unused in its body":
        raise EvidenceError("omega_odd.note mismatch")
    return [max_abs == 0.0, not requires_grad]


def _validate_bgk(payload: dict[str, Any]) -> list[bool]:
    row = _exact_keys(payload["bgk_default"], BGK_KEYS, "bgk_default")
    explicit = _number(row["default_vs_explicit_bgk_max_abs"], "bgk_default.default_vs_explicit_bgk_max_abs")
    legacy = _number(row["default_vs_legacy_compose_max_abs"], "bgk_default.default_vs_legacy_compose_max_abs")
    return [explicit == 0.0, legacy == 0.0]


def validate_evidence(payload: dict[str, Any]) -> dict[str, Any]:
    """Validate the complete evidence contract and recompute its summary."""

    _exact_keys(payload, TOP_KEYS, "top-level")
    if _string(payload["task"], "task") != "theme_adapp_1229_1635_90":
        raise EvidenceError("task mismatch")
    _validate_config(payload["config"])
    _validate_thresholds(payload["thresholds"])
    checks: list[bool] = []
    checks.extend(_validate_parity(payload))
    checks.extend(_validate_ad_rows(payload))
    checks.extend(_validate_rate_rows(payload))
    checks.extend(_validate_omega(payload))
    checks.extend(_validate_bgk(payload))
    verdict = _exact_keys(payload["verdict"], VERDICT_KEYS, "verdict")
    expected = {"checks": len(checks), "passed": int(sum(checks)), "pass": bool(all(checks))}
    if _integer(verdict["checks"], "verdict.checks") != expected["checks"]:
        raise EvidenceError("verdict.checks mismatch")
    if _integer(verdict["passed"], "verdict.passed") != expected["passed"]:
        raise EvidenceError("verdict.passed mismatch")
    if _bool(verdict["pass"], "verdict.pass") is not expected["pass"]:
        raise EvidenceError("verdict.pass mismatch")
    if not expected["pass"]:
        raise EvidenceError("evidence checks do not all pass")
    return expected


def legacy_summary_gate(payload: dict[str, Any]) -> bool:
    """Reproduce the old gate: trust the stored summary verdict only."""

    return isinstance(payload, dict) and payload.get("verdict", {}).get("pass") is True


def recompute_metrics(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """Independently recompute every relative metric with stored operands."""

    validate_evidence(payload)
    rows: list[dict[str, Any]] = []

    def add(label: str, stored: Any, recomputed: float) -> None:
        stored_value = _number(stored, label)
        rows.append(
            {
                "metric": label,
                "stored": stored_value,
                "recomputed": recomputed,
                "abs_diff": abs(stored_value - recomputed),
            }
        )

    for name in PARITY_CASES:
        row = payload["forward_gradient_parity"][name]
        add(
            f"forward_gradient_parity.{name}.grad_tau_rel",
            row["grad_tau_rel"],
            _relative(float(row["grad_tau_gemm"]), float(row["grad_tau_eager"])),
        )
    for index, row in enumerate(payload["ad_vs_fd"]):
        for h in (1.0e-4, 1.0e-5):
            suffix = f"h{h:.0e}"
            add(
                f"ad_vs_fd[{index}].rel_{suffix}",
                row[f"rel_{suffix}"],
                _relative(float(row["ad"]), float(row[f"fd_{suffix}"])),
            )
    for name, row in payload["rate_gradient_parity_vs_eager"].items():
        add(
            f"rate_gradient_parity_vs_eager.{name}.rel",
            row["rel"],
            _relative(float(row["gemm"]), float(row["eager"])),
        )
    return rows


def _load_harness():
    spec = importlib.util.spec_from_file_location("t03_first_order_harness", HARNESS)
    if spec is None or spec.loader is None:
        raise EvidenceError("cannot load original harness")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def regenerate_expected() -> dict[str, Any]:
    """Regenerate the canonical scalar bundle from the current source tree."""

    module = _load_harness()
    f0, probe = module.make_state()
    mask = torch.zeros(module.GRID, dtype=torch.bool)
    mask[1, 1, 1] = True
    results: dict[str, Any] = {
        "task": "theme_adapp_1229_1635_90",
        "config": {
            "lattice": "D3Q19",
            "grid": list(module.GRID),
            "steps": module.STEPS,
            "dtype": "float64",
            "seed": module.SEED,
            "tau": module.TAU,
            "fd_steps": list(module.FD_STEPS),
            "loss": "sum(probe * f_final), seeded fixed probe weights",
        },
        "thresholds": {
            "forward_rel": module.TOL_FORWARD,
            "grad_rel_vs_eager": module.TOL_GRAD_EAGER,
            "ad_vs_fd_rel": module.TOL_AD_FD,
        },
        "forward_gradient_parity": {
            "mrt_periodic": module.forward_and_gradient_parity(f0, probe, "mrt"),
            "cumulant_periodic": module.forward_and_gradient_parity(f0, probe, "cumulant"),
            "mrt_mask": module.forward_and_gradient_parity(f0, probe, "mrt", mask=mask),
            "cumulant_mask": module.forward_and_gradient_parity(f0, probe, "cumulant", mask=mask),
        },
        "ad_vs_fd": [
            module.ad_vs_fd(f0, probe, "mrt", "tau", module.TAU),
            module.ad_vs_fd(f0, probe, "mrt", "s_e", 1.19),
            module.ad_vs_fd(f0, probe, "cumulant", "tau", module.TAU),
            module.ad_vs_fd(f0, probe, "cumulant", "omega_b", 1.3),
            module.ad_vs_fd(f0, probe, "cumulant", "omega_even", 1.1),
        ],
        "rate_gradient_parity_vs_eager": {},
        "omega_odd": module.omega_odd_probe(f0, probe),
        "bgk_default": module.default_bgk_unchanged(f0),
    }
    for collision, param, value in (
        ("mrt", "s_e", 1.19),
        ("cumulant", "omega_b", 1.3),
        ("cumulant", "omega_even", 1.1),
    ):
        pg = torch.tensor(value, dtype=torch.float64, requires_grad=True)
        pe = torch.tensor(value, dtype=torch.float64, requires_grad=True)
        (probe * module.run_gemm(f0, module.TAU, collision, rates={param: pg})).sum().backward()
        (probe * module.run_eager(f0, module.TAU, collision, rates={param: pe})).sum().backward()
        g_gemm, g_eager = float(pg.grad), float(pe.grad)
        results["rate_gradient_parity_vs_eager"][f"{collision}.{param}"] = {
            "gemm": g_gemm,
            "eager": g_eager,
            "rel": abs(g_gemm - g_eager) / max(abs(g_eager), 1.0e-300),
        }
    checks: list[bool] = []
    for row in results["forward_gradient_parity"].values():
        checks.extend(
            [
                row["forward_max_rel"] <= module.TOL_FORWARD,
                row["grad_f_max_rel"] <= module.TOL_GRAD_EAGER,
                row["grad_tau_rel"] <= module.TOL_GRAD_EAGER,
            ]
        )
    for row in results["ad_vs_fd"]:
        for h in module.FD_STEPS:
            checks.append(row[f"rel_h{h:.0e}"] <= module.TOL_AD_FD)
    for row in results["rate_gradient_parity_vs_eager"].values():
        checks.append(row["rel"] <= module.TOL_GRAD_EAGER)
    checks.extend(
        [
            results["bgk_default"]["default_vs_explicit_bgk_max_abs"] == 0.0,
            results["bgk_default"]["default_vs_legacy_compose_max_abs"] == 0.0,
            results["omega_odd"]["max_abs_diff_1.0_vs_1.4"] == 0.0,
            not results["omega_odd"]["output_requires_grad"],
        ]
    )
    results["verdict"] = {"checks": len(checks), "passed": int(sum(checks)), "pass": bool(all(checks))}
    validate_evidence(results)
    return results


def _flatten(value: Any, prefix: str = "") -> dict[str, Any]:
    if isinstance(value, dict):
        result: dict[str, Any] = {}
        for key, item in value.items():
            result.update(_flatten(item, f"{prefix}.{key}" if prefix else str(key)))
        return result
    if isinstance(value, list):
        result = {}
        for index, item in enumerate(value):
            result.update(_flatten(item, f"{prefix}[{index}]"))
        return result
    return {prefix: value}


def compare_regenerated(actual: dict[str, Any], expected: dict[str, Any]) -> dict[str, Any]:
    """Compare all scalar leaves of two validated evidence bundles."""

    validate_evidence(actual)
    validate_evidence(expected)
    left, right = _flatten(actual), _flatten(expected)
    if set(left) != set(right):
        raise EvidenceError("regenerated evidence leaf paths mismatch")
    rows: list[dict[str, Any]] = []
    for path in sorted(left):
        a, b = left[path], right[path]
        if isinstance(a, bool) or isinstance(b, bool):
            if type(a) is not type(b) or a != b:
                raise EvidenceError(f"regenerated boolean mismatch at {path}")
            continue
        if isinstance(a, (int, float)) and isinstance(b, (int, float)):
            diff = abs(float(a) - float(b))
            rows.append({"path": path, "archived": float(a), "regenerated": float(b), "abs_diff": diff})
            if diff > RECOMPUTE_ABS_TOL:
                raise EvidenceError(f"regenerated numeric mismatch at {path}: {diff}")
        elif a != b:
            raise EvidenceError(f"regenerated value mismatch at {path}")
    return {
        "numeric_leaves": len(rows),
        "max_abs_diff": max((row["abs_diff"] for row in rows), default=0.0),
        "rows": rows,
    }


def _set(payload: dict[str, Any], path: tuple[Any, ...], value: Any) -> None:
    cursor: Any = payload
    for key in path[:-1]:
        cursor = cursor[key]
    cursor[path[-1]] = value


def _add(payload: dict[str, Any], path: tuple[Any, ...], delta: float) -> None:
    cursor: Any = payload
    for key in path[:-1]:
        cursor = cursor[key]
    cursor[path[-1]] += delta


MUTATIONS: tuple[tuple[str, Callable[[dict[str, Any]], None]], ...] = (
    ("config_grid", lambda p: _set(p, ("config", "grid"), [5, 4, 4])),
    ("config_seed", lambda p: _set(p, ("config", "seed"), 20261230)),
    ("config_steps", lambda p: _set(p, ("config", "steps"), 2)),
    ("threshold_forward", lambda p: _set(p, ("thresholds", "forward_rel"), 1.0e-3)),
    ("threshold_gradient", lambda p: _set(p, ("thresholds", "grad_rel_vs_eager"), 1.0e-3)),
    ("threshold_ad_fd", lambda p: _set(p, ("thresholds", "ad_vs_fd_rel"), 1.0e-3)),
    ("parity_forward_abs_without_rel", lambda p: _set(p, ("forward_gradient_parity", "mrt_periodic", "forward_max_abs"), 1.0e-3)),
    ("parity_grad_abs_without_rel", lambda p: _set(p, ("forward_gradient_parity", "mrt_periodic", "grad_f_max_abs"), 1.0e-3)),
    ("parity_tau_scalar", lambda p: _add(p, ("forward_gradient_parity", "mrt_periodic", "grad_tau_gemm"), 1.0e-3)),
    ("ad_scalar", lambda p: _add(p, ("ad_vs_fd", 0, "ad"), 1.0e-3)),
    ("fd_scalar", lambda p: _add(p, ("ad_vs_fd", 0, "fd_h1e-04"), 1.0e-3)),
    ("ad_derived_rel", lambda p: _set(p, ("ad_vs_fd", 0, "rel_h1e-04"), 0.0)),
    ("rate_scalar", lambda p: _add(p, ("rate_gradient_parity_vs_eager", "mrt.s_e", "gemm"), 1.0e-3)),
    ("duplicate_ad_case", lambda p: p["ad_vs_fd"].__setitem__(1, copy.deepcopy(p["ad_vs_fd"][0]))),
    ("verdict_count", lambda p: _set(p, ("verdict", "passed"), 28)),
    ("omega_odd_gradient", lambda p: _set(p, ("omega_odd", "output_requires_grad"), True)),
)


def _reverse_dict_order(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _reverse_dict_order(value[key]) for key in reversed(list(value))}
    if isinstance(value, list):
        return [_reverse_dict_order(item) for item in value]
    return value


def _integral_floats_to_ints(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _integral_floats_to_ints(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_integral_floats_to_ints(item) for item in value]
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return value


def _negative_zero(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _negative_zero(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_negative_zero(item) for item in value]
    if isinstance(value, float) and value == 0.0:
        return -0.0
    return value


def valid_controls(canonical: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    """Return semantically equivalent records that must remain acceptable."""

    return [
        ("canonical", copy.deepcopy(canonical)),
        ("reversed_key_order", _reverse_dict_order(canonical)),
        ("integral_numbers_as_ints", _integral_floats_to_ints(canonical)),
        ("negative_zero", _negative_zero(canonical)),
        ("compact_json_roundtrip", json.loads(json.dumps(canonical, separators=(",", ":")))),
        ("pretty_json_roundtrip", json.loads(json.dumps(canonical, indent=2))),
    ]


def evaluate_mutations(canonical: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for name, mutate in MUTATIONS:
        candidate = copy.deepcopy(canonical)
        mutate(candidate)
        legacy = legacy_summary_gate(candidate)
        try:
            validate_evidence(candidate)
            strict = True
            error = None
        except EvidenceError as exc:
            strict = False
            error = str(exc)
        rows.append({"mutation": name, "legacy_accepted": legacy, "strict_accepted": strict, "strict_error": error})
    return rows


def evaluate_controls(canonical: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for name, candidate in valid_controls(canonical):
        try:
            validate_evidence(candidate)
            accepted = True
            error = None
        except EvidenceError as exc:
            accepted = False
            error = str(exc)
        rows.append({"control": name, "strict_accepted": accepted, "strict_error": error})
    return rows


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def run_audit(input_path: Path, output_dir: Path, *, regenerate: bool = True) -> dict[str, Any]:
    canonical = load_evidence(input_path)
    summary = validate_evidence(canonical)
    recompute = recompute_metrics(canonical)
    recompute_max = max(row["abs_diff"] for row in recompute)
    if recompute_max > RECOMPUTE_ABS_TOL:
        raise EvidenceError(f"recompute max abs diff exceeds tolerance: {recompute_max}")

    regeneration = None
    if regenerate:
        expected = regenerate_expected()
        regeneration = compare_regenerated(canonical, expected)

    mutation_rows = evaluate_mutations(canonical)
    control_rows = evaluate_controls(canonical)
    legacy_accepted = sum(row["legacy_accepted"] for row in mutation_rows)
    strict_rejected = sum(not row["strict_accepted"] for row in mutation_rows)
    controls_accepted = sum(row["strict_accepted"] for row in control_rows)
    passed = (
        summary["pass"]
        and recompute_max <= RECOMPUTE_ABS_TOL
        and (regeneration is None or regeneration["max_abs_diff"] <= RECOMPUTE_ABS_TOL)
        and legacy_accepted >= 12
        and strict_rejected == len(MUTATIONS)
        and controls_accepted == len(control_rows)
    )
    audit = {
        "schema": AUDIT_SCHEMA,
        "task": TASK_KEY,
        "input": {"path": _repo_rel(input_path), "sha256": _sha256(input_path)},
        "harness": {"path": _repo_rel(HARNESS), "sha256": _sha256(HARNESS)},
        "source_sha256": {name: _sha256(path) for name, path in SOURCE_PATHS.items()},
        "environment": {"python": platform.python_version(), "torch": torch.__version__},
        "canonical": {
            "valid": True,
            "checks": summary["checks"],
            "passed": summary["passed"],
            "recompute_metrics": len(recompute),
            "recompute_max_abs_diff": recompute_max,
            "regeneration_max_abs_diff": None if regeneration is None else regeneration["max_abs_diff"],
        },
        "mutations": {
            "total": len(mutation_rows),
            "legacy_accepted": legacy_accepted,
            "strict_rejected": strict_rejected,
            "rows": mutation_rows,
        },
        "controls": {"total": len(control_rows), "strict_accepted": controls_accepted, "rows": control_rows},
        "verdict": {
            "pass": passed,
            "legacy_false_acceptance_rate": legacy_accepted / len(mutation_rows),
            "strict_false_acceptance_rate": (len(mutation_rows) - strict_rejected) / len(mutation_rows),
            "note": "implementation complete, pending independent verification",
        },
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_json(output_dir / "audit.json", audit)
    _write_json(output_dir / "mutations.json", {"schema": AUDIT_SCHEMA + "/mutations", "rows": mutation_rows})
    _write_json(output_dir / "recompute.json", {"schema": AUDIT_SCHEMA + "/recompute", "max_abs_diff": recompute_max, "rows": recompute})
    if regeneration is not None:
        _write_json(output_dir / "regeneration.json", {"schema": AUDIT_SCHEMA + "/regeneration", **regeneration})
    return audit


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", action="store_true", help="run mutation, control, and regeneration audit")
    parser.add_argument("--json", type=Path, default=DEFAULT_INPUT, help="canonical evidence JSON")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="evidence output directory")
    parser.add_argument("--no-regenerate", action="store_true", help="skip current-source regeneration")
    args = parser.parse_args(argv)
    try:
        if not args.audit:
            payload = load_evidence(args.json)
            summary = validate_evidence(payload)
            print(json.dumps({"valid": True, "verdict": summary}, indent=2))
            return 0
        audit = run_audit(args.json, args.output, regenerate=not args.no_regenerate)
        print(
            json.dumps(
                {
                    "output": _repo_rel(args.output / "audit.json"),
                    "canonical": audit["canonical"],
                    "mutations": {
                        "legacy_accepted": audit["mutations"]["legacy_accepted"],
                        "strict_rejected": audit["mutations"]["strict_rejected"],
                        "total": audit["mutations"]["total"],
                    },
                    "controls": {"strict_accepted": audit["controls"]["strict_accepted"], "total": audit["controls"]["total"]},
                    "pass": audit["verdict"]["pass"],
                },
                indent=2,
            )
        )
        return 0 if audit["verdict"]["pass"] else 1
    except EvidenceError as exc:
        print(json.dumps({"error": str(exc)}, indent=2))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
