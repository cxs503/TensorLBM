"""Preregistered residual audit of the X238 SUBOFF drag-normalization contract.

The audit probes finite-float boundaries that survive ordinary NaN/Inf/zero/negative
validation and strict-JSON sidecar cases that the default JSON parser accepts.  It
compares the production X238 functions with a high-precision Decimal reference and a
strict JSON loader.  No flow-solver step is performed.

Run:
    PYTHONPATH=$PWD/src python3 tools/suboff_accuracy/x248_x238_residual_audit.py --run
    PYTHONPATH=$PWD/src python3 tools/suboff_accuracy/x248_x238_residual_audit.py --check
"""

from __future__ import annotations

import argparse
import datetime
import decimal
import hashlib
import json
import math
import numbers
import os
from pathlib import Path
import sys
import tempfile
from typing import Any, Callable

REPO = Path(__file__).resolve().parents[2]
SRC = REPO / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from tensorlbm.suboff_fast_cpu import (  # noqa: E402
    _load_weight_sidecar,
    drag_coefficient,
)

SCHEMA = "x248-x238-residual-audit/v1"
TARGET_COMMIT = "b882168521306ee1f43cb5d4ad58c2ada277c220"
REL_TOL = 2.0e-15
DECIMAL_PRECISION = 120
PI_DECIMAL = decimal.Decimal.from_float(math.pi)

DEFAULT_OUT = REPO / "docs/suboff_accuracy/X248_x238_residual_audit.json"
DEFAULT_MD = REPO / "docs/suboff_accuracy/X248_x238_residual_audit.md"
PREREG_PATH = REPO / "docs/suboff_accuracy/X248_prereg.json"

SOURCE_PATHS = {
    "production": "src/tensorlbm/suboff_fast_cpu.py",
    "x238_tool": "tools/suboff_accuracy/x238_drag_normalization_contract.py",
    "x238_tests": "tools/suboff_accuracy/x238_test_drag_normalization_contract.py",
    "x238_json": "docs/suboff_accuracy/X238_drag_normalization_contract.json",
    "x238_markdown": "docs/suboff_accuracy/X238_drag_normalization_contract.md",
    "x248_prereg": "docs/suboff_accuracy/X248_prereg.json",
}

NUMERIC_CASES: tuple[dict[str, Any], ...] = (
    {
        "name": "denominator_overflow_returns_zero",
        "kwargs": {"fx": 1.0e200, "r_over_l": 1.0 / 17.14, "L": 1.0e100, "u_in": 1.0e100, "rho0": 2.0},
        "expected": "target_zero_reference_finite_nonzero",
    },
    {
        "name": "denominator_underflow_untyped",
        "kwargs": {"fx": 1.0e-200, "r_over_l": 1.0 / 17.14, "L": 1.0e-100, "u_in": 1.0e-100, "rho0": 2.0},
        "expected": "target_zero_division_reference_finite_nonzero",
    },
    {
        "name": "huge_integer_untyped_overflow",
        "kwargs": {"fx": 10**1000, "r_over_l": 1.0 / 17.14, "L": 40.0, "u_in": 0.06, "rho0": 1.0},
        "expected": "target_overflow_reference_value_error",
    },
    {
        "name": "dynamic_pressure_intermediate_underflow",
        "kwargs": {"fx": 1.0, "r_over_l": 1.0 / 17.14, "L": 40.0, "u_in": 1.0e162, "rho0": 5.0e-324},
        "expected": "target_zero_division_reference_finite_nonzero",
    },
    {
        "name": "coefficient_overflow_returns_inf",
        "kwargs": {"fx": 1.0e308, "r_over_l": 5.0e-324, "L": 1.0, "u_in": 1.0, "rho0": 1.0},
        "expected": "target_infinite_reference_value_error",
    },
)

SIDECAR_CASES: tuple[dict[str, str], ...] = (
    {
        "name": "duplicate_invalid_then_valid",
        "raw": '{"r_over_l": -1, "r_over_l": 0.0583}',
    },
    {
        "name": "duplicate_valid_different",
        "raw": '{"r_over_l": 0.0583, "r_over_l": 0.1166}',
    },
    {
        "name": "unused_nan_constant",
        "raw": '{"r_over_l": 0.0583, "unused": NaN}',
    },
    {
        "name": "unused_infinity_constant",
        "raw": '{"r_over_l": 0.0583, "unused": Infinity}',
    },
)

ORDINARY_CASES: tuple[tuple[str, tuple[Any, ...]], ...] = (
    ("canonical", (1.0, 0.0583, 4.356, 0.06)),
    ("canonical_rho2", (1.0, 0.0583, 4.356, 0.06, 2.0)),
    ("negative_fx", (-1.0, 0.0583, 4.356, 0.06)),
    ("zero_fx", (0.0, 0.0583, 4.356, 0.06)),
    ("large_fx", (1.0e6, 0.0583, 4.356, 0.06)),
    ("small_fx", (1.0e-9, 0.0583, 4.356, 0.06)),
    ("integer_inputs", (1, 1, 1, 1)),
    ("lattice_units", (0.001, 0.0583, 20.0, 0.06)),
    ("rho_0p5", (3.0, 0.0583, 4.356, 0.06, 0.5)),
    ("float_inputs", (2.5, 0.06, 12.0, 0.06)),
    ("tiny_u", (1.0, 0.0583, 4.356, 1.0e-3)),
    ("big_L", (7.5, 0.0583, 240.0, 0.06)),
)

VALID_SIDECARS: tuple[tuple[str, str], ...] = (
    ("bare_r_over_l", '{"r_over_l": 0.0583}'),
    ("full_sidecar", '{"r_over_l": 0.0583, "L": 4.356, "eps": 0.5}'),
)


def _utc() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _canonical_sha256(value: Any) -> str:
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def source_hashes() -> dict[str, str]:
    return {name: _sha256_file(REPO / relative) for name, relative in SOURCE_PATHS.items()}


def _strict_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _reject_constant(value: str) -> None:
    raise ValueError(f"non-finite JSON constant: {value}")


def load_json_strict(path: Path) -> Any:
    return json.loads(
        path.read_text(encoding="utf-8"),
        object_pairs_hook=_strict_object,
        parse_constant=_reject_constant,
    )


def _decimal_real(value: Any, name: str, *, positive: bool = False) -> decimal.Decimal:
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ValueError(f"{name} must be a real number")
    try:
        converted = float(value)
    except (OverflowError, TypeError, ValueError) as exc:
        raise ValueError(f"{name} is outside the finite float range") from exc
    if not math.isfinite(converted):
        raise ValueError(f"{name} must be finite")
    if positive and converted <= 0.0:
        raise ValueError(f"{name} must be positive")
    return decimal.Decimal.from_float(converted)


def _decimal_to_float(value: decimal.Decimal, name: str) -> float:
    if not value.is_finite():
        raise ValueError(f"{name} is non-finite")
    converted = float(value)
    if not math.isfinite(converted):
        raise ValueError(f"{name} overflows the finite float range")
    if value != 0 and converted == 0.0:
        raise ValueError(f"{name} underflows the positive float range")
    return converted


def strict_drag_coefficient(
    fx: Any, r_over_l: Any, L: Any, u_in: Any, rho0: Any = 1.0
) -> float:
    """Overflow/underflow-safe reference for the X238 float-based API."""
    with decimal.localcontext() as ctx:
        ctx.prec = DECIMAL_PRECISION
        force = _decimal_real(fx, "fx")
        radius_ratio = _decimal_real(r_over_l, "r_over_l", positive=True)
        length = _decimal_real(L, "L", positive=True)
        speed = _decimal_real(u_in, "u_in", positive=True)
        density = _decimal_real(rho0, "rho0", positive=True)
        dynamic_pressure = decimal.Decimal("0.5") * density * speed * speed
        wet_area = PI_DECIMAL * decimal.Decimal(2) * radius_ratio * length * length
        if dynamic_pressure <= 0 or wet_area <= 0:
            raise ValueError("dynamic pressure and wetted area must be positive")
        coefficient = force / (dynamic_pressure * wet_area)
        return _decimal_to_float(coefficient, "C_T")


def strict_load_weight_sidecar(path: Path) -> float:
    """Reject duplicate keys and non-standard constants anywhere in a sidecar."""
    try:
        doc = load_json_strict(path)
    except (OSError, ValueError) as exc:
        raise ValueError(f"weight sidecar is not strict JSON: {exc}") from exc
    if not isinstance(doc, dict):
        raise ValueError("weight sidecar must be a JSON object carrying r_over_l")
    if "r_over_l" not in doc:
        raise ValueError("weight sidecar must carry r_over_l")
    value = _decimal_real(doc["r_over_l"], "r_over_l", positive=True)
    return _decimal_to_float(value, "r_over_l")


def _behavior(call: Callable[[], Any]) -> dict[str, Any]:
    try:
        value = call()
    except Exception as exc:  # noqa: BLE001 - exact public exception type is evidence
        return {"status": "raised", "error_type": type(exc).__name__, "message": str(exc)[:240]}
    if isinstance(value, float) and not math.isfinite(value):
        return {"status": "accepted", "value": repr(value), "finite": False}
    return {"status": "accepted", "value": value, "finite": True}


def _serialize_inputs(kwargs: dict[str, Any]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in kwargs.items():
        if isinstance(value, int) and not isinstance(value, bool) and value.bit_length() > 256:
            result[key] = str(value)
        else:
            result[key] = value
    return result


def _numeric_defect(expected: str, target: dict[str, Any], reference: dict[str, Any]) -> bool:
    if expected == "target_zero_reference_finite_nonzero":
        return (
            target.get("status") == "accepted"
            and target.get("value") == 0.0
            and reference.get("status") == "accepted"
            and reference.get("finite") is True
            and reference.get("value") != 0.0
        )
    if expected == "target_zero_division_reference_finite_nonzero":
        return (
            target.get("error_type") == "ZeroDivisionError"
            and reference.get("status") == "accepted"
            and reference.get("finite") is True
            and reference.get("value") != 0.0
        )
    if expected == "target_overflow_reference_value_error":
        return target.get("error_type") == "OverflowError" and reference.get("error_type") == "ValueError"
    if expected == "target_infinite_reference_value_error":
        return (
            target.get("status") == "accepted"
            and target.get("finite") is False
            and reference.get("error_type") == "ValueError"
        )
    raise ValueError(f"unknown expected behavior: {expected}")


def _reference_handled(expected: str, reference: dict[str, Any]) -> bool:
    if expected in ("target_zero_reference_finite_nonzero", "target_zero_division_reference_finite_nonzero"):
        return reference.get("status") == "accepted" and reference.get("finite") is True and reference.get("value") != 0.0
    return reference.get("error_type") == "ValueError"


def evaluate_numeric_cases() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for case in NUMERIC_CASES:
        kwargs = case["kwargs"]
        target = _behavior(lambda kwargs=kwargs: drag_coefficient(**kwargs))
        reference = _behavior(lambda kwargs=kwargs: strict_drag_coefficient(**kwargs))
        rows.append(
            {
                "name": case["name"],
                "inputs": _serialize_inputs(kwargs),
                "expected": case["expected"],
                "target": target,
                "reference": reference,
                "target_defect": _numeric_defect(case["expected"], target, reference),
                "reference_handled": _reference_handled(case["expected"], reference),
            }
        )
    return rows


def evaluate_sidecar_cases() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory() as tmp:
        for case in SIDECAR_CASES:
            path = Path(tmp) / (case["name"] + ".json")
            path.write_text(case["raw"], encoding="utf-8")
            target = _behavior(lambda path=path: _load_weight_sidecar(str(path)))
            reference = _behavior(lambda path=path: strict_load_weight_sidecar(path))
            rows.append(
                {
                    "name": case["name"],
                    "raw": case["raw"],
                    "target": target,
                    "strict_reference": reference,
                    "target_false_accept": target.get("status") == "accepted",
                    "strict_rejected": reference.get("error_type") == "ValueError",
                }
            )
    return rows


def _relative_error(actual: float, expected: float) -> float:
    scale = max(abs(actual), abs(expected))
    if scale == 0.0:
        return 0.0
    return abs(actual - expected) / scale


def evaluate_ordinary_controls() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for name, args in ORDINARY_CASES:
        target = _behavior(lambda args=args: drag_coefficient(*args))
        reference = _behavior(lambda args=args: strict_drag_coefficient(*args))
        rel = None
        if target.get("status") == "accepted" and reference.get("status") == "accepted":
            rel = _relative_error(target["value"], reference["value"])
        rows.append(
            {
                "name": name,
                "args": [repr(value) for value in args],
                "target": target,
                "strict_reference": reference,
                "relative_error": rel,
                "within_tolerance": rel is not None and rel <= REL_TOL,
            }
        )
    return rows


def evaluate_valid_sidecar_controls() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory() as tmp:
        for name, raw in VALID_SIDECARS:
            path = Path(tmp) / (name + ".json")
            path.write_text(raw, encoding="utf-8")
            target = _behavior(lambda path=path: _load_weight_sidecar(str(path)))
            reference = _behavior(lambda path=path: strict_load_weight_sidecar(path))
            rows.append(
                {
                    "name": name,
                    "target": target,
                    "strict_reference": reference,
                    "equal": target.get("status") == "accepted"
                    and reference.get("status") == "accepted"
                    and target.get("value") == reference.get("value"),
                }
            )
    return rows


def build_audit() -> dict[str, Any]:
    prereg = load_json_strict(PREREG_PATH)
    numeric = evaluate_numeric_cases()
    sidecars = evaluate_sidecar_cases()
    ordinary = evaluate_ordinary_controls()
    valid_sidecars = evaluate_valid_sidecar_controls()
    max_rel = max(row["relative_error"] for row in ordinary if row["relative_error"] is not None)
    summary = {
        "target_commit": TARGET_COMMIT,
        "n_numeric_cases": len(numeric),
        "n_target_numeric_defects": sum(row["target_defect"] for row in numeric),
        "n_reference_numeric_handled": sum(row["reference_handled"] for row in numeric),
        "n_sidecar_mutations": len(sidecars),
        "n_target_sidecar_false_accepts": sum(row["target_false_accept"] for row in sidecars),
        "n_strict_sidecar_rejections": sum(row["strict_rejected"] for row in sidecars),
        "n_ordinary_controls": len(ordinary),
        "n_ordinary_within_tolerance": sum(row["within_tolerance"] for row in ordinary),
        "max_ordinary_relative_error": max_rel,
        "ordinary_relative_tolerance": REL_TOL,
        "n_valid_sidecar_controls": len(valid_sidecars),
        "n_valid_sidecar_equal": sum(row["equal"] for row in valid_sidecars),
    }
    expected_findings_reproduced = (
        summary["n_target_numeric_defects"] == len(NUMERIC_CASES)
        and summary["n_target_sidecar_false_accepts"] == len(SIDECAR_CASES)
    )
    reference_gate_pass = (
        summary["n_reference_numeric_handled"] == len(NUMERIC_CASES)
        and summary["n_strict_sidecar_rejections"] == len(SIDECAR_CASES)
        and summary["n_ordinary_within_tolerance"] == len(ORDINARY_CASES)
        and summary["n_valid_sidecar_equal"] == len(VALID_SIDECARS)
    )
    target_gate_pass = summary["n_target_numeric_defects"] == 0 and summary["n_target_sidecar_false_accepts"] == 0
    return {
        "schema": SCHEMA,
        "target": {
            "commit": TARGET_COMMIT,
            "source_hashes": source_hashes(),
            "prereg_sha256": _canonical_sha256(prereg),
            "prereg_created_at": prereg["created_at"],
        },
        "scope": {
            "solver_steps": 0,
            "remote_jobs": 0,
            "gpu_jobs": 0,
            "node_hours": 0.0,
            "physical_accuracy_claim": False,
            "independence_limitation": "Designed and executed by one agent; no different-model reviewer has repeated this audit.",
        },
        "method": {
            "decimal_precision": DECIMAL_PRECISION,
            "pi_definition": "exact Decimal conversion of the production math.pi binary64 value",
            "input_conversion": "numbers.Real to finite binary64, then exact Decimal.from_float",
            "sidecar_strictness": "object_pairs_hook rejects duplicate keys; parse_constant rejects NaN/Infinity",
        },
        "numeric_cases": numeric,
        "sidecar_mutations": sidecars,
        "ordinary_controls": ordinary,
        "valid_sidecar_controls": valid_sidecars,
        "summary": summary,
        "expected_findings_reproduced": expected_findings_reproduced,
        "reference_gate_pass": reference_gate_pass,
        "target_gate_pass": target_gate_pass,
        "disposition": "request_changes_to_X238_before_reuse_as_SP1_normalization_authority",
        "error_judgment": {
            "ordinary_formula_relative_error": max_rel,
            "physical_C_T_error_vs_0.003142": "not_evaluated_no_solver_run",
            "within_3_percent": "not_evaluated",
        },
        "checks_not_run": [
            "flow-solver run",
            "remote or accelerator computation",
            "physical C_T comparison with the experimental anchor",
            "different-model independent review",
            "engineering acceptance",
        ],
        "overstated_claims_avoided": [
            "No archived or newly computed C_T is claimed accurate or stationary.",
            "The Decimal reference checks numerical contract behavior, not physical model accuracy.",
            "A reproducible audit is not an engineering-acceptance verdict.",
        ],
    }


def _tree_errors(actual: Any, expected: Any, where: str = "$") -> list[str]:
    errors: list[str] = []
    if isinstance(actual, bool) or isinstance(expected, bool):
        if actual is not expected:
            errors.append(f"{where}: boolean mismatch")
        return errors
    if isinstance(actual, numbers.Real) and isinstance(expected, numbers.Real):
        if actual != expected:
            errors.append(f"{where}: numeric mismatch")
        return errors
    if isinstance(actual, dict) and isinstance(expected, dict):
        if set(actual) != set(expected):
            errors.append(f"{where}: key mismatch")
            return errors
        for key in sorted(expected):
            errors.extend(_tree_errors(actual[key], expected[key], f"{where}.{key}"))
        return errors
    if isinstance(actual, list) and isinstance(expected, list):
        if len(actual) != len(expected):
            errors.append(f"{where}: length mismatch")
            return errors
        for index, (left, right) in enumerate(zip(actual, expected)):
            errors.extend(_tree_errors(left, right, f"{where}[{index}]"))
        return errors
    if actual != expected:
        errors.append(f"{where}: value mismatch")
    return errors


def render_markdown(audit: dict[str, Any]) -> str:
    s = audit["summary"]
    lines = [
        "# X248 — X238 阻力归一化合同的有限浮点与严格 JSON 残余审计",
        "",
        "## 1. 案例与合同",
        "",
        f"审查对象：X238 / `drag_coefficient` 与 `_load_weight_sidecar`，目标提交 `{TARGET_COMMIT}`。",
        "X238 声称对非有限、零、负、布尔与非数值输入 fail-closed；本单检查有限正实数在浮点运算中的溢出/下溢，以及默认 JSON 解析对重复键和非标准常量的处理。",
        "",
        "## 2. 方法",
        "",
        f"- 数值参考：{DECIMAL_PRECISION} 位十进制计算，输入先按生产 API 转为有限 binary64，再以 `Decimal.from_float` 精确表示；π 使用生产 `math.pi` 的精确十进制转换。",
        "- 严格 sidecar：`object_pairs_hook` 拒绝任意层级重复键，`parse_constant` 拒绝 `NaN`/`Infinity`。",
        "- 对照：同一输入分别调用生产 X238 函数与 X248 严格参考；记录精确返回类型、有限性与相对误差。",
        "- 预注册阈值：普通合法控件相对误差 ≤2e-15；未在观察结果后调整。",
        "",
        "## 3. 结果",
        "",
        f"- 数值边界：X238 缺陷 **{s['n_target_numeric_defects']}/{s['n_numeric_cases']}**；严格参考正确处理 **{s['n_reference_numeric_handled']}/{s['n_numeric_cases']}**。",
        f"- sidecar 变异：X238 假接受 **{s['n_target_sidecar_false_accepts']}/{s['n_sidecar_mutations']}**；严格门拒绝 **{s['n_strict_sidecar_rejections']}/{s['n_sidecar_mutations']}**。",
        f"- 普通合法控件：**{s['n_ordinary_within_tolerance']}/{s['n_ordinary_controls']}** 在阈值内；最大相对误差 **{s['max_ordinary_relative_error']:.3e}**。",
        f"- 合法 sidecar 控件：**{s['n_valid_sidecar_equal']}/{s['n_valid_sidecar_controls']}** 与生产解析一致。",
        "",
        "| 数值边界 | X238 行为 | X248 参考 | 缺陷复现 |",
        "|---|---|---|---:|",
    ]
    for row in audit["numeric_cases"]:
        target = row["target"]
        reference = row["reference"]
        if target["status"] == "accepted":
            target_text = f"accepted {target['value']}"
        else:
            target_text = target["error_type"]
        if reference["status"] == "accepted":
            reference_text = f"{reference['value']:.12e}"
        else:
            reference_text = reference["error_type"]
        lines.append(f"| {row['name']} | {target_text} | {reference_text} | {row['target_defect']} |")
    lines.extend(
        [
            "",
            "| sidecar 变异 | X238 行为 | 严格门 | 假接受 |",
            "|---|---|---|---:|",
        ]
    )
    for row in audit["sidecar_mutations"]:
        target = row["target"]
        target_text = f"accepted {target['value']}" if target["status"] == "accepted" else target["error_type"]
        strict_text = "rejected" if row["strict_rejected"] else "accepted"
        lines.append(f"| {row['name']} | {target_text} | {strict_text} | {row['target_false_accept']} |")
    lines.extend(
        [
            "",
            "## 4. 严重度排序的发现",
            "",
            "1. **HIGH / blocking — 有限正输入仍可静默产生错误 C_T。** 分母溢出返回 `0.0`，系数溢出返回 `inf`；二者都不是可用的有限阻力系数。",
            "2. **MEDIUM — 可表示结果被非契约异常阻断。** 分母下溢与动态压力中间下溢抛 `ZeroDivisionError`；巨大整数抛 `OverflowError`，违反类型化拒绝合同。",
            "3. **MEDIUM — sidecar 仍接受歧义 JSON。** 重复 `r_over_l` 键可把无效值或不同合法值静默覆盖；未用字段中的 `NaN`/`Infinity` 不参与语义却被接受。",
            "",
            "## 5. 误差判定、局限与未运行项",
            "",
            f"普通公式最大相对误差为 **{s['max_ordinary_relative_error']:.3e}**，只说明数值实现一致性。物理 `C_T` 对实验锚点 `0.003142` 的偏差**未评估**，因为没有求解器运行；因此「是否 <3%」的答案是**未评估**，不是通过。",
            "",
            "未运行：流求解器、远端/加速计算、物理实验对标、异模型独立复核、工程验收。审计由单一执行者完成；源文件哈希绑定审查字节，但不能替代独立复核。",
            "",
            "## 6. 处置与复现",
            "",
            "**请求在 X238 作为 SP1 归一化证据入口前修改**：采用溢出/下溢安全算术并把不可表示结果类型化为 `ValueError`；sidecar 使用严格 JSON 解析。",
            "",
            "```bash",
            "PYTHONPATH=$PWD/src python3 tools/suboff_accuracy/x248_x238_residual_audit.py --run",
            "PYTHONPATH=$PWD/src python3 tools/suboff_accuracy/x248_x238_residual_audit.py --check",
            "PYTHONPATH=$PWD/src python3 -m pytest -q tools/suboff_accuracy/x248_test_x238_residual_audit.py",
            "```",
            "",
            "状态：**待独立复核**。",
        ]
    )
    return "\n".join(lines) + "\n"


def write_evidence(audit: dict[str, Any]) -> None:
    DEFAULT_OUT.parent.mkdir(parents=True, exist_ok=True)
    DEFAULT_OUT.write_text(json.dumps(audit, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    DEFAULT_MD.write_text(render_markdown(audit), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--run", action="store_true")
    mode.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    fresh = build_audit()
    if args.run:
        write_evidence(fresh)
        print(json.dumps({"ok": True, "summary": fresh["summary"], "target_gate_pass": fresh["target_gate_pass"], "reference_gate_pass": fresh["reference_gate_pass"], "disposition": fresh["disposition"]}, ensure_ascii=False, sort_keys=True))
        return 0
    stored = load_json_strict(DEFAULT_OUT)
    errors = _tree_errors(stored, fresh, "audit")
    markdown_ok = DEFAULT_MD.read_text(encoding="utf-8") == render_markdown(fresh)
    ok = (
        not errors
        and markdown_ok
        and fresh["expected_findings_reproduced"]
        and fresh["reference_gate_pass"]
        and fresh["target_gate_pass"] is False
    )
    print(json.dumps({"ok": ok, "errors": errors[:5], "markdown_ok": markdown_ok, "summary": fresh["summary"], "target_gate_pass": fresh["target_gate_pass"], "reference_gate_pass": fresh["reference_gate_pass"]}, ensure_ascii=False, sort_keys=True))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
