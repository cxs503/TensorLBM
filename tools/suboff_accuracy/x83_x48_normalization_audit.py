#!/usr/bin/env python3
"""X83: adversarial normalization-contract audit for the X48 force-to-C_T gate.

The audit replays the four real X48 cases embedded in its evidence JSON, independently
recomputes the tail coefficients with Decimal arithmetic, and applies predeclared
single-field mutations.  X48 is expected to accept normalization drift because it checks
force-history consistency but not the independent production configuration.  X83 adds a
read-only fail-closed contract check; it does not modify X48 or run a solver.
"""

from __future__ import annotations

import argparse
import ast
import copy
import hashlib
import json
import math
import re
import struct
import sys
from dataclasses import dataclass, replace
from decimal import Decimal, localcontext
from pathlib import Path
from typing import Any, Callable, Sequence

TOOLS = Path(__file__).resolve().parent
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import x48_fast_force_ct as x48  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
X48_EVIDENCE_REL = "docs/suboff_accuracy/X48_fast_force_ct.json"
X48_TOOL_REL = "tools/suboff_accuracy/x48_fast_force_ct.py"
CASE_REL = "benchmarks/LBM-SUBOFF-BENCH/case.json"
VERDICT_REL = "benchmarks/LBM-SUBOFF-BENCH/verdict.json"
FAST_REL = "src/tensorlbm/suboff_fast_cpu.py"
CAD_REL = "src/tensorlbm/suboff_cad.py"

PINNED_SHA256 = {
    X48_EVIDENCE_REL: "d1abd08bd616269d08509ba9f1de2fbbe39c9f8867ff19d7468fa352f5f05a19",
    X48_TOOL_REL: "954257f7883074ea2979c2dd6cd42a16f6907ac68f6a6ed7abd8f188fa8617f9",
    CASE_REL: "2ce4473a47e6df99020ab32c343fb1174de71eaa2327c6b724eaee4ef3579414",
    VERDICT_REL: "1da4d2cf0c3b692b9e19d96437b8641ab9f57828fc073d31fcdea64980d5d44f",
    FAST_REL: "c79f7579b185927f975511ab0d21b2545e9b505e143cb5a020c79b9bcc171dd5",
    CAD_REL: "9e97470f291fa62f1ba1eefc68d6385283f473480ae4f469f5150be8152b832b",
}

EXPECTED_CASE_NAMES = ("L12_uniform", "L12_rest", "L20_uniform", "L20_rest")
CT_NORMALIZATION = "C_T = fx / (0.5 * rho0 * u_in^2 * S_WSA); S_WSA uses the frozen experimental area"
CD_NORMALIZATION = "C_D = fx / (0.5 * rho0 * u_in^2 * pi*D*L); D = 2*r_over_l*L"


@dataclass(frozen=True)
class Mutation:
    mutation_id: str
    severity: str
    description: str
    apply: Callable[[dict[str, Any], x48.Reference, float], tuple[dict[str, Any], x48.Reference, float]]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{path.name}: top-level JSON must be an object")
    return value


def _pinned_files(repo_root: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for rel, expected in PINNED_SHA256.items():
        path = repo_root / rel
        actual = _sha256(path)
        rows.append({"path": rel, "expected_sha256": expected, "actual_sha256": actual, "pass": actual == expected})
    return rows


def _require_pins(repo_root: Path) -> None:
    failed = [row["path"] for row in _pinned_files(repo_root) if not row["pass"]]
    if failed:
        raise ValueError("pinned source identity mismatch: " + ", ".join(failed))


def _class_node(tree: ast.AST, class_name: str) -> ast.ClassDef:
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            return node
    raise ValueError(f"class {class_name} not found")


def _eval_numeric(node: ast.AST) -> float:
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return float(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        value = _eval_numeric(node.operand)
        return value if isinstance(node.op, ast.UAdd) else -value
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div)):
        left = _eval_numeric(node.left)
        right = _eval_numeric(node.right)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        return left / right
    raise ValueError("unsupported numeric expression in production configuration")


def _class_defaults(path: Path, class_name: str) -> dict[str, float]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    cls = _class_node(tree, class_name)
    defaults: dict[str, float] = {}
    for node in cls.body:
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.value is not None:
            try:
                defaults[node.target.id] = _eval_numeric(node.value)
            except ValueError:
                pass
    return defaults


def _float32(value: float) -> float:
    return struct.unpack("<f", struct.pack("<f", value))[0]


def load_contract(repo_root: Path = REPO_ROOT) -> dict[str, Any]:
    """Load production defaults and frozen references only after identity checks."""

    _require_pins(repo_root)
    fast_defaults = _class_defaults(repo_root / FAST_REL, "SuboffFastConfig")
    cad_defaults = _class_defaults(repo_root / CAD_REL, "SuboffConfig")
    reference = x48.load_reference(repo_root)
    evidence = _load_json(repo_root / X48_EVIDENCE_REL)
    names = tuple(case.get("name") for case in evidence.get("cases", []))
    if names != EXPECTED_CASE_NAMES:
        raise ValueError(f"unexpected X48 case set: {names!r}")
    case_lengths: dict[str, float] = {}
    for name in names:
        match = re.fullmatch(r"L(\d+)_(uniform|rest)", str(name))
        if match is None:
            raise ValueError(f"cannot derive frozen case length from {name!r}")
        case_lengths[str(name)] = float(match.group(1))
    required_fast = {"u_in", "rho0", "re", "eps"}
    missing = sorted(required_fast - set(fast_defaults))
    if missing:
        raise ValueError("production defaults missing: " + ", ".join(missing))
    if "r_over_l" not in cad_defaults:
        raise ValueError("SuboffConfig.r_over_l default missing")
    return {
        "reference": reference,
        "evidence": evidence,
        "u_in": fast_defaults["u_in"],
        "rho0": fast_defaults["rho0"],
        "re": fast_defaults["re"],
        "eps": fast_defaults["eps"],
        "r_over_l": _float32(cad_defaults["r_over_l"]),
        "case_lengths": case_lengths,
        "expected_sources": copy.deepcopy(reference.sources),
    }


def _rows(case: dict[str, Any]) -> list[x48.FxRow]:
    raw = case["inputs"]["raw_fx"]
    if not isinstance(raw, list) or not raw:
        raise ValueError("raw_fx must be a non-empty list")
    rows: list[x48.FxRow] = []
    for item in raw:
        rows.append(
            x48.FxRow(
                step=int(item["step"]),
                fx=float(item["fx"]),
                fy=float(item["fy"]),
                fz=float(item["fz"]),
            )
        )
    return rows


def _stdout_rows(rows: Sequence[x48.FxRow]) -> list[x48.FxRow]:
    """Reconstruct the documented .6e stdout serialization from embedded .7e rows."""

    return [
        x48.FxRow(row.step, float(format(row.fx, ".6e")), float(format(row.fy, ".6e")), float(format(row.fz, ".6e")))
        for row in rows
    ]


def run_x48(case: dict[str, Any], reference: x48.Reference, rho0: float) -> dict[str, Any]:
    rows = _rows(case)
    return x48.audit_case(
        str(case["name"]),
        copy.deepcopy(case["inputs"]["sres"]),
        rows,
        reference,
        rho0=rho0,
        log_every=int(case["inputs"]["log_every"]),
        stdout_rows=_stdout_rows(rows),
    )


def _decimal_coefficients(case: dict[str, Any], reference: x48.Reference, rho0: float) -> dict[str, Any]:
    rows = _rows(case)
    tail = rows[-max(1, len(rows) // 10) :]
    sres = case["inputs"]["sres"]
    with localcontext() as ctx:
        ctx.prec = 60
        d_rho = Decimal(str(rho0))
        d_u = Decimal(str(sres["u_in"]))
        d_l = Decimal(str(sres["L"]))
        d_r = Decimal(str(sres["r_over_l"]))
        d_wsa = Decimal(str(reference.wsa_m2))
        d_length = Decimal(str(reference.length_m))
        q = Decimal("0.5") * d_rho * d_u * d_u
        area_pi = Decimal(2) * Decimal(str(math.pi)) * d_r * d_l * d_l
        area_wsa = d_wsa * (d_l / d_length) ** 2
        fx_sum = sum((Decimal(str(row.fx)) for row in tail), Decimal(0))
        cd = fx_sum / Decimal(len(tail)) / (q * area_pi)
        ct = fx_sum / Decimal(len(tail)) / (q * area_wsa)
        ratio = ct / cd
        return {
            "ct_tail": str(ct),
            "cd_tail": str(cd),
            "area_ratio": str(ratio),
            "ct_tail_float": float(ct),
            "cd_tail_float": float(cd),
            "area_ratio_float": float(ratio),
        }


def _rel_err(actual: float, expected: float) -> float:
    return abs(actual - expected) / max(abs(expected), 1.0e-300)


def _strict_number(value: Any) -> bool:
    return type(value) in (int, float) and math.isfinite(float(value))


def validate_contract(case: dict[str, Any], reference: x48.Reference, rho0: float, contract: dict[str, Any]) -> dict[str, Any]:
    """Fail closed when normalization inputs are not bound to pinned production sources."""

    checks: list[dict[str, Any]] = []

    def check(name: str, passed: bool, *, actual: Any = None, expected: Any = None) -> None:
        item: dict[str, Any] = {"name": name, "pass": bool(passed)}
        if actual is not None:
            item["actual"] = actual
        if expected is not None:
            item["expected"] = expected
        checks.append(item)

    name = str(case.get("name"))
    sres = case.get("inputs", {}).get("sres")
    if not isinstance(sres, dict):
        raise ValueError("case.inputs.sres must be an object")
    expected_l = contract["case_lengths"].get(name)
    check("case_length_is_frozen", expected_l is not None, actual=name, expected=sorted(contract["case_lengths"]))
    check("tag_matches_case", sres.get("tag") == f"x48_{name}", actual=sres.get("tag"), expected=f"x48_{name}")
    expected_init = name.rsplit("_", 1)[-1]
    check("init_matches_case", sres.get("init") == expected_init, actual=sres.get("init"), expected=expected_init)

    for key in ("L", "u_in", "r_over_l", "re", "eps", "tau"):
        check(f"{key}_is_strict_finite_number", _strict_number(sres.get(key)), actual=repr(sres.get(key)))
    check("rho0_is_strict_finite_number", _strict_number(rho0), actual=repr(rho0))
    check("embedded_rho0_is_strict_finite_number", _strict_number(case["inputs"].get("rho0")), actual=repr(case["inputs"].get("rho0")))

    check("L_matches_frozen_case", _strict_number(sres.get("L")) and float(sres["L"]) == expected_l, actual=sres.get("L"), expected=expected_l)
    check("u_in_matches_production_default", _strict_number(sres.get("u_in")) and float(sres["u_in"]) == contract["u_in"], actual=sres.get("u_in"), expected=contract["u_in"])
    check("r_over_l_matches_float32_geometry", _strict_number(sres.get("r_over_l")) and float(sres["r_over_l"]) == contract["r_over_l"], actual=sres.get("r_over_l"), expected=contract["r_over_l"])
    check("re_matches_production_default", _strict_number(sres.get("re")) and float(sres["re"]) == contract["re"], actual=sres.get("re"), expected=contract["re"])
    check("eps_matches_production_default", _strict_number(sres.get("eps")) and float(sres["eps"]) == contract["eps"], actual=sres.get("eps"), expected=contract["eps"])
    check("rho0_matches_production_default", _strict_number(rho0) and float(rho0) == contract["rho0"], actual=rho0, expected=contract["rho0"])
    check("embedded_rho0_matches_argument", _strict_number(case["inputs"].get("rho0")) and _strict_number(rho0) and float(case["inputs"]["rho0"]) == float(rho0), actual=case["inputs"].get("rho0"), expected=rho0)

    if expected_l is not None and _strict_number(sres.get("L")):
        expected_tau = 0.5 + 3.0 * contract["u_in"] * expected_l / contract["re"]
        check("tau_matches_production_bookkeeping", _strict_number(sres.get("tau")) and math.isclose(float(sres["tau"]), expected_tau, rel_tol=0.0, abs_tol=1.0e-15), actual=sres.get("tau"), expected=expected_tau)
        expected_grid = [int(round(2.1 * expected_l)), int(round(2.1 * expected_l)), int(round(6.0 * expected_l))]
        check("grid_matches_frozen_case", sres.get("grid") == expected_grid, actual=sres.get("grid"), expected=expected_grid)
        check("cell_count_matches_frozen_case", sres.get("n_cells") == expected_grid[0] * expected_grid[1] * expected_grid[2], actual=sres.get("n_cells"), expected=expected_grid[0] * expected_grid[1] * expected_grid[2])

    frozen = contract["reference"]
    check("reference_wsa_matches_pinned_source", reference.wsa_m2 == frozen.wsa_m2, actual=reference.wsa_m2, expected=frozen.wsa_m2)
    check("reference_length_matches_pinned_source", reference.length_m == frozen.length_m, actual=reference.length_m, expected=frozen.length_m)
    check("reference_ct_matches_pinned_source", reference.ct_ref == frozen.ct_ref, actual=reference.ct_ref, expected=frozen.ct_ref)
    check("reference_sources_match_pinned_identity", reference.sources == contract["expected_sources"], actual=reference.sources, expected=contract["expected_sources"])

    coeff = case.get("coefficients", {})
    check("ct_normalization_declaration_is_exact", coeff.get("ct_normalization") == CT_NORMALIZATION, actual=coeff.get("ct_normalization"), expected=CT_NORMALIZATION)
    check("cd_normalization_declaration_is_exact", coeff.get("cd_normalization") == CD_NORMALIZATION, actual=coeff.get("cd_normalization"), expected=CD_NORMALIZATION)
    check("sres_finite_flag_is_true", sres.get("finite") is True, actual=sres.get("finite"), expected=True)
    return {"pass": all(item["pass"] for item in checks), "checks": checks, "failed_checks": [item["name"] for item in checks if not item["pass"]]}


def _mutate_case(case: dict[str, Any]) -> dict[str, Any]:
    return copy.deepcopy(case)


def _mutate_reference(reference: x48.Reference, **changes: Any) -> x48.Reference:
    return replace(reference, **changes)


def _u_in_x2(case: dict[str, Any], reference: x48.Reference, rho0: float) -> tuple[dict[str, Any], x48.Reference, float]:
    case = _mutate_case(case)
    case["inputs"]["sres"]["u_in"] = float(case["inputs"]["sres"]["u_in"]) * 2.0
    return case, reference, rho0


def _rho0_x2(case: dict[str, Any], reference: x48.Reference, rho0: float) -> tuple[dict[str, Any], x48.Reference, float]:
    return case, reference, float(rho0) * 2.0


def _r_over_l_x2(case: dict[str, Any], reference: x48.Reference, rho0: float) -> tuple[dict[str, Any], x48.Reference, float]:
    case = _mutate_case(case)
    case["inputs"]["sres"]["r_over_l"] = float(case["inputs"]["sres"]["r_over_l"]) * 2.0
    return case, reference, rho0


def _l_plus(case: dict[str, Any], reference: x48.Reference, rho0: float) -> tuple[dict[str, Any], x48.Reference, float]:
    case = _mutate_case(case)
    case["inputs"]["sres"]["L"] = float(case["inputs"]["sres"]["L"]) + 0.01
    return case, reference, rho0


def _l_string_plus(case: dict[str, Any], reference: x48.Reference, rho0: float) -> tuple[dict[str, Any], x48.Reference, float]:
    case = _mutate_case(case)
    case["inputs"]["sres"]["L"] = str(float(case["inputs"]["sres"]["L"]) + 0.01)
    return case, reference, rho0


def _wsa_plus_1pct(case: dict[str, Any], reference: x48.Reference, rho0: float) -> tuple[dict[str, Any], x48.Reference, float]:
    return case, _mutate_reference(reference, wsa_m2=reference.wsa_m2 * 1.01), rho0


def _reference_length_plus_1pct(case: dict[str, Any], reference: x48.Reference, rho0: float) -> tuple[dict[str, Any], x48.Reference, float]:
    return case, _mutate_reference(reference, length_m=reference.length_m * 1.01), rho0


def _ct_ref_plus_1pct(case: dict[str, Any], reference: x48.Reference, rho0: float) -> tuple[dict[str, Any], x48.Reference, float]:
    return case, _mutate_reference(reference, ct_ref=reference.ct_ref * 1.01), rho0


def _source_hash_zero(case: dict[str, Any], reference: x48.Reference, rho0: float) -> tuple[dict[str, Any], x48.Reference, float]:
    sources = copy.deepcopy(reference.sources)
    sources["wsa_m2"]["sha256"] = "0" * 64
    return case, _mutate_reference(reference, sources=sources), rho0


def _source_path_swap(case: dict[str, Any], reference: x48.Reference, rho0: float) -> tuple[dict[str, Any], x48.Reference, float]:
    sources = copy.deepcopy(reference.sources)
    sources["wsa_m2"]["path"] = VERDICT_REL
    return case, _mutate_reference(reference, sources=sources), rho0


def _u_in_string_x2(case: dict[str, Any], reference: x48.Reference, rho0: float) -> tuple[dict[str, Any], x48.Reference, float]:
    case = _mutate_case(case)
    case["inputs"]["sres"]["u_in"] = str(float(case["inputs"]["sres"]["u_in"]) * 2.0)
    return case, reference, rho0


def _r_over_l_plus_1ppm(case: dict[str, Any], reference: x48.Reference, rho0: float) -> tuple[dict[str, Any], x48.Reference, float]:
    case = _mutate_case(case)
    case["inputs"]["sres"]["r_over_l"] = float(case["inputs"]["sres"]["r_over_l"]) * (1.0 + 1.0e-6)
    return case, reference, rho0


def _tau_plus(case: dict[str, Any], reference: x48.Reference, rho0: float) -> tuple[dict[str, Any], x48.Reference, float]:
    case = _mutate_case(case)
    case["inputs"]["sres"]["tau"] = float(case["inputs"]["sres"]["tau"]) + 0.01
    return case, reference, rho0


def _re_x2(case: dict[str, Any], reference: x48.Reference, rho0: float) -> tuple[dict[str, Any], x48.Reference, float]:
    case = _mutate_case(case)
    case["inputs"]["sres"]["re"] = float(case["inputs"]["sres"]["re"]) * 2.0
    return case, reference, rho0


MUTATIONS = (
    Mutation("u_in_x2", "high", "Double SRES u_in; C_T must fall by 75%, but X48 has no independent u_in check.", _u_in_x2),
    Mutation("rho0_x2", "high", "Double the rho0 argument; C_T must fall by 50%, but X48 does not bind rho0 to production defaults.", _rho0_x2),
    Mutation("r_over_l_x2", "high", "Double SRES r_over_l; C_D halves and the piDL/WSA area ratio doubles while X48 remains internally consistent.", _r_over_l_x2),
    Mutation("L_plus_0p01", "high", "Increase L by 0.01 without changing the rounded grid; C_T drifts although all X48 checks pass.", _l_plus),
    Mutation("L_string_plus_0p01", "medium", "Use a numeric string for drifted L; X48 coerces it, while the contract requires a strict finite number.", _l_string_plus),
    Mutation("wsa_plus_1pct", "high", "Increase frozen WSA by 1%; C_T falls by 0.990099%, but X48 does not pin reference values.", _wsa_plus_1pct),
    Mutation("reference_length_plus_1pct", "high", "Increase reference length by 1%; scaled WSA and C_T drift without an X48 identity failure.", _reference_length_plus_1pct),
    Mutation("ct_ref_plus_1pct", "medium", "Change the experimental C_T reference; integrity stays PASS while the anchor error changes.", _ct_ref_plus_1pct),
    Mutation("source_hash_zero", "medium", "Replace the WSA source hash with zeros; X48 records but never validates source identity.", _source_hash_zero),
    Mutation("source_path_swap", "medium", "Point the WSA source at the verdict file; X48 accepts the impossible provenance triple.", _source_path_swap),
    Mutation("u_in_string_x2", "medium", "Encode doubled u_in as a numeric string; X48 coerces it and reports a false coefficient pass.", _u_in_string_x2),
    Mutation("r_over_l_plus_1ppm", "medium", "Perturb r_over_l by 1 ppm; the area-ratio identity still passes because both sides use the drifted input.", _r_over_l_plus_1ppm),
    Mutation("tau_plus_0p01", "medium", "Break tau = 0.5 + 3 u_in L / Re bookkeeping; X48 does not inspect tau.", _tau_plus),
    Mutation("re_x2", "medium", "Double the resolved Reynolds number; X48 accepts metadata inconsistent with the pinned production run.", _re_x2),
)


def _drift(base: dict[str, Any], mutated: dict[str, Any]) -> dict[str, Any]:
    b = base["coefficients"]
    m = mutated["coefficients"]
    out: dict[str, Any] = {}
    for key in ("ct_tail", "cd_tail", "area_ratio_pi_dl_over_wsa"):
        out[f"{key}_rel_drift_pct"] = 100.0 * (float(m[key]) / float(b[key]) - 1.0)
    out["anchor_error_drift_pp"] = float(m["ct_tail_anchor_rel_err_pct"]) - float(b["ct_tail_anchor_rel_err_pct"])
    out["material_coefficient_drift"] = any(abs(out[f"{key}_rel_drift_pct"]) > 1.0e-10 for key in ("ct_tail", "cd_tail", "area_ratio_pi_dl_over_wsa"))
    return out


def _safe_run_x48(case: dict[str, Any], reference: x48.Reference, rho0: float) -> tuple[dict[str, Any] | None, str | None]:
    try:
        return run_x48(case, reference, rho0), None
    except Exception as exc:  # mutation harness must record, not crash
        return None, f"{type(exc).__name__}: {exc}"


def _safe_contract(case: dict[str, Any], reference: x48.Reference, rho0: float, contract: dict[str, Any]) -> tuple[dict[str, Any] | None, str | None]:
    try:
        return validate_contract(case, reference, rho0, contract), None
    except Exception as exc:  # mutation harness must record, not crash
        return None, f"{type(exc).__name__}: {exc}"


def build_report(repo_root: Path = REPO_ROOT) -> dict[str, Any]:
    contract = load_contract(repo_root)
    reference: x48.Reference = contract["reference"]
    evidence: dict[str, Any] = contract["evidence"]
    pinned = _pinned_files(repo_root)

    baseline_cases: list[dict[str, Any]] = []
    for case in evidence["cases"]:
        name = str(case["name"])
        rho0 = float(case["inputs"]["rho0"])
        rerun = run_x48(case, reference, rho0)
        decimal = _decimal_coefficients(case, reference, rho0)
        saved_ct = float(case["coefficients"]["ct_tail"])
        saved_cd = float(case["coefficients"]["cd_tail"])
        saved_ratio = float(case["coefficients"]["area_ratio_pi_dl_over_wsa"])
        ctr = validate_contract(case, reference, rho0, contract)
        baseline_cases.append(
            {
                "name": name,
                "saved_x48_integrity_pass": bool(case["summary"]["integrity_pass"]),
                "rerun_x48_integrity_pass": bool(rerun["summary"]["integrity_pass"]),
                "x83_contract_pass": bool(ctr["pass"]),
                "saved_ct_tail": saved_ct,
                "decimal_ct_tail": decimal["ct_tail"],
                "ct_decimal_rel_err": _rel_err(decimal["ct_tail_float"], saved_ct),
                "saved_cd_tail": saved_cd,
                "decimal_cd_tail": decimal["cd_tail"],
                "cd_decimal_rel_err": _rel_err(decimal["cd_tail_float"], saved_cd),
                "saved_area_ratio": saved_ratio,
                "decimal_area_ratio": decimal["area_ratio"],
                "area_ratio_decimal_rel_err": _rel_err(decimal["area_ratio_float"], saved_ratio),
                "rerun_ct_tail": float(rerun["coefficients"]["ct_tail"]),
                "rerun_ct_rel_err": _rel_err(float(rerun["coefficients"]["ct_tail"]), saved_ct),
            }
        )

    mutation_reports: list[dict[str, Any]] = []
    for mutation in MUTATIONS:
        case_reports: list[dict[str, Any]] = []
        for original in evidence["cases"]:
            name = str(original["name"])
            base_rho = float(original["inputs"]["rho0"])
            base = run_x48(original, reference, base_rho)
            mutated_case, mutated_reference, mutated_rho = mutation.apply(copy.deepcopy(original), reference, base_rho)
            mutated, x48_error = _safe_run_x48(mutated_case, mutated_reference, mutated_rho)
            ctr, contract_error = _safe_contract(mutated_case, mutated_reference, mutated_rho, contract)
            x48_pass = bool(mutated is not None and mutated["summary"]["integrity_pass"])
            x83_pass = bool(ctr is not None and ctr["pass"])
            row: dict[str, Any] = {
                "name": name,
                "x48_integrity_pass": x48_pass,
                "x48_error": x48_error,
                "x83_contract_pass": x83_pass,
                "x83_error": contract_error,
                "x83_failed_checks": [] if ctr is None else ctr["failed_checks"],
            }
            if mutated is not None:
                row.update(_drift(base, mutated))
            case_reports.append(row)
        x48_pass_cases = sum(row["x48_integrity_pass"] for row in case_reports)
        x83_reject_cases = sum(not row["x83_contract_pass"] and row["x83_error"] is None for row in case_reports)
        x83_crash_cases = sum(row["x83_error"] is not None for row in case_reports)
        drift_cases = sum(bool(row.get("material_coefficient_drift", False)) for row in case_reports)
        mutation_reports.append(
            {
                "mutation_id": mutation.mutation_id,
                "severity": mutation.severity,
                "description": mutation.description,
                "n_cases": len(case_reports),
                "x48_false_pass_cases": x48_pass_cases,
                "coefficient_drift_cases": drift_cases,
                "x83_reject_cases": x83_reject_cases,
                "x83_crash_cases": x83_crash_cases,
                "cases": case_reports,
            }
        )

    baseline_ok = all(
        row["saved_x48_integrity_pass"] and row["rerun_x48_integrity_pass"] and row["x83_contract_pass"] and row["ct_decimal_rel_err"] <= 1.0e-12
        for row in baseline_cases
    )
    false_pass_mutations = sum(row["x48_false_pass_cases"] == row["n_cases"] for row in mutation_reports)
    coefficient_drift_mutations = sum(row["coefficient_drift_cases"] == row["n_cases"] for row in mutation_reports)
    all_rejected = all(row["x83_reject_cases"] == row["n_cases"] and row["x83_crash_cases"] == 0 for row in mutation_reports)
    expectations_met = bool(baseline_ok and false_pass_mutations >= 6 and coefficient_drift_mutations >= 6 and all_rejected)
    return {
        "schema": "suboff-x48-normalization-contract-audit/v1",
        "source_generated_at": evidence.get("generated_at"),
        "pinned_files": pinned,
        "contract": {
            "u_in": contract["u_in"],
            "rho0": contract["rho0"],
            "re": contract["re"],
            "eps": contract["eps"],
            "r_over_l_float32": contract["r_over_l"],
            "case_lengths": contract["case_lengths"],
            "reference": {
                "wsa_m2": reference.wsa_m2,
                "length_m": reference.length_m,
                "ct_ref": reference.ct_ref,
                "sources": reference.sources,
            },
        },
        "baseline": {
            "n_cases": len(baseline_cases),
            "all_pass": baseline_ok,
            "max_ct_decimal_rel_err": max(row["ct_decimal_rel_err"] for row in baseline_cases),
            "max_cd_decimal_rel_err": max(row["cd_decimal_rel_err"] for row in baseline_cases),
            "max_area_ratio_decimal_rel_err": max(row["area_ratio_decimal_rel_err"] for row in baseline_cases),
            "max_rerun_ct_rel_err": max(row["rerun_ct_rel_err"] for row in baseline_cases),
            "cases": baseline_cases,
        },
        "mutations": mutation_reports,
        "summary": {
            "n_mutations": len(mutation_reports),
            "x48_false_pass_mutations": false_pass_mutations,
            "coefficient_drift_mutations": coefficient_drift_mutations,
            "x83_reject_mutations": sum(row["x83_reject_cases"] == row["n_cases"] for row in mutation_reports),
            "x83_crash_cases": sum(row["x83_crash_cases"] for row in mutation_reports),
            "expectations_met": expectations_met,
        },
        "scope": {
            "solver_steps": 0,
            "remote_jobs": 0,
            "physical_accuracy_claim": False,
            "stationarity_assessed": False,
            "original_stdout_text_available": False,
            "stdout_reconstruction": "embedded .7e fx rows formatted to the documented .6e stdout precision",
            "note": "This is a deterministic audit of archived real X48 evidence. It does not validate the solver, geometry, stationarity, or agreement with the experiment.",
        },
        "limitations": [
            "The original SRES/stdout and fx text files are not embedded in X48 evidence; the audit uses its pinned JSON, embedded SRES payload, and embedded raw_fx rows.",
            "The stdout cross-check is reconstructed from the embedded fx rows, so it is not an independent recovery of the original stdout bytes.",
            "Coordinated replacement of the entire pinned evidence JSON is outside the gate unless the pinned hash is updated by a reviewed audit.",
            "No pressure/friction decomposition or physical-accuracy conclusion is made.",
        ],
    }


def build_markdown(report: dict[str, Any]) -> str:
    baseline = report["baseline"]
    summary = report["summary"]
    lines = [
        "# X83 — X48 normalization-contract adversarial audit",
        "",
        "## 1. Case and frozen criteria",
        "",
        "X48 converts fast-path force histories to protocol C_T using `u_in`, `rho0`, `L`, `r_over_l`, and a frozen WSA reference. The audit asks whether those normalization inputs are bound to independent production sources or merely used consistently inside X48.",
        "",
        "Acceptance requires 4/4 real X48 baselines to reproduce, Decimal C_T recomputation within `1e-12` relative error, at least 6 predeclared mutation classes falsely accepted by X48, and zero X83 acceptance or crash across all mutation classes.",
        "",
        "## 2. Method",
        "",
        "The tool pins the X48 evidence, X48 implementation, production configuration sources, and reference JSON by SHA-256. It derives `u_in`, `rho0`, `Re`, `eps`, and the float32 geometry ratio from the production source AST, then replays each embedded force history. Decimal arithmetic independently recomputes tail C_T, C_D, and the area ratio. Fourteen single-field mutations probe normalization values, strict typing, reference identity, and relaxation-time bookkeeping.",
        "",
        "## 3. Baseline results",
        "",
        "| case | saved X48 | rerun X48 | X83 contract | C_T | Decimal C_T rel err | C_D rel err | area-ratio rel err |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in baseline["cases"]:
        lines.append(
            f"| {row['name']} | {row['saved_x48_integrity_pass']} | {row['rerun_x48_integrity_pass']} | {row['x83_contract_pass']} | {row['saved_ct_tail']:.15g} | {row['ct_decimal_rel_err']:.3e} | {row['cd_decimal_rel_err']:.3e} | {row['area_ratio_decimal_rel_err']:.3e} |"
        )
    lines.extend(
        [
            "",
            f"Baseline: **{baseline['n_cases']}/4 pass**; maximum Decimal C_T relative error **{baseline['max_ct_decimal_rel_err']:.3e}**; maximum rerun C_T relative error **{baseline['max_rerun_ct_rel_err']:.3e}**.",
            "",
            "## 4. Mutation results",
            "",
            "| mutation | severity | X48 false-pass cases | coefficient-drift cases | X83 rejected | X83 crashes |",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    for row in report["mutations"]:
        lines.append(
            f"| {row['mutation_id']} | {row['severity']} | {row['x48_false_pass_cases']}/{row['n_cases']} | {row['coefficient_drift_cases']}/{row['n_cases']} | {row['x83_reject_cases']}/{row['n_cases']} | {row['x83_crash_cases']} |"
        )
    lines.extend(
        [
            "",
            f"Summary: X48 falsely accepted **{summary['x48_false_pass_mutations']}/{summary['n_mutations']}** mutation classes; **{summary['coefficient_drift_mutations']}/{summary['n_mutations']}** produced coefficient drift in every case. X83 rejected **{summary['x83_reject_mutations']}/{summary['n_mutations']}** with **{summary['x83_crash_cases']}** crashes.",
            "",
            "### Highest-impact reproduced examples",
            "",
            "| mutation | case | C_T drift (%) | C_D drift (%) | area-ratio drift (%) | anchor-error drift (pp) |",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    for mutation_id in ("u_in_x2", "rho0_x2", "r_over_l_x2", "L_plus_0p01", "wsa_plus_1pct", "reference_length_plus_1pct"):
        row = next(item for item in report["mutations"] if item["mutation_id"] == mutation_id)
        case = row["cases"][0]
        lines.append(
            f"| {mutation_id} | {case['name']} | {case['ct_tail_rel_drift_pct']:.9f} | {case['cd_tail_rel_drift_pct']:.9f} | {case['area_ratio_pi_dl_over_wsa_rel_drift_pct']:.9f} | {case['anchor_error_drift_pp']:.9f} |"
        )
    lines.extend(
        [
            "",
            "## 5. Findings and disposition",
            "",
            "- **High — C_T normalization is not independently bound.** Doubling `u_in` or `rho0`, increasing WSA, increasing reference length, or making a small rounded-grid-preserving `L` change leaves every X48 integrity check passing while C_T drifts. The coefficient identity is therefore necessary but not sufficient.",
            "- **High — piDL normalization is not independently bound.** `r_over_l` can be doubled or perturbed; X48 recomputes both C_D and the area ratio from the same drifted value and passes the identity.",
            "- **Medium — reference provenance is recorded, not enforced.** A zeroed source hash, swapped source path, changed C_T reference, or changed reference value is accepted by X48.",
            "- **Medium — production bookkeeping is outside X48.** Inconsistent `tau`, `Re`, and numeric-string coercions are accepted.",
            "- **Disposition:** request changes before X48 is used as a standalone C_T evidence gate. X83 demonstrates a fail-closed contract wrapper; independent review is pending.",
            "",
            "## 6. Error judgment and limitations",
            "",
            "The baseline Decimal recomputation is an arithmetic identity check, not a SUBOFF accuracy result. Whether any C_T is within 3% of the experimental anchor is **not evaluated** because these archived micro-smokes are not stationary and are not main-anchor predictions. No field cloud is produced because no field solution is generated.",
            "",
            "The original stdout text is not embedded in X48 evidence; the audit reconstructs the documented `.6e` serialization from embedded `.7e` rows. The pinned JSON binds the embedded SRES and force rows, but coordinated replacement of the whole evidence file requires a reviewed hash update. No solver step, remote job, stationarity analysis, or physical validation was performed.",
            "",
            "## 7. Reproduction",
            "",
            "```bash",
            "python3 tools/suboff_accuracy/x83_x48_normalization_audit.py \\",
            "  --output docs/suboff_accuracy/X83_x48_normalization_audit.json \\",
            "  --markdown docs/suboff_accuracy/X83_x48_normalization_audit.md",
            "python3 tools/suboff_accuracy/x83_x48_normalization_audit.py \\",
            "  --output docs/suboff_accuracy/X83_x48_normalization_audit.json --check",
            "PYTHONPATH=. pytest -q tools/suboff_accuracy/x83_test_x48_normalization_audit.py",
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    parser.add_argument("--output", type=Path, default=REPO_ROOT / "docs/suboff_accuracy/X83_x48_normalization_audit.json")
    parser.add_argument("--markdown", type=Path, default=REPO_ROOT / "docs/suboff_accuracy/X83_x48_normalization_audit.md")
    parser.add_argument("--check", action="store_true", help="compare regenerated evidence with the saved JSON")
    args = parser.parse_args(argv)
    try:
        report = build_report(args.repo_root)
    except (ValueError, KeyError, OSError, json.JSONDecodeError) as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    if args.check:
        try:
            existing = json.loads(args.output.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
            return 2
        ok = existing == report and report["summary"]["expectations_met"]
        print(json.dumps({"check_pass": ok, "summary": report["summary"]}, ensure_ascii=False, allow_nan=False))
        return 0 if ok else 1
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.markdown.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    args.markdown.write_text(build_markdown(report), encoding="utf-8")
    print(json.dumps(report["summary"], ensure_ascii=False, allow_nan=False))
    return 0 if report["summary"]["expectations_met"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
