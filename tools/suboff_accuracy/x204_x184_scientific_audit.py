#!/usr/bin/env python3
"""X204: adversarial scientific-claim audit of the X184 stair-step estimator.

The audit replays the archived four-point data set, separates the pure-power
scale from a non-zero asymptote, and tests the inference on known-parameter
synthetic controls.  It performs no solver runs and makes no engineering
acceptance claim.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

REPO = Path(__file__).resolve().parents[2]
TARGET_COMMIT = "41374212886700eebb3110ecbaf7b117be8fde30"
TARGET_PATHS = {
    "source": ("tools/suboff_accuracy/x184_stair_step_estimation.py", "6038c118e915c502f209363f37e5b4d261c6095706976b716dbf6aa6408945e1"),
    "results": ("docs/suboff_accuracy/X184_stair_step_results.json", "c8bf1e062724803cc6afe998ab0c36b85fa78df16b21fd49edad0eb4510fcdcc"),
}
PREREG_SNAPSHOT = Path("docs/suboff_accuracy/X204_prereg.json")
EVIDENCE_PATH = Path("docs/suboff_accuracy/X204_x184_scientific_audit.json")
REPORT_PATH = Path("docs/suboff_accuracy/X204_x184_scientific_audit.md")
SCHEMA = "x184-scientific-claim-audit/v1"
IDENTITY_REL_TOL = 1.0e-12
SYNTHETIC_REL_TOL = 1.0e-8
P_MIN = 0.05
P_MAX = 8.0
GRID_SIZE = 4096


def _strict_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise ValueError(f"duplicate JSON key: {key}")
        out[key] = value
    return out


def _reject_constant(value: str) -> None:
    raise ValueError(f"non-finite JSON constant: {value}")


def strict_json_loads(text: str) -> Any:
    return json.loads(text, object_pairs_hook=_strict_object, parse_constant=_reject_constant)


def load_json_strict(path: Path) -> Any:
    return strict_json_loads(path.read_text(encoding="utf-8"))


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def canonical_sha256(value: Any) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return sha256_bytes(payload.encode("utf-8"))


def source_hashes() -> dict[str, str]:
    return {name: sha256_bytes((REPO / path).read_bytes()) for name, (path, _) in TARGET_PATHS.items()}


def verify_target_identity() -> dict[str, Any]:
    observed = source_hashes()
    expected = {name: expected for name, (_, expected) in TARGET_PATHS.items()}
    if observed != expected:
        raise ValueError(f"target identity mismatch: observed={observed}, expected={expected}")
    return {"commit": TARGET_COMMIT, "sha256": observed}


def _finite_positive(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a real number")
    result = float(value)
    if not math.isfinite(result) or result <= 0.0:
        raise ValueError(f"{name} must be finite and positive")
    return result


def validate_series(lengths: Iterable[Any], values: Iterable[Any]) -> tuple[list[float], list[float]]:
    ls = [_finite_positive(value, "L") for value in lengths]
    ys = []
    for value in values:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("C_T must be a real number")
        number = float(value)
        if not math.isfinite(number) or number <= 0.0:
            raise ValueError("C_T must be finite and positive")
        ys.append(number)
    if len(ls) != len(ys) or len(ls) < 3:
        raise ValueError("at least three paired positive observations are required")
    if len(set(ls)) != len(ls):
        raise ValueError("L values must be distinct")
    return ls, ys


def rel_error(actual: float, expected: float) -> float:
    if expected == 0.0:
        return 0.0 if actual == 0.0 else math.inf
    return abs(actual - expected) / abs(expected)


def fit_pure_power(lengths: Iterable[float], values: Iterable[float]) -> dict[str, Any]:
    """Independently reproduce X184's log-linear C_T = exp(a) L^-p fit."""
    ls, ys = validate_series(lengths, values)
    xs = [math.log(value) for value in ls]
    zs = [math.log(value) for value in ys]
    n = len(xs)
    sx = math.fsum(xs)
    sz = math.fsum(zs)
    sxx = math.fsum(value * value for value in xs)
    sxz = math.fsum(x * z for x, z in zip(xs, zs))
    denom = n * sxx - sx * sx
    if abs(denom) < 1.0e-15:
        raise ValueError("singular log-log design")
    b = (n * sxz - sx * sz) / denom
    a = (sz - b * sx) / n
    predictions = [a + b * x for x in xs]
    sse = math.fsum((z - pred) ** 2 for z, pred in zip(zs, predictions))
    sst = math.fsum((z - sz / n) ** 2 for z in zs)
    r2 = 1.0 - sse / sst if sst > 0.0 else 1.0
    p = -b
    scale_at_l1 = math.exp(a)
    l_for_2pct = (1.02 ** (-1.0 / p)) if p > 0.0 else None
    return {
        "model": "C_T=exp(a)*L^-p",
        "a": a,
        "b": b,
        "p": p,
        "R2": r2,
        "scale_at_L1": scale_at_l1,
        "limit_at_infinite_L": 0.0 if p > 0.0 else scale_at_l1,
        "l_for_2pct_relative_to_L1": l_for_2pct,
        "l_for_2pct_upper_bound_for_positive_p": 1.02 if p > 0.0 else None,
    }


def _profile_at_p(lengths: list[float], values: list[float], p: float) -> tuple[float, float, float, float]:
    """Return SSE, C_INF, A, p for the best non-negative linear profile."""
    xs = [value ** (-p) for value in lengths]
    n = len(xs)
    sx = math.fsum(xs)
    sy = math.fsum(values)
    sxx = math.fsum(value * value for value in xs)
    sxy = math.fsum(x * y for x, y in zip(xs, values))
    denom = n * sxx - sx * sx
    candidates: list[tuple[float, float, float]] = []
    if abs(denom) > 1.0e-18:
        amplitude = (n * sxy - sx * sy) / denom
        c_inf = (sy - amplitude * sx) / n
        if c_inf >= 0.0 and amplitude >= 0.0:
            candidates.append((c_inf, amplitude, 0.0))
    if sxx > 0.0:
        amplitude = max(0.0, sxy / sxx)
        candidates.append((0.0, amplitude, 0.0))
    candidates.append((max(0.0, sy / n), 0.0, 0.0))
    best: tuple[float, float, float, float] | None = None
    for c_inf, amplitude, _ in candidates:
        sse = math.fsum((y - (c_inf + amplitude * x)) ** 2 for x, y in zip(xs, values))
        candidate = (sse, c_inf, amplitude, p)
        if best is None or candidate[0] < best[0]:
            best = candidate
    assert best is not None
    return best


def _golden_refine(lengths: list[float], values: list[float], left: float, right: float) -> float:
    ratio = (math.sqrt(5.0) - 1.0) / 2.0
    c = right - ratio * (right - left)
    d = left + ratio * (right - left)
    fc = _profile_at_p(lengths, values, c)[0]
    fd = _profile_at_p(lengths, values, d)[0]
    for _ in range(100):
        if right - left < 1.0e-13:
            break
        if fc < fd:
            right, d, fd = d, c, fc
            c = right - ratio * (right - left)
            fc = _profile_at_p(lengths, values, c)[0]
        else:
            left, c, fc = c, d, fd
            d = left + ratio * (right - left)
            fd = _profile_at_p(lengths, values, d)[0]
    return (left + right) / 2.0


def fit_asymptotic(lengths: Iterable[float], values: Iterable[float]) -> dict[str, Any]:
    """Fit C_T(L) = C_INF + A L^-p with C_INF,A >= 0 and p > 0."""
    ls, ys = validate_series(lengths, values)
    best = _profile_at_p(ls, ys, P_MIN)
    best_p = P_MIN
    for index in range(GRID_SIZE + 1):
        p = P_MIN + (P_MAX - P_MIN) * index / GRID_SIZE
        candidate = _profile_at_p(ls, ys, p)
        if candidate[0] < best[0]:
            best = candidate
            best_p = p
    step = (P_MAX - P_MIN) / GRID_SIZE
    refined_p = _golden_refine(ls, ys, max(P_MIN, best_p - step), min(P_MAX, best_p + step))
    refined = _profile_at_p(ls, ys, refined_p)
    if refined[0] <= best[0]:
        best = refined
    sse, c_inf, amplitude, p = best
    if c_inf > 0.0 and amplitude > 0.0:
        l_for_2pct = (0.02 * c_inf / amplitude) ** (-1.0 / p)
    else:
        l_for_2pct = None
    return {
        "model": "C_T=C_INF+A*L^-p",
        "C_INF": c_inf,
        "A": amplitude,
        "p": p,
        "SSE": sse,
        "RMSE": math.sqrt(sse / len(ls)),
        "l_for_2pct": l_for_2pct,
        "l_for_2pct_formula": "(0.02*C_INF/A)^(-1/p)",
    }


def leave_one_out(lengths: list[float], values: list[float]) -> list[dict[str, Any]]:
    out = []
    for omitted in range(len(lengths)):
        kept = [index for index in range(len(lengths)) if index != omitted]
        fit = fit_asymptotic([lengths[index] for index in kept], [values[index] for index in kept])
        out.append({"omitted_index": omitted, "omitted_L": lengths[omitted], **fit})
    return out


def old_claim_gate(lengths: Iterable[float], fit: dict[str, Any]) -> dict[str, Any]:
    ls = [_finite_positive(value, "L") for value in lengths]
    l2 = fit.get("l_for_2pct_relative_to_L1")
    reasons = []
    if fit.get("model") != "C_T=exp(a)*L^-p":
        reasons.append("model_is_not_target_pure_power")
    if fit.get("limit_at_infinite_L") != 0.0:
        reasons.append("nonzero_limit_not_identified")
    if not isinstance(l2, (int, float)) or isinstance(l2, bool) or not math.isfinite(float(l2)):
        reasons.append("missing_l_for_2pct")
    elif float(l2) < min(ls) or float(l2) > max(ls):
        reasons.append("l_for_2pct_outside_observed_domain")
    if fit.get("scale_at_L1") is None:
        reasons.append("missing_L1_scale")
    return {"engineering_eligible": not reasons, "reasons": reasons}


def extrapolation_gate(
    *,
    model: str,
    lengths: Iterable[float],
    l_for_2pct: Any,
    c_inf: Any,
    stationary: bool,
    independent_smooth_reference: bool,
    loo_l2_values: Iterable[Any],
) -> dict[str, Any]:
    """Fail-closed gate for using a fit as an engineering stair-error estimate."""
    ls = [_finite_positive(value, "L") for value in lengths]
    reasons: list[str] = []
    if model != "C_T=C_INF+A*L^-p":
        reasons.append("wrong_model")
    c_inf_value = _finite_positive(c_inf, "C_INF")
    if l_for_2pct is None or isinstance(l_for_2pct, bool) or not isinstance(l_for_2pct, (int, float)):
        reasons.append("missing_l_for_2pct")
        l2 = None
    else:
        l2 = float(l_for_2pct)
        if not math.isfinite(l2):
            reasons.append("nonfinite_l_for_2pct")
        elif l2 < min(ls) or l2 > max(ls):
            reasons.append("l_for_2pct_outside_observed_domain")
    if stationary is not True:
        reasons.append("not_stationary")
    if independent_smooth_reference is not True:
        reasons.append("no_independent_smooth_reference")
    loo = [_finite_positive(value, "L_for_2pct") for value in loo_l2_values]
    if len(loo) < 3:
        reasons.append("insufficient_leave_one_out_refits")
    elif max(loo) / min(loo) > 2.0:
        reasons.append("leave_one_out_spread_exceeds_2x")
    return {
        "engineering_eligible": not reasons,
        "reasons": reasons,
        "C_INF": c_inf_value,
        "l_for_2pct": l2,
        "loo_spread_ratio": (max(loo) / min(loo)) if loo else None,
    }


def synthetic_controls() -> list[dict[str, Any]]:
    """Known-parameter controls generated before implementation."""
    specs = [
        (0.20, 0.50, 1.50),
        (0.10, 2.00, 1.00),
        (0.30, 8.00, 2.00),
        (0.05, 0.20, 0.80),
        (0.40, 20.00, 2.50),
        (0.15, 1.50, 1.20),
        (0.25, 5.00, 1.80),
        (0.12, 0.80, 1.60),
    ]
    lengths = [12.0, 20.0, 30.0, 40.0]
    out = []
    for index, (c_inf, amplitude, p) in enumerate(specs):
        values = [c_inf + amplitude * value ** (-p) for value in lengths]
        old = fit_pure_power(lengths, values)
        corrected = fit_asymptotic(lengths, values)
        expected_l2 = (0.02 * c_inf / amplitude) ** (-1.0 / p)
        errors = {
            "C_INF": rel_error(corrected["C_INF"], c_inf),
            "A": rel_error(corrected["A"], amplitude),
            "p": rel_error(corrected["p"], p),
            "l_for_2pct": rel_error(corrected["l_for_2pct"], expected_l2),
        }
        out.append({
            "id": f"synthetic_{index + 1:02d}",
            "truth": {"C_INF": c_inf, "A": amplitude, "p": p, "l_for_2pct": expected_l2},
            "lengths": lengths,
            "values": values,
            "old_fit": old,
            "old_gate": old_claim_gate(lengths, old),
            "corrected_fit": corrected,
            "relative_errors": errors,
            "recovered": max(errors.values()) <= SYNTHETIC_REL_TOL,
        })
    return out


def compute_audit() -> dict[str, Any]:
    identity = verify_target_identity()
    archived = load_json_strict(REPO / TARGET_PATHS["results"][0])
    lengths = [float(row["L"]) for row in archived["results"]]
    values = [float(row["C_T"]) for row in archived["results"]]
    old = fit_pure_power(lengths, values)
    stored = archived["fit"]
    identity_errors = {
        "a": rel_error(old["a"], float(stored["a"])),
        "b": rel_error(old["b"], float(stored["b"])),
        "p": rel_error(old["p"], float(stored["p"])),
        "R2": rel_error(old["R2"], float(stored["R2"])),
        "scale_at_L1": rel_error(old["scale_at_L1"], float(stored["ct_smooth"])),
        "l_for_2pct": rel_error(old["l_for_2pct_relative_to_L1"], float(stored["l_for_2pct"])),
    }
    if max(identity_errors.values()) > IDENTITY_REL_TOL:
        raise ValueError(f"old-fit replay mismatch: {identity_errors}")
    corrected = fit_asymptotic(lengths, values)
    loo = leave_one_out(lengths, values)
    loo_l2 = [row["l_for_2pct"] for row in loo if row["l_for_2pct"] is not None]
    if len(loo_l2) != len(loo):
        raise ValueError("a leave-one-out fit has no finite positive asymptote")
    controls = synthetic_controls()
    if len(controls) < 8 or not all(row["recovered"] for row in controls):
        raise ValueError("synthetic known-parameter recovery failed")
    if not all(not row["old_gate"]["engineering_eligible"] for row in controls):
        raise ValueError("an old pure-power control was falsely eligible")
    old_gate = old_claim_gate(lengths, old)
    corrected_gate = extrapolation_gate(
        model=corrected["model"],
        lengths=lengths,
        l_for_2pct=corrected["l_for_2pct"],
        c_inf=corrected["C_INF"],
        stationary=False,
        independent_smooth_reference=False,
        loo_l2_values=loo_l2,
    )
    legal = controls[0]
    legal_loo = leave_one_out(legal["lengths"], legal["values"])
    legal_loo_l2 = [row["l_for_2pct"] for row in legal_loo]
    legal_gate = extrapolation_gate(
        model=legal["corrected_fit"]["model"],
        lengths=legal["lengths"],
        l_for_2pct=legal["corrected_fit"]["l_for_2pct"],
        c_inf=legal["corrected_fit"]["C_INF"],
        stationary=True,
        independent_smooth_reference=True,
        loo_l2_values=legal_loo_l2,
    )
    if legal_gate["engineering_eligible"] is not True:
        raise ValueError(f"legal gate control rejected: {legal_gate}")
    prereg = load_json_strict(REPO / PREREG_SNAPSHOT)
    extrapolation_factor = min(lengths) / float(old["l_for_2pct_relative_to_L1"])
    return {
        "schema": SCHEMA,
        "target": identity,
        "scope": {
            "solver_steps": 0,
            "remote_jobs": 0,
            "gpu_jobs": 0,
            "physical_accuracy_claim": False,
            "engineering_acceptance_claim": False,
            "independence": "same-executor static adversarial audit; different-model review pending",
        },
        "prereg": {"object": prereg, "canonical_sha256": canonical_sha256(prereg)},
        "archived_input": {"lengths": lengths, "C_T": values, "stored_fit": stored},
        "old_model_replay": {
            "fit": old,
            "stored_identity_relative_errors": identity_errors,
            "max_stored_identity_relative_error": max(identity_errors.values()),
            "min_observed_L": min(lengths),
            "max_observed_L": max(lengths),
            "extrapolation_factor_min_L_over_l2": extrapolation_factor,
            "gate": old_gate,
        },
        "asymptotic_model": {
            "full_fit": corrected,
            "leave_one_out": loo,
            "l2_min": min(loo_l2),
            "l2_max": max(loo_l2),
            "l2_spread_ratio": max(loo_l2) / min(loo_l2),
            "gate": corrected_gate,
        },
        "synthetic_controls": controls,
        "gate_controls": {
            "canonical_old": old_gate,
            "canonical_corrected": corrected_gate,
            "legal_in_domain_stationary": legal_gate,
        },
        "findings": [
            {
                "id": "X204-F1",
                "severity": "HIGH",
                "claim": "ct_smooth is the smooth-geometry asymptote",
                "evidence": "The implemented model is C_T=exp(a)L^-p, so its limit at infinite L is zero and exp(a)=C_T(1).",
            },
            {
                "id": "X204-F2",
                "severity": "HIGH",
                "claim": "L_for_2pct=0.984 supports sub-2% stair error on the studied grids",
                "evidence": "For every p>0, (1.02)^(-1/p)<1.02, while the smallest observed L is 12; the extrapolation factor is greater than 12.",
            },
            {
                "id": "X204-F3",
                "severity": "HIGH",
                "claim": "the four transient points identify a geometry-only error law",
                "evidence": "No independent smooth geometry or stationarity triple is present; the non-zero-asymptote fit is model-dependent and leave-one-out L_for_2pct spans more than 2x.",
            },
        ],
        "limitations": [
            "No solver was rerun; the audit replays the archived four C_T values only.",
            "The archived runs are not stationary and have no independent smooth-geometry reference.",
            "The corrected three-parameter fit has four observations and is a diagnostic, not an identified engineering error law.",
            "The archived numerical values were inspected during task selection; blind status is limited to the predeclared synthetic controls.",
            "Different-model independent review and main-anchor accuracy evaluation were not performed.",
        ],
        "summary": {
            "old_model_limit": old["limit_at_infinite_L"],
            "ct_smooth_equals_C_at_L1": rel_error(old["scale_at_L1"], math.exp(old["a"])),
            "old_l_for_2pct": old["l_for_2pct_relative_to_L1"],
            "old_extrapolation_factor": extrapolation_factor,
            "corrected_C_INF": corrected["C_INF"],
            "corrected_A": corrected["A"],
            "corrected_p": corrected["p"],
            "corrected_l_for_2pct": corrected["l_for_2pct"],
            "loo_l2_min": min(loo_l2),
            "loo_l2_max": max(loo_l2),
            "loo_spread_ratio": max(loo_l2) / min(loo_l2),
            "synthetic_recovered": sum(row["recovered"] for row in controls),
            "synthetic_total": len(controls),
            "old_gate_false_accepts": sum(row["old_gate"]["engineering_eligible"] for row in controls),
            "canonical_old_engineering_eligible": old_gate["engineering_eligible"],
            "canonical_corrected_engineering_eligible": corrected_gate["engineering_eligible"],
            "legal_control_engineering_eligible": legal_gate["engineering_eligible"],
        },
    }


def render_markdown(audit: dict[str, Any]) -> str:
    old = audit["old_model_replay"]
    fit = audit["asymptotic_model"]["full_fit"]
    loo = audit["asymptotic_model"]["leave_one_out"]
    summary = audit["summary"]
    lines = [
        "# X204 — adversarial scientific-claim audit of X184",
        "",
        "## 1. Case and contract",
        "",
        "The target is the X184 four-point stair-step estimator at L=12/20/30/40. The reviewed claim is that its fitted `ct_smooth` and `L_for_2pct` estimate a smooth-geometry asymptote and a sub-2% stair-step error. The frozen target commit is `" + TARGET_COMMIT + "`.",
        "",
        "## 2. Method",
        "",
        "The audit independently replays the log-log fit, derives the model limit algebraically, fits `C_T=C_INF+A*L^-p` with non-negative `C_INF` and `A`, performs leave-one-out refits, and runs eight known-parameter synthetic controls. No solver steps or remote jobs are used.",
        "",
        "## 3. Results",
        "",
        "| quantity | value |",
        "|---|---:|",
        f"| old p | {old['fit']['p']:.12g} |",
        f"| old R2 | {old['fit']['R2']:.12g} |",
        f"| old limit at L→∞ | {summary['old_model_limit']:.12g} |",
        f"| old ct_smooth = C_T(1) relative identity error | {summary['ct_smooth_equals_C_at_L1']:.3e} |",
        f"| old L_for_2pct | {summary['old_l_for_2pct']:.12g} |",
        f"| min observed L / old L_for_2pct | {summary['old_extrapolation_factor']:.12g} |",
        f"| corrected C_INF | {summary['corrected_C_INF']:.12g} |",
        f"| corrected A | {summary['corrected_A']:.12g} |",
        f"| corrected p | {summary['corrected_p']:.12g} |",
        f"| corrected L_for_2pct | {summary['corrected_l_for_2pct']:.12g} |",
        f"| leave-one-out L_for_2pct min | {summary['loo_l2_min']:.12g} |",
        f"| leave-one-out L_for_2pct max | {summary['loo_l2_max']:.12g} |",
        f"| leave-one-out spread ratio | {summary['loo_spread_ratio']:.12g} |",
        f"| synthetic controls recovered | {summary['synthetic_recovered']}/{summary['synthetic_total']} |",
        "",
        "### Leave-one-out diagnostic",
        "",
        "| omitted L | C_INF | A | p | L_for_2pct |",
        "|---:|---:|---:|---:|---:|",
    ]
    for row in loo:
        lines.append(f"| {row['omitted_L']:g} | {row['C_INF']:.12g} | {row['A']:.12g} | {row['p']:.12g} | {row['l_for_2pct']:.12g} |")
    lines += [
        "",
        "## 4. Figure",
        "",
        "The progress report embeds a comparison curve of the archived points, the old pure-power model, and the non-zero-asymptote model. No field cloud is produced because this is a static inference audit with no solver field output.",
        "",
        "## 5. Findings and limitations",
        "",
    ]
    for finding in audit["findings"]:
        lines.append(f"- **{finding['severity']} {finding['id']}** — {finding['evidence']}")
    lines += ["", "All archived C_T values are transient diagnostics. The corrected fit is model-dependent and is not an engineering acceptance result.", ""]
    lines += [f"- {item}" for item in audit["limitations"]]
    lines += [
        "",
        "## 6. Error judgment and disposition",
        "",
        f"The old-fit identity replay maximum relative error is {old['max_stored_identity_relative_error']:.3e}. This checks arithmetic identity only. Physical C_T error against the experimental anchor and the question whether it is below 3% are **not evaluated**. The old extrapolation is rejected; the corrected fit remains ineligible for engineering use because it is out of domain, not stationary, lacks an independent smooth reference, and has a leave-one-out spread above 2x. Disposition: **request changes to the X184 scientific wording before its resolution estimate is reused**. Independent review is pending.",
        "",
        "## 7. Reproduction",
        "",
        "```bash",
        "PYTHONPATH=. python3 tools/suboff_accuracy/x204_x184_scientific_audit.py --run",
        "PYTHONPATH=. python3 tools/suboff_accuracy/x204_x184_scientific_audit.py --check",
        "PYTHONPATH=. python3 -m pytest -q tools/suboff_accuracy/x204_test_x184_scientific_audit.py",
        "```",
        "",
    ]
    return "\n".join(lines)


def write_outputs(audit: dict[str, Any]) -> None:
    EVIDENCE_PATH.parent.mkdir(parents=True, exist_ok=True)
    EVIDENCE_PATH.write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    REPORT_PATH.write_text(render_markdown(audit), encoding="utf-8")


def check_outputs() -> None:
    stored = load_json_strict(REPO / EVIDENCE_PATH)
    computed = compute_audit()
    stored_without_time = {key: value for key, value in stored.items() if key != "generated_at"}
    if canonical_sha256(stored_without_time) != canonical_sha256(computed):
        raise ValueError("stored evidence does not match deterministic recomputation")
    expected_md = render_markdown(computed)
    if (REPO / REPORT_PATH).read_text(encoding="utf-8") != expected_md:
        raise ValueError("stored Markdown does not match deterministic rendering")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--run", action="store_true", help="write deterministic evidence and report")
    mode.add_argument("--check", action="store_true", help="recompute and compare stored outputs")
    args = parser.parse_args(argv)
    if args.run:
        audit = compute_audit()
        audit["generated_at"] = datetime.now(timezone.utc).isoformat()
        write_outputs(audit)
        print(json.dumps({"status": "PASS", "summary": audit["summary"]}, ensure_ascii=False))
        return 0
    check_outputs()
    print(json.dumps({"status": "PASS", "checked": str(EVIDENCE_PATH)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
