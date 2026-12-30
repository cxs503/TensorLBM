#!/usr/bin/env python3
"""X232: residual adversarial audit of the X204 extrapolation gate.

The audit projects twelve predeclared invalid payloads into X204's limited
``extrapolation_gate`` signature and evaluates a companion gate that binds the
sample set, fitted parameters, and leave-one-out records.  It performs no
solver runs and makes no physical-accuracy or engineering-acceptance claim.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

REPO = Path(__file__).resolve().parents[2]
TARGET_PATH = Path("tools/suboff_accuracy/x204_x184_scientific_audit.py")
TARGET_SHA256 = "38e52ca2c2d98c6a350ec12314d310bdb7cb6de3206b475094df3937ef921038"
TARGET_EVIDENCE_PATH = Path("docs/suboff_accuracy/X204_x184_scientific_audit.json")
TARGET_EVIDENCE_SHA256 = "928ce19bfaf5a2bf821596fe691dd6dbb702b4dfbea8f30ba0a51d9e8ec3e002"
PREREG_PATH = Path("docs/suboff_accuracy/X232_prereg.json")
EVIDENCE_PATH = Path("docs/suboff_accuracy/X232_x204_extrapolation_gate_audit.json")
REPORT_PATH = Path("docs/suboff_accuracy/X232_x204_extrapolation_gate_audit.md")
SCHEMA = "x204-extrapolation-gate-residual-audit/v1"
L2_REL_TOL = 1.0e-12
LOO_SPREAD_MAX = 2.0
MODEL = "C_T=C_INF+A*L^-p"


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


def _load_target() -> Any:
    spec = importlib.util.spec_from_file_location("x232_x204_target", REPO / TARGET_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load X204 target module")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def verify_target_identity() -> dict[str, str]:
    observed = {
        "source": sha256_bytes((REPO / TARGET_PATH).read_bytes()),
        "evidence": sha256_bytes((REPO / TARGET_EVIDENCE_PATH).read_bytes()),
    }
    expected = {"source": TARGET_SHA256, "evidence": TARGET_EVIDENCE_SHA256}
    if observed != expected:
        raise ValueError(f"target identity mismatch: observed={observed}, expected={expected}")
    return observed


def _positive_real(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a real number")
    number = float(value)
    if not math.isfinite(number) or number <= 0.0:
        raise ValueError(f"{name} must be finite and positive")
    return number


def _close(left: float, right: float, rel_tol: float = L2_REL_TOL) -> bool:
    return abs(left - right) <= rel_tol * max(abs(left), abs(right))


def expected_l2(c_inf: float, amplitude: float, p: float) -> float:
    c_inf = _positive_real(c_inf, "C_INF")
    amplitude = _positive_real(amplitude, "A")
    p = _positive_real(p, "p")
    value = (0.02 * c_inf / amplitude) ** (-1.0 / p)
    return _positive_real(value, "recomputed L_for_2pct")


def _fit(c_inf: float = 0.2, amplitude: float = 0.5, p: float = 1.5) -> dict[str, Any]:
    return {
        "C_INF": c_inf,
        "A": amplitude,
        "p": p,
        "l_for_2pct": expected_l2(c_inf, amplitude, p),
    }


def _fit_for_l2(l2: float, c_inf: float = 0.2, p: float = 1.5) -> dict[str, Any]:
    amplitude = 0.02 * c_inf * l2**p
    return _fit(c_inf=c_inf, amplitude=amplitude, p=p)


def _record(omitted_l: float, fit: dict[str, Any]) -> dict[str, Any]:
    return {"omitted_L": omitted_l, "fit": copy.deepcopy(fit)}


def canonical_payload() -> dict[str, Any]:
    lengths = [12.0, 20.0, 30.0, 40.0]
    fit = _fit()
    return {
        "model": MODEL,
        "lengths": lengths,
        "fit": fit,
        "gate": {"C_INF": fit["C_INF"], "l_for_2pct": fit["l_for_2pct"]},
        "stationary": True,
        "independent_smooth_reference": True,
        "loo_records": [_record(value, fit) for value in lengths],
    }


def project_old_gate(target: Any, payload: dict[str, Any]) -> dict[str, Any]:
    return target.extrapolation_gate(
        model=payload["model"],
        lengths=payload["lengths"],
        l_for_2pct=payload["gate"]["l_for_2pct"],
        c_inf=payload["gate"]["C_INF"],
        stationary=payload["stationary"],
        independent_smooth_reference=payload["independent_smooth_reference"],
        loo_l2_values=[row["fit"]["l_for_2pct"] for row in payload["loo_records"]],
    )


def _validate_fit(fit: Any, label: str, violations: list[str]) -> float | None:
    if not isinstance(fit, dict):
        violations.append(f"{label}: fit must be an object")
        return None
    missing = sorted({"C_INF", "A", "p", "l_for_2pct"} - set(fit))
    if missing:
        violations.append(f"{label}: missing fit keys {missing}")
        return None
    try:
        c_inf = _positive_real(fit["C_INF"], f"{label}.C_INF")
        amplitude = _positive_real(fit["A"], f"{label}.A")
        p = _positive_real(fit["p"], f"{label}.p")
        stored_l2 = _positive_real(fit["l_for_2pct"], f"{label}.l_for_2pct")
        recomputed = expected_l2(c_inf, amplitude, p)
    except ValueError as exc:
        violations.append(f"{label}: {exc}")
        return None
    if not _close(stored_l2, recomputed):
        violations.append(f"{label}: l_for_2pct identity mismatch")
    return recomputed


def strict_gate(payload: Any) -> dict[str, Any]:
    """Fail-closed companion gate for a complete X204-style payload."""
    violations: list[str] = []
    recomputed_l2: float | None = None
    loo_spread: float | None = None
    if not isinstance(payload, dict):
        return {"engineering_eligible": False, "violations": ["payload must be an object"]}

    if payload.get("model") != MODEL:
        violations.append("wrong_model")
    lengths_value = payload.get("lengths")
    if not isinstance(lengths_value, list):
        violations.append("lengths must be a list")
        lengths: list[float] = []
    else:
        try:
            lengths = [_positive_real(value, "L") for value in lengths_value]
        except ValueError as exc:
            violations.append(str(exc))
            lengths = []
        if len(lengths) < 3:
            violations.append("at_least_three_distinct_lengths_required")
        if len(set(lengths)) != len(lengths):
            violations.append("duplicate_lengths")

    fit = payload.get("fit")
    recomputed_l2 = _validate_fit(fit, "full_fit", violations)
    gate = payload.get("gate")
    if not isinstance(gate, dict):
        violations.append("gate projection must be an object")
    else:
        try:
            gate_c_inf = _positive_real(gate.get("C_INF"), "gate.C_INF")
            gate_l2 = _positive_real(gate.get("l_for_2pct"), "gate.l_for_2pct")
            if isinstance(fit, dict):
                if not _close(gate_c_inf, _positive_real(fit.get("C_INF"), "fit.C_INF")):
                    violations.append("gate.C_INF does not match full fit")
                if not _close(gate_l2, _positive_real(fit.get("l_for_2pct"), "fit.l_for_2pct")):
                    violations.append("gate.l_for_2pct does not match full fit")
        except ValueError as exc:
            violations.append(str(exc))

    if payload.get("stationary") is not True:
        violations.append("not_stationary")
    if payload.get("independent_smooth_reference") is not True:
        violations.append("no_independent_smooth_reference")

    if lengths:
        lower, upper = min(lengths), max(lengths)
        if isinstance(gate, dict):
            try:
                gate_l2 = _positive_real(gate.get("l_for_2pct"), "gate.l_for_2pct")
                if not lower <= gate_l2 <= upper:
                    violations.append("l_for_2pct_outside_observed_domain")
            except ValueError:
                pass
    else:
        lower = upper = 0.0

    records = payload.get("loo_records")
    if not isinstance(records, list):
        violations.append("loo_records must be a list")
        records = []
    if len(records) != len(lengths):
        violations.append("loo_record_count_does_not_match_lengths")

    omitted: list[float] = []
    loo_values: list[float] = []
    for index, row in enumerate(records):
        label = f"loo_records[{index}]"
        if not isinstance(row, dict):
            violations.append(f"{label}: record must be an object")
            continue
        try:
            omitted_l = _positive_real(row.get("omitted_L"), f"{label}.omitted_L")
            omitted.append(omitted_l)
        except ValueError as exc:
            violations.append(str(exc))
        record_l2 = _validate_fit(row.get("fit"), label, violations)
        if record_l2 is None:
            continue
        try:
            stored_l2 = _positive_real(row["fit"]["l_for_2pct"], f"{label}.l_for_2pct")
            loo_values.append(stored_l2)
            if lengths and not lower <= stored_l2 <= upper:
                violations.append(f"{label}: l_for_2pct_outside_observed_domain")
        except (KeyError, ValueError):
            pass

    if lengths and sorted(omitted) != sorted(lengths):
        violations.append("loo_omitted_lengths_do_not_cover_sample")
    if len(loo_values) >= 2:
        loo_spread = max(loo_values) / min(loo_values)
        if loo_spread > LOO_SPREAD_MAX:
            violations.append("leave_one_out_spread_exceeds_2x")

    return {
        "engineering_eligible": not violations,
        "violations": violations,
        "recomputed_l_for_2pct": recomputed_l2,
        "loo_spread_ratio": loo_spread,
    }


def mutation_campaign() -> list[dict[str, Any]]:
    base = canonical_payload()
    mutations: list[tuple[str, str, dict[str, Any]]] = []

    payload = copy.deepcopy(base)
    payload["lengths"] = [25.0]
    payload["gate"]["l_for_2pct"] = 25.0
    for row in payload["loo_records"]:
        row["fit"] = _fit_for_l2(25.0)
        row["fit"]["l_for_2pct"] = 25.0
    mutations.append(("M01", "single_observation", payload))

    payload = copy.deepcopy(base)
    payload["lengths"] = [25.0, 25.0, 25.0]
    payload["gate"]["l_for_2pct"] = 25.0
    payload["loo_records"] = payload["loo_records"][:3]
    for row in payload["loo_records"]:
        row["fit"] = _fit_for_l2(25.0)
        row["fit"]["l_for_2pct"] = 25.0
    mutations.append(("M02", "duplicate_lengths", payload))

    payload = copy.deepcopy(base)
    payload["loo_records"] = payload["loo_records"][:3]
    mutations.append(("M03", "loo_count_too_few", payload))

    payload = copy.deepcopy(base)
    payload["lengths"] = [12.0, 20.0, 30.0]
    mutations.append(("M04", "loo_count_too_many", payload))

    payload = copy.deepcopy(base)
    for row, value in zip(payload["loo_records"], [100.0, 101.0, 102.0, 103.0]):
        row["fit"] = _fit_for_l2(value)
    mutations.append(("M05", "loo_all_outside_domain", payload))

    payload = copy.deepcopy(base)
    payload["loo_records"][-1]["fit"] = _fit_for_l2(49.0)
    mutations.append(("M06", "loo_one_outside_domain_below_2x", payload))

    payload = copy.deepcopy(base)
    payload["loo_records"][1]["omitted_L"] = 12.0
    mutations.append(("M07", "loo_omitted_identity_not_covering", payload))

    payload = copy.deepcopy(base)
    payload["gate"]["l_for_2pct"] = 30.0
    mutations.append(("M08", "gate_l2_does_not_match_fit", payload))

    payload = copy.deepcopy(base)
    payload["fit"]["A"] = 0.0
    mutations.append(("M09", "zero_amplitude_with_finite_l2", payload))

    payload = copy.deepcopy(base)
    payload["fit"]["p"] = 0.0
    mutations.append(("M10", "nonpositive_exponent_with_finite_l2", payload))

    payload = copy.deepcopy(base)
    payload["gate"]["C_INF"] = 0.3
    mutations.append(("M11", "gate_asymptote_does_not_match_fit", payload))

    payload = copy.deepcopy(base)
    payload["loo_records"][2]["fit"]["A"] = 0.6
    mutations.append(("M12", "loo_fit_identity_inconsistent", payload))

    return [{"id": ident, "name": name, "payload": payload} for ident, name, payload in mutations]


def legal_controls() -> list[dict[str, Any]]:
    base = canonical_payload()
    controls: list[tuple[str, str, dict[str, Any]]] = []

    controls.append(("L01", "key_reorder", dict(reversed(list(base.items())))))

    payload = copy.deepcopy(base)
    payload["lengths"] = list(reversed(payload["lengths"]))
    controls.append(("L02", "lengths_reorder", payload))

    payload = copy.deepcopy(base)
    payload["loo_records"] = list(reversed(payload["loo_records"]))
    controls.append(("L03", "loo_records_reorder", payload))

    payload = copy.deepcopy(base)
    payload["gate"]["l_for_2pct"] = 25
    controls.append(("L04", "integer_equivalent_gate_l2", payload))

    payload = copy.deepcopy(base)
    payload["gate"]["l_for_2pct"] = 25.0 * (1.0 + 1.0e-13)
    controls.append(("L05", "float_roundoff_within_identity_tolerance", payload))

    payload = copy.deepcopy(base)
    payload["lengths"] = [12.0, 20.0, 25.0, 30.0, 40.0]
    payload["loo_records"] = [_record(value, payload["fit"]) for value in payload["lengths"]]
    controls.append(("L06", "extra_resolution_with_complete_loo", payload))

    return [{"id": ident, "name": name, "payload": payload} for ident, name, payload in controls]


def compute_audit() -> dict[str, Any]:
    identity = verify_target_identity()
    target = _load_target()
    prereg = load_json_strict(REPO / PREREG_PATH)
    mutations = mutation_campaign()
    controls = legal_controls()
    mutation_results = []
    for row in mutations:
        old = project_old_gate(target, row["payload"])
        strict = strict_gate(row["payload"])
        mutation_results.append({**row, "old_gate": old, "strict_gate": strict})
    control_results = []
    for row in controls:
        old = project_old_gate(target, row["payload"])
        strict = strict_gate(row["payload"])
        control_results.append({**row, "old_gate": old, "strict_gate": strict})
    canonical = canonical_payload()
    canonical_old = project_old_gate(target, canonical)
    canonical_strict = strict_gate(canonical)
    old_false_accepts = sum(row["old_gate"]["engineering_eligible"] is True for row in mutation_results)
    strict_rejects = sum(row["strict_gate"]["engineering_eligible"] is False for row in mutation_results)
    legal_accepts = sum(row["strict_gate"]["engineering_eligible"] is True for row in control_results)
    if old_false_accepts != 12 or strict_rejects != 12 or legal_accepts != 6:
        raise ValueError(
            f"predeclared campaign failed: old_false_accepts={old_false_accepts}, "
            f"strict_rejects={strict_rejects}, legal_accepts={legal_accepts}"
        )
    if canonical_old["engineering_eligible"] is not True or canonical_strict["engineering_eligible"] is not True:
        raise ValueError("canonical control was rejected")
    return {
        "schema": SCHEMA,
        "target": {
            "path": TARGET_PATH.as_posix(),
            "source_sha256": identity["source"],
            "evidence_path": TARGET_EVIDENCE_PATH.as_posix(),
            "evidence_sha256": identity["evidence"],
        },
        "prereg": {"object": prereg, "canonical_sha256": canonical_sha256(prereg)},
        "scope": {
            "solver_steps": 0,
            "remote_jobs": 0,
            "gpu_jobs": 0,
            "physical_accuracy_claim": False,
            "engineering_acceptance_claim": False,
            "independence": "same-executor static adversarial audit; different-model review pending",
        },
        "canonical_control": {"payload": canonical, "old_gate": canonical_old, "strict_gate": canonical_strict},
        "mutations": mutation_results,
        "legal_controls": control_results,
        "findings": [
            {
                "id": "X232-F1",
                "severity": "HIGH",
                "claim": "X204 extrapolation_gate validates the sample and leave-one-out structure",
                "evidence": "M01-M07: single/duplicate L, mismatched leave-one-out counts, out-of-domain leave-one-out values, and broken omitted-L coverage are all accepted.",
            },
            {
                "id": "X232-F2",
                "severity": "HIGH",
                "claim": "X204 extrapolation_gate binds l_for_2pct to the fitted model",
                "evidence": "M08-M12: gate/full-fit mismatch, zero amplitude, nonpositive exponent, asymptote mismatch, and inconsistent leave-one-out fits are all accepted.",
            },
            {
                "id": "X232-F3",
                "severity": "MEDIUM",
                "claim": "X204 tests establish the residual gate contract",
                "evidence": "The X204 suite exercises wrong model, missing asymptote, stationarity, and spread, but not the twelve structural/identity mutations reproduced here.",
            },
        ],
        "limitations": [
            "No solver was rerun; the audit evaluates gate semantics only.",
            "The canonical and legal controls are synthetic known-parameter payloads, not physical SUBOFF runs.",
            "The same executor and repository were used; different-model independent review is pending.",
            "No physical C_T error, grid convergence, stationarity, or engineering acceptance is claimed.",
        ],
        "summary": {
            "old_false_accepts": old_false_accepts,
            "strict_rejects": strict_rejects,
            "legal_controls_accepted": legal_accepts,
            "canonical_old_eligible": canonical_old["engineering_eligible"],
            "canonical_strict_eligible": canonical_strict["engineering_eligible"],
            "mutation_total": len(mutation_results),
            "legal_control_total": len(control_results),
        },
    }


def render_markdown(audit: dict[str, Any]) -> str:
    summary = audit["summary"]
    lines = [
        "# X232 — residual audit of the X204 extrapolation gate",
        "",
        "## 1. Case and contract",
        "",
        "X204 correctly rejects the X184 pure-power extrapolation, but its companion `extrapolation_gate` is a pure function with a reduced signature. The reviewed contract is whether that function can safely classify a complete stair-step extrapolation payload as engineering eligible.",
        "",
        "## 2. Method",
        "",
        "Twelve predeclared single-concept payload mutations are projected into X204's signature. X232 independently validates sample cardinality/uniqueness, full-fit and gate consistency, the `L_for_2pct=(0.02*C_INF/A)^(-1/p)` identity, leave-one-out count/coverage/domain, and the frozen 2x spread limit. No solver steps or remote jobs are used.",
        "",
        "## 3. Results",
        "",
        "| metric | value |",
        "|---|---:|",
        f"| X204 false accepts | {summary['old_false_accepts']}/{summary['mutation_total']} |",
        f"| X232 strict rejections | {summary['strict_rejects']}/{summary['mutation_total']} |",
        f"| legal controls accepted | {summary['legal_controls_accepted']}/{summary['legal_control_total']} |",
        f"| canonical old/strict eligible | {summary['canonical_old_eligible']} / {summary['canonical_strict_eligible']} |",
        "",
        "### Mutation campaign",
        "",
        "| id | mutation | X204 eligible | X232 eligible | first X232 violations |",
        "|---|---|---:|---:|---|",
    ]
    for row in audit["mutations"]:
        violations = ", ".join(row["strict_gate"]["violations"][:3]) or "none"
        lines.append(
            f"| {row['id']} | {row['name']} | {row['old_gate']['engineering_eligible']} | "
            f"{row['strict_gate']['engineering_eligible']} | {violations} |"
        )
    lines += [
        "",
        "### Legal controls",
        "",
        "| id | control | X204 eligible | X232 eligible |",
        "|---|---|---:|---:|",
    ]
    for row in audit["legal_controls"]:
        lines.append(
            f"| {row['id']} | {row['name']} | {row['old_gate']['engineering_eligible']} | "
            f"{row['strict_gate']['engineering_eligible']} |"
        )
    lines += [
        "",
        "## 4. Figure",
        "",
        "The progress report contains a mutation acceptance/rejection chart. No field cloud is produced because this static gate audit executes zero solver steps.",
        "",
        "## 5. Findings and limitations",
        "",
        "- **HIGH X232-F1** — X204 does not validate sample cardinality/uniqueness or leave-one-out count, coverage, and domain (M01-M07).",
        "- **HIGH X232-F2** — X204 does not bind the gate projection or leave-one-out records to the fitted `C_INF/A/p/L_for_2pct` identity (M08-M12).",
        "- **MEDIUM X232-F3** — Existing X204 tests do not cover these structural and identity failure modes.",
        "",
        "The canonical payload is synthetic. This audit does not establish physical C_T accuracy, stationarity, grid convergence, or engineering acceptance. Different-model independent review is pending.",
        "",
        "## 6. Error judgment and disposition",
        "",
        "The result is a gate-contract defect count, not a physical error percentage. The question whether SUBOFF C_T is below 3% is **not evaluated**. Disposition: **request changes to X204 before `extrapolation_gate` is reused as an SP1 evidence authority**. The X232 companion gate is implementation complete, pending independent review.",
        "",
        "## 7. Reproduction",
        "",
        "```bash",
        "PYTHONPATH=. python3 tools/suboff_accuracy/x232_x204_extrapolation_gate_audit.py --write",
        "PYTHONPATH=. python3 tools/suboff_accuracy/x232_x204_extrapolation_gate_audit.py --check",
        "PYTHONPATH=. python3 -m pytest -q tools/suboff_accuracy/x232_test_x204_extrapolation_gate_audit.py",
        "```",
        "",
    ]
    return "\n".join(lines)


def write_evidence() -> dict[str, Any]:
    audit = compute_audit()
    audit["generated_at"] = datetime.now(timezone.utc).isoformat()
    (REPO / EVIDENCE_PATH).write_text(
        json.dumps(audit, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    (REPO / REPORT_PATH).write_text(render_markdown(audit), encoding="utf-8")
    return audit


def check_evidence() -> dict[str, Any]:
    stored = load_json_strict(REPO / EVIDENCE_PATH)
    generated_at = stored.pop("generated_at", None)
    if generated_at is None:
        raise ValueError("stored evidence has no generated_at")
    recomputed = compute_audit()
    if canonical_sha256(stored) != canonical_sha256(recomputed):
        raise ValueError("stored evidence does not match deterministic recomputation")
    return recomputed


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--write", action="store_true", help="write evidence and Markdown report")
    group.add_argument("--check", action="store_true", help="recompute and compare stored evidence")
    group.add_argument("--self-test", action="store_true", help="run the predeclared campaign without writing")
    args = parser.parse_args(argv)
    if args.write:
        audit = write_evidence()
    elif args.check:
        audit = check_evidence()
    else:
        audit = compute_audit()
    summary = audit["summary"]
    print(
        json.dumps(
            {
                "status": "PASS",
                "old_false_accepts": summary["old_false_accepts"],
                "strict_rejects": summary["strict_rejects"],
                "legal_controls_accepted": summary["legal_controls_accepted"],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
