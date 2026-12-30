"""Adversarial evidence-integrity audit for the T10 mixed-precision AD bound.

The original T10 ``--check`` accepts an artifact when its stored ``pass`` is
true and every stored ``gates_passed`` value is true.  It does not recompute
those claims from the archived gradients.  This tool reproduces that gap with
predeclared mutations and provides a strict, fail-closed verifier.

Only archived real evidence is used; no solver result is synthesized.  The
strict verifier checks JSON ambiguity, schema, types, finite values, forward
loss equality, relative-L2 metrics, finite-difference metrics, and all eight
predeclared gates.  It does not claim independent model verification or prove
the provenance of the original artifact; those limitations are recorded in
the generated report.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
TASK_KEY = "theme-adapp-1230-0732-17"
EVIDENCE = ROOT / "docs" / "theme-adapp-1230-0019-40" / "results.json"
ORIGINAL_TOOL = ROOT / "tools" / "theme-adapp-1230-0019-40_bf16_bound.py"

PARAMS = ("r_over_l", "l_over_d_mult", "nose_len_mult", "stern_len_mult")
STEPS = (20, 40)
GATE_FP32 = 1.0e-4
GATE_BF16 = 5.0e-2
GATE_FD = 1.0e-5
STABILITY_FACTOR = 2.0
STABILITY_FLOOR = 1.0e-6
METRIC_TOLERANCE = 1.0e-12

ROOT_KEYS = {"task_key", "scheme", "gates", "rows", "gates_passed", "pass"}
SCHEME_KEYS = {
    "forward",
    "backward",
    "cpu_bf16_optin",
    "grid",
    "params",
    "fd_relative_step",
}
GATE_KEYS = {"fp32_max", "bf16_max", "fd_max", "stability"}
GATE_FLAGS = {
    "fp32_20",
    "fp32_40",
    "bf16_20",
    "bf16_40",
    "stability_fp32",
    "stability_bf16",
    "fd_20",
    "fd_40",
}
ROW_KEYS = {
    "steps",
    "loss_fp64",
    "loss_fp32",
    "loss_bf16",
    "grad_fp64",
    "grad_fp32",
    "grad_bf16",
    "grad_fd",
    "rel_fp32",
    "rel_bf16",
    "rel_fd",
}
EXPECTED_SCHEME = {
    "forward": "FP64 GEMM (differentiable_step_gemm, checkpoint=True)",
    "backward": (
        "constant-left GEMM VJP quantized to the arm dtype, FP32 accumulation "
        "for bf16 (bf16_mm_fp32), cast to FP64"
    ),
    "cpu_bf16_optin": "TENSORLBM_BF16_CPU=1",
    "grid": "L=12 SUBOFF bare hull, 25x25x72 cells, Re=1000, u_in=0.06",
    "params": list(PARAMS),
    "fd_relative_step": 1.0e-6,
}

MUTATIONS = (
    "bf16_gradient_drift",
    "fp32_gradient_drift",
    "fp64_gradient_drift",
    "fd_gradient_drift",
    "rel_bf16_forged",
    "rel_fp32_forged",
    "rel_fd_forged",
    "nonfinite_gradient",
    "infinite_gradient",
    "loss_mismatch",
    "missing_row",
    "duplicate_row",
    "bool_steps",
    "float_steps",
    "wrong_params",
    "relaxed_threshold",
    "extra_gate_flag",
    "extra_root_key",
    "wrong_task_key",
    "duplicate_pass_key",
)
CONTROLS = ("original", "compact", "sorted_keys", "reordered_grad_dicts")


class EvidenceError(ValueError):
    """Raised when an artifact violates the strict evidence contract."""


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _reject_constant(value: str) -> None:
    raise EvidenceError(f"non-finite JSON constant: {value}")


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise EvidenceError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def strict_json_loads(text: str) -> Any:
    """Parse JSON without duplicate keys or NaN/Infinity extensions."""
    return json.loads(
        text,
        object_pairs_hook=_unique_object,
        parse_constant=_reject_constant,
    )


def legacy_check_text(text: str) -> dict[str, Any]:
    """Reproduce the original T10 ``--check`` semantics exactly."""
    try:
        payload = json.loads(text)
        accepted = bool(payload.get("pass")) and all(payload.get("gates_passed", {}).values())
        return {"accepted": accepted, "error": None}
    except Exception as exc:  # pragma: no cover - defensive CLI boundary
        return {"accepted": False, "error": type(exc).__name__}


def _require_dict(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise EvidenceError(f"{name} must be an object")
    return value


def _require_exact_keys(value: dict[str, Any], expected: set[str], name: str) -> None:
    actual = set(value)
    if actual != expected:
        missing = sorted(expected - actual)
        extra = sorted(actual - expected)
        raise EvidenceError(f"{name} keys mismatch: missing={missing}, extra={extra}")


def _require_number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise EvidenceError(f"{name} must be a number, not {type(value).__name__}")
    number = float(value)
    if not math.isfinite(number):
        raise EvidenceError(f"{name} must be finite")
    return number


def _require_bool(value: Any, name: str) -> bool:
    if type(value) is not bool:
        raise EvidenceError(f"{name} must be a boolean")
    return value


def _relative_l2(values: list[float], reference: list[float]) -> float:
    numerator = math.sqrt(sum((x - y) ** 2 for x, y in zip(values, reference)))
    denominator = math.sqrt(sum(x * x for x in reference))
    if denominator > 0.0:
        return numerator / denominator
    return 0.0 if numerator == 0.0 else float("inf")


def _gradient_vector(row: dict[str, Any], key: str) -> list[float]:
    gradient = _require_dict(row[key], key)
    _require_exact_keys(gradient, set(PARAMS), key)
    return [_require_number(gradient[name], f"{key}.{name}") for name in PARAMS]


def _metric_difference(stored: Any, recomputed: float, name: str) -> float:
    stored_number = _require_number(stored, name)
    if not math.isfinite(recomputed):
        raise EvidenceError(f"recomputed {name} is not finite")
    difference = abs(stored_number - recomputed)
    if difference > METRIC_TOLERANCE:
        raise EvidenceError(
            f"{name} does not match raw gradients: stored={stored_number:.17g}, "
            f"recomputed={recomputed:.17g}"
        )
    return difference


def verify_payload(payload: Any, *, require_pass: bool = True) -> dict[str, Any]:
    """Validate and independently recompute a T10 evidence artifact.

    ``require_pass=True`` implements the CLI acceptance contract.  Callers may
    set it to false to validate the integrity of an honestly failing artifact.
    """
    root = _require_dict(payload, "root")
    _require_exact_keys(root, ROOT_KEYS, "root")
    if root["task_key"] != "theme-adapp-1230-0019-40":
        raise EvidenceError("unexpected task_key")

    scheme = _require_dict(root["scheme"], "scheme")
    _require_exact_keys(scheme, SCHEME_KEYS, "scheme")
    for key, expected in EXPECTED_SCHEME.items():
        if key == "fd_relative_step":
            actual = _require_number(scheme[key], "scheme.fd_relative_step")
            if actual != expected:
                raise EvidenceError("unexpected finite-difference relative step")
        elif scheme[key] != expected:
            raise EvidenceError(f"unexpected scheme.{key}")

    gates = _require_dict(root["gates"], "gates")
    _require_exact_keys(gates, GATE_KEYS, "gates")
    for key, expected in (
        ("fp32_max", GATE_FP32),
        ("bf16_max", GATE_BF16),
        ("fd_max", GATE_FD),
    ):
        if _require_number(gates[key], f"gates.{key}") != expected:
            raise EvidenceError(f"unexpected gate threshold: {key}")
    if gates["stability"] != "rel(40) <= 2*rel(20) + 1e-6":
        raise EvidenceError("unexpected stability contract")

    rows = root["rows"]
    if not isinstance(rows, list) or len(rows) != len(STEPS):
        raise EvidenceError("rows must contain exactly the 20-step and 40-step records")
    if any(not isinstance(row, dict) for row in rows):
        raise EvidenceError("every row must be an object")
    if tuple(row.get("steps") for row in rows) != STEPS:
        raise EvidenceError("row steps must be exactly [20, 40] in order")
    for row in rows:
        _require_exact_keys(row, ROW_KEYS, f"row[{row['steps']}]")
        if type(row["steps"]) is not int:
            raise EvidenceError("row steps must be integers")

    recomputed_rows: list[dict[str, Any]] = []
    metric_differences: list[float] = []
    loss_differences: list[float] = []
    for row in rows:
        steps = row["steps"]
        g64 = _gradient_vector(row, "grad_fp64")
        g32 = _gradient_vector(row, "grad_fp32")
        g16 = _gradient_vector(row, "grad_bf16")
        gfd = _gradient_vector(row, "grad_fd")
        losses = {
            key: _require_number(row[key], key)
            for key in ("loss_fp64", "loss_fp32", "loss_bf16")
        }
        rel32 = _relative_l2(g32, g64)
        rel16 = _relative_l2(g16, g64)
        relfd = _relative_l2(g64, gfd)
        for key, recomputed in (
            ("rel_fp32", rel32),
            ("rel_bf16", rel16),
            ("rel_fd", relfd),
        ):
            metric_differences.append(_metric_difference(row[key], recomputed, f"row[{steps}].{key}"))
        for key in ("loss_fp32", "loss_bf16"):
            difference = abs(losses[key] - losses["loss_fp64"])
            allowed = 1.0e-12 * max(1.0, abs(losses["loss_fp64"]))
            if difference > allowed:
                raise EvidenceError(f"row[{steps}].{key} differs from the FP64 forward loss")
            loss_differences.append(difference)
        recomputed_rows.append(
            {
                "steps": steps,
                "rel_fp32": rel32,
                "rel_bf16": rel16,
                "rel_fd": relfd,
            }
        )

    by_steps = {row["steps"]: row for row in recomputed_rows}
    recomputed_gates = {
        "fp32_20": by_steps[20]["rel_fp32"] <= GATE_FP32,
        "fp32_40": by_steps[40]["rel_fp32"] <= GATE_FP32,
        "bf16_20": by_steps[20]["rel_bf16"] <= GATE_BF16,
        "bf16_40": by_steps[40]["rel_bf16"] <= GATE_BF16,
        "stability_fp32": (
            by_steps[40]["rel_fp32"]
            <= STABILITY_FACTOR * by_steps[20]["rel_fp32"] + STABILITY_FLOOR
        ),
        "stability_bf16": (
            by_steps[40]["rel_bf16"]
            <= STABILITY_FACTOR * by_steps[20]["rel_bf16"] + STABILITY_FLOOR
        ),
        "fd_20": by_steps[20]["rel_fd"] <= GATE_FD,
        "fd_40": by_steps[40]["rel_fd"] <= GATE_FD,
    }
    stored_gates = _require_dict(root["gates_passed"], "gates_passed")
    _require_exact_keys(stored_gates, GATE_FLAGS, "gates_passed")
    for key in GATE_FLAGS:
        _require_bool(stored_gates[key], f"gates_passed.{key}")
    if stored_gates != recomputed_gates:
        raise EvidenceError("stored gates_passed does not match recomputed gates")
    stored_pass = _require_bool(root["pass"], "pass")
    recomputed_pass = all(recomputed_gates.values())
    if stored_pass != recomputed_pass:
        raise EvidenceError("stored pass does not match recomputed gates")
    if require_pass and not recomputed_pass:
        raise EvidenceError("artifact honestly fails one or more predeclared gates")

    return {
        "pass": recomputed_pass,
        "max_metric_difference": max(metric_differences, default=0.0),
        "max_loss_difference": max(loss_differences, default=0.0),
        "recomputed_rows": recomputed_rows,
        "recomputed_gates": recomputed_gates,
        "review_status": "pending_independent_review",
    }


def _mutate_payload(payload: dict[str, Any], name: str) -> dict[str, Any]:
    mutated = copy.deepcopy(payload)
    if name == "bf16_gradient_drift":
        mutated["rows"][0]["grad_bf16"][PARAMS[0]] += 1.0
    elif name == "fp32_gradient_drift":
        mutated["rows"][1]["grad_fp32"][PARAMS[0]] += 1.0
    elif name == "fp64_gradient_drift":
        mutated["rows"][0]["grad_fp64"][PARAMS[0]] += 1.0
    elif name == "fd_gradient_drift":
        mutated["rows"][1]["grad_fd"][PARAMS[0]] += 1.0
    elif name == "rel_bf16_forged":
        mutated["rows"][0]["rel_bf16"] = 0.0
    elif name == "rel_fp32_forged":
        mutated["rows"][1]["rel_fp32"] = 0.0
    elif name == "rel_fd_forged":
        mutated["rows"][0]["rel_fd"] = 0.0
    elif name == "nonfinite_gradient":
        mutated["rows"][0]["grad_bf16"][PARAMS[0]] = float("nan")
    elif name == "infinite_gradient":
        mutated["rows"][1]["grad_fp32"][PARAMS[0]] = float("inf")
    elif name == "loss_mismatch":
        mutated["rows"][0]["loss_bf16"] += 1.0
    elif name == "missing_row":
        mutated["rows"].pop()
    elif name == "duplicate_row":
        mutated["rows"][1] = copy.deepcopy(mutated["rows"][0])
    elif name == "bool_steps":
        mutated["rows"][0]["steps"] = True
    elif name == "float_steps":
        mutated["rows"][0]["steps"] = 20.0
    elif name == "wrong_params":
        mutated["scheme"]["params"] = list(reversed(PARAMS))
    elif name == "relaxed_threshold":
        mutated["gates"]["bf16_max"] = 1.0
    elif name == "extra_gate_flag":
        mutated["gates_passed"]["always_true"] = True
    elif name == "extra_root_key":
        mutated["unclaimed_extension"] = True
    elif name == "wrong_task_key":
        mutated["task_key"] = "not-the-t10-artifact"
    elif name == "duplicate_pass_key":
        raise EvidenceError("duplicate_pass_key is a raw-text mutation")
    else:  # pragma: no cover - test contract guard
        raise AssertionError(name)
    return mutated


def mutation_text(payload: dict[str, Any], name: str) -> str:
    if name == "duplicate_pass_key":
        text = json.dumps(payload, indent=1)
        needle = '"pass": true'
        if text.count(needle) != 1:
            raise EvidenceError("could not locate unique root pass field")
        return text.replace(needle, '"pass": false, "pass": true', 1)
    return json.dumps(_mutate_payload(payload, name), indent=1)


def control_text(payload: dict[str, Any], name: str) -> str:
    if name == "original":
        return json.dumps(payload, indent=1)
    if name == "compact":
        return json.dumps(payload, separators=(",", ":"))
    if name == "sorted_keys":
        return json.dumps(payload, indent=2, sort_keys=True)
    if name == "reordered_grad_dicts":
        reordered = copy.deepcopy(payload)
        for row in reordered["rows"]:
            for key in ("grad_fp64", "grad_fp32", "grad_bf16", "grad_fd"):
                row[key] = dict(reversed(list(row[key].items())))
        reordered["gates_passed"] = dict(reversed(list(reordered["gates_passed"].items())))
        return json.dumps(reordered, indent=1)
    raise AssertionError(name)


def run_audit(evidence_path: Path = EVIDENCE) -> dict[str, Any]:
    text = evidence_path.read_text(encoding="utf-8")
    real = strict_json_loads(text)
    real_check = verify_payload(real)
    legacy_real = legacy_check_text(text)

    mutation_rows: list[dict[str, Any]] = []
    for name in MUTATIONS:
        candidate = mutation_text(real, name)
        legacy = legacy_check_text(candidate)
        try:
            verify_payload(strict_json_loads(candidate))
            strict = {"rejected": False, "error": None}
        except Exception as exc:
            strict = {"rejected": True, "error": type(exc).__name__}
        mutation_rows.append(
            {
                "name": name,
                "legacy_accepted": legacy["accepted"],
                "legacy_error": legacy["error"],
                "strict_rejected": strict["rejected"],
                "strict_error": strict["error"],
            }
        )

    control_rows: list[dict[str, Any]] = []
    for name in CONTROLS:
        candidate = control_text(real, name)
        try:
            verify_payload(strict_json_loads(candidate))
            control_rows.append({"name": name, "strict_accepted": True, "error": None})
        except Exception as exc:
            control_rows.append(
                {"name": name, "strict_accepted": False, "error": type(exc).__name__}
            )

    legacy_false_accepts = sum(row["legacy_accepted"] for row in mutation_rows)
    legacy_crashes = sum(row["legacy_error"] is not None for row in mutation_rows)
    strict_rejections = sum(row["strict_rejected"] for row in mutation_rows)
    strict_control_acceptances = sum(row["strict_accepted"] for row in control_rows)
    passed = (
        legacy_real["accepted"]
        and real_check["pass"]
        and real_check["max_metric_difference"] <= METRIC_TOLERANCE
        and legacy_false_accepts >= 16
        and legacy_crashes == 0
        and strict_rejections == len(MUTATIONS)
        and strict_control_acceptances == len(CONTROLS)
    )
    return {
        "schema": "tensorlbm.t10-ad-evidence-audit/v1",
        "task_key": TASK_KEY,
        "evidence": {
            "path": evidence_path.relative_to(ROOT).as_posix(),
            "sha256": _sha256(evidence_path),
            "legacy_check_accepted": legacy_real["accepted"],
            "strict_check": real_check,
        },
        "source_sha256": {
            ORIGINAL_TOOL.relative_to(ROOT).as_posix(): _sha256(ORIGINAL_TOOL),
            Path(__file__).relative_to(ROOT).as_posix(): _sha256(Path(__file__)),
        },
        "predeclared": {
            "mutation_count": len(MUTATIONS),
            "minimum_legacy_false_accepts": 16,
            "required_strict_rejections": len(MUTATIONS),
            "legal_control_count": len(CONTROLS),
            "metric_tolerance": METRIC_TOLERANCE,
        },
        "mutations": mutation_rows,
        "controls": control_rows,
        "summary": {
            "legacy_false_accepts": legacy_false_accepts,
            "legacy_crashes": legacy_crashes,
            "strict_rejections": strict_rejections,
            "strict_control_acceptances": strict_control_acceptances,
        },
        "limitations": [
            "The original artifact does not embed a source hash; source provenance is not proven by this audit.",
            "The artifact stores final FD gradients but not the plus/minus perturbed losses, so FD derivative provenance is not independently recomputed.",
            "The audit independently recomputes evidence arithmetic but is not an independent-model engineering verification.",
            "No new solver rollout was run; numerical values come from the archived real T10 artifact.",
        ],
        "review_status": "pending_independent_review",
        "pass": passed,
    }


def render_markdown(audit: dict[str, Any]) -> str:
    evidence = audit["evidence"]
    check = evidence["strict_check"]
    summary = audit["summary"]
    lines = [
        "# T10 mixed-precision AD evidence-integrity audit",
        "",
        "## Scope and independence",
        "",
        "The original T10 checker trusts stored `pass` and `gates_passed` fields. "
        "This audit reconstructs the acceptance path, mutates the archived real "
        "artifact, and recomputes every metric from raw gradients. It is an "
        "executor-side adversarial review, not an independent-model engineering "
        "verification; independent review remains pending.",
        "",
        "## Method",
        "",
        "The strict verifier rejects duplicate JSON keys and non-finite constants, "
        "enforces the exact T10 schema and types, checks forward-loss equality, "
        "recomputes FP32/BF16/FD relative-L2 errors, and recomputes all eight "
        "predeclared gates. Twenty mutations were declared before running the "
        "audit. Four semantically equivalent JSON layouts are legal controls.",
        "",
        "## Reproduction",
        "",
        "```bash",
        "PYTHONPATH=src python3 tools/theme-adapp-1230-0732-17_t10_evidence_audit.py --out docs/theme-adapp-1230-0732-17",
        "PYTHONPATH=src python3 tools/theme-adapp-1230-0732-17_t10_evidence_audit.py --check docs/theme-adapp-1230-0019-40/results.json",
        "PYTHONPATH=src python3 -m pytest -q tests/test_theme-adapp-1230-0732-17_t10_evidence_audit.py",
        "```",
        "",
        "## Results",
        "",
        "| quantity | result |",
        "|---|---:|",
        f"| legacy false accepts | {summary['legacy_false_accepts']}/{audit['predeclared']['mutation_count']} |",
        f"| legacy crashes | {summary['legacy_crashes']} |",
        f"| strict mutation rejections | {summary['strict_rejections']}/{audit['predeclared']['mutation_count']} |",
        f"| strict legal-control acceptances | {summary['strict_control_acceptances']}/{audit['predeclared']['legal_control_count']} |",
        f"| maximum recomputed metric difference | {check['max_metric_difference']:.3e} |",
        f"| maximum forward-loss difference | {check['max_loss_difference']:.3e} |",
        "",
        "### Recomputed metrics",
        "",
        "| steps | rel_fp32 | rel_bf16 | rel_fd |",
        "|---:|---:|---:|---:|",
    ]
    for row in check["recomputed_rows"]:
        lines.append(
            f"| {row['steps']} | {row['rel_fp32']:.12e} | {row['rel_bf16']:.12e} | {row['rel_fd']:.12e} |"
        )
    lines += [
        "",
        "### Mutation outcomes",
        "",
        "| mutation | legacy accepted | strict rejected | strict error |",
        "|---|:---:|:---:|---|",
    ]
    for row in audit["mutations"]:
        lines.append(
            f"| {row['name']} | {str(row['legacy_accepted']).lower()} | "
            f"{str(row['strict_rejected']).lower()} | {row['strict_error']} |"
        )
    lines += [
        "",
        "## Limitations",
        "",
    ]
    lines.extend(f"- {item}" for item in audit["limitations"])
    lines += [
        "",
        "## Disposition",
        "",
        "Request changes to the original evidence checker: replace summary-only "
        "acceptance with the strict verifier delivered here. The numerical T10 "
        "result is not re-judged as engineering-usable; that requires independent "
        "verification against the preregistered scenario acceptance card.",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--evidence", type=Path, default=EVIDENCE)
    parser.add_argument("--check", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--emit-mutation", choices=MUTATIONS, default=None)
    parser.add_argument("--mutation-out", type=Path, default=None)
    args = parser.parse_args(argv)

    if args.emit_mutation is not None:
        if args.mutation_out is None:
            parser.error("--emit-mutation requires --mutation-out")
        payload = strict_json_loads(args.evidence.read_text(encoding="utf-8"))
        args.mutation_out.write_text(mutation_text(payload, args.emit_mutation) + "\n", encoding="utf-8")
        print(json.dumps({"mutation": args.emit_mutation, "out": str(args.mutation_out)}))
        return 0

    if args.check is not None:
        try:
            payload = strict_json_loads(args.check.read_text(encoding="utf-8"))
            result = verify_payload(payload)
            print(json.dumps({"check": str(args.check), "pass": True, **result}))
            return 0
        except Exception as exc:
            print(json.dumps({"check": str(args.check), "pass": False, "error": type(exc).__name__, "detail": str(exc)}))
            return 1

    audit = run_audit(args.evidence)
    if args.out is not None:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "results.json").write_text(
            json.dumps(audit, indent=1, allow_nan=False) + "\n", encoding="utf-8"
        )
        (args.out / "REPORT.md").write_text(render_markdown(audit), encoding="utf-8")
    print(
        json.dumps(
            {
                "pass": audit["pass"],
                "summary": audit["summary"],
                "max_metric_difference": audit["evidence"]["strict_check"]["max_metric_difference"],
            }
        )
    )
    return 0 if audit["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
