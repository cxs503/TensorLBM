"""Adversarial audit of the X153 strict analytic-basis evidence gate."""

from __future__ import annotations

import copy
import hashlib
import json
import math
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Any

TOOLS = Path(__file__).resolve().parent
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))
import x153_audit_x152 as x153  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
SCHEMA = "suboff-accuracy/x159-x153-strict-gate-audit/v1"
TARGET_COMMIT = x153.TARGET_COMMIT
PREREG_REL = Path("docs/suboff_accuracy/X159_prereg.json")
DEFAULT_OUT = ROOT / "docs/suboff_accuracy/X159_x153_strict_gate_audit.json"
DEFAULT_MD_OUT = ROOT / "docs/suboff_accuracy/X159_x153_strict_gate_audit.md"
RATIO_CHECK = "ct_over_cd_equals_area_ratio"
TOL = 1.0e-12

CASE_MUTATIONS = [
    "drop_nonratio_check",
    "forge_nonratio_check_actual",
    "forge_nonratio_check_expected",
    "rename_nonratio_check",
    "forge_ratio_tolerance",
    "drop_summary_ct_over_cd_scaled_error",
    "forge_summary_ct_over_cd_scaled_error",
    "forge_summary_fx_last_scaled_error",
    "forge_summary_max_fx_summary_scaled_error",
    "forge_summary_max_stdout_fx_scaled_error",
    "forge_summary_coefficient_tolerance",
    "forge_summary_history_tolerance",
    "forge_summary_stdout_tolerance",
    "raw_step_float_coercion",
]

LEGAL_CONTROLS = [
    "fully_repaired_base",
    "reordered_checks",
    "extra_check_metadata",
    "extra_top_level_metadata",
]

EVIDENCE_MUTATIONS = ["bool_true_to_int", "int_to_float"]

SUMMARY_FIELDS = [
    "coefficient_tolerance",
    "ct_over_cd_scaled_error",
    "fx_last_scaled_error",
    "history_tolerance",
    "integrity_pass",
    "max_fx_summary_scaled_error",
    "max_stdout_fx_scaled_error",
    "n_checks",
    "n_pass",
    "stdout_tolerance",
]


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _reject_nonfinite_token(value: str) -> None:
    raise ValueError(f"non-finite JSON token: {value}")


def _parse_finite_float(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed):
        raise ValueError(f"JSON number overflowed to non-finite: {value}")
    return parsed


def load_json_strict(path: Path) -> Any:
    return json.loads(
        path.read_text(encoding="utf-8"),
        object_pairs_hook=_reject_duplicate_keys,
        parse_constant=_reject_nonfinite_token,
        parse_float=_parse_finite_float,
    )


def strict_equal(left: Any, right: Any) -> bool:
    """JSON equality without Python bool/int or int/float coercion."""
    if type(left) is not type(right):
        return False
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(strict_equal(left[key], right[key]) for key in left)
    if isinstance(left, list):
        return len(left) == len(right) and all(strict_equal(a, b) for a, b in zip(left, right, strict=True))
    if isinstance(left, float) and not math.isfinite(left):
        return False
    return left == right


def _number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a JSON number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _close(actual: Any, expected: float, tolerance: float = TOL) -> bool:
    try:
        value = _number(actual, "value")
    except (ValueError, OverflowError):
        return False
    return abs(value - expected) <= tolerance * max(abs(expected), 1.0e-30)


def _source_cases() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, dict[str, Any]]]:
    case_payload = x153.load_json(ROOT / x153.CASE_REL)
    x48_payload = x153.load_json(ROOT / x153.X48_REL)
    target = x153.load_json(ROOT / x153.X152_SNAPSHOT_REL)
    reference = x153._reference_inputs(case_payload, x48_payload)
    sources = {str(case["name"]): case for case in x48_payload["cases"]}
    return case_payload, x48_payload, target, {**sources, "__reference__": reference}


def build_bases() -> list[dict[str, Any]]:
    x153._verify_target_identity()
    _, _, target, packed = _source_cases()
    reference = packed["__reference__"]
    bases: list[dict[str, Any]] = []
    for target_case in target["cases"]:
        name = str(target_case["name"])
        source_case = packed[name]
        bases.append(
            {
                "name": name,
                "case": x153.strict_repair_case(target_case, reference, source_case),
                "reference": reference,
                "source_case": source_case,
            }
        )
    if len(bases) != 4:
        raise ValueError("expected four archived cases")
    return bases


def _check_names(case: dict[str, Any]) -> list[str]:
    checks = case.get("checks")
    if not isinstance(checks, list):
        raise ValueError("checks must be a list")
    names: list[str] = []
    for check in checks:
        if not isinstance(check, dict) or not isinstance(check.get("name"), str):
            raise ValueError("each check must have a string name")
        names.append(check["name"])
    return names


def _find_check(case: dict[str, Any], name: str) -> dict[str, Any]:
    matches = [check for check in case["checks"] if check.get("name") == name]
    if len(matches) != 1:
        raise ValueError(f"expected exactly one check named {name}")
    return matches[0]


def _sync_summary_counts(case: dict[str, Any]) -> None:
    checks = case["checks"]
    case["summary"]["n_checks"] = len(checks)
    case["summary"]["n_pass"] = sum(1 for check in checks if check.get("pass") is True)
    case["summary"]["integrity_pass"] = case["summary"]["n_pass"] == len(checks)


def apply_case_mutation(name: str, base: dict[str, Any]) -> dict[str, Any]:
    case = copy.deepcopy(base)
    if name == "drop_nonratio_check":
        index = next(i for i, check in enumerate(case["checks"]) if check.get("name") != RATIO_CHECK)
        case["checks"].pop(index)
        _sync_summary_counts(case)
    elif name in {"forge_nonratio_check_actual", "forge_nonratio_check_expected"}:
        check = next(check for check in case["checks"] if check.get("name") != RATIO_CHECK and "actual" in check)
        key = "actual" if name.endswith("actual") else "expected"
        check[key] = 123.456
    elif name == "rename_nonratio_check":
        check = next(check for check in case["checks"] if check.get("name") != RATIO_CHECK)
        check["name"] = "forged_unreviewed_check"
    elif name == "forge_ratio_tolerance":
        _find_check(case, RATIO_CHECK)["tolerance"] = 1.0
    elif name == "drop_summary_ct_over_cd_scaled_error":
        case["summary"].pop("ct_over_cd_scaled_error")
    elif name.startswith("forge_summary_"):
        field = name.removeprefix("forge_summary_")
        if field not in SUMMARY_FIELDS:
            raise ValueError(f"unknown summary field: {field}")
        case["summary"][field] = 1.0
    elif name == "raw_step_float_coercion":
        case["inputs"]["raw_fx"][0]["step"] = float(case["inputs"]["raw_fx"][0]["step"])
    else:
        raise ValueError(f"unknown case mutation: {name}")
    return case


def make_legal_control(name: str, base: dict[str, Any]) -> dict[str, Any]:
    case = copy.deepcopy(base)
    if name == "reordered_checks":
        case["checks"] = list(reversed(case["checks"]))
    elif name == "extra_check_metadata":
        case["checks"][0]["audit_note"] = "legal extra metadata"
    elif name == "extra_top_level_metadata":
        case["audit_metadata"] = {"legal_extra_field": True}
    elif name != "fully_repaired_base":
        raise ValueError(f"unknown legal control: {name}")
    return case


def strict_validate_case(
    case: dict[str, Any], reference: dict[str, Any], source_case: dict[str, Any]
) -> list[str]:
    """Fail-closed X159 reference gate for one repaired analytic-basis case."""
    errors = x153.strict_validate_case(case, reference, source_case)
    if not isinstance(case, dict):
        return errors or ["case must be an object"]
    inputs = case.get("inputs")
    checks = case.get("checks")
    summary = case.get("summary")
    if not isinstance(inputs, dict) or not isinstance(checks, list) or not isinstance(summary, dict):
        return errors or ["malformed case containers"]

    for key in ("log_every", "n_fx_rows", "n_fx_stdout_rows", "tail_rows"):
        if type(inputs.get(key)) is not int:
            errors.append(f"inputs.{key} must be a strict integer")
    raw_fx = inputs.get("raw_fx")
    if isinstance(raw_fx, list):
        for index, row in enumerate(raw_fx):
            if not isinstance(row, dict) or type(row.get("step")) is not int:
                errors.append(f"inputs.raw_fx[{index}].step must be a strict integer")

    try:
        actual_names = _check_names(case)
        source_checks = source_case["checks"]
        expected_names = [check["name"] for check in source_checks]
        if Counter(actual_names) != Counter(expected_names):
            errors.append("check names do not match the archived source check set")
        actual_by_name = {check["name"]: check for check in checks}
        for source_check in source_checks:
            name = source_check["name"]
            if name == RATIO_CHECK:
                continue
            actual = actual_by_name.get(name)
            if actual is None:
                continue
            for key in ("actual", "expected", "tolerance", "pass"):
                if key in source_check and not strict_equal(actual.get(key), source_check[key]):
                    errors.append(f"check {name}.{key} does not match the archived source")
        ratio = actual_by_name.get(RATIO_CHECK)
        if ratio is not None:
            length = x153._case_length(case["name"])
            r_over_l = _number(inputs["sres"]["r_over_l"], "r_over_l")
            _, analytic_area, _ = x153._expected_areas(case["name"], reference)
            expected_ratio = x153._expected_pi_dl(length, r_over_l) / analytic_area
            if not _close(ratio.get("actual"), expected_ratio) or not _close(ratio.get("expected"), expected_ratio):
                errors.append("ratio check endpoints are inconsistent")
            if not _close(ratio.get("tolerance"), TOL, tolerance=0.0):
                errors.append("ratio check tolerance must be exactly 1e-12")
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        errors.append(f"malformed check contract: {exc}")

    source_summary = source_case.get("summary")
    if isinstance(source_summary, dict):
        for key in SUMMARY_FIELDS:
            if key not in summary:
                errors.append(f"summary.{key} is required")
            else:
                expected_summary_value = 0.0 if key == "ct_over_cd_scaled_error" else source_summary[key]
                if not strict_equal(summary[key], expected_summary_value):
                    errors.append(f"summary.{key} does not match the required recomputed value")
    return errors


def _x153_outcome(case: dict[str, Any], reference: dict[str, Any], source_case: dict[str, Any]) -> dict[str, Any]:
    try:
        errors = x153.strict_validate_case(case, reference, source_case)
    except Exception as exc:  # noqa: BLE001 - record uncaught target failures
        return {"kind": "uncaught_crash", "exception": type(exc).__name__, "errors": []}
    if errors:
        return {"kind": "correct_rejection", "exception": None, "errors": errors[:8]}
    return {"kind": "false_accept", "exception": None, "errors": []}


def run_case_mutations(bases: list[dict[str, Any]]) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for mutation in CASE_MUTATIONS:
        case_rows: list[dict[str, Any]] = []
        for base in bases:
            case = apply_case_mutation(mutation, base["case"])
            target = _x153_outcome(case, base["reference"], base["source_case"])
            strict_errors = strict_validate_case(case, base["reference"], base["source_case"])
            case_rows.append(
                {
                    "case": base["name"],
                    "x153_outcome": target["kind"],
                    "x153_exception": target["exception"],
                    "x153_errors": target["errors"],
                    "x159_rejected": bool(strict_errors),
                    "x159_errors": strict_errors[:8],
                }
            )
        rows.append({"mutation": mutation, "cases": case_rows})
    flat = [case for row in rows for case in row["cases"]]
    return {
        "n_mutation_types": len(rows),
        "n_cases": len(bases),
        "n_runs": len(flat),
        "n_x153_false_accept": sum(case["x153_outcome"] == "false_accept" for case in flat),
        "n_x153_correct_rejection": sum(case["x153_outcome"] == "correct_rejection" for case in flat),
        "n_x153_uncaught_crash": sum(case["x153_outcome"] == "uncaught_crash" for case in flat),
        "n_x159_strict_rejection": sum(case["x159_rejected"] for case in flat),
        "results": rows,
    }


def run_legal_controls(bases: list[dict[str, Any]]) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for control in LEGAL_CONTROLS:
        for base in bases:
            case = make_legal_control(control, base["case"])
            errors = strict_validate_case(case, base["reference"], base["source_case"])
            rows.append({"control": control, "case": base["name"], "x159_accepted": not errors, "x159_errors": errors[:8]})
    return {
        "n_control_types": len(LEGAL_CONTROLS),
        "n_cases": len(bases),
        "n_runs": len(rows),
        "n_x159_accepted": sum(row["x159_accepted"] for row in rows),
        "results": rows,
    }


def _first_path(value: Any, predicate: Any, path: tuple[Any, ...] = ()) -> tuple[Any, ...]:
    if isinstance(value, dict):
        for key, item in value.items():
            found = _first_path(item, predicate, path + (key,))
            if found:
                return found
    elif isinstance(value, list):
        for index, item in enumerate(value):
            found = _first_path(item, predicate, path + (index,))
            if found:
                return found
    elif predicate(value):
        return path
    return ()


def _set_path(value: Any, path: tuple[Any, ...], replacement: Any) -> None:
    current = value
    for key in path[:-1]:
        current = current[key]
    current[path[-1]] = replacement


def mutate_evidence(name: str, expected: dict[str, Any]) -> tuple[dict[str, Any], list[Any]]:
    mutated = copy.deepcopy(expected)
    if name == "bool_true_to_int":
        path = _first_path(mutated, lambda value: value is True)
        if not path:
            raise ValueError("no true boolean found in evidence")
        _set_path(mutated, path, 1)
    elif name == "int_to_float":
        path = ("summary", "n_cases")
        _set_path(mutated, path, float(mutated["summary"]["n_cases"]))
    else:
        raise ValueError(f"unknown evidence mutation: {name}")
    return mutated, list(path)


def check_evidence_strict(out: Path, md_out: Path, expected: dict[str, Any] | None = None) -> bool:
    try:
        stored = load_json_strict(out)
        wanted = expected if expected is not None else x153.build_payload()
        return strict_equal(stored, wanted) and md_out.read_text(encoding="utf-8") == x153.render_markdown(wanted)
    except (OSError, ValueError, KeyError, TypeError, OverflowError):
        return False


def run_evidence_mutations(expected: dict[str, Any]) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for mutation in EVIDENCE_MUTATIONS:
        mutated, path = mutate_evidence(mutation, expected)
        with TemporaryDirectory() as temporary:
            out = Path(temporary) / "evidence.json"
            md_out = Path(temporary) / "evidence.md"
            out.write_text(json.dumps(mutated, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            md_out.write_text(x153.render_markdown(expected), encoding="utf-8")
            x153_accepted = x153.check_evidence(out, md_out)
            x159_accepted = check_evidence_strict(out, md_out, expected)
        rows.append(
            {
                "mutation": mutation,
                "path": path,
                "x153_accepted": x153_accepted,
                "x159_accepted": x159_accepted,
            }
        )
    return {
        "n_mutations": len(rows),
        "n_x153_false_accept": sum(row["x153_accepted"] for row in rows),
        "n_x159_false_accept": sum(row["x159_accepted"] for row in rows),
        "results": rows,
    }


# Imported late to keep the public helper list readable.
from tempfile import TemporaryDirectory  # noqa: E402


def committed_evidence_status() -> dict[str, Any]:
    stored = x153.load_json(x153.DEFAULT_OUT)
    current = sha256_file(ROOT / x153.PREREG_REL)
    archived = stored["target"]["prereg_sha256"]
    proc = subprocess.run(
        [sys.executable, str(ROOT / "tools/suboff_accuracy/x153_audit_x152.py"), "--check"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    return {
        "x153_check_evidence_return": x153.check_evidence(x153.DEFAULT_OUT, x153.DEFAULT_MD_OUT),
        "cli_returncode": proc.returncode,
        "cli_stdout": proc.stdout.strip(),
        "current_prereg_sha256": current,
        "archived_prereg_sha256": archived,
        "prereg_hash_mismatch": current != archived,
    }


def build_payload() -> dict[str, Any]:
    x153._verify_target_identity()
    bases = build_bases()
    expected_x153_evidence = x153.build_payload()
    mutations = run_case_mutations(bases)
    controls = run_legal_controls(bases)
    evidence_mutations = run_evidence_mutations(expected_x153_evidence)
    committed = committed_evidence_status()
    source_files = {
        "benchmarks/LBM-SUBOFF-BENCH/case.json": sha256_file(ROOT / x153.CASE_REL),
        "docs/suboff_accuracy/X48_fast_force_ct.json": sha256_file(ROOT / x153.X48_REL),
        "docs/suboff_accuracy/X152_target_X150_evidence.json": sha256_file(ROOT / x153.X152_SNAPSHOT_REL),
        "docs/suboff_accuracy/X153_prereg.json": sha256_file(ROOT / x153.PREREG_REL),
        "docs/suboff_accuracy/X153_x152_strict_gate_audit.json": sha256_file(x153.DEFAULT_OUT),
        "docs/suboff_accuracy/X153_x152_strict_gate_audit.md": sha256_file(x153.DEFAULT_MD_OUT),
        "docs/suboff_accuracy/X159_prereg.json": sha256_file(ROOT / PREREG_REL),
        "tools/suboff_accuracy/x153_audit_x152.py": sha256_file(ROOT / "tools/suboff_accuracy/x153_audit_x152.py"),
        "tools/suboff_accuracy/x153_test_audit_x152.py": sha256_file(ROOT / "tools/suboff_accuracy/x153_test_audit_x152.py"),
        "tools/suboff_accuracy/x159_x153_strict_gate_audit.py": sha256_file(Path(__file__)),
        "tools/suboff_accuracy/x159_test_x153_strict_gate_audit.py": sha256_file(ROOT / "tools/suboff_accuracy/x159_test_x153_strict_gate_audit.py"),
    }
    thresholds_passed = (
        committed["cli_returncode"] == 1
        and committed["prereg_hash_mismatch"] is True
        and mutations["n_runs"] == 56
        and mutations["n_x153_false_accept"] >= 48
        and mutations["n_x159_strict_rejection"] == 56
        and controls["n_runs"] == 16
        and controls["n_x159_accepted"] == 16
        and evidence_mutations["n_x153_false_accept"] == 2
        and evidence_mutations["n_x159_false_accept"] == 0
    )
    return {
        "schema": SCHEMA,
        "target": {
            "commit": TARGET_COMMIT,
            "code_sha256": source_files["tools/suboff_accuracy/x153_audit_x152.py"],
            "test_sha256": source_files["tools/suboff_accuracy/x153_test_audit_x152.py"],
        },
        "scope": {
            "solver_steps": 0,
            "remote_jobs": 0,
            "gpu_jobs": 0,
            "physical_validation": False,
            "ct_normalization": "not_applicable_no_force_or_resistance_result",
            "threat_model": "One check, summary, type, or evidence-binding field is changed at a time; legal metadata controls are retained.",
        },
        "committed_evidence": committed,
        "case_mutations": mutations,
        "legal_controls": controls,
        "evidence_type_mutations": evidence_mutations,
        "summary": {
            "n_case_mutation_types": mutations["n_mutation_types"],
            "n_case_mutation_runs": mutations["n_runs"],
            "n_x153_case_false_accept": mutations["n_x153_false_accept"],
            "n_x153_case_correct_rejection": mutations["n_x153_correct_rejection"],
            "n_x153_case_uncaught_crash": mutations["n_x153_uncaught_crash"],
            "n_x159_case_strict_rejection": mutations["n_x159_strict_rejection"],
            "n_legal_control_runs": controls["n_runs"],
            "n_x159_legal_control_accept": controls["n_x159_accepted"],
            "n_evidence_type_mutations": evidence_mutations["n_mutations"],
            "n_x153_evidence_false_accept": evidence_mutations["n_x153_false_accept"],
            "n_x159_evidence_false_accept": evidence_mutations["n_x159_false_accept"],
            "thresholds_passed": thresholds_passed,
        },
        "findings": [
            {
                "id": "X159-F1",
                "severity": "blocking",
                "finding": "The committed X153 evidence is stale: its archived prereg hash does not match the current prereg, so the default --check returns 1.",
                "remediation": "Regenerate the X153 evidence after the final prereg update and add a regression test that checks the committed default paths.",
            },
            {
                "id": "X159-F2",
                "severity": "high",
                "finding": "X153 accepts deletion or renaming of non-ratio checks and forged actual/expected/tolerance fields when pass remains true.",
                "remediation": "Bind the complete check-name multiset and every source semantic field; validate the ratio tolerance explicitly.",
            },
            {
                "id": "X159-F3",
                "severity": "high",
                "finding": "X153 does not validate derived summary fields; forged scaled errors and tolerances, or a missing ct_over_cd_scaled_error, are accepted.",
                "remediation": "Require and recompute or source-bind every summary field, including ct_over_cd_scaled_error.",
            },
            {
                "id": "X159-F4",
                "severity": "medium",
                "finding": "X153 accepts raw step and count type coercion because its typed equality treats int and float as equal; its evidence check also accepts true-to-int and int-to-float mutations.",
                "remediation": "Use strict JSON type equality for counts, steps, booleans, and evidence comparison; reject non-finite overflow literals.",
            },
        ],
        "checks_not_run": [
            "No solver step, force history, stationarity assessment, or physical C_T comparison was performed.",
            "No remote job, GPU job, concurrency, permission, rollback, or resource-exhaustion test was performed.",
            "No different-model or human independent review was performed.",
        ],
        "overstated_claims": [
            "The 56 case mutations cover four archived cases but do not prove completeness against all possible evidence attacks.",
            "A strict evidence gate does not establish physical accuracy or engineering acceptance.",
        ],
        "disposition": "request_changes_to_x153_strict_gate_and_regenerate_committed_evidence",
        "source_files": source_files,
    }


def render_markdown(payload: dict[str, Any]) -> str:
    summary = payload["summary"]
    committed = payload["committed_evidence"]
    mutations = payload["case_mutations"]
    controls = payload["legal_controls"]
    evidence = payload["evidence_type_mutations"]
    lines = [
        "# X159 — adversarial audit of the X153 strict evidence gate",
        "",
        "## Scope and identity",
        "",
        f"Target commit: `{payload['target']['commit']}`.",
        "The review reconstructs the X153 validation path from source, raw archived forces, the frozen reference inputs, and the committed X153 artifacts. The reviewer shares the author's model family; independence is limited to separate implementation and raw-artifact replay.",
        "",
        "No solver or remote job is used. This is a static evidence-contract audit, not a physical-accuracy result.",
        "",
        "## Committed evidence reproducibility",
        "",
        f"- X153 default `--check` return code: `{committed['cli_returncode']}`.",
        f"- Current prereg SHA-256: `{committed['current_prereg_sha256']}`.",
        f"- Archived prereg SHA-256: `{committed['archived_prereg_sha256']}`.",
        f"- Hash mismatch: `{committed['prereg_hash_mismatch']}`.",
        "",
        "## Predeclared case mutations",
        "",
        f"- Mutation types: `{mutations['n_mutation_types']}`; archived cases: `{mutations['n_cases']}`; runs: `{mutations['n_runs']}`.",
        f"- X153 false accepts: `{mutations['n_x153_false_accept']}/{mutations['n_runs']}`.",
        f"- X153 correct rejections: `{mutations['n_x153_correct_rejection']}/{mutations['n_runs']}`; uncaught crashes: `{mutations['n_x153_uncaught_crash']}/{mutations['n_runs']}`.",
        f"- X159 strict rejections: `{mutations['n_x159_strict_rejection']}/{mutations['n_runs']}`.",
        "",
        "| mutation | X153 false accepts | X159 strict rejections |",
        "|---|---:|---:|",
    ]
    for row in mutations["results"]:
        false_accepts = sum(case["x153_outcome"] == "false_accept" for case in row["cases"])
        rejections = sum(case["x159_rejected"] for case in row["cases"])
        lines.append(f"| {row['mutation']} | {false_accepts}/{len(row['cases'])} | {rejections}/{len(row['cases'])} |")
    lines.extend(
        [
            "",
            "## Legal controls",
            "",
            f"- Control types: `{controls['n_control_types']}`; runs: `{controls['n_runs']}`; X159 accepts: `{controls['n_x159_accepted']}/{controls['n_runs']}`.",
            "",
            "| control | X159 accepted |",
            "|---|---:|",
        ]
    )
    for control in LEGAL_CONTROLS:
        accepted = sum(row["x159_accepted"] for row in controls["results"] if row["control"] == control)
        lines.append(f"| {control} | {accepted}/4 |")
    lines.extend(
        [
            "",
            "## Evidence type mutations",
            "",
            f"- X153 false accepts: `{evidence['n_x153_false_accept']}/{evidence['n_mutations']}`.",
            f"- X159 false accepts: `{evidence['n_x159_false_accept']}/{evidence['n_mutations']}`.",
            "",
            "| mutation | path | X153 accepted | X159 accepted |",
            "|---|---|---:|---:|",
        ]
    )
    for row in evidence["results"]:
        lines.append(f"| {row['mutation']} | `{row['path']}` | {row['x153_accepted']} | {row['x159_accepted']} |")
    lines.extend(["", "## Severity-ranked findings", ""])
    for finding in payload["findings"]:
        lines.append(f"### {finding['id']} — {finding['severity']}")
        lines.append("")
        lines.append(finding["finding"])
        lines.append("")
        lines.append(f"Remediation: {finding['remediation']}")
        lines.append("")
    lines.extend(["## Error judgment", ""])
    lines.append("No experimental C_T baseline is used, so the question 'is the error <3%' is not applicable. The audit criteria are exact reproduction of the stale committed evidence, predeclared mutation rejection, legal-control acceptance, and strict JSON type equality.")
    lines.extend(["", "## Limitations and checks not run", ""])
    lines.extend(f"- {item}" for item in payload["checks_not_run"])
    lines.extend(["", "## Overstated claims", ""])
    lines.extend(f"- {item}" for item in payload["overstated_claims"])
    lines.extend(["", "## Disposition", "", "**Request changes** to the X153 strict gate and committed evidence. Status: **待独立复核**.", ""])
    return "\n".join(lines)


def write_evidence(payload: dict[str, Any], out: Path, md_out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    md_out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    md_out.write_text(render_markdown(payload), encoding="utf-8")


def check_evidence(out: Path = DEFAULT_OUT, md_out: Path = DEFAULT_MD_OUT) -> bool:
    try:
        stored = load_json_strict(out)
        expected = build_payload()
        return strict_equal(stored, expected) and md_out.read_text(encoding="utf-8") == render_markdown(expected)
    except (OSError, ValueError, KeyError, TypeError, OverflowError):
        return False


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    out = DEFAULT_OUT
    md_out = DEFAULT_MD_OUT
    if "--out" in args:
        out = Path(args[args.index("--out") + 1])
    if "--md-out" in args:
        md_out = Path(args[args.index("--md-out") + 1])
    if "--check-target" in args:
        status = committed_evidence_status()
        print(json.dumps(status, ensure_ascii=False, indent=2, sort_keys=True))
        return 1 if status["cli_returncode"] == 1 and status["prereg_hash_mismatch"] else 0
    if "--check-evidence" in args:
        ok = check_evidence(out, md_out)
        print(json.dumps({"evidence_reproduces": ok}, ensure_ascii=False))
        return 0 if ok else 1
    payload = build_payload()
    write_evidence(payload, out, md_out)
    print(json.dumps(payload["summary"], ensure_ascii=False, indent=2, sort_keys=True))
    return 0 if payload["summary"]["thresholds_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
