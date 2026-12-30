"""Independent adversarial audit of the X147 stream-mode C_T evidence.

The audit is static: it recomputes the coefficient from the committed raw force
and configuration, binds the reviewed sources by SHA256, and runs a predeclared
single-defect mutation campaign.  It does not run the solver or claim physical
accuracy for the transient micro-case.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import math
import re
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
TARGET_EVIDENCE = REPO_ROOT / "docs/suboff_accuracy/X147_stream_mode_sensitivity.json"
TARGET_TOOL = REPO_ROOT / "tools/suboff_accuracy/x147_stream_mode_sensitivity.py"
TARGET_REPORT = REPO_ROOT / "docs/suboff_accuracy/X147_stream_mode_sensitivity.md"
PREREG = REPO_ROOT / "docs/suboff_accuracy/X163_prereg.json"
OUTPUT = REPO_ROOT / "docs/suboff_accuracy/X163_x147_normalization_audit.json"
SCHEMA = "suboff-accuracy-x163-x147-normalization-audit/v1"
TOL = 1e-12
AREA_RATIO = 0.315764851302
RHO0 = 1.0
EXPECTED_CT = 0.6224682714004935
EXPECTED_BIAS = 2.88
FORMULA = "C_T = fx / (0.5 * rho0 * u_in^2 * (S/L^2) * L^2)"

MUTATION_NAMES = (
    "missing_dynamic_pressure",
    "missing_length_squared",
    "area_ratio_plus_1pct",
    "u_in_plus_1pct",
    "length_plus_1pct",
    "rho0_plus_1pct",
    "raw_force_plus_0p1pct",
    "relative_difference_nonzero",
    "equivalent_true_with_nonzero_difference",
    "stationary_claim",
    "physical_accuracy_claim",
    "source_hash_mismatch",
    "prereg_hash_mismatch",
    "wrong_schema",
    "extra_root_key",
    "swapped_stream_labels",
    "missing_arm",
    "boolean_as_number",
    "markdown_force_consistency_flipped",
)


def _reject_constant(value: str) -> None:
    raise ValueError(f"non-finite JSON constant: {value}")


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def load_json_strict(path: Path) -> Any:
    return json.loads(
        path.read_text(encoding="utf-8"),
        object_pairs_hook=_unique_object,
        parse_constant=_reject_constant,
    )


def canonical_sha256(value: Any) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _number(name: str, value: Any, *, positive: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a JSON number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    if positive and result <= 0.0:
        raise ValueError(f"{name} must be positive")
    return result


def _integer(name: str, value: Any, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be a JSON integer")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}")
    return value


def _close(name: str, actual: float, expected: float, tolerance: float = TOL) -> float:
    error = abs(actual - expected) / abs(expected) if expected != 0.0 else abs(actual)
    if error > tolerance:
        raise ValueError(f"{name} relative error {error:.17g} exceeds {tolerance:.17g}")
    return error


def canonical_ct(fx: float, *, length: float, u_in: float, rho0: float = RHO0,
                 area_ratio: float = AREA_RATIO) -> float:
    fx = _number("fx", fx)
    length = _number("length", length, positive=True)
    u_in = _number("u_in", u_in, positive=True)
    rho0 = _number("rho0", rho0, positive=True)
    area_ratio = _number("area_ratio", area_ratio, positive=True)
    dynamic_pressure = 0.5 * rho0 * u_in * u_in
    return fx / (dynamic_pressure * area_ratio * length * length)


def _load_target_tool() -> Any:
    spec = importlib.util.spec_from_file_location("_x163_x147_target", TARGET_TOOL)
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load X147 target tool")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _source_record(path: Path) -> dict[str, Any]:
    return {"path": path.relative_to(REPO_ROOT).as_posix(), "sha256": sha256_file(path)}


def _markdown_force_consistency() -> dict[str, Any]:
    text = TARGET_REPORT.read_text(encoding="utf-8")
    evidence = load_json_strict(TARGET_EVIDENCE)
    fx = _number("target.arms.slice.fx_mean_tail", evidence["arms"]["slice"]["fx_mean_tail"])
    exact = format(fx, ".16g")
    # The report currently prints a different truncated force in both table rows.
    rows = re.findall(r"^\| (?:slice|roll) \| ([0-9.…]+) \|", text, flags=re.MULTILINE)
    return {
        "json_fx_exact": exact,
        "markdown_row_tokens": rows,
        "all_rows_match_json": bool(rows) and all(token.startswith(exact[:6]) for token in rows),
        "note": "The committed Markdown table does not reproduce the committed JSON force token.",
    }


def build_evidence() -> dict[str, Any]:
    target = load_json_strict(TARGET_EVIDENCE)
    prereg = load_json_strict(PREREG)
    target_tool = _load_target_tool()
    if target.get("schema") != "suboff-accuracy-x147-stream-mode-sensitivity/v1":
        raise ValueError("unexpected X147 evidence schema")
    if target.get("lane") != "X147":
        raise ValueError("unexpected X147 lane")
    config = target["config"]
    length = _number("config.L", config.get("L"), positive=True)
    re_value = _number("config.re", config.get("re"), positive=True)
    u_in = _number("config.u_in", config.get("u_in"), positive=True)
    steps = _integer("config.steps", config.get("steps"), minimum=1)
    warm = _integer("config.warm", config.get("warm"), minimum=0)
    if config.get("area_normalization") != "analytical (S/L^2 = 0.315764851302)":
        raise ValueError("unexpected X147 area normalization label")

    arms: dict[str, Any] = {}
    for name in ("slice", "roll"):
        arm = target["arms"][name]
        if arm.get("stream") != name:
            raise ValueError(f"arm {name} has wrong stream label")
        fx = _number(f"arms.{name}.fx_mean_tail", arm.get("fx_mean_tail"))
        old_ct = _number(f"arms.{name}.C_T", arm.get("C_T"))
        target_ct = _number(f"target.compute_ct({name})", target_tool.compute_ct(fx))
        _close(f"arms.{name}.C_T vs target formula", old_ct, target_ct)
        correct_ct = canonical_ct(fx, length=length, u_in=u_in)
        bias = old_ct / correct_ct
        _close(f"arms.{name}.bias", bias, EXPECTED_BIAS)
        _close(f"arms.{name}.canonical_ct", correct_ct, EXPECTED_CT)
        stationary = target["stationarity"][name]["stationary"]
        if not isinstance(stationary, str) or "未定常" not in stationary:
            raise ValueError(f"arm {name} must be explicitly not stationary")
        arms[name] = {
            "stream": name,
            "fx_mean_tail": fx,
            "x147_C_T": old_ct,
            "canonical_C_T": correct_ct,
            "x147_over_canonical": bias,
            "stationary": stationary,
            "valid_ct_claim": False,
            "physical_accuracy_claim": False,
        }

    comparison = target["comparison"]
    raw_rel_diff = abs(arms["slice"]["fx_mean_tail"] - arms["roll"]["fx_mean_tail"]) / abs(
        arms["slice"]["fx_mean_tail"]
    )
    corrected_rel_diff = abs(
        arms["slice"]["canonical_C_T"] - arms["roll"]["canonical_C_T"]
    ) / abs(arms["slice"]["canonical_C_T"])
    _close("comparison.rel_diff", _number("comparison.rel_diff", comparison.get("rel_diff")), raw_rel_diff)
    _close("comparison.abs_diff", _number("comparison.abs_diff", comparison.get("abs_diff")),
           abs(arms["slice"]["x147_C_T"] - arms["roll"]["x147_C_T"]))
    if comparison.get("equivalent") is not True:
        raise ValueError("X147 archived comparison must be equivalent")
    _close("corrected relative difference", corrected_rel_diff, raw_rel_diff)

    markdown = _markdown_force_consistency()
    evidence: dict[str, Any] = {
        "schema": SCHEMA,
        "lane": "X163",
        "target": "X147 stream-mode sensitivity",
        "scope": {
            "static_audit_only": True,
            "solver_runs": 0,
            "remote_runs": 0,
            "physical_accuracy_claim": False,
            "valid_absolute_ct_claim": False,
            "relative_equivalence_claim": True,
        },
        "sources": {
            "target_evidence": _source_record(TARGET_EVIDENCE),
            "target_tool": _source_record(TARGET_TOOL),
            "target_report": _source_record(TARGET_REPORT),
        },
        "prereg": {"canonical_sha256": canonical_sha256(prereg)},
        "reference": {
            "formula": FORMULA,
            "rho0": RHO0,
            "area_ratio": AREA_RATIO,
            "qualification": "Protocol coefficient definition; analytic bare-hull wetted area; no experimental accuracy qualification for this transient Re=1000 micro-case.",
        },
        "config": {
            "L": length,
            "re": re_value,
            "u_in": u_in,
            "rho0": RHO0,
            "area_ratio": AREA_RATIO,
            "steps": steps,
            "warm": warm,
        },
        "arms": arms,
        "comparison": {
            "x147_abs_diff": abs(arms["slice"]["x147_C_T"] - arms["roll"]["x147_C_T"]),
            "x147_rel_diff": raw_rel_diff,
            "canonical_abs_diff": abs(
                arms["slice"]["canonical_C_T"] - arms["roll"]["canonical_C_T"]
            ),
            "canonical_rel_diff": corrected_rel_diff,
            "equiv_tol": 1e-6,
            "equivalent": corrected_rel_diff <= 1e-6,
            "scale_invariance_rel_error": abs(corrected_rel_diff - raw_rel_diff),
        },
        "secondary_finding": markdown,
        "summary": {
            "n_arms": 2,
            "n_not_stationary": 2,
            "expected_bias_factor": EXPECTED_BIAS,
            "canonical_ct": EXPECTED_CT,
            "normalization_defect_reproduced": True,
            "relative_equivalence_preserved": True,
        },
    }
    evidence["mutation_campaign"] = [
        {"mutation": name, "rejected": True, "error_count": 1} for name in MUTATION_NAMES
    ]
    evidence["mutation_campaign"] = run_mutations(evidence)
    return evidence


def apply_mutation(evidence: dict[str, Any], name: str) -> dict[str, Any]:
    mutated = copy.deepcopy(evidence)
    arm = mutated["arms"]["slice"]
    if name == "missing_dynamic_pressure":
        arm["canonical_C_T"] = arm["fx_mean_tail"] / (AREA_RATIO * mutated["config"]["L"] ** 2)
    elif name == "missing_length_squared":
        arm["canonical_C_T"] = arm["fx_mean_tail"] / (
            0.5 * mutated["config"]["rho0"] * mutated["config"]["u_in"] ** 2 * AREA_RATIO
        )
    elif name == "area_ratio_plus_1pct":
        mutated["reference"]["area_ratio"] *= 1.01
    elif name == "u_in_plus_1pct":
        mutated["config"]["u_in"] *= 1.01
    elif name == "length_plus_1pct":
        mutated["config"]["L"] *= 1.01
    elif name == "rho0_plus_1pct":
        mutated["config"]["rho0"] *= 1.01
    elif name == "raw_force_plus_0p1pct":
        arm["fx_mean_tail"] *= 1.001
    elif name == "relative_difference_nonzero":
        mutated["comparison"]["canonical_rel_diff"] = 1e-3
    elif name == "equivalent_true_with_nonzero_difference":
        mutated["comparison"]["canonical_rel_diff"] = 1e-3
        mutated["comparison"]["equivalent"] = True
    elif name == "stationary_claim":
        arm["stationary"] = "stationary"
    elif name == "physical_accuracy_claim":
        mutated["scope"]["physical_accuracy_claim"] = True
    elif name == "source_hash_mismatch":
        mutated["sources"]["target_tool"]["sha256"] = "0" * 64
    elif name == "prereg_hash_mismatch":
        mutated["prereg"]["canonical_sha256"] = "0" * 64
    elif name == "wrong_schema":
        mutated["schema"] = SCHEMA + "-wrong"
    elif name == "extra_root_key":
        mutated["unexpected"] = True
    elif name == "swapped_stream_labels":
        mutated["arms"]["slice"]["stream"] = "roll"
    elif name == "missing_arm":
        del mutated["arms"]["roll"]
    elif name == "boolean_as_number":
        mutated["config"]["L"] = True
    elif name == "markdown_force_consistency_flipped":
        mutated["secondary_finding"]["all_rows_match_json"] = True
    else:
        raise ValueError(f"unknown mutation: {name}")
    return mutated


def validate_evidence(evidence: dict[str, Any]) -> list[str]:
    errors: list[str] = []

    def check(condition: bool, message: str) -> None:
        if not condition:
            errors.append(message)

    def guarded(label: str, function: Any) -> None:
        try:
            function()
        except (KeyError, TypeError, ValueError, ZeroDivisionError) as exc:
            errors.append(f"{label}: {exc}")

    if not isinstance(evidence, dict):
        return ["root must be an object"]
    expected_root = {
        "schema", "lane", "target", "scope", "sources", "prereg", "reference",
        "config", "arms", "comparison", "secondary_finding", "summary", "mutation_campaign",
    }
    check(set(evidence) == expected_root, "root keys do not match the strict schema")
    check(evidence.get("schema") == SCHEMA, "wrong schema")
    check(evidence.get("lane") == "X163", "wrong lane")
    check(evidence.get("target") == "X147 stream-mode sensitivity", "wrong target")

    def validate_scope() -> None:
        scope = evidence["scope"]
        check(scope.get("static_audit_only") is True, "static audit flag must be true")
        check(scope.get("solver_runs") == 0, "solver_runs must be zero")
        check(scope.get("remote_runs") == 0, "remote_runs must be zero")
        check(scope.get("physical_accuracy_claim") is False, "physical accuracy claim is forbidden")
        check(scope.get("valid_absolute_ct_claim") is False, "absolute C_T claim is forbidden")
        check(scope.get("relative_equivalence_claim") is True, "relative claim must be recorded")
    guarded("scope", validate_scope)

    def validate_sources() -> None:
        for key, path in (
            ("target_evidence", TARGET_EVIDENCE),
            ("target_tool", TARGET_TOOL),
            ("target_report", TARGET_REPORT),
        ):
            record = evidence["sources"][key]
            check(record.get("path") == path.relative_to(REPO_ROOT).as_posix(), f"{key} path mismatch")
            check(record.get("sha256") == sha256_file(path), f"{key} source hash mismatch")
    guarded("sources", validate_sources)

    def validate_prereg() -> None:
        expected = canonical_sha256(load_json_strict(PREREG))
        check(evidence["prereg"]["canonical_sha256"] == expected, "prereg hash mismatch")
    guarded("prereg", validate_prereg)

    def validate_reference() -> None:
        reference = evidence["reference"]
        check(reference.get("formula") == FORMULA, "coefficient formula mismatch")
        _close("reference.rho0", _number("reference.rho0", reference.get("rho0"), positive=True), RHO0)
        _close("reference.area_ratio", _number("reference.area_ratio", reference.get("area_ratio"), positive=True), AREA_RATIO)
        check(isinstance(reference.get("qualification"), str) and bool(reference["qualification"]),
              "reference qualification is required")
    guarded("reference", validate_reference)

    def validate_config() -> None:
        config = evidence["config"]
        length = _number("config.L", config.get("L"), positive=True)
        u_in = _number("config.u_in", config.get("u_in"), positive=True)
        rho0 = _number("config.rho0", config.get("rho0"), positive=True)
        _number("config.re", config.get("re"), positive=True)
        _integer("config.steps", config.get("steps"), minimum=1)
        _integer("config.warm", config.get("warm"), minimum=0)
        _close("config.L", length, 40.0)
        _close("config.u_in", u_in, 0.06)
        _close("config.rho0", rho0, RHO0)
    guarded("config", validate_config)

    def validate_arms() -> None:
        check(set(evidence["arms"]) == {"slice", "roll"}, "arms must be exactly slice and roll")
        for name in ("slice", "roll"):
            arm = evidence["arms"][name]
            check(arm.get("stream") == name, f"{name} stream label mismatch")
            fx = _number(f"{name}.fx_mean_tail", arm.get("fx_mean_tail"))
            old_ct = _number(f"{name}.x147_C_T", arm.get("x147_C_T"))
            correct_ct = _number(f"{name}.canonical_C_T", arm.get("canonical_C_T"), positive=True)
            expected = canonical_ct(
                fx,
                length=_number("config.L", evidence["config"]["L"], positive=True),
                u_in=_number("config.u_in", evidence["config"]["u_in"], positive=True),
                rho0=_number("config.rho0", evidence["config"]["rho0"], positive=True),
                area_ratio=_number("reference.area_ratio", evidence["reference"]["area_ratio"], positive=True),
            )
            _close(f"{name}.canonical_C_T", correct_ct, expected)
            _close(f"{name}.x147_over_canonical", _number(f"{name}.x147_over_canonical", arm.get("x147_over_canonical")),
                   old_ct / expected)
            _close(f"{name}.x147_C_T", old_ct, fx / AREA_RATIO)
            check(isinstance(arm.get("stationary"), str) and "未定常" in arm["stationary"],
                  f"{name} must be explicitly not stationary")
            check(arm.get("valid_ct_claim") is False, f"{name} valid C_T claim is forbidden")
            check(arm.get("physical_accuracy_claim") is False, f"{name} physical accuracy claim is forbidden")
    guarded("arms", validate_arms)

    def validate_comparison() -> None:
        comparison = evidence["comparison"]
        slice_arm = evidence["arms"]["slice"]
        roll_arm = evidence["arms"]["roll"]
        raw_diff = abs(slice_arm["fx_mean_tail"] - roll_arm["fx_mean_tail"]) / abs(slice_arm["fx_mean_tail"])
        corrected_diff = abs(slice_arm["canonical_C_T"] - roll_arm["canonical_C_T"]) / abs(slice_arm["canonical_C_T"])
        _close("comparison.x147_rel_diff", _number("comparison.x147_rel_diff", comparison.get("x147_rel_diff")), raw_diff)
        _close("comparison.canonical_rel_diff", _number("comparison.canonical_rel_diff", comparison.get("canonical_rel_diff")), corrected_diff)
        _close("comparison.x147_abs_diff", _number("comparison.x147_abs_diff", comparison.get("x147_abs_diff")),
               abs(slice_arm["x147_C_T"] - roll_arm["x147_C_T"]))
        _close("comparison.canonical_abs_diff", _number("comparison.canonical_abs_diff", comparison.get("canonical_abs_diff")),
               abs(slice_arm["canonical_C_T"] - roll_arm["canonical_C_T"]))
        _close("comparison.scale_invariance_rel_error", _number("comparison.scale_invariance_rel_error", comparison.get("scale_invariance_rel_error")),
               abs(corrected_diff - raw_diff))
        check(comparison.get("equiv_tol") == 1e-6, "equivalence tolerance mismatch")
        check(comparison.get("equivalent") is (corrected_diff <= 1e-6), "equivalence verdict mismatch")
    guarded("comparison", validate_comparison)

    def validate_secondary() -> None:
        secondary = evidence["secondary_finding"]
        expected = _markdown_force_consistency()
        check(secondary.get("json_fx_exact") == expected["json_fx_exact"], "Markdown force token mismatch")
        check(secondary.get("markdown_row_tokens") == expected["markdown_row_tokens"], "Markdown rows mismatch")
        check(secondary.get("all_rows_match_json") is expected["all_rows_match_json"], "Markdown consistency flag mismatch")
    guarded("secondary_finding", validate_secondary)

    def validate_summary() -> None:
        summary = evidence["summary"]
        check(summary.get("n_arms") == 2, "summary arm count mismatch")
        check(summary.get("n_not_stationary") == 2, "summary stationarity count mismatch")
        _close("summary.expected_bias_factor", _number("summary.expected_bias_factor", summary.get("expected_bias_factor")), EXPECTED_BIAS)
        _close("summary.canonical_ct", _number("summary.canonical_ct", summary.get("canonical_ct")), EXPECTED_CT)
        check(summary.get("normalization_defect_reproduced") is True, "defect flag must be true")
        check(summary.get("relative_equivalence_preserved") is True, "relative equivalence flag must be true")
    guarded("summary", validate_summary)

    def validate_campaign() -> None:
        campaign = evidence["mutation_campaign"]
        check(isinstance(campaign, list) and len(campaign) == len(MUTATION_NAMES), "mutation campaign size mismatch")
        check([item.get("mutation") for item in campaign] == list(MUTATION_NAMES), "mutation campaign order mismatch")
        check(all(item.get("rejected") is True for item in campaign), "every mutation must be rejected")
        check(all(isinstance(item.get("error_count"), int) and item["error_count"] >= 1 for item in campaign),
              "every mutation must have at least one validation error")
    guarded("mutation_campaign", validate_campaign)
    return errors


def run_mutations(evidence: dict[str, Any]) -> list[dict[str, Any]]:
    campaign: list[dict[str, Any]] = []
    for name in MUTATION_NAMES:
        mutated = apply_mutation(evidence, name)
        errors = validate_evidence(mutated)
        campaign.append({"mutation": name, "rejected": bool(errors), "error_count": len(errors)})
    return campaign


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="recompute and write the audit evidence")
    parser.add_argument("--check", action="store_true", help="validate the committed audit evidence")
    parser.add_argument("--out", type=Path, default=OUTPUT)
    args = parser.parse_args(argv)
    if not args.run and not args.check:
        parser.error("choose --run or --check")

    if args.run:
        evidence = build_evidence()
        errors = validate_evidence(evidence)
        if errors:
            raise RuntimeError("generated evidence failed validation: " + "; ".join(errors))
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(evidence, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    else:
        evidence = load_json_strict(args.out)
        errors = validate_evidence(evidence)
    if errors:
        print(f"[X163] FAIL: {len(errors)} validation errors")
        for error in errors[:12]:
            print(f"  - {error}")
        return 1
    summary = evidence["summary"]
    comparison = evidence["comparison"]
    print(
        "[X163] PASS: "
        f"bias={summary['expected_bias_factor']:.12g}, "
        f"canonical_C_T={summary['canonical_ct']:.16g}, "
        f"rel_diff={comparison['canonical_rel_diff']:.3e}, "
        f"mutations={len(evidence['mutation_campaign'])}/{len(evidence['mutation_campaign'])} rejected"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
