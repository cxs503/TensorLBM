"""Adversarial contract audit of the X61 mother-hull configuration gate.

The audit is deterministic and executes only an L=30 bare-hull mask.  It does
not run a solver, compute force, or make a physical-accuracy claim.

Usage::

    PYTHONPATH=src python3 tools/suboff_accuracy/x85_x61_config_contract.py \
        --json docs/suboff_accuracy/X85_x61_config_contract.json \
        --markdown docs/suboff_accuracy/X85_x61_config_contract.md

    PYTHONPATH=src python3 tools/suboff_accuracy/x85_x61_config_contract.py --check
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import math
import warnings
from datetime import datetime, timezone
from numbers import Real
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable

from tensorlbm.suboff_cad import SuboffConfig

REPO_ROOT = Path(__file__).resolve().parents[2]
LANE = "X85"
LENGTH_LU = 30.0
GRID = (60, 30, 30, 21.0, 15.0, 15.0)
AXIS_FIELDS = ("l_over_d_mult", "nose_len_mult", "stern_len_mult")
MUTATIONS: dict[str, tuple[str | None, Any]] = {
    "zero_radius": ("r_over_l", 0.0),
    "negative_radius": ("r_over_l", -0.1),
    "nan_radius": ("r_over_l", float("nan")),
    "positive_inf_radius": ("r_over_l", float("inf")),
    "negative_inf_radius": ("r_over_l", -float("inf")),
    "string_radius": ("r_over_l", "0.058343057176196034"),
    "none_radius": ("r_over_l", None),
    "bool_radius": ("r_over_l", True),
    "string_l_over_d": ("l_over_d_mult", "1.0"),
    "bool_l_over_d": ("l_over_d_mult", True),
    "string_nose": ("nose_len_mult", "1.0"),
    "string_stern": ("stern_len_mult", "1.0"),
    "missing_radius": (None, None),
}


def _load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path.name}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_X01 = _load_module(
    "_x85_x01_geometry_fidelity",
    Path(__file__).with_name("x01_geometry_fidelity.py"),
)
_X61 = _load_module(
    "_x85_x61_config_audit",
    Path(__file__).with_name("x61_x01_config_audit.py"),
)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _input_manifest() -> dict[str, str]:
    paths = [
        Path(__file__),
        Path(__file__).with_name("x01_geometry_fidelity.py"),
        Path(__file__).with_name("x61_x01_config_audit.py"),
        REPO_ROOT / "src/tensorlbm/suboff_cad.py",
        REPO_ROOT / "docs/suboff_accuracy/X61_x01_config_audit.json",
    ]
    manifest: dict[str, str] = {}
    for path in paths:
        resolved = path.resolve()
        try:
            name = resolved.relative_to(REPO_ROOT).as_posix()
        except ValueError:
            name = resolved.name
        manifest[name] = _sha256_file(resolved)
    return manifest


def _json_safe(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return value


def _capture(call: Callable[[], Any]) -> dict[str, Any]:
    try:
        value = call()
    except Exception as exc:  # noqa: BLE001 - the audit records crash classes
        return {
            "outcome": "crash",
            "error_type": type(exc).__name__,
            "error": str(exc),
        }
    return {"outcome": "return", "value": _json_safe(value)}


def _validation_label(result: dict[str, Any]) -> str:
    if result["outcome"] == "return":
        return "accept"
    if result.get("error_type") == "ValueError":
        return "reject"
    return f"crash:{result.get('error_type')}"


def _display_value(value: Any) -> str:
    if isinstance(value, float):
        if math.isnan(value):
            return "NaN"
        if math.isinf(value):
            return "+Inf" if value > 0.0 else "-Inf"
    return repr(value)


def _mutation_config(name: str) -> Any:
    field, value = MUTATIONS[name]
    if name == "missing_radius":
        return SimpleNamespace(
            l_over_d_mult=1.0,
            nose_len_mult=1.0,
            stern_len_mult=1.0,
        )
    config = SuboffConfig()
    setattr(config, field, value)
    return config


def strict_config_issues(config: Any) -> list[str]:
    """Return all reasons a configuration is unsafe for X01.

    Unlike X61, this contract is total: missing attributes, booleans, strings,
    non-finite values, and non-positive radii are rejected without raising.
    Only real numeric values are accepted.  The three hull-form axes must be
    exactly the mother hull within the same tolerance used by X61.
    """
    issues: list[str] = []
    for name in ("r_over_l", *AXIS_FIELDS):
        if not hasattr(config, name):
            issues.append(f"{name} is missing")
            continue
        value = getattr(config, name)
        if isinstance(value, bool) or not isinstance(value, Real):
            issues.append(f"{name} must be a real number, got {type(value).__name__}")
            continue
        number = float(value)
        if not math.isfinite(number):
            issues.append(f"{name} must be finite, got {_display_value(number)}")
            continue
        if name == "r_over_l":
            if number <= 0.0:
                issues.append(f"r_over_l must be positive, got {number:g}")
        elif abs(number - 1.0) > 1.0e-15:
            issues.append(f"{name}={number:g} changes the mother-hull reference")
    return issues


def validate_x01_config_strict(config: Any) -> None:
    """Fail closed on every configuration outside the X01 mother-hull contract."""
    issues = strict_config_issues(config)
    if issues:
        raise ValueError("X01 strict mother-hull contract rejected: " + "; ".join(issues))


def _x01_metrics(config: Any) -> dict[str, Any]:
    nx, ny, nz, cx, cy, cz = GRID
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        metrics = _X01.voxel_metrics(
            LENGTH_LU,
            nx=nx,
            ny=ny,
            nz=nz,
            cx=cx,
            cy=cy,
            cz=cz,
            config=config,
        )
    keys = (
        "radius_lu",
        "cells",
        "volume_ratio",
        "area_face_ratio",
        "area_proj_ratio",
        "midbody_radius_ratio",
    )
    return {key: metrics[key] for key in keys}


def _baseline_rows() -> dict[str, Any]:
    configs = {
        "default": SuboffConfig(),
        "l_over_d_1p2": SuboffConfig(l_over_d_mult=1.2),
        "nose_1p2": SuboffConfig(nose_len_mult=1.2),
        "stern_1p2": SuboffConfig(stern_len_mult=1.2),
    }
    rows: dict[str, Any] = {}
    for name, config in configs.items():
        x61_issues = _capture(lambda cfg=config: _X61.config_issues(cfg))
        x61_validate = _capture(lambda cfg=config: _X61.validate_x01_config(cfg))
        x85_issues = strict_config_issues(config)
        x85_validate = _capture(lambda cfg=config: validate_x01_config_strict(cfg))
        rows[name] = {
            "x61_config_issues": x61_issues,
            "x61_validate": x61_validate,
            "x85_config_issues": x85_issues,
            "x85_validate": x85_validate,
        }
    return rows


def _mutation_rows() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for name, (field, value) in MUTATIONS.items():
        config = _mutation_config(name)
        x61_issues = _capture(lambda cfg=config: _X61.config_issues(cfg))
        x61_validate = _capture(lambda cfg=config: _X61.validate_x01_config(cfg))
        x01_result = _capture(lambda cfg=config: _x01_metrics(cfg))
        x85_issues = strict_config_issues(config)
        x85_validate = _capture(lambda cfg=config: validate_x01_config_strict(config))
        rows.append(
            {
                "name": name,
                "field": field,
                "value": _display_value(value),
                "x61_config_issues": x61_issues,
                "x61_validate": x61_validate,
                "x01_metrics": x01_result,
                "x85_config_issues": x85_issues,
                "x85_validate": x85_validate,
            }
        )
    return rows


def _x61_saved_evidence_check() -> dict[str, Any]:
    path = REPO_ROOT / "docs/suboff_accuracy/X61_x01_config_audit.json"
    saved = json.loads(path.read_text(encoding="utf-8"))
    recomputed = _X61.run_audit(REPO_ROOT / "docs/suboff_accuracy/X01_geometry_fidelity.json")
    comparison = _X61.compare_evidence(saved, recomputed)
    return {
        "path": path.relative_to(REPO_ROOT).as_posix(),
        "comparison": comparison,
        "recomputed_verdicts": recomputed["verdicts"],
    }


def run_audit() -> dict[str, Any]:
    """Run the complete deterministic audit and return JSON-ready evidence."""
    baselines = _baseline_rows()
    mutations = _mutation_rows()
    x61_check = _x61_saved_evidence_check()

    x61_accept = sum(row["x61_validate"]["outcome"] == "return" for row in mutations)
    x61_reject = sum(row["x61_validate"]["outcome"] == "crash" and row["x61_validate"]["error_type"] == "ValueError" for row in mutations)
    x61_crash = sum(row["x61_validate"]["outcome"] == "crash" and row["x61_validate"]["error_type"] != "ValueError" for row in mutations)
    x85_reject = sum(row["x85_validate"]["outcome"] == "crash" and row["x85_validate"]["error_type"] == "ValueError" for row in mutations)
    x85_accept = sum(row["x85_validate"]["outcome"] == "return" for row in mutations)
    x85_crash = sum(row["x85_validate"]["outcome"] == "crash" and row["x85_validate"]["error_type"] != "ValueError" for row in mutations)
    x01_crash = sum(row["x01_metrics"]["outcome"] == "crash" for row in mutations)
    x01_return = sum(row["x01_metrics"]["outcome"] == "return" for row in mutations)

    by_name = {row["name"]: row for row in mutations}
    zero_error = by_name["zero_radius"]["x01_metrics"].get("error_type")
    negative_ratio = by_name["negative_radius"]["x01_metrics"].get("value", {}).get("area_proj_ratio")
    string_radius_error = by_name["string_radius"]["x01_metrics"].get("error_type")
    nonfinite_errors = {
        name: by_name[name]["x01_metrics"].get("error_type")
        for name in ("nan_radius", "positive_inf_radius", "negative_inf_radius")
    }

    baseline_default_ok = baselines["default"]["x61_validate"]["outcome"] == "return"
    baseline_variants_ok = all(
        baselines[name]["x61_validate"]["outcome"] == "crash"
        and baselines[name]["x61_validate"]["error_type"] == "ValueError"
        for name in ("l_over_d_1p2", "nose_1p2", "stern_1p2")
    )
    verdicts = {
        "x61_saved_evidence_reproduced": bool(x61_check["comparison"]["passed"]),
        "baseline_default_accepted": baseline_default_ok,
        "baseline_three_variants_rejected": baseline_variants_ok,
        "x61_false_pass_at_least_8": x61_accept >= 8,
        "x85_rejects_all_mutations": x85_reject == len(MUTATIONS),
        "x85_zero_crashes": x85_crash == 0,
        "zero_radius_signature": zero_error == "ZeroDivisionError",
        "negative_radius_signature": isinstance(negative_ratio, (int, float)) and negative_ratio < 0.0,
        "nonfinite_radius_signature": all(value is not None for value in nonfinite_errors.values()),
        "string_radius_signature": string_radius_error is not None,
    }
    return {
        "lane": LANE,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "deterministic L=30 bare-hull geometry contract; no solver step, force, or C_T",
        "inputs_sha256": _input_manifest(),
        "thresholds": {
            "minimum_x61_false_passes": 8,
            "required_x85_rejections": len(MUTATIONS),
            "allowed_x85_crashes": 0,
            "mother_hull_axis_tolerance": 1.0e-15,
        },
        "x61_saved_evidence_check": x61_check,
        "baselines": baselines,
        "mutations": mutations,
        "summary": {
            "mutation_classes": len(MUTATIONS),
            "x61_false_passes": int(x61_accept),
            "x61_value_rejections": int(x61_reject),
            "x61_unexpected_crashes": int(x61_crash),
            "x01_crashes": int(x01_crash),
            "x01_returns": int(x01_return),
            "x85_rejections": int(x85_reject),
            "x85_accepts": int(x85_accept),
            "x85_unexpected_crashes": int(x85_crash),
            "zero_radius_x01_error": zero_error,
            "negative_radius_area_proj_ratio": negative_ratio,
            "string_radius_x01_error": string_radius_error,
            "nonfinite_radius_x01_errors": nonfinite_errors,
        },
        "verdicts": verdicts,
    }


def compare_evidence(saved: dict[str, Any], recomputed: dict[str, Any]) -> dict[str, Any]:
    """Compare evidence while ignoring only the generation timestamp."""
    left = copy.deepcopy(saved)
    right = copy.deepcopy(recomputed)
    left.pop("generated_utc", None)
    right.pop("generated_utc", None)
    return {
        "passed": left == right,
        "same_keys": left.keys() == right.keys(),
    }


def write_markdown(audit: dict[str, Any], path: Path) -> None:
    summary = audit["summary"]
    lines = [
        "# X85 - adversarial audit of the X61 configuration gate",
        "",
        f"Generated {audit['generated_utc']} by `tools/suboff_accuracy/x85_x61_config_contract.py`.",
        "Every number below is produced by that script; nothing is transcribed by hand.",
        "",
        "## 1. Scope and baseline",
        "",
        "The audit challenges whether X61 is fail-closed for the full `SuboffConfig` contract used by X01, not only for the three hull-form axes. It executes only an L=30 bare-hull mask.",
        "",
        "| baseline | X61 validate | X85 validate |",
        "|---|---|---|",
    ]
    for name, row in audit["baselines"].items():
        lines.append(
            f"| {name} | {_validation_label(row['x61_validate'])} | {_validation_label(row['x85_validate'])} |"
        )
    lines.extend(
        [
            "",
            f"Saved X61 evidence reproduced: **{audit['x61_saved_evidence_check']['comparison']['passed']}**.",
            "",
            "## 2. Predeclared mutation results",
            "",
            "| mutation | field | value | X61 validate | X01 result | X85 validate |",
            "|---|---|---:|---|---|---|",
        ]
    )
    for row in audit["mutations"]:
        x01 = row["x01_metrics"]
        if x01["outcome"] == "crash":
            x01_text = f"crash:{x01['error_type']}"
        else:
            x01_text = f"return:A_proj_ratio={x01['value']['area_proj_ratio']}"
        lines.append(
            f"| {row['name']} | {row['field']} | `{row['value']}` | "
            f"{_validation_label(row['x61_validate'])} | {x01_text} | {_validation_label(row['x85_validate'])} |"
        )
    lines.extend(
        [
            "",
            "## 3. Key numerical evidence",
            "",
            f"- Mutation classes: **{summary['mutation_classes']}**.",
            f"- X61 false passes: **{summary['x61_false_passes']}/{summary['mutation_classes']}**.",
            f"- X01 crashes among those configurations: **{summary['x01_crashes']}**; returns: **{summary['x01_returns']}**.",
            f"- X85 rejections: **{summary['x85_rejections']}/{summary['mutation_classes']}**; unexpected crashes: **{summary['x85_unexpected_crashes']}**.",
            f"- Zero radius X01 error: **{summary['zero_radius_x01_error']}**.",
            f"- Negative radius X01 area-projection ratio: **{summary['negative_radius_area_proj_ratio']}**.",
            f"- String radius X01 error: **{summary['string_radius_x01_error']}**.",
            f"- Non-finite radius X01 errors: **{summary['nonfinite_radius_x01_errors']}**.",
            "",
            "## 4. Severity-ranked findings",
            "",
            "1. **High - radius domain is not checked.** X61 accepts zero, negative, NaN, and infinite `r_over_l`; X01 either crashes or returns a negative area-projection ratio. The mother-hull axis checks do not imply a complete configuration contract.",
            "2. **High - strict typing is bypassed.** X61 coerces the three axes with `float(...)` and does not inspect `r_over_l`; numeric strings and booleans are accepted. X01 then crashes on strings or silently treats booleans as one.",
            "3. **Medium - the validator is not total.** A configuration missing `r_over_l` is accepted by X61 because the attribute is never read, while X01 crashes later. A fail-closed gate should return a rejection rather than defer an avoidable crash.",
            "4. **Medium - claim scope is overstated.** X61's saved evidence supports its three-axis variant finding, but not the broader statement that the delivered validator fails closed on every X01 configuration.",
            "",
            "## 5. Disposition and limits",
            "",
            "**Request changes before X61 is used as a standalone X01 configuration gate.** X85 supplies a read-only strict wrapper that rejects all predeclared invalid classes with zero unexpected crashes.",
            "",
            "No solver step, force, C_T, stationarity analysis, remote job, grid-convergence study, or physical-accuracy assessment was performed. The negative-radius and boolean cases are contract counterexamples, not candidate hull geometries. Independent review is pending.",
            "",
            "## 6. Reproduction",
            "",
            "```bash",
            "PYTHONPATH=src python3 tools/suboff_accuracy/x85_x61_config_contract.py --check",
            "PYTHONPATH=src:. pytest -q tools/suboff_accuracy/x85_test_x61_config_contract.py",
            "```",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--json",
        type=Path,
        default=Path("docs/suboff_accuracy/X85_x61_config_contract.json"),
    )
    parser.add_argument(
        "--markdown",
        type=Path,
        default=Path("docs/suboff_accuracy/X85_x61_config_contract.md"),
    )
    parser.add_argument("--check", action="store_true", help="recompute and compare with saved JSON")
    args = parser.parse_args(argv)
    audit = run_audit()
    if args.check:
        saved = json.loads(args.json.read_text(encoding="utf-8"))
        comparison = compare_evidence(saved, audit)
        print(json.dumps(comparison, ensure_ascii=False, sort_keys=True))
        return 0 if comparison["passed"] else 1
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.markdown.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(audit, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    write_markdown(audit, args.markdown)
    print(json.dumps(audit["summary"], ensure_ascii=False, sort_keys=True))
    print(json.dumps(audit["verdicts"], ensure_ascii=False, sort_keys=True))
    return 0 if all(audit["verdicts"].values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
