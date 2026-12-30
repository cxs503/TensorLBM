#!/usr/bin/env python3
"""X228: audit the residual X224 bare-hull reference/source contract.

The X224 repair rejects the inherited AFF-8 value for ``BARE_HULL`` but does
not bind a positive reference to the in-repo Table 14 configuration-1 registry
and does not validate ``reference_source``.  This tool reproduces the residual
false accepts and supplies a fail-closed companion contract for the SUBOFF
benchmark driver.  It performs no solver step and no remote computation.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import numbers
import pathlib
import sys
from typing import Any

REPO = pathlib.Path(__file__).resolve().parents[2]
SRC = REPO / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from tensorlbm.suboff_reference_data import get_tow_tank_resistance_points  # noqa: E402
from tensorlbm.suboff_wallmodel_les_runner import (  # noqa: E402
    FULL_HULL_REFERENCE_CT,
    FULL_HULL_REFERENCE_SOURCE,
    SuboffWallModelLesConfig,
)

TARGET_COMMIT = "25119dcadbe1662994796cb81a1d455a8c7f6a40"
OUT_JSON = REPO / "docs/suboff_accuracy/X228_x224_reference_contract_audit.json"
OUT_MD = REPO / "docs/suboff_accuracy/X228_x224_reference_contract_audit.md"
PREREG = REPO / "docs/suboff_accuracy/X228_prereg.json"
REFS_LOCK = REPO / "benchmarks/pending/suboff_highre_resistance/refs_lock.json"
REFERENCE_DATA = REPO / "src/tensorlbm/suboff_reference_data.py"
RUNNER = REPO / "src/tensorlbm/suboff_wallmodel_les_runner.py"
X224_TOOL = REPO / "tools/suboff_accuracy/x224_aff1_reference_binding.py"
DRIVER = REPO / "benchmarks/LBM-SUBOFF-BENCH/solver_run.py"
PINNED_SOURCE_SHA256 = {
    "src/tensorlbm/suboff_wallmodel_les_runner.py": "cc340cb291e6e94dd7b28b2bac99f321149c786ed358e75297ea1a8ff8ef489c",
    "tools/suboff_accuracy/x224_aff1_reference_binding.py": "cf6d85f86263175c3d1aab58e08391d7d3cbc7e0a0ab6865ececdf9170764478",
    "benchmarks/LBM-SUBOFF-BENCH/solver_run.py": "f8b8a36c8efe600f583d5725c5f8b063cbfc2d23acf454bd57af7654e4ad4d85",
    "src/tensorlbm/suboff_reference_data.py": "dc0c55111a34ce66ec43dbd29a01864011fdebd3ab36308df9bbaed5297fd314",
    "benchmarks/pending/suboff_highre_resistance/refs_lock.json": "fe31e9dc414425fa929593444a2d82f57fbf25a9cec764938137c644b08afc3c",
}

OMITTED = object()


def _sha256_file(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _source_hashes() -> dict[str, str]:
    return {
        str(path.relative_to(REPO)): _sha256_file(path)
        for path in (RUNNER, X224_TOOL, DRIVER, REFERENCE_DATA, REFS_LOCK)
    }


def verify_target_sources() -> None:
    actual = _source_hashes()
    if actual != PINNED_SOURCE_SHA256:
        raise ValueError("target source hash mismatch; X228 evidence must be regenerated after review")


def _table14_registry(hull_type: str) -> list[dict[str, Any]]:
    """Recompute C_T from dimensional Table 14 rows; zero hand-copy."""
    refs = json.loads(REFS_LOCK.read_text(encoding="utf-8"))
    rho = float(refs["assumptions"]["rho"])
    wsa = float(refs["S1_Table1_verbatim"]["WSA_m2"])
    rows: list[dict[str, Any]] = []
    for point in get_tow_tank_resistance_points(hull_type):
        speed_mps = float(point.speed_mps)
        ct = float(point.resistance_n) / (0.5 * rho * speed_mps**2 * wsa)
        rows.append(
            {
                "speed_kn": float(point.speed_knots),
                "speed_mps": speed_mps,
                "resistance_n": float(point.resistance_n),
                "ct_reference": ct,
                "configuration": int(point.configuration),
                "source_citation": str(point.source_citation),
            }
        )
    return rows


def _base_kwargs(hull_type: str = "BARE_HULL") -> dict[str, Any]:
    return {
        "nx": 32,
        "ny": 16,
        "nz": 16,
        "hull_length": 8.0,
        "hull_type": hull_type,
        "mesh_source": "suboff" if hull_type == "BARE_HULL" else "hybrid",
        "reynolds": 1.1647e7,
        "resolved_reynolds": 1200.0,
        "lattice_speed": 0.06,
        "steps": 4,
        "warmup_steps": 2,
        "report_interval": 1,
        "wall_diagnostic_interval": 1,
        "checkpoint_interval": 0,
        "device": "cpu",
    }


def _make_config(
    *, ct_reference: Any, reference_source: Any = OMITTED, hull_type: str = "BARE_HULL"
) -> SuboffWallModelLesConfig:
    kwargs = _base_kwargs(hull_type)
    kwargs["ct_reference"] = ct_reference
    if reference_source is not OMITTED:
        kwargs["reference_source"] = reference_source
    return SuboffWallModelLesConfig(**kwargs)


def _current_outcome(config: SuboffWallModelLesConfig) -> dict[str, Any]:
    try:
        config.validate()
    except Exception as exc:  # current gate may raise TypeError for bad types
        return {"accepted": False, "error_type": type(exc).__name__, "error": str(exc)}
    return {
        "accepted": True,
        "error_type": None,
        "error": None,
        "ct_reference": config.ct_reference,
        "reference_source": config.reference_source,
    }


def _source_tokens(source: str) -> set[str]:
    return set(source.lower().replace("_", " ").replace("-", " ").split())


def _validate_bare_source(source: Any, ct_reference: float) -> list[str]:
    errors: list[str] = []
    if not isinstance(source, str) or not source.strip():
        return ["reference_source must be a non-empty string"]
    lowered = source.lower()
    tokens = _source_tokens(source)
    aff8_markers = ("aff 8", "aff8", "configuration 8", "config 8")
    if any(marker in lowered for marker in aff8_markers):
        errors.append("bare-hull source contains AFF-8/configuration-8 provenance")
    if ct_reference == 0.0:
        diagnostic = bool(tokens & {"diagnostic", "disabled", "none"})
        if not diagnostic:
            errors.append("zero reference requires explicit diagnostic/disabled provenance")
        return errors
    has_table14 = "table 14" in lowered
    has_config1 = bool(
        tokens & {"aff1", "aff", "bare", "hull", "configuration", "config"}
    ) and ("configuration 1" in lowered or "config 1" in lowered or "aff 1" in lowered or "aff1" in lowered or "bare hull" in lowered)
    if not has_table14 or not has_config1:
        errors.append("positive bare-hull source must identify Table 14 configuration 1/AFF-1")
    return errors


def _validate_full_source(source: Any, ct_reference: float) -> list[str]:
    errors: list[str] = []
    if not isinstance(source, str) or not source.strip():
        return ["reference_source must be a non-empty string"]
    if ct_reference == FULL_HULL_REFERENCE_CT:
        lowered = source.lower()
        if source != FULL_HULL_REFERENCE_SOURCE and not (
            "refs_lock" in lowered and "anchor 1" in lowered
        ):
            errors.append("locked default AFF-8 reference requires its refs_lock anchor-1 source")
        return errors
    lowered = source.lower()
    has_table14 = "table 14" in lowered
    has_config8 = any(
        marker in lowered for marker in ("configuration 8", "config 8", "aff 8", "aff8", "full")
    )
    if not has_table14 or not has_config8:
        errors.append("full-hull Table 14 reference requires configuration-8/AFF-8 provenance")
    return errors


def validate_reference_contract_x228(config: SuboffWallModelLesConfig) -> dict[str, Any]:
    """Fail closed unless value and source match the locked hull family."""
    errors: list[str] = []
    current = _current_outcome(config)
    if not current["accepted"]:
        errors.append("X224 base configuration validation rejected the configuration")

    hull_type = getattr(config, "hull_type", None)
    if not isinstance(hull_type, str):
        errors.append("hull_type must be a string")
        hull = ""
    else:
        hull = hull_type.upper()

    ct = getattr(config, "ct_reference", None)
    source = getattr(config, "reference_source", None)
    numeric_ok = isinstance(ct, numbers.Real) and not isinstance(ct, bool)
    if not numeric_ok:
        errors.append("ct_reference must be a real number, not bool")
        ct_value = None
    else:
        ct_value = float(ct)
        if not math.isfinite(ct_value) or ct_value < 0.0:
            errors.append("ct_reference must be finite and non-negative")
            ct_value = None

    matched: dict[str, Any] | None = None
    if ct_value is not None:
        if hull == "BARE_HULL":
            errors.extend(_validate_bare_source(source, ct_value))
            if ct_value > 0.0:
                registry = _table14_registry("bare_hull")
                hits = [row for row in registry if row["ct_reference"] == ct_value]
                if len(hits) != 1:
                    errors.append("positive bare-hull C_T is not an exact Table 14 configuration-1 value")
                else:
                    matched = hits[0]
        elif hull in {"FULL", "WITH_SAIL"}:
            errors.extend(_validate_full_source(source, ct_value))
            if ct_value > 0.0 and ct_value != FULL_HULL_REFERENCE_CT:
                registry = _table14_registry("full")
                hits = [row for row in registry if row["ct_reference"] == ct_value]
                if len(hits) != 1:
                    errors.append("positive full-hull C_T is not the locked default or a Table 14 configuration-8 value")
                else:
                    matched = hits[0]
            elif ct_value == FULL_HULL_REFERENCE_CT:
                matched = {"ct_reference": ct_value, "configuration": 8, "source": "locked default"}
        else:
            errors.append("unsupported hull_type for reference contract")

    return {
        "accepted": not errors,
        "errors": errors,
        "hull_type": hull,
        "ct_reference": ct_value,
        "reference_source": source if isinstance(source, str) else repr(source),
        "matched_reference": matched,
        "x224_current": current,
    }


def require_reference_contract_x228(config: SuboffWallModelLesConfig) -> None:
    result = validate_reference_contract_x228(config)
    if not result["accepted"]:
        raise ValueError("X228 reference contract rejected: " + "; ".join(result["errors"]))


def _bare_source(speed_kn: float) -> str:
    return (
        "Liu & Huang (1998) Table 14 configuration 1 (AFF-1 bare hull), "
        f"speed {speed_kn:g} kn"
    )


def build_mutations() -> list[dict[str, Any]]:
    bare = _table14_registry("bare_hull")
    exact = bare[0]["ct_reference"]
    good_source = _bare_source(bare[0]["speed_kn"])
    specs = [
        ("arbitrary_positive_0p001", 0.001, good_source),
        ("arbitrary_positive_1p0", 1.0, good_source),
        ("near_aff8_outside_x224_band", 0.00366, good_source),
        ("bool_true_reference", True, good_source),
        ("zero_with_default_aff8_source", 0.0, OMITTED),
        ("exact_aff1_with_default_aff8_source", exact, OMITTED),
        ("exact_aff1_with_empty_source", exact, ""),
        ("exact_aff1_with_aff8_source", exact, "refs_lock AFF-8 anchor 1"),
        ("exact_aff1_with_nonstring_source", exact, 123),
        ("exact_aff1_with_ambiguous_source", exact, good_source + "; AFF-8 configuration 8"),
        ("nan_reference", float("nan"), good_source),
        ("negative_reference", -0.003142, good_source),
    ]
    return [
        {
            "name": name,
            "ct_reference": ct,
            "reference_source": None if source is OMITTED else source,
            "source_omitted": source is OMITTED,
            "config": _make_config(ct_reference=ct, reference_source=source),
        }
        for name, ct, source in specs
    ]


def build_legal_controls() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for point in _table14_registry("bare_hull"):
        rows.append(
            {
                "name": f"bare_table14_{point['speed_kn']:g}kn",
                "family": "bare_table14",
                "config": _make_config(
                    ct_reference=point["ct_reference"],
                    reference_source=_bare_source(point["speed_kn"]),
                ),
            }
        )
    for index, source in enumerate(("none (diagnostic)", "reference disabled (diagnostic)"), 1):
        rows.append(
            {
                "name": f"bare_diagnostic_zero_{index}",
                "family": "bare_diagnostic",
                "config": _make_config(ct_reference=0.0, reference_source=source),
            }
        )
    rows.append(
        {
            "name": "full_locked_default",
            "family": "full",
            "config": _make_config(
                ct_reference=FULL_HULL_REFERENCE_CT,
                reference_source=FULL_HULL_REFERENCE_SOURCE,
                hull_type="FULL",
            ),
        }
    )
    for point in _table14_registry("full")[:2]:
        rows.append(
            {
                "name": f"full_table14_{point['speed_kn']:g}kn",
                "family": "full",
                "config": _make_config(
                    ct_reference=point["ct_reference"],
                    reference_source=(
                        "Liu & Huang (1998) Table 14 configuration 8 (AFF-8 full hull), "
                        f"speed {point['speed_kn']:g} kn"
                    ),
                    hull_type="FULL",
                ),
            }
        )
    return rows


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return repr(value)
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return repr(value)


def run_audit() -> dict[str, Any]:
    verify_target_sources()
    mutations = build_mutations()
    controls = build_legal_controls()
    mutation_rows: list[dict[str, Any]] = []
    for case in mutations:
        current = _current_outcome(case["config"])
        strict = validate_reference_contract_x228(case["config"])
        mutation_rows.append(
            {
                "name": case["name"],
                "ct_reference": _jsonable(case["ct_reference"]),
                "reference_source": _jsonable(case["reference_source"]),
                "source_omitted": case["source_omitted"],
                "x224": current,
                "x228": strict,
                "x224_false_accept": bool(current["accepted"]),
                "x228_rejection": not strict["accepted"],
            }
        )
    control_rows: list[dict[str, Any]] = []
    for case in controls:
        current = _current_outcome(case["config"])
        strict = validate_reference_contract_x228(case["config"])
        control_rows.append(
            {
                "name": case["name"],
                "family": case["family"],
                "ct_reference": _jsonable(case["config"].ct_reference),
                "reference_source": case["config"].reference_source,
                "x224": current,
                "x228": strict,
                "x228_accept": strict["accepted"],
            }
        )
    summary = {
        "n_mutations": len(mutation_rows),
        "x224_false_accepts": sum(row["x224_false_accept"] for row in mutation_rows),
        "x228_rejections": sum(row["x228_rejection"] for row in mutation_rows),
        "n_legal_controls": len(control_rows),
        "x228_legal_control_accepts": sum(row["x228_accept"] for row in control_rows),
        "n_bare_table14_controls": sum(row["family"] == "bare_table14" for row in control_rows),
        "n_bare_diagnostic_controls": sum(row["family"] == "bare_diagnostic" for row in control_rows),
        "n_full_controls": sum(row["family"] == "full" for row in control_rows),
        "solver_steps": 0,
        "remote_jobs": 0,
        "gpu_jobs": 0,
        "node_hours": 0.0,
    }
    return {
        "schema": "tensorlbm.suboff-accuracy/x228-reference-contract-audit/v1",
        "target_commit": TARGET_COMMIT,
        "source_sha256": _source_hashes(),
        "target_hashes_ok": True,
        "ct_normalization": "C_T = RT_N / (0.5 * rho * V_mps^2 * WSA_m2)",
        "table14_configuration1": _table14_registry("bare_hull"),
        "table14_configuration8": _table14_registry("full"),
        "mutations": mutation_rows,
        "legal_controls": control_rows,
        "summary": summary,
        "disposition": "REQUEST_CHANGES_TO_X224_REFERENCE_VALUE_SOURCE_CONTRACT_BEFORE_REUSE",
        "limitations": [
            "Static configuration/artifact-provenance audit; no physical C_T accuracy claim.",
            "No solver step, remote job, GPU job, or node-hour was used.",
            "Same-executor evidence; independent different-model review not run.",
        ],
    }


def _render_markdown(result: dict[str, Any]) -> str:
    summary = result["summary"]
    lines = [
        "# X228 — residual X224 bare-hull reference/source contract audit",
        "",
        "## Scope",
        "",
        "X224 rejects the inherited AFF-8 value for a bare hull, but its validator",
        "does not bind positive `ct_reference` values to the Table 14",
        "configuration-1 registry and does not validate `reference_source`.",
        "X228 recomputes the registry from dimensional Table 14 rows and applies",
        "a fail-closed value/source contract. No solver step or remote job is used.",
        "",
        "## Result",
        "",
        f"- X224 false accepts: **{summary['x224_false_accepts']}/{summary['n_mutations']}**.",
        f"- X228 mutation rejections: **{summary['x228_rejections']}/{summary['n_mutations']}**.",
        f"- X228 legal-control accepts: **{summary['x228_legal_control_accepts']}/{summary['n_legal_controls']}** "
        f"({summary['n_bare_table14_controls']} Table 14 AFF-1, "
        f"{summary['n_bare_diagnostic_controls']} diagnostic, "
        f"{summary['n_full_controls']} FULL).",
        "",
        "## Mutation matrix",
        "",
        "| case | X224 | X228 | rejection evidence |",
        "|---|---:|---:|---|",
    ]
    for row in result["mutations"]:
        evidence = "; ".join(row["x228"]["errors"]) or "none"
        lines.append(
            f"| {row['name']} | {'accept' if row['x224']['accepted'] else 'reject'} "
            f"| {'accept' if row['x228']['accepted'] else 'reject'} | {evidence} |"
        )
    lines.extend(
        [
            "",
            "## Reference qualification",
            "",
            "Positive bare-hull references must exactly equal a C_T recomputed",
            "from the in-repo Liu & Huang (1998) Table 14 configuration-1 rows:",
            "",
            "| speed (kn) | C_T |",
            "|---:|---:|",
        ]
    )
    for row in result["table14_configuration1"]:
        lines.append(f"| {row['speed_kn']:g} | {row['ct_reference']:.17g} |")
    lines.extend(
        [
            "",
            "The source must identify Table 14 configuration 1/AFF-1 and must",
            "not contain AFF-8/configuration-8 provenance. Zero is accepted only",
            "with explicit diagnostic/disabled provenance. FULL controls retain",
            "the locked AFF-8 default or exact Table 14 configuration-8 values.",
            "",
            "## Limitations",
            "",
            "- This is a static contract audit, not a resistance validation.",
            "- No physical field, stationarity, grid convergence, or engineering",
            "  acceptance claim is made.",
            "- The executor does not self-approve; independent review is pending.",
            "",
        ]
    )
    return "\n".join(lines)


def validate_files(json_path: pathlib.Path, md_path: pathlib.Path) -> dict[str, Any]:
    stored = json.loads(json_path.read_text(encoding="utf-8"))
    fresh = run_audit()
    if stored != fresh:
        raise ValueError("stored X228 evidence does not match a fresh X228 audit")
    expected_md = _render_markdown(fresh)
    if md_path.read_text(encoding="utf-8") != expected_md:
        raise ValueError("Markdown does not match fresh X228 evidence")
    return fresh


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true", help="write deterministic JSON/Markdown evidence")
    mode.add_argument("--check", action="store_true", help="recompute and verify committed evidence")
    args = parser.parse_args(argv)
    result = run_audit()
    if args.write:
        OUT_JSON.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        OUT_MD.write_text(_render_markdown(result), encoding="utf-8")
    else:
        validate_files(OUT_JSON, OUT_MD)
        prereg = json.loads(PREREG.read_text(encoding="utf-8"))
        if prereg.get("lane") != "X228" or prereg.get("kind") != "audit":
            raise ValueError("X228 preregistration is missing or invalid")
    print(json.dumps(result["summary"], ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
