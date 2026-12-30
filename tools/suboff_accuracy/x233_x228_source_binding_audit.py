"""X233: bind SUBOFF reference provenance to the exact Table 14 anchor.

This is a static evidence-contract audit.  It does not run a solver and does not
make a physical-accuracy or engineering-acceptance claim.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import pathlib
from typing import Any

REPO = pathlib.Path(__file__).resolve().parents[2]
X228_TOOL = REPO / "tools/suboff_accuracy/x228_x224_reference_contract_audit.py"
DRIVER = REPO / "benchmarks/LBM-SUBOFF-BENCH/solver_run.py"
PREREG = REPO / "docs/suboff_accuracy/X233_prereg.json"
OUT_JSON = REPO / "docs/suboff_accuracy/X233_x228_source_binding_audit.json"
OUT_MD = REPO / "docs/suboff_accuracy/X233_x228_source_binding_audit.md"


def _load_x228():
    spec = importlib.util.spec_from_file_location("x233_x228_target", X228_TOOL)
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load X228 target tool")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


X228 = _load_x228()


def _sha256_file(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_prereg() -> dict[str, Any]:
    return json.loads(PREREG.read_text(encoding="utf-8"))


def verify_target_source() -> dict[str, Any]:
    prereg = _load_prereg()
    actual = _sha256_file(X228_TOOL)
    if actual != prereg["target_source_sha256"]:
        raise ValueError("target source hash mismatch; X233 evidence must be regenerated")
    return prereg


def canonical_full_source_x233(speed_kn: float) -> str:
    return (
        "Liu & Huang (1998) Table 14 configuration 8 (AFF-8 full hull), "
        f"speed {speed_kn:g} kn"
    )


def _expected_source(base: dict[str, Any]) -> tuple[str | None, str | None]:
    hull = base["hull_type"]
    ct = base["ct_reference"]
    if hull == "BARE_HULL" and ct == 0.0:
        return None, "diagnostic-zero"
    if hull == "BARE_HULL":
        matched = base.get("matched_reference")
        if not matched:
            return None, None
        return X228._bare_source(float(matched["speed_kn"])), "bare-table14-anchor"
    if hull in {"FULL", "WITH_SAIL"}:
        if ct == X228.FULL_HULL_REFERENCE_CT:
            return X228.FULL_HULL_REFERENCE_SOURCE, "full-locked-default"
        matched = base.get("matched_reference")
        if not matched:
            return None, None
        return canonical_full_source_x233(float(matched["speed_kn"])), "full-table14-anchor"
    return None, None


def validate_reference_source_binding_x233(config: Any) -> dict[str, Any]:
    """Fail closed unless provenance is the canonical string for the matched anchor."""
    base = X228.validate_reference_contract_x228(config)
    if not base["accepted"]:
        return {
            "accepted": False,
            "errors": list(base["errors"]),
            "expected_source": None,
            "binding": None,
            "matched_reference": base.get("matched_reference"),
            "x228": base,
        }

    source = getattr(config, "reference_source", None)
    expected, binding = _expected_source(base)
    errors: list[str] = []
    if binding == "diagnostic-zero":
        pass
    elif expected is None:
        errors.append("positive reference has no matched Table 14 anchor")
    elif source != expected:
        errors.append("reference_source is not the canonical source for the matched Table 14 anchor")

    return {
        "accepted": not errors,
        "errors": errors,
        "expected_source": expected,
        "binding": binding,
        "matched_reference": base.get("matched_reference"),
        "x228": base,
    }


def require_reference_source_binding_x233(config: Any) -> None:
    result = validate_reference_source_binding_x233(config)
    if not result["accepted"]:
        raise ValueError("X233 source binding rejected: " + "; ".join(result["errors"]))


def _production_like_source(point: dict[str, Any]) -> str:
    """Reproduce the driver's current speed-free provenance shape from locked data."""
    refs = json.loads(X228.REFS_LOCK.read_text(encoding="utf-8"))
    wsa = float(refs["S1_Table1_verbatim"]["WSA_m2"])
    return (
        f"{point['source_citation']} [configuration 1, bare hull; "
        "C_T = RT_N / (0.5 * rho * V_mps^2 * WSA_m2), "
        f"WSA = {wsa:g} m^2]"
    )


def build_mutations() -> list[dict[str, Any]]:
    bare = X228._table14_registry("bare_hull")
    full = X228._table14_registry("full")
    a1, a3 = bare[0], bare[2]
    f1, f2 = full[0], full[1]
    source_a1 = X228._bare_source(a1["speed_kn"])
    source_a3 = X228._bare_source(a3["speed_kn"])
    source_f2 = canonical_full_source_x233(f2["speed_kn"])
    refs = json.loads(X228.REFS_LOCK.read_text(encoding="utf-8"))
    wsa = float(refs["S1_Table1_verbatim"]["WSA_m2"])

    specs = [
        (
            "bare_wrong_speed_10kn",
            a1["ct_reference"],
            source_a1.replace(f"speed {a1['speed_kn']:g} kn", f"speed {bare[1]['speed_kn']:g} kn"),
            "BARE_HULL",
        ),
        (
            "bare_missing_speed",
            a1["ct_reference"],
            "Liu & Huang (1998) Table 14 configuration 1 (AFF-1 bare hull)",
            "BARE_HULL",
        ),
        (
            "bare_multiple_speeds",
            a1["ct_reference"],
            source_a1 + "; " + source_a3,
            "BARE_HULL",
        ),
        (
            "bare_wrong_speed_unit",
            a1["ct_reference"],
            source_a1.replace(" kn", " m/s"),
            "BARE_HULL",
        ),
        (
            "bare_wrong_resistance",
            a1["ct_reference"],
            source_a1 + f"; RT = {bare[1]['resistance_n']:g} N",
            "BARE_HULL",
        ),
        (
            "bare_contradictory_aff8_hyphen",
            a1["ct_reference"],
            source_a1 + "; AFF-8",
            "BARE_HULL",
        ),
        (
            "bare_contradictory_configuration_hyphen",
            a1["ct_reference"],
            source_a1 + "; configuration-8",
            "BARE_HULL",
        ),
        (
            "bare_wrong_wetted_area",
            a1["ct_reference"],
            source_a1 + f"; WSA = {wsa + 1.0:g} m^2",
            "BARE_HULL",
        ),
        (
            "bare_production_speed_free_source",
            a1["ct_reference"],
            _production_like_source(a1),
            "BARE_HULL",
        ),
        (
            "bare_value_source_swapped",
            a3["ct_reference"],
            source_a1,
            "BARE_HULL",
        ),
        (
            "full_wrong_speed",
            f2["ct_reference"],
            source_f2.replace(f"speed {f2['speed_kn']:g} kn", f"speed {f1['speed_kn']:g} kn"),
            "FULL",
        ),
        (
            "full_contradictory_aff1",
            f2["ct_reference"],
            source_f2 + "; AFF-1 bare hull",
            "FULL",
        ),
    ]
    return [
        {
            "name": name,
            "hull_type": hull,
            "ct_reference": ct,
            "reference_source": source,
            "config": X228._make_config(
                ct_reference=ct,
                reference_source=source,
                hull_type=hull,
            ),
        }
        for name, ct, source, hull in specs
    ]


def build_legal_controls() -> list[dict[str, Any]]:
    return X228.build_legal_controls()


def _evaluate(case: dict[str, Any]) -> dict[str, Any]:
    config = case["config"]
    base = X228.validate_reference_contract_x228(config)
    strict = validate_reference_source_binding_x233(config)
    row = {
        "name": case["name"],
        "hull_type": getattr(config, "hull_type", None),
        "ct_reference": getattr(config, "ct_reference", None),
        "reference_source": getattr(config, "reference_source", None),
        "x228": base,
        "x233": strict,
        "x228_accepted": base["accepted"],
        "x233_accepted": strict["accepted"],
    }
    if "family" in case:
        row["family"] = case["family"]
    return row


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return repr(value)
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return repr(value)


def _production_driver_evidence() -> dict[str, Any]:
    text = DRIVER.read_text(encoding="utf-8")
    start = text.index("    reference_source = (")
    end = text.index("    )", start) + len("    )")
    block = text[start:end]
    return {
        "source_sha256": _sha256_file(DRIVER),
        "reference_source_block_sha256": hashlib.sha256(block.encode("utf-8")).hexdigest(),
        "reference_source_block": block,
        "contains_speed_token": "speed" in block.lower(),
    }


def run_audit() -> dict[str, Any]:
    prereg = verify_target_source()
    mutations = [_evaluate(case) for case in build_mutations()]
    controls = [_evaluate(case) for case in build_legal_controls()]
    prior_x228 = [_evaluate(case) for case in X228.build_mutations()]
    production = next(
        row for row in mutations if row["name"] == "bare_production_speed_free_source"
    )
    summary = {
        "n_mutations": len(mutations),
        "x228_false_accepts": sum(row["x228_accepted"] for row in mutations),
        "x233_rejections": sum(not row["x233_accepted"] for row in mutations),
        "n_legal_controls": len(controls),
        "x233_legal_control_accepts": sum(row["x233_accepted"] for row in controls),
        "n_bare_table14_controls": sum(row.get("family") == "bare_table14" for row in controls),
        "n_bare_diagnostic_controls": sum(row.get("family") == "bare_diagnostic" for row in controls),
        "n_full_controls": sum(row.get("family") == "full" for row in controls),
        "production_unbound_x228_accept": production["x228_accepted"],
        "production_unbound_x233_reject": not production["x233_accepted"],
        "prior_x228_mutation_rejections": sum(not row["x233_accepted"] for row in prior_x228),
        "solver_steps": 0,
        "remote_jobs": 0,
        "gpu_jobs": 0,
        "node_hours": 0.0,
    }
    result = {
        "schema": "suboff-x233-x228-reference-source-binding-audit/v1",
        "target_commit": prereg["target"].split(" at commit ")[-1],
        "target_source_sha256": prereg["target_source_sha256"],
        "prereg_sha256": _sha256_file(PREREG),
        "production_driver": _production_driver_evidence(),
        "table14_configuration1": X228._table14_registry("bare_hull"),
        "table14_configuration8": X228._table14_registry("full"),
        "mutations": mutations,
        "legal_controls": controls,
        "prior_x228_mutations": prior_x228,
        "summary": summary,
        "findings": [
            "X228 accepts source speed/unit/resistance/wetted-area claims that are not bound to the matched C_T anchor.",
            "X228 accepts contradictory AFF-8/configuration-8 provenance when hyphenated markers bypass its lexical denylist.",
            "The production driver's current speed-free source is accepted by X228 but cannot bind C_T to a Table 14 speed.",
            "X233 requires the canonical anchor-derived source string and preserves all X228 legal controls.",
        ],
        "disposition": "REQUEST_CHANGES_TO_X228_SOURCE_BINDING_BEFORE_REUSE",
        "limitations": [
            "Static contract audit only; no solver step or physical C_T accuracy is evaluated.",
            "The strict gate is intentionally canonical and rejects the current speed-free production provenance.",
            "Same executor implemented and tested the audit; independent review is pending.",
        ],
    }
    return _jsonable(result)


def _render_markdown(result: dict[str, Any]) -> str:
    s = result["summary"]
    lines = [
        "# X233 — residual reference source-binding audit of X228",
        "",
        "## Scope",
        "",
        "Static audit of the X228 reference-value/source contract. No solver was run.",
        "",
        "## Results",
        "",
        f"- X228 false accepts: **{s['x228_false_accepts']}/{s['n_mutations']}**.",
        f"- X233 rejections: **{s['x233_rejections']}/{s['n_mutations']}**.",
        f"- X233 legal controls accepted: **{s['x233_legal_control_accepts']}/{s['n_legal_controls']}**.",
        f"- Production speed-free source: X228 accepted=`{s['production_unbound_x228_accept']}`, X233 rejected=`{s['production_unbound_x233_reject']}`.",
        f"- Prior X228 mutations rejected: **{s['prior_x228_mutation_rejections']}/12**.",
        "",
        "| Mutation | X228 accepted | X233 accepted | X233 reason |",
        "|---|---:|---:|---|",
    ]
    for row in result["mutations"]:
        reason = "; ".join(row["x233"]["errors"]) or "accepted"
        lines.append(
            f"| {row['name']} | {row['x228_accepted']} | {row['x233_accepted']} | {reason} |"
        )
    lines.extend(
        [
            "",
            "## Legal controls",
            "",
            "| Control | Family | X233 accepted |",
            "|---|---|---:|",
        ]
    )
    for row in result["legal_controls"]:
        lines.append(f"| {row['name']} | {row.get('family')} | {row['x233_accepted']} |")
    lines.extend(["", "## Findings", ""])
    lines.extend(f"- {finding}" for finding in result["findings"])
    lines.extend(["", "## Limitations", ""])
    lines.extend(f"- {item}" for item in result["limitations"])
    lines.extend(["", f"Disposition: **{result['disposition']}**."])
    return "\n".join(lines)


def validate_files(json_path: pathlib.Path, md_path: pathlib.Path) -> dict[str, Any]:
    expected = run_audit()
    actual = json.loads(json_path.read_text(encoding="utf-8"))
    if actual != expected:
        raise ValueError("JSON does not match a fresh X233 audit")
    expected_md = _render_markdown(expected) + "\n"
    if md_path.read_text(encoding="utf-8") != expected_md:
        raise ValueError("Markdown does not match the fresh X233 audit")
    return expected


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true", help="write evidence JSON and Markdown")
    mode.add_argument("--check", action="store_true", help="validate committed evidence")
    args = parser.parse_args(argv)
    if args.write:
        result = run_audit()
        OUT_JSON.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        OUT_MD.write_text(_render_markdown(result) + "\n", encoding="utf-8")
    else:
        result = validate_files(OUT_JSON, OUT_MD)
    print(json.dumps({"ok": True, "summary": result["summary"]}, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
