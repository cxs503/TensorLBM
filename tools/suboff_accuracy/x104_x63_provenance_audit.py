"""X104: independent provenance and semantic audit of the X63 anchor audit.

The tool recomputes the six frozen bare-hull anchors with Decimal arithmetic,
binds the preserved X10 preregistration to its original content hash, and runs a
predeclared mutation campaign against X63's regenerate-plus-check path.  It does
not execute a flow solver or claim physical CFD validation.
"""

from __future__ import annotations

import argparse
import copy
import datetime as _dt
import hashlib
import importlib.util
import json
import math
import re
import shutil
import sys
import tempfile
from decimal import Decimal, localcontext
from pathlib import Path
from typing import Any, Callable

SCHEMA = "suboff-x104-x63-provenance-audit/v1"
CASE_REL = Path("benchmarks/LBM-SUBOFF-BENCH/case.json")
RESULTS_REL = Path("benchmarks/LBM-SUBOFF-BENCH/results.json")
SNAPSHOT_REL = Path("docs/suboff_accuracy/X63_x10_prereg_snapshot.json")
X63_EVIDENCE_REL = Path("docs/suboff_accuracy/X63_intermediate_anchor_audit.json")
X63_TOOL_REL = Path("tools/suboff_accuracy/x63_intermediate_anchor_audit.py")
EXPECTED_SPEEDS = ("5.92", "10.00", "11.84", "13.92", "16.00", "17.99")
REPRO_TOL = Decimal("1e-12")
EXPECTED_SOURCE_SHA256 = "0c5779d2bd1553fa474ecf44bd6146d4d12ee246c3b32cd54427541f6eab7f0c"
EXPECTED_PREREG_CANONICAL_SHA256 = "054c7a1bbde19077820044699bd52064e5e4ace668b04bdc09f9008f5ff98e53"
EXPECTED_SNAPSHOT_CREATED_AT = "2026-12-29T18:37:13.996417+00:00"
EXPECTED_SNAPSHOT_NOTE = (
    "Sanitized snapshot of the shared X10 preregistration; no runtime paths or site metadata."
)
EXPECTED_HASHES = {
    CASE_REL.as_posix(): "2ce4473a47e6df99020ab32c343fb1174de71eaa2327c6b724eaee4ef3579414",
    RESULTS_REL.as_posix(): "253c14cd1d7ede9be644ca32c2eb39d5cbdbb2bda597fd1585db3ae29b4c96bd",
    SNAPSHOT_REL.as_posix(): "b5859e29c395cb6d677c10ec10df4254462ac839b5b8d3391767a6a706f8691c",
    X63_EVIDENCE_REL.as_posix(): "1325a7ffb87573253d9f8261b65f1ee384de685f8edfbb0fed9a3a40b9cf5b13",
    X63_TOOL_REL.as_posix(): "272a9a8f795b5717441b75a9bd31beda745851bf53c420a527463f5bdc5651e7",
}


class AuditError(ValueError):
    """Raised when evidence is missing, malformed, or outside the frozen scope."""


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def _canonical_hash(value: Any) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return _sha256_bytes(payload)


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise AuditError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _reject_nonfinite(token: str) -> None:
    raise AuditError(f"non-finite JSON number: {token}")


def load_json_strict(path: Path) -> Any:
    """Load JSON while rejecting duplicate keys and non-finite numbers."""

    try:
        with path.open(encoding="utf-8") as handle:
            return json.load(
                handle,
                object_pairs_hook=_reject_duplicate_keys,
                parse_constant=_reject_nonfinite,
            )
    except FileNotFoundError as exc:
        raise AuditError(f"missing evidence file: {path.as_posix()}") from exc
    except json.JSONDecodeError as exc:
        raise AuditError(f"invalid JSON in {path.as_posix()}: {exc.msg}") from exc


def _parse_time(value: Any, name: str) -> _dt.datetime:
    if not isinstance(value, str):
        raise AuditError(f"{name} must be an ISO timestamp string")
    try:
        parsed = _dt.datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise AuditError(f"{name} is not a valid ISO timestamp") from exc
    if parsed.tzinfo is None:
        raise AuditError(f"{name} must include a timezone")
    return parsed


def _decimal(value: Any, name: str) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise AuditError(f"{name} must be numeric")
    if isinstance(value, float) and not math.isfinite(value):
        raise AuditError(f"{name} must be finite")
    result = Decimal(str(value))
    if not result.is_finite():
        raise AuditError(f"{name} must be finite")
    return result


def _positive_decimal(value: Any, name: str) -> Decimal:
    result = _decimal(value, name)
    if result <= 0:
        raise AuditError(f"{name} must be positive")
    return result


def _relative_error(actual: Decimal, reference: Decimal) -> Decimal:
    if reference == 0:
        return Decimal(0) if actual == 0 else Decimal("Infinity")
    return abs(actual - reference) / abs(reference)


def _dec_text(value: Decimal) -> str:
    return format(value, ".30g")


def snapshot_problems(snapshot: Any) -> list[str]:
    """Return all strict snapshot-contract violations."""

    problems: list[str] = []
    if not isinstance(snapshot, dict):
        return ["snapshot root is not an object"]
    expected_keys = {"schema", "source_lane", "source_sha256", "snapshot_created_at", "prereg", "note"}
    if set(snapshot) != expected_keys:
        problems.append(f"snapshot keys differ: {sorted(set(snapshot) ^ expected_keys)}")
    if snapshot.get("schema") != "suboff-x63-x10-prereg-snapshot/v1":
        problems.append("snapshot schema mismatch")
    if snapshot.get("source_lane") != "X10":
        problems.append("snapshot source_lane mismatch")
    if snapshot.get("source_sha256") != EXPECTED_SOURCE_SHA256:
        problems.append("original prereg source hash mismatch")
    if snapshot.get("snapshot_created_at") != EXPECTED_SNAPSHOT_CREATED_AT:
        problems.append("snapshot creation timestamp mismatch")
    if snapshot.get("note") != EXPECTED_SNAPSHOT_NOTE:
        problems.append("snapshot note mismatch")
    prereg = snapshot.get("prereg")
    if not isinstance(prereg, dict):
        problems.append("prereg is not an object")
        return problems
    if _canonical_hash(prereg) != EXPECTED_PREREG_CANONICAL_SHA256:
        problems.append("prereg semantic content hash mismatch")
    try:
        created = _parse_time(prereg.get("created_at"), "prereg.created_at")
        snapped = _parse_time(snapshot.get("snapshot_created_at"), "snapshot.snapshot_created_at")
        if created > snapped:
            problems.append("prereg creation is after snapshot creation")
    except AuditError as exc:
        problems.append(str(exc))
    return problems


def _validate_bare_hull(case: dict[str, Any], results: dict[str, Any]) -> None:
    for label, source in (("case", case), ("results", results)):
        hull = source.get("hull_configuration")
        if not isinstance(hull, dict):
            raise AuditError(f"{label}.hull_configuration is not an object")
        if hull.get("code") != "S0" or hull.get("name") != "bare hull":
            raise AuditError(f"{label} is not the S0 bare hull")
        if hull.get("solver_hull_type") != "BARE_HULL":
            raise AuditError(f"{label} does not declare BARE_HULL")
        text = hull.get("experimental_configuration")
        if not isinstance(text, str) or not text.startswith("AFF-1 / configuration 1"):
            raise AuditError(f"{label} is not labelled AFF-1 configuration 1")


def _points(results: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    try:
        paths = results["reference_recomputation"]["paths"]
        p1 = paths["P1"]["points"]
        p2 = paths["P2"]["points"]
    except KeyError as exc:
        raise AuditError(f"missing reference path: {exc.args[0]}") from exc
    if not isinstance(p1, dict) or not isinstance(p2, dict):
        raise AuditError("P1 and P2 points must be objects")
    if set(p1) != set(EXPECTED_SPEEDS) or set(p2) != set(EXPECTED_SPEEDS):
        raise AuditError("P1 and P2 must contain exactly the six frozen speeds")
    return p1, p2


def independent_recomputation(root: Path) -> dict[str, Any]:
    """Recompute all anchor arithmetic using 60-digit Decimal operations."""

    case = load_json_strict(root / CASE_REL)
    results = load_json_strict(root / RESULTS_REL)
    if not isinstance(case, dict) or not isinstance(results, dict):
        raise AuditError("case and results roots must be objects")
    _validate_bare_hull(case, results)
    conventions = results.get("conventions")
    if not isinstance(conventions, dict):
        raise AuditError("results.conventions is missing")
    rho = _positive_decimal(conventions.get("rho_kg_m3"), "rho_kg_m3")
    nu = _positive_decimal(conventions.get("nu_m2_s"), "nu_m2_s")
    kn_to_ms = _positive_decimal(conventions.get("kn_to_ms"), "kn_to_ms")
    wsa = _positive_decimal(conventions.get("WSA_m2"), "WSA_m2")
    length = _positive_decimal(conventions.get("L_max_m"), "L_max_m")
    p1, p2 = _points(results)

    rows: list[dict[str, Any]] = []
    with localcontext() as context:
        context.prec = 60
        for speed in EXPECTED_SPEEDS:
            stored = p1[speed]
            alternate = p2[speed]
            if not isinstance(stored, dict) or not isinstance(alternate, dict):
                raise AuditError(f"point {speed} must be an object")
            for field in ("V_ms", "RT_N", "Re", "CT"):
                if field not in stored or field not in alternate:
                    raise AuditError(f"point {speed} is missing {field}")
            stored_v = _positive_decimal(stored["V_ms"], f"{speed}.V_ms")
            stored_rt = _positive_decimal(stored["RT_N"], f"{speed}.RT_N")
            stored_re = _positive_decimal(stored["Re"], f"{speed}.Re")
            stored_ct = _positive_decimal(stored["CT"], f"{speed}.CT")
            alt_v = _positive_decimal(alternate["V_ms"], f"{speed}.P2.V_ms")
            alt_rt = _positive_decimal(alternate["RT_N"], f"{speed}.P2.RT_N")
            alt_re = _positive_decimal(alternate["Re"], f"{speed}.P2.Re")
            alt_ct = _positive_decimal(alternate["CT"], f"{speed}.P2.CT")
            speed_dec = Decimal(speed)
            computed_v = speed_dec * kn_to_ms
            computed_re = computed_v * length / nu
            computed_ct = stored_rt / (Decimal("0.5") * rho * computed_v * computed_v * wsa)
            cf = Decimal("0.075") / ((computed_re.log10() - Decimal(2)) ** 2)
            ct_ittc = Decimal("1.075") * cf
            errors = {
                "V_ms": _relative_error(computed_v, stored_v),
                "Re": _relative_error(computed_re, stored_re),
                "CT": _relative_error(computed_ct, stored_ct),
            }
            p1_p2 = {
                "V_ms": _relative_error(stored_v, alt_v),
                "RT_N": _relative_error(stored_rt, alt_rt),
                "Re": _relative_error(stored_re, alt_re),
                "CT": _relative_error(stored_ct, alt_ct),
            }
            share = Decimal(100) * (stored_ct - cf) / stored_ct
            excess = Decimal(100) * (stored_ct - cf) / cf
            vs_ittc = Decimal(100) * (stored_ct - ct_ittc) / ct_ittc
            rows.append(
                {
                    "speed_kn": speed,
                    "stored": {
                        "V_ms": _dec_text(stored_v),
                        "RT_N": _dec_text(stored_rt),
                        "Re": _dec_text(stored_re),
                        "CT": _dec_text(stored_ct),
                    },
                    "recomputed": {
                        "V_ms": _dec_text(computed_v),
                        "Re": _dec_text(computed_re),
                        "CT": _dec_text(computed_ct),
                    },
                    "reproduction_rel_error": {key: _dec_text(value) for key, value in errors.items()},
                    "p1_p2_rel_error": {key: _dec_text(value) for key, value in p1_p2.items()},
                    "ITTC1957_CF": _dec_text(cf),
                    "ITTC1957_CT_1p075": _dec_text(ct_ittc),
                    "CT_minus_CF_pct_of_CT": _dec_text(share),
                    "CT_minus_CF_pct_of_CF": _dec_text(excess),
                    "CT_vs_ITTC_CT_pct": _dec_text(vs_ittc),
                    "reproduced": max(errors.values()) <= REPRO_TOL,
                }
            )
    return {
        "precision_digits": 60,
        "ct_normalization": "C_T = R_T / (0.5 rho V^2 S_wetted), WSA from results.conventions",
        "rows": rows,
        "all_reproduced": all(row["reproduced"] for row in rows),
        "max_reproduction_rel_error": _dec_text(
            max(Decimal(value) for row in rows for value in row["reproduction_rel_error"].values())
        ),
        "max_p1_p2_rel_error": _dec_text(
            max(Decimal(value) for row in rows for value in row["p1_p2_rel_error"].values())
        ),
    }


def _parse_re_estimates(prereg: dict[str, Any]) -> dict[str, float]:
    text = prereg.get("predicted_magnitude")
    if not isinstance(text, str):
        raise AuditError("predicted_magnitude must be text")
    patterns = {
        "5.92": r"5\.92\s*节\s*,\s*Re\s*~?\s*([0-9]+(?:\.[0-9]+)?)\s*[eE]\s*([0-9]+)",
        "17.99": r"17\.99\s*节\s*,\s*Re\s*~?\s*([0-9]+(?:\.[0-9]+)?)\s*[eE]\s*([0-9]+)",
    }
    estimates: dict[str, float] = {}
    for speed, pattern in patterns.items():
        match = re.search(pattern, text)
        if match is None:
            raise AuditError(f"cannot parse Re estimate for {speed}")
        estimates[speed] = float(match.group(1)) * 10.0 ** int(match.group(2))
    return estimates


def adjudicate_predictions(recomputation: dict[str, Any], snapshot: dict[str, Any]) -> dict[str, Any]:
    rows = recomputation["rows"]
    shares = [float(Decimal(row["CT_minus_CF_pct_of_CT"])) for row in rows]
    estimates = _parse_re_estimates(snapshot["prereg"])
    re_errors = {
        speed: 100.0 * abs(estimates[speed] - float(Decimal(rows[index]["stored"]["Re"])))
        / float(Decimal(rows[index]["stored"]["Re"]))
        for speed, index in (("5.92", 0), ("17.99", 5))
    }
    decreasing = all(later <= earlier + 1.0e-12 for earlier, later in zip(shares, shares[1:]))
    increasing = all(later + 1.0e-12 >= earlier for earlier, later in zip(shares, shares[1:]))
    statuses = {
        "X10-P1": all(Decimal(row["stored"]["CT"]) > Decimal(row["ITTC1957_CF"]) for row in rows),
        "X10-P2": decreasing,
        "X10-P3": 5.0 <= shares[0] <= 8.0,
        "X10-P4": 2.0 <= shares[-1] <= 4.0,
        "X10-P5": re_errors["5.92"] <= 10.0,
        "X10-P6": re_errors["17.99"] <= 10.0,
    }
    return {
        "statuses": {key: "PASS" if value else "FAIL" for key, value in statuses.items()},
        "pass_count": sum(statuses.values()),
        "fail_count": len(statuses) - sum(statuses.values()),
        "pressure_share_pct": shares,
        "pressure_share_monotonic_decreasing": decreasing,
        "pressure_share_monotonic_increasing": increasing,
        "x10_re_estimates": estimates,
        "x10_re_estimate_abs_rel_error_pct": re_errors,
    }


def _load_x63_module(root: Path) -> Any:
    path = root / X63_TOOL_REL
    spec = importlib.util.spec_from_file_location("_x104_x63_target", path)
    if spec is None or spec.loader is None:
        raise AuditError("cannot import X63 tool")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _mut_hypothesis(obj: dict[str, Any]) -> None:
    obj["prereg"]["hypothesis"] = "post-hoc opposite hypothesis"


def _mut_predicted_sign(obj: dict[str, Any]) -> None:
    obj["prereg"]["predicted_sign"] = "post-hoc opposite sign"


def _mut_distinguishing(obj: dict[str, Any]) -> None:
    obj["prereg"]["distinguishing_experiment"] = "post-hoc different experiment"


def _mut_falsification(obj: dict[str, Any]) -> None:
    obj["prereg"]["falsification_condition"] = "post-hoc different falsification condition"


def _mut_planned_runs(obj: dict[str, Any]) -> None:
    obj["prereg"]["planned_runs"] = "post-hoc different runs"


def _mut_prereg_created(obj: dict[str, Any]) -> None:
    obj["prereg"]["created_at"] = "2099-01-01T00:00:00Z"


def _mut_update_note(obj: dict[str, Any]) -> None:
    obj["prereg"]["updates"][0]["note"] = "post-hoc update note"


def _mut_append_update(obj: dict[str, Any]) -> None:
    obj["prereg"]["updates"].append({"ts": "2099-01-01T00:00:00Z", "note": "post-hoc update"})


def _mut_source_hash(obj: dict[str, Any]) -> None:
    obj["source_sha256"] = "0" * 64


def _mut_snapshot_schema(obj: dict[str, Any]) -> None:
    obj["schema"] = "tampered-schema"


def _mut_snapshot_created(obj: dict[str, Any]) -> None:
    obj["snapshot_created_at"] = "2099-01-01T00:00:00+00:00"


def _mut_snapshot_note(obj: dict[str, Any]) -> None:
    obj["note"] = "post-hoc note"


def _mut_remove_source_hash(obj: dict[str, Any]) -> None:
    obj.pop("source_sha256")


def _mut_remove_prereg_created(obj: dict[str, Any]) -> None:
    obj["prereg"].pop("created_at")


def _mut_extra_prereg(obj: dict[str, Any]) -> None:
    obj["prereg"]["extra"] = "post-hoc extra field"


def _mut_prereg_lane(obj: dict[str, Any]) -> None:
    obj["prereg"]["lane"] = "X99"


def _mut_remove_prereg_lane(obj: dict[str, Any]) -> None:
    obj["prereg"].pop("lane")


def _mut_magnitude_prefix(obj: dict[str, Any]) -> None:
    obj["prereg"]["predicted_magnitude"] = "POST-HOC " + obj["prereg"]["predicted_magnitude"]


def _mut_extra_snapshot(obj: dict[str, Any]) -> None:
    obj["extra"] = "post-hoc extra field"


def _mut_updates_type(obj: dict[str, Any]) -> None:
    obj["prereg"]["updates"] = "post-hoc wrong type"


def _mut_nonfinite_extra(obj: dict[str, Any]) -> None:
    obj["prereg"]["extra"] = float("nan")


Mutation = tuple[str, str, Callable[[dict[str, Any]], None]]
MUTATIONS: list[Mutation] = [
    ("M01", "prereg.hypothesis", _mut_hypothesis),
    ("M02", "prereg.predicted_sign", _mut_predicted_sign),
    ("M03", "prereg.distinguishing_experiment", _mut_distinguishing),
    ("M04", "prereg.falsification_condition", _mut_falsification),
    ("M05", "prereg.planned_runs", _mut_planned_runs),
    ("M06", "prereg.created_at", _mut_prereg_created),
    ("M07", "prereg.updates[0].note", _mut_update_note),
    ("M08", "prereg.updates append", _mut_append_update),
    ("M09", "snapshot.source_sha256", _mut_source_hash),
    ("M10", "snapshot.schema", _mut_snapshot_schema),
    ("M11", "snapshot.snapshot_created_at", _mut_snapshot_created),
    ("M12", "snapshot.note", _mut_snapshot_note),
    ("M13", "snapshot.source_sha256 removed", _mut_remove_source_hash),
    ("M14", "prereg.created_at removed", _mut_remove_prereg_created),
    ("M15", "prereg extra field", _mut_extra_prereg),
    ("M16", "prereg.lane", _mut_prereg_lane),
    ("M17", "prereg.lane removed", _mut_remove_prereg_lane),
    ("M18", "prereg.predicted_magnitude prefix", _mut_magnitude_prefix),
    ("M19", "snapshot extra field", _mut_extra_snapshot),
    ("M20", "prereg.updates wrong type", _mut_updates_type),
    ("M21", "prereg non-finite extra field", _mut_nonfinite_extra),
]


def _duplicate_hypothesis_raw(raw: str) -> str:
    obj = json.loads(raw)
    original = json.dumps(obj["prereg"]["hypothesis"], ensure_ascii=False)
    needle = f'"hypothesis": {original}'
    replacement = f'"hypothesis": {original},\n  "hypothesis": "post-hoc duplicate key"'
    if needle not in raw:
        raise AuditError("cannot construct duplicate-key mutation")
    return raw.replace(needle, replacement, 1)


def _copy_sources(root: Path, destination: Path) -> None:
    for rel in (CASE_REL, RESULTS_REL):
        target = destination / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(root / rel, target)


def _run_x63_on_snapshot(root: Path, x63: Any, raw: str) -> tuple[bool, list[str]]:
    with tempfile.TemporaryDirectory(prefix="x104_mutation_") as directory:
        temp_root = Path(directory)
        _copy_sources(root, temp_root)
        snapshot_path = temp_root / SNAPSHOT_REL
        snapshot_path.parent.mkdir(parents=True, exist_ok=True)
        snapshot_path.write_text(raw, encoding="utf-8")
        try:
            audit = x63.build_audit(temp_root)
            problems = x63.check_evidence(audit, temp_root)
            return not problems, problems
        except Exception as exc:  # A crash is a rejection, never a pass.
            return False, [f"{type(exc).__name__}: {exc}"]


def _strict_snapshot_check(raw: str) -> tuple[bool, list[str]]:
    with tempfile.TemporaryDirectory(prefix="x104_strict_") as directory:
        path = Path(directory) / "snapshot.json"
        path.write_text(raw, encoding="utf-8")
        try:
            snapshot = load_json_strict(path)
            problems = snapshot_problems(snapshot)
            return not problems, problems
        except AuditError as exc:
            return False, [str(exc)]


def mutation_campaign(root: Path, x63: Any, legal_raw: str) -> dict[str, Any]:
    legal_x63, legal_x63_problems = _run_x63_on_snapshot(root, x63, legal_raw)
    legal_strict, legal_strict_problems = _strict_snapshot_check(legal_raw)
    records: list[dict[str, Any]] = []
    for mutation_id, target, mutate in MUTATIONS:
        snapshot = json.loads(legal_raw)
        mutate(snapshot)
        raw = json.dumps(snapshot, ensure_ascii=False, indent=2, allow_nan=True) + "\n"
        x63_accepted, x63_problems = _run_x63_on_snapshot(root, x63, raw)
        strict_accepted, strict_problems = _strict_snapshot_check(raw)
        strict_rejected = not strict_accepted
        records.append(
            {
                "id": mutation_id,
                "target": target,
                "x63_accepted_after_regeneration": x63_accepted,
                "x63_problems": x63_problems,
                "x104_rejected": strict_rejected,
                "x104_problems": strict_problems,
            }
        )
    duplicate_raw = _duplicate_hypothesis_raw(legal_raw)
    x63_accepted, x63_problems = _run_x63_on_snapshot(root, x63, duplicate_raw)
    strict_accepted, strict_problems = _strict_snapshot_check(duplicate_raw)
    strict_rejected = not strict_accepted
    records.append(
        {
            "id": "M22",
            "target": "duplicate prereg.hypothesis JSON key",
            "x63_accepted_after_regeneration": x63_accepted,
            "x63_problems": x63_problems,
            "x104_rejected": strict_rejected,
            "x104_problems": strict_problems,
        }
    )
    return {
        "legal_control": {
            "x63_accepted": legal_x63,
            "x63_problems": legal_x63_problems,
            "x104_rejected": not legal_strict,
            "x104_problems": legal_strict_problems,
        },
        "records": records,
        "mutation_count": len(records),
        "x63_accepted_count": sum(row["x63_accepted_after_regeneration"] for row in records),
        "x104_rejected_count": sum(row["x104_rejected"] for row in records),
    }


def validate_x63_evidence(audit: Any, root: Path, x63: Any) -> list[str]:
    """Validate X63 evidence with strict timestamp and provenance checks."""

    if not isinstance(audit, dict):
        return ["X63 evidence root is not an object"]
    problems: list[str] = []
    if audit.get("schema") != "suboff-x63-intermediate-anchor-audit/v1":
        problems.append("X63 evidence schema mismatch")
    try:
        _parse_time(audit.get("generated_at"), "X63 generated_at")
    except AuditError as exc:
        problems.append(str(exc))
    snapshot_path = root / SNAPSHOT_REL
    try:
        snapshot = load_json_strict(snapshot_path)
        problems.extend(f"snapshot: {item}" for item in snapshot_problems(snapshot))
    except AuditError as exc:
        problems.append(str(exc))
    try:
        rebuilt = x63.build_audit(root)
        left = {key: value for key, value in audit.items() if key != "generated_at"}
        right = {key: value for key, value in rebuilt.items() if key != "generated_at"}
        if left != right:
            problems.append("X63 evidence differs from rebuilt audit")
    except Exception as exc:
        problems.append(f"X63 rebuild failed: {type(exc).__name__}: {exc}")
    return problems


def evidence_mutation_controls(root: Path, x63: Any) -> dict[str, Any]:
    legal = load_json_strict(root / X63_EVIDENCE_REL)
    mutations: list[tuple[str, Callable[[dict[str, Any]], None]]] = [
        ("E01_summary_count", lambda obj: obj["summary"].__setitem__("x10_prediction_fail_count", 0)),
        ("E02_prediction_status", lambda obj: obj["predictions"][0].__setitem__("status", "FAIL")),
        ("E03_row_ct", lambda obj: obj["rows"][0]["stored"].__setitem__("CT", 0.004)),
        ("E04_source_hash", lambda obj: obj["sources"]["results"].__setitem__("sha256", "0" * 64)),
        ("E05_generated_at_invalid", lambda obj: obj.__setitem__("generated_at", "not-a-time")),
        ("E06_extra_field", lambda obj: obj.__setitem__("extra", "post-hoc")),
        ("E07_remove_scope", lambda obj: obj.pop("scope")),
        ("E08_schema", lambda obj: obj.__setitem__("schema", "tampered")),
    ]
    records: list[dict[str, Any]] = []
    for mutation_id, mutate in mutations:
        tampered = copy.deepcopy(legal)
        mutate(tampered)
        x63_problems = x63.check_evidence(tampered, root)
        strict_problems = validate_x63_evidence(tampered, root, x63)
        records.append(
            {
                "id": mutation_id,
                "x63_rejected": bool(x63_problems),
                "x63_problems": x63_problems,
                "x104_rejected": bool(strict_problems),
                "x104_problems": strict_problems,
            }
        )
    return {
        "records": records,
        "mutation_count": len(records),
        "x63_rejected_count": sum(row["x63_rejected"] for row in records),
        "x104_rejected_count": sum(row["x104_rejected"] for row in records),
    }


def _source_hashes(root: Path) -> dict[str, str]:
    hashes: dict[str, str] = {}
    for rel in EXPECTED_HASHES:
        try:
            hashes[rel] = _sha256_file(root / rel)
        except FileNotFoundError as exc:
            raise AuditError(f"missing evidence file: {rel}") from exc
    return hashes


def build_audit(root: Path) -> dict[str, Any]:
    root = Path(root)
    hashes = _source_hashes(root)
    hash_problems = [f"source hash mismatch: {rel}" for rel, expected in EXPECTED_HASHES.items() if hashes[rel] != expected]
    if hash_problems:
        raise AuditError("; ".join(hash_problems))
    snapshot = load_json_strict(root / SNAPSHOT_REL)
    problems = snapshot_problems(snapshot)
    if problems:
        raise AuditError("strict snapshot validation failed: " + "; ".join(problems))
    recomputation = independent_recomputation(root)
    predictions = adjudicate_predictions(recomputation, snapshot)
    x63 = _load_x63_module(root)
    x63_evidence = load_json_strict(root / X63_EVIDENCE_REL)
    x63_evidence_problems = validate_x63_evidence(x63_evidence, root, x63)
    if x63_evidence_problems:
        raise AuditError("X63 evidence validation failed: " + "; ".join(x63_evidence_problems))
    campaign = mutation_campaign(root, x63, (root / SNAPSHOT_REL).read_text(encoding="utf-8"))
    controls = evidence_mutation_controls(root, x63)
    findings = [
        {
            "severity": "HIGH",
            "id": "X104-F1",
            "statement": "X63 regenerate-plus-check accepts post-hoc changes to preregistration semantics.",
            "evidence": {
                "x63_accepted": campaign["x63_accepted_count"],
                "mutations": campaign["mutation_count"],
            },
        },
        {
            "severity": "HIGH",
            "id": "X104-F2",
            "statement": "X63 does not validate the original prereg source hash or snapshot schema/timestamps.",
            "evidence": {"mutations": ["M06", "M09", "M10", "M11", "M13", "M14"]},
        },
        {
            "severity": "MEDIUM",
            "id": "X104-F3",
            "statement": "X63 JSON loading accepts duplicate keys and non-finite values in unused fields.",
            "evidence": {"mutations": ["M21", "M22"]},
        },
        {
            "severity": "MEDIUM",
            "id": "X104-F4",
            "statement": "X63 evidence checking ignores generated_at, accepting an invalid timestamp.",
            "evidence": {"mutation": "E05_generated_at_invalid", "x63_rejected": False},
        },
        {
            "severity": "INFO",
            "id": "X104-F5",
            "statement": "Independent Decimal arithmetic reproduces all six anchors and the 2/6 PASS, 4/6 FAIL adjudication.",
            "evidence": {
                "all_reproduced": recomputation["all_reproduced"],
                "max_reproduction_rel_error": recomputation["max_reproduction_rel_error"],
                "pass_count": predictions["pass_count"],
                "fail_count": predictions["fail_count"],
            },
        },
    ]
    return {
        "schema": SCHEMA,
        "generated_at": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        "scope": {
            "configuration": "AFF-1 / S0 bare hull",
            "n_points": 6,
            "solver_steps": 0,
            "remote_jobs": 0,
            "ct_normalization": recomputation["ct_normalization"],
            "reviewed_x63_commit": "74b8c0d86",
        },
        "sources": {
            "sha256": hashes,
            "original_prereg_sha256": EXPECTED_SOURCE_SHA256,
            "prereg_canonical_sha256": EXPECTED_PREREG_CANONICAL_SHA256,
        },
        "snapshot_contract": {
            "status": "PASS",
            "source_lane": snapshot["source_lane"],
            "source_sha256": snapshot["source_sha256"],
            "snapshot_created_at": snapshot["snapshot_created_at"],
            "prereg_created_at": snapshot["prereg"]["created_at"],
        },
        "independent_recomputation": recomputation,
        "prediction_adjudication": predictions,
        "snapshot_mutation_campaign": campaign,
        "x63_evidence_mutation_controls": controls,
        "findings": findings,
        "independence_limitations": [
            "The audit is implemented and executed by the same agent that registered the task.",
            "No second model or external reviewer has reproduced the result.",
            "The original preregistration is represented by its preserved raw SHA256 and canonical semantic hash; the shared original is not read at check time.",
        ],
        "checks_not_run": [
            "Primary-source re-transcription of Table 14",
            "Any flow-solver run or stationarity analysis",
            "Independent external review",
        ],
        "overstated_claims": [
            "X63 self-consistency is not proof that the preserved preregistration is semantically unchanged.",
            "Decimal reproduction of stored anchors is not physical CFD validation.",
            "No <3% physical-accuracy claim is made.",
        ],
        "remediation": [
            "Pin the original preregistration hash and canonical semantic hash in X63 or its checker.",
            "Reject duplicate JSON keys and non-finite numbers at the X63 evidence boundary.",
            "Validate generated_at and all provenance timestamps instead of ignoring them.",
        ],
        "disposition": "request changes to X63 evidence contract; X63 arithmetic remains reproduced",
    }


def _comparison_payload(audit: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in audit.items() if key != "generated_at"}


def check_evidence(audit: dict[str, Any], root: Path) -> list[str]:
    try:
        rebuilt = build_audit(root)
    except (AuditError, OSError) as exc:
        return [f"rebuild failed: {exc}"]
    problems: list[str] = []
    try:
        _parse_time(audit.get("generated_at"), "generated_at")
    except AuditError as exc:
        problems.append(str(exc))
    left = _comparison_payload(audit)
    right = _comparison_payload(rebuilt)
    for key in sorted(set(left) | set(right)):
        if left.get(key) != right.get(key):
            problems.append(f"evidence drift in {key}")
    return problems


def render_md(audit: dict[str, Any]) -> str:
    recomputation = audit["independent_recomputation"]
    predictions = audit["prediction_adjudication"]
    campaign = audit["snapshot_mutation_campaign"]
    controls = audit["x63_evidence_mutation_controls"]
    lines = [
        "# X104 — independent provenance and semantic audit of X63",
        "",
        "## 1. Case and frozen criteria",
        "",
        "The reviewed object is X63's six-point AFF-1 / S0 bare-hull intermediate-anchor audit. "
        "The frozen reference remains the repository transcription; no solver is run and no physical CFD error is claimed.",
        "",
        "## 2. Method",
        "",
        "- Recompute `V`, `Re`, `C_T`, and ITTC-1957 `C_F` with 60-digit Decimal arithmetic.",
        "- Bind the preserved X10 preregistration to raw SHA256 "
        f"`{EXPECTED_SOURCE_SHA256}` and canonical semantic SHA256 `{EXPECTED_PREREG_CANONICAL_SHA256}`.",
        "- Apply predeclared single-defect snapshot mutations in isolated copies, regenerate X63 evidence, and compare X63 check with the X104 strict gate.",
        "- Probe X63 evidence mutations separately, including the ignored `generated_at` field.",
        "",
        "## 3. Independent anchor recomputation",
        "",
        "| speed (kn) | Re stored | C_T stored | C_F ITTC | pressure share (%) | max rel err |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for row in recomputation["rows"]:
        lines.append(
            "| {speed} | {re} | {ct} | {cf} | {share} | {err} |".format(
                speed=row["speed_kn"],
                re=row["stored"]["Re"],
                ct=row["stored"]["CT"],
                cf=row["ITTC1957_CF"],
                share=row["CT_minus_CF_pct_of_CT"],
                err=max(Decimal(value) for value in row["reproduction_rel_error"].values()),
            )
        )
    lines.extend(
        [
            "",
            f"All six reproduced: **{recomputation['all_reproduced']}**; maximum relative error "
            f"**{recomputation['max_reproduction_rel_error']}**; maximum P1/P2 difference "
            f"**{recomputation['max_p1_p2_rel_error']}**.",
            "",
            f"Prediction adjudication: **{predictions['pass_count']}/6 PASS, {predictions['fail_count']}/6 FAIL**; "
            f"statuses `{json.dumps(predictions['statuses'], sort_keys=True)}`.",
            "",
            "## 4. Mutation campaign",
            "",
            f"X63 accepted **{campaign['x63_accepted_count']}/{campaign['mutation_count']}** snapshot mutations after regeneration; "
            f"X104 rejected **{campaign['x104_rejected_count']}/{campaign['mutation_count']}**.",
            "",
            "| mutation | target | X63 accepted | X104 rejected |",
            "|---|---|---:|---:|",
        ]
    )
    for row in campaign["records"]:
        lines.append(
            f"| {row['id']} | {row['target']} | {row['x63_accepted_after_regeneration']} | {row['x104_rejected']} |"
        )
    lines.extend(
        [
            "",
            f"X63 evidence controls: X63 rejected **{controls['x63_rejected_count']}/{controls['mutation_count']}**; "
            f"X104 rejected **{controls['x104_rejected_count']}/{controls['mutation_count']}**.",
            "",
            "## 5. Findings and disposition",
            "",
        ]
    )
    for finding in audit["findings"]:
        lines.append(
            f"- **{finding['severity']} {finding['id']}** — {finding['statement']} "
            f"Evidence: `{json.dumps(finding['evidence'], ensure_ascii=False, sort_keys=True)}`."
        )
    lines.extend(["", f"Disposition: **{audit['disposition']}**.", "", "Remediation:"])
    lines.extend(f"- {item}" for item in audit["remediation"])
    lines.extend(["", "## 6. Limitations and error judgment", "", "Independence limitations:"])
    lines.extend(f"- {item}" for item in audit["independence_limitations"])
    lines.extend(["", "Checks not run:"])
    lines.extend(f"- {item}" for item in audit["checks_not_run"])
    lines.extend(
        [
            "",
            "Error judgment: the six stored anchors are algebraically reproduced within `1e-12`; "
            "this is not a CFD error against experiment. No `<3%` physical-accuracy claim is made.",
            "",
        ]
    )
    return "\n".join(lines)


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path("."))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--markdown", type=Path)
    parser.add_argument("--check", type=Path)
    args = parser.parse_args(argv)
    try:
        if args.check is not None:
            evidence = load_json_strict(args.check)
            if not isinstance(evidence, dict):
                raise AuditError("evidence root must be an object")
            problems = check_evidence(evidence, args.repo_root)
            print(json.dumps({"status": "PASS" if not problems else "FAIL", "problems": problems}, ensure_ascii=False))
            return 0 if not problems else 1
        audit = build_audit(args.repo_root)
        if args.output is not None:
            _write_text(args.output, json.dumps(audit, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
        if args.markdown is not None:
            _write_text(args.markdown, render_md(audit))
        campaign = audit["snapshot_mutation_campaign"]
        print(
            json.dumps(
                {
                    "status": "PASS",
                    "n_points": audit["scope"]["n_points"],
                    "max_reproduction_rel_error": audit["independent_recomputation"]["max_reproduction_rel_error"],
                    "x63_accepted_mutations": campaign["x63_accepted_count"],
                    "x104_rejected_mutations": campaign["x104_rejected_count"],
                },
                ensure_ascii=False,
            )
        )
        return 0
    except (AuditError, OSError) as exc:
        print(json.dumps({"status": "FAIL", "error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
