#!/usr/bin/env python3
"""X308 fail-closed reference-chain gate for the SUBOFF bare-hull artifacts.

The gate answers one question: *does every tracked artifact that reports a
resistance coefficient against an experimental reference use the reference
that belongs to its own hull configuration and its own declared anchor, and
are the reference-derived fields reproducible from the artifact itself?*

Clauses (all blocking unless stated):

``artifact_reference``
    A bare-hull artifact must not carry the fully appended hull (AFF-8)
    reference.  The band is the merged wall-model guard's band
    (``rel_tol = 1e-3`` around ``FULL_HULL_REFERENCE_CT``), read from the
    repository module, never hard-coded here.
``missing_reference``
    A consumer-scope artifact that declares a bare-hull anchor must carry
    ``result.ct_reference`` at all.
``anchor_provenance``
    For a bare-hull artifact the stored reference must equal the value
    derived from the in-repo tow-tank registry (configuration 1) at the
    artifact's own declared anchor speed, normalised with the artifact's own
    density and wetted-surface metadata (relative tolerance 1e-9).  This
    catches both the appended-hull contamination and a single anchor value
    applied to artifacts that declare different anchors.
``anchor_metadata``
    The artifact's declared anchor force and speed must match the registry
    point at that speed (relative tolerance 1e-9).
``hull_metadata``
    ``benchmark_meta.hull_type`` and ``configuration.hull_type`` must agree,
    and a ``hull_configuration`` of ``S0`` must be a bare hull.
``derived_field``
    ``result.reference_error_pct`` must be reproducible from
    ``result.Ct_cv`` and ``result.ct_reference`` with the runner's own
    formula ``|Ct - ref| / ref * 100`` (relative tolerance 1e-9).
``config_guard`` / ``config_guard_divergence``
    Every configuration dataclass that exposes ``ct_reference`` must reject a
    bare-hull configuration whose reference lies inside the appended-hull
    band, and all such classes must agree on a pre-declared probe table.
``uncovered`` / ``remediation_invalid`` / ``remediation_stale``
    Every blocking artifact violation must be covered by a remediation record
    (``docs/suboff_accuracy/X308_reference_chain_remediation.json``) whose
    proposed values pass the same clauses and whose recorded ``stored_*``
    fields still match the file on disk.

Scope policy: artifacts under ``benchmarks/`` are consumer scope and must be
remediated in place.  Artifacts under ``development/archived/`` (frozen
workspace snapshots) and ``docs/`` (evidence copies of earlier lanes) may
instead be declared superseded by a record entry that carries the corrected
values; such entries downgrade the violation to a non-blocking warning.

Usage::

    python3 tools/suboff_accuracy/x308_reference_chain_gate.py            # rc 0 clean / 1 violations
    python3 tools/suboff_accuracy/x308_reference_chain_gate.py --json out.json

Zero solver steps, zero remote jobs: this is a static corpus gate.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]

ARTIFACT_GLOBS = (
    "benchmarks/**/*.json",
    "development/archived/**/*.json",
    "docs/suboff_accuracy/**/*.json",
    "artifacts/**/*.json",
    "runs/**/*.json",
)

CONSUMER_PREFIX = "benchmarks/"
ARCHIVE_PREFIX = "development/archived/"
DOCS_PREFIX = "docs/"

REMEDIATION_REL = "docs/suboff_accuracy/X308_reference_chain_remediation.json"

# Pre-declared probe table for the configuration-guard clause.  The three
# in-band values must be rejected for a bare hull; the three out-of-band
# values must be accepted.  The band itself is read from the repository.
GUARD_PROBES = (0.003667, 0.0036670000001, 0.003668, 0.0036743, 0.0036633, 0.003142)

REL_TOL_DERIVED = 1e-9
REL_TOL_ANCHOR = 1e-9


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def _rel_diff(a: float, b: float) -> float:
    denom = max(abs(a), abs(b), 1e-300)
    return abs(a - b) / denom


def _finite(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def _scope(rel: str) -> str:
    if rel.startswith(CONSUMER_PREFIX):
        return "consumer"
    if rel.startswith(ARCHIVE_PREFIX):
        return "archive"
    if rel.startswith(DOCS_PREFIX):
        return "docs"
    return "other"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _violation(clause: str, rel: str, detail: dict[str, Any], *, blocking: bool = True) -> dict[str, Any]:
    return {
        "clause": clause,
        "path": rel,
        "scope": _scope(rel),
        "blocking": blocking,
        "detail": detail,
    }


# --------------------------------------------------------------------------
# repository-derived constants (never hard-coded)
# --------------------------------------------------------------------------
class RepoConstants:
    """Reference constants imported from the repository under test."""

    def __init__(self, root: Path) -> None:
        src = root / "src"
        if not (src / "tensorlbm" / "__init__.py").exists():
            raise RuntimeError(f"no package under {src}")
        sys.path.insert(0, str(src))
        import tensorlbm  # noqa: F401  (import side effect: registers the package)

        pkg_file = Path(tensorlbm.__file__)
        if not str(pkg_file).startswith(str(src)):
            raise RuntimeError("imported tensorlbm does not come from the repository under test")

        from tensorlbm.suboff_reference_data import get_tow_tank_resistance_points
        from tensorlbm.suboff_wallmodel_les_runner import (
            FULL_HULL_REFERENCE_CT,
            FULL_HULL_REFERENCE_REL_TOL,
            SuboffWallModelLesConfig,
        )
        from tensorlbm.suboff_amr_wallmodel_runner import SuboffAMRWallModelConfig

        self.full_hull_ct = float(FULL_HULL_REFERENCE_CT)
        self.full_hull_rel_tol = float(FULL_HULL_REFERENCE_REL_TOL)
        self.config_classes = {
            "SuboffWallModelLesConfig": SuboffWallModelLesConfig,
            "SuboffAMRWallModelConfig": SuboffAMRWallModelConfig,
        }
        self.registry: dict[str, tuple[float, float]] = {}
        for point in get_tow_tank_resistance_points("bare_hull"):
            self.registry[f"{float(point.speed_knots):.2f}"] = (
                float(point.resistance_n),
                float(point.speed_mps),
            )

    def in_appended_band(self, value: float) -> bool:
        return math.isclose(value, self.full_hull_ct, rel_tol=self.full_hull_rel_tol)


# --------------------------------------------------------------------------
# artifact clauses
# --------------------------------------------------------------------------
def _artifact_hull_type(blob: dict[str, Any]) -> tuple[str | None, str | None, str | None]:
    meta = blob.get("benchmark_meta") if isinstance(blob.get("benchmark_meta"), dict) else {}
    cfg = blob.get("configuration") if isinstance(blob.get("configuration"), dict) else {}
    return (
        meta.get("hull_type"),
        cfg.get("hull_type"),
        meta.get("hull_configuration"),
    )


def _expected_reference(blob: dict[str, Any], const: RepoConstants) -> tuple[float | None, list[dict[str, Any]]]:
    """Reference implied by the in-repo registry at the artifact's own anchor."""
    problems: list[dict[str, Any]] = []
    meta = blob.get("benchmark_meta") if isinstance(blob.get("benchmark_meta"), dict) else {}
    kn = meta.get("anchor_speed_kn")
    rt_meta = meta.get("anchor_RT_N")
    v_meta = meta.get("anchor_speed_mps")
    rho = meta.get("rho_kg_m3")
    wsa = meta.get("wsa_m2")
    for key, value in (
        ("anchor_speed_kn", kn),
        ("anchor_RT_N", rt_meta),
        ("anchor_speed_mps", v_meta),
        ("rho_kg_m3", rho),
        ("wsa_m2", wsa),
    ):
        if not _finite(value):
            problems.append({"kind": "anchor_metadata_missing", "field": key, "value": value})
    if problems:
        return None, problems
    key = f"{float(kn):.2f}"
    if key not in const.registry:
        problems.append({"kind": "anchor_not_in_registry", "anchor_speed_kn": float(kn)})
        return None, problems
    rt_reg, v_reg = const.registry[key]
    if _rel_diff(float(rt_meta), rt_reg) > REL_TOL_ANCHOR:
        problems.append(
            {
                "kind": "anchor_force_mismatch",
                "declared_RT_N": float(rt_meta),
                "registry_RT_N": rt_reg,
                "rel_diff": _rel_diff(float(rt_meta), rt_reg),
            }
        )
    if _rel_diff(float(v_meta), v_reg) > REL_TOL_ANCHOR:
        problems.append(
            {
                "kind": "anchor_speed_mismatch",
                "declared_V_ms": float(v_meta),
                "registry_V_ms": v_reg,
                "rel_diff": _rel_diff(float(v_meta), v_reg),
            }
        )
    expected = rt_reg / (0.5 * float(rho) * v_reg * v_reg * float(wsa))
    return expected, problems


def check_artifact(rel: str, blob: dict[str, Any], const: RepoConstants) -> list[dict[str, Any]]:
    """Run every artifact clause; returns the (possibly empty) violation list."""
    out: list[dict[str, Any]] = []
    result = blob.get("result")
    if not isinstance(result, dict):
        return out

    meta_hull, cfg_hull, hull_config = _artifact_hull_type(blob)
    hull_types = [h for h in (meta_hull, cfg_hull) if isinstance(h, str)]
    if len(hull_types) == 2 and hull_types[0].upper() != hull_types[1].upper():
        out.append(
            _violation(
                "hull_metadata",
                rel,
                {"kind": "hull_type_disagreement", "benchmark_meta": meta_hull, "configuration": cfg_hull},
            )
        )
    if isinstance(hull_config, str) and hull_config.upper() == "S0":
        for name, value in (("benchmark_meta", meta_hull), ("configuration", cfg_hull)):
            if isinstance(value, str) and value.upper() != "BARE_HULL":
                out.append(
                    _violation(
                        "hull_metadata",
                        rel,
                        {"kind": "s0_configuration_not_bare_hull", "field": name, "value": value},
                    )
                )

    is_bare = any(h.upper() == "BARE_HULL" for h in hull_types)
    stored = result.get("ct_reference")
    scope = _scope(rel)

    if "ct_reference" not in result:
        if is_bare and scope == "consumer":
            out.append(_violation("missing_reference", rel, {"kind": "ct_reference_absent"}))
        return out

    if stored is None or not _finite(stored):
        if is_bare and scope == "consumer":
            out.append(
                _violation(
                    "missing_reference",
                    rel,
                    {"kind": "ct_reference_absent_or_non_finite", "value": stored},
                )
            )
        return out
    stored = float(stored)

    if is_bare and const.in_appended_band(stored):
        out.append(
            _violation(
                "artifact_reference",
                rel,
                {
                    "kind": "bare_hull_carries_appended_hull_reference",
                    "stored_ct_reference": stored,
                    "appended_hull_reference": const.full_hull_ct,
                    "rel_tol": const.full_hull_rel_tol,
                },
            )
        )

    if is_bare:
        expected, problems = _expected_reference(blob, const)
        for problem in problems:
            out.append(_violation("anchor_metadata", rel, problem))
        if expected is not None and _rel_diff(stored, expected) > REL_TOL_ANCHOR:
            out.append(
                _violation(
                    "anchor_provenance",
                    rel,
                    {
                        "kind": "stored_reference_not_the_anchor_reference",
                        "stored_ct_reference": stored,
                        "expected_ct_reference": expected,
                        "rel_diff": _rel_diff(stored, expected),
                        "relative_offset_pct": (stored - expected) / expected * 100.0,
                    },
                )
            )

    err = result.get("reference_error_pct")
    numerator = result.get("Ct_cv")
    if err is None:
        if is_bare and scope == "consumer":
            out.append(_violation("derived_field", rel, {"kind": "derived_field_absent"}))
    else:
        if not _finite(err) or not _finite(numerator) or stored <= 0.0:
            out.append(
                _violation(
                    "derived_field",
                    rel,
                    {
                        "kind": "derived_field_unverifiable",
                        "reference_error_pct": err,
                        "Ct_cv": numerator,
                        "ct_reference": stored,
                    },
                )
            )
        else:
            recomputed = abs(float(numerator) - stored) / stored * 100.0
            if _rel_diff(float(err), recomputed) > REL_TOL_DERIVED:
                out.append(
                    _violation(
                        "derived_field",
                        rel,
                        {
                            "kind": "reference_error_pct_not_reproducible",
                            "stored": float(err),
                            "recomputed": recomputed,
                            "rel_diff": _rel_diff(float(err), recomputed),
                            "numerator_field": "result.Ct_cv",
                            "numerator": float(numerator),
                        },
                    )
                )
    return out


# --------------------------------------------------------------------------
# configuration-guard clause
# --------------------------------------------------------------------------
def _guard_probe(cls: Any, value: float) -> dict[str, Any]:
    try:
        cfg = cls(hull_type="BARE_HULL", mesh_source="suboff", ct_reference=value)
        cfg.validate()
    except ValueError as exc:
        message = str(exc)
        reference_rejection = "ct_reference" in message or "bare-hull" in message
        return {
            "value": value,
            "outcome": "rejected" if reference_rejection else "rejected_other",
            "message": message[:160],
        }
    except Exception as exc:  # pragma: no cover - defensive
        return {"value": value, "outcome": "error", "message": f"{type(exc).__name__}: {exc}"[:160]}
    return {"value": value, "outcome": "accepted", "message": ""}


def check_config_guards(const: RepoConstants) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    out: list[dict[str, Any]] = []
    table: dict[str, Any] = {}
    for name, cls in const.config_classes.items():
        rows = []
        for value in GUARD_PROBES:
            probe = _guard_probe(cls, float(value))
            probe["in_appended_band"] = const.in_appended_band(float(value))
            rows.append(probe)
        table[name] = rows
        for row in rows:
            expected = "rejected" if row["in_appended_band"] else "accepted"
            if row["outcome"] != expected:
                out.append(
                    _violation(
                        "config_guard",
                        f"src/tensorlbm/{name}",
                        {
                            "kind": "guard_probe_mismatch",
                            "class": name,
                            "probe": row["value"],
                            "expected": expected,
                            "observed": row["outcome"],
                            "message": row["message"],
                        },
                    )
                )
    names = list(table)
    if len(names) >= 2:
        for i, value in enumerate(GUARD_PROBES):
            outcomes = {name: table[name][i]["outcome"] for name in names}
            if len(set(outcomes.values())) > 1:
                out.append(
                    _violation(
                        "config_guard_divergence",
                        "src/tensorlbm",
                        {"kind": "classes_disagree", "probe": float(value), "outcomes": outcomes},
                    )
                )
    return out, table


# --------------------------------------------------------------------------
# remediation record
# --------------------------------------------------------------------------
def _load_record(root: Path) -> tuple[dict[str, Any] | None, str | None]:
    path = root / REMEDIATION_REL
    if not path.exists():
        return None, f"{REMEDIATION_REL} absent"
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:  # pragma: no cover - defensive
        return None, f"{REMEDIATION_REL} unreadable: {type(exc).__name__}"
    if not isinstance(record, dict) or not isinstance(record.get("artifacts"), list):
        return None, f"{REMEDIATION_REL} malformed"
    return record, None


def _record_index(record: dict[str, Any] | None) -> dict[str, dict[str, Any]]:
    if not record:
        return {}
    return {
        str(entry.get("path")): entry
        for entry in record.get("artifacts", [])
        if isinstance(entry, dict) and isinstance(entry.get("path"), str)
    }


def _verify_entry(
    rel: str,
    blob: dict[str, Any],
    entry: dict[str, Any],
    const: RepoConstants,
    sha256: str,
) -> list[dict[str, Any]]:
    """The proposed values must pass the artifact clauses and describe the file.

    A record entry is either *pending* (the file still carries the stored
    values) or *applied* (the file already carries the corrected values).  The
    state is detected from the file, so a record cannot silently go stale.
    """
    out: list[dict[str, Any]] = []
    result = blob.get("result") if isinstance(blob.get("result"), dict) else {}
    on_disk_ref = result.get("ct_reference")
    on_disk_err = result.get("reference_error_pct")
    corrected_ref = entry.get("corrected_ct_reference")
    corrected_err = entry.get("corrected_reference_error_pct")
    if not _finite(corrected_ref):
        out.append(_violation("remediation_invalid", rel, {"kind": "corrected_ct_reference_invalid"}))
        return out
    corrected_ref = float(corrected_ref)

    applied = _finite(on_disk_ref) and _rel_diff(float(on_disk_ref), corrected_ref) <= REL_TOL_DERIVED
    if applied:
        if _finite(on_disk_err) and _finite(corrected_err):
            if _rel_diff(float(on_disk_err), float(corrected_err)) > REL_TOL_DERIVED:
                out.append(
                    _violation(
                        "remediation_invalid",
                        rel,
                        {
                            "kind": "applied_file_error_differs_from_record",
                            "on_disk": float(on_disk_err),
                            "recorded": float(corrected_err),
                        },
                    )
                )
        elif on_disk_err is not None or corrected_err is not None:
            out.append(
                _violation(
                    "remediation_invalid",
                    rel,
                    {"kind": "applied_file_error_missing", "on_disk": on_disk_err, "recorded": corrected_err},
                )
            )
    else:
        for key, on_disk in (
            ("stored_ct_reference", on_disk_ref),
            ("stored_reference_error_pct", on_disk_err),
        ):
            recorded = entry.get(key)
            if (
                not _finite(recorded)
                or not _finite(on_disk)
                or _rel_diff(float(recorded), float(on_disk)) > REL_TOL_DERIVED
            ):
                out.append(
                    _violation(
                        "remediation_stale",
                        rel,
                        {
                            "kind": "record_does_not_match_file",
                            "field": key,
                            "recorded": recorded,
                            "on_disk": on_disk,
                        },
                    )
                )
        recorded_sha = entry.get("sha256")
        if isinstance(recorded_sha, str) and recorded_sha and recorded_sha != sha256:
            out.append(
                _violation(
                    "remediation_stale",
                    rel,
                    {"kind": "sha256_mismatch", "recorded": recorded_sha, "on_disk": sha256},
                )
            )

    if const.in_appended_band(corrected_ref):
        out.append(
            _violation(
                "remediation_invalid",
                rel,
                {"kind": "corrected_reference_still_appended_hull", "value": corrected_ref},
            )
        )
    expected, problems = _expected_reference(blob, const)
    for problem in problems:
        out.append(_violation("remediation_invalid", rel, {"kind": "anchor_metadata", **problem}))
    if expected is not None and _rel_diff(corrected_ref, expected) > REL_TOL_ANCHOR:
        out.append(
            _violation(
                "remediation_invalid",
                rel,
                {
                    "kind": "corrected_reference_not_the_anchor_reference",
                    "corrected": corrected_ref,
                    "expected": expected,
                    "rel_diff": _rel_diff(corrected_ref, expected),
                },
            )
        )
    numerator = result.get("Ct_cv")
    if _finite(numerator) and corrected_ref > 0.0:
        recomputed = abs(float(numerator) - corrected_ref) / corrected_ref * 100.0
        if not _finite(corrected_err) or _rel_diff(float(corrected_err), recomputed) > REL_TOL_DERIVED:
            out.append(
                _violation(
                    "remediation_invalid",
                    rel,
                    {
                        "kind": "corrected_error_not_reproducible",
                        "recorded": corrected_err,
                        "recomputed": recomputed,
                    },
                )
            )
    return out


# --------------------------------------------------------------------------
# driver
# --------------------------------------------------------------------------
def scan(root: Path) -> dict[str, Any]:
    const = RepoConstants(root)
    record, record_error = _load_record(root)
    index = _record_index(record)

    artifacts: list[dict[str, Any]] = []
    violations: list[dict[str, Any]] = []
    seen: set[str] = set()
    for pattern in ARTIFACT_GLOBS:
        for path in sorted(root.glob(pattern)):
            if not path.is_file():
                continue
            rel = path.relative_to(root).as_posix()
            if rel in seen:
                continue
            seen.add(rel)
            try:
                blob = json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                continue
            if not isinstance(blob, dict):
                continue
            result_block = blob.get("result")
            has_reference = isinstance(result_block, dict) and "ct_reference" in result_block
            looks_like_artifact = isinstance(result_block, dict) and (
                isinstance(blob.get("benchmark_meta"), dict) or isinstance(blob.get("configuration"), dict)
            )
            if not looks_like_artifact:
                continue
            found = check_artifact(rel, blob, const)
            if not found and not has_reference:
                continue
            sha = _sha256(path)
            entry = index.get(rel)
            superseded = bool(entry and entry.get("mode") == "superseded")
            for violation in found:
                if superseded and violation["scope"] in ("archive", "docs"):
                    violation["blocking"] = False
                    violation["superseded_by_record"] = True
                violations.append(violation)
            if entry is not None:
                violations.extend(_verify_entry(rel, blob, entry, const, sha))
            else:
                for violation in found:
                    if violation["scope"] in ("consumer", "archive", "docs"):
                        violations.append(
                            _violation(
                                "uncovered",
                                rel,
                                {"kind": "no_remediation_record", "clauses": sorted({v["clause"] for v in found})},
                            )
                        )
            artifacts.append(
                {
                    "path": rel,
                    "scope": _scope(rel),
                    "sha256": sha,
                    "n_violations": len(found),
                    "remediation_mode": entry.get("mode") if entry else None,
                }
            )

    guard_violations, guard_table = check_config_guards(const)
    violations.extend(guard_violations)

    blocking = [v for v in violations if v["blocking"]]
    return {
        "schema": "suboff-accuracy-x308-reference-chain-gate/v1",
        "root": str(root),
        "remediation_record": REMEDIATION_REL if record else None,
        "remediation_record_error": record_error,
        "appended_hull_reference": const.full_hull_ct,
        "appended_hull_rel_tol": const.full_hull_rel_tol,
        "registry_points": {k: {"RT_N": v[0], "V_ms": v[1]} for k, v in sorted(const.registry.items())},
        "artifacts": artifacts,
        "guard_probe_table": guard_table,
        "violations": violations,
        "n_violations": len(violations),
        "n_blocking": len(blocking),
        "clauses": sorted({v["clause"] for v in violations}),
        "clean": len(blocking) == 0,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=str(REPO_ROOT), help="repository root to scan")
    parser.add_argument("--json", default=None, help="write the full report to this path")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)

    report = scan(Path(args.root).resolve())
    if args.json:
        Path(args.json).write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if not args.quiet:
        print(
            json.dumps(
                {
                    "clean": report["clean"],
                    "n_blocking": report["n_blocking"],
                    "n_violations": report["n_violations"],
                    "clauses": report["clauses"],
                    "n_artifacts": len(report["artifacts"]),
                },
                ensure_ascii=False,
            )
        )
    return 0 if report["clean"] else 1


if __name__ == "__main__":
    raise SystemExit(main())