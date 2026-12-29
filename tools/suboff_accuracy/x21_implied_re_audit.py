#!/usr/bin/env python3
"""Audit archived SUBOFF resistance records for Reynolds-number bookkeeping.

The audit is static: it reads JSON records that already exist in the
repository, binds every extracted number to a JSON pointer, and converts each
total resistance coefficient into ratios against the ITTC-1957 friction line
plus a frozen form factor, evaluated at the Reynolds numbers the record
itself declares.  It runs no flow solver, produces no new simulation number and
claims no physical validation.

Three questions are answered per record:

1. Which Reynolds number does the record *declare*, and which Reynolds number
   does the collision operator actually see (``resolved_reynolds`` style
   fields)?  The ratio of the two is the ladder factor of the record.
2. How far is the archived total coefficient from ``(1+k) C_F`` evaluated at
   the declared Reynolds number, at the collision Reynolds number, and at the
   frozen main anchor?  The inverse of the same line gives an implied Reynolds
   number, which is reported as a diagnostic only.
3. Do the record's own wall-model applicability bounds and declared relaxation
   time agree with its own measurements and viscosities?

All reference values are read from in-repository files at run time; no
experimental number is hard-coded in this module.
"""

from __future__ import annotations

import argparse
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence

ITTC1957_NUMERATOR = 0.075
DEFAULT_ONE_PLUS_K = 1.075
MIN_REYNOLDS = 100.0
# The ITTC-1957 line is a high-Reynolds correlation.  Below this value the
# inverse is reported but flagged as an extrapolation of the correlation.
ITTC_VALID_MIN_RE = 1.0e5
CONSISTENCY_LOW = 0.5
CONSISTENCY_HIGH = 2.0
SERIES_MIN_ELEMENTS = 2
#: Records below this declared step count are treated as start-up smokes.
MIN_CREDIBLE_STEPS = 1000.0

#: Keys accepted as a *total* resistance coefficient (compared lower-case).
CT_TOTAL_KEYS = frozenset(
    {
        "ct",
        "c_t",
        "ct_cv",
        "ct_total",
        "ct_wall_total",
        "ct_mean",
        "total_ct",
        "drag_coefficient",
        "cd",
        "cd_total",
        "ct_sim_cv",
        "ct_sim_cv_post_warmup",
        "ct_sim_wall_traction",
        "ct_sim_wall_traction_post_warmup",
        "ct_sim_primary",
        "ct_hybrid_m4",
    }
)

#: Substrings that disqualify a key even if it is in the allow-list above.
CT_BLOCK_SUBSTRINGS = (
    "fric",
    "pres",
    "ref",
    "import",
    "change",
    "visc",
    "sgs",
    "pct",
    "err",
    "ratio",
    "share",
    "drift",
    "trend",
    "fraction",
    "count",
    "width",
    "range",
    "block",
    "definition",
    "source",
    "scheme",
)

#: Concept -> accepted key names (compared lower-case).
FIELD_ALIASES: dict[str, tuple[str, ...]] = {
    "re_declared": (
        "reynolds",
        "re",
        "re_l",
        "re_anchor",
        "physical_reynolds",
        "re_phys",
        "reynolds_number",
    ),
    "re_collision": (
        "resolved_reynolds",
        "collision_reynolds",
        "re_resolved",
        "re_collision",
    ),
    "lattice_speed": ("lattice_speed", "u_in", "u0", "u_lattice", "inlet_speed"),
    "hull_length": (
        "hull_length",
        "hull_length_lu",
        "hull_length_cells",
        "hull_cells_l",
        "l_hull",
    ),
    "collision_nu": ("collision_nu", "nu_collision"),
    "wall_nu": ("wall_nu", "nu_wall"),
    "nu": ("nu", "nu_lattice"),
    "tau": ("tau", "tau_eff"),
    "smagorinsky_cs": ("smagorinsky_cs", "cs_smag"),
    "y_plus_mean": ("y_plus_mean",),
    "y_plus_max": ("y_plus_max",),
    "y_plus_min": ("y_plus_min",),
    "y_plus_bounds": ("y_plus_bounds",),
    "maximum_rejected_fraction": (
        "maximum_rejected_fraction",
        "rejected_fraction",
    ),
    "observer_difference_pct": ("observer_difference_pct",),
    "steps": ("steps", "n_steps", "steps_completed"),
    "warmup_steps": ("warmup_steps", "warmup"),
    "mean_resistance_n": ("mean_resistance_n", "mean_force_n"),
    "run_id": ("run_id",),
    "physical_validation": ("physical_validation",),
    "record_status": ("status",),
    "steady_state": ("steady_state",),
}

#: Concepts carried as text or flags rather than as numbers.
NON_NUMERIC_CONCEPTS = frozenset(
    {"run_id", "physical_validation", "record_status", "steady_state"}
)

#: Concepts that must be numeric when present.
NUMERIC_CONCEPTS = frozenset(FIELD_ALIASES) - NON_NUMERIC_CONCEPTS

#: Child dictionaries merged into the context of every row of a document.
CONTEXT_BLOCK_KEYS = frozenset(
    {
        "configuration",
        "config",
        "benchmark_meta",
        "meta",
        "metadata",
        "solver_config",
        "run_config",
        "case",
        "setup",
        "inputs",
        "parameters",
        "physics",
        "settings",
        "options",
        "wall_stress_applicability",
        "y_plus_history",
        "diagnostics",
        "wall_diagnostics",
    }
)

#: Pointer-path fragments that mark a node as a deviation, criterion or target
#: rather than a measured coefficient.
PATH_BLOCK_SUBSTRINGS = (
    "rel_dev",
    "deviation",
    "/criteria/",
    "threshold",
    "target",
    "tolerance",
    "uncertainty",
    "sensitivity",
    "elasticity",
    "/error",
    "error_pct",
)

#: Keys that mark a list of dictionaries as a sampled time series.
SERIES_ELEMENT_KEYS = frozenset({"step", "iteration", "iter", "time", "t"})
SERIES_KEY_SUBSTRINGS = ("series", "history")

SIMULATION_CONTEXT_FIELDS = (
    "re_collision",
    "collision_nu",
    "tau",
    "lattice_speed",
    "hull_length",
    "smagorinsky_cs",
    "steps",
)

DEFAULT_SOURCE_GLOBS = (
    "benchmarks/LBM-SUBOFF-BENCH/solver_runs/*.json",
    "benchmarks/LBM-SUBOFF-BENCH/results.json",
    "docs/evidence/suboff-*.json",
)


# --------------------------------------------------------------------------
# numeric helpers
# --------------------------------------------------------------------------
def _finite_float(name: str, value: Any) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite number") from exc
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _positive_float(name: str, value: Any) -> float:
    result = _finite_float(name, value)
    if result <= 0.0:
        raise ValueError(f"{name} must be positive")
    return result


def _checked_reynolds(reynolds: Any) -> float:
    result = _positive_float("reynolds", reynolds)
    if result <= MIN_REYNOLDS:
        raise ValueError(f"reynolds must be greater than {MIN_REYNOLDS:g}")
    return result


def ittc1957_cf(reynolds: float) -> float:
    """Return ``C_F = 0.075 / (log10(Re) - 2)^2``."""

    re = _checked_reynolds(reynolds)
    return ITTC1957_NUMERATOR / (math.log10(re) - 2.0) ** 2


def ittc1957_re_from_cf(cf: float) -> float:
    """Invert the friction line on its ``Re > 100`` branch.

    ``log10(Re) = 2 + sqrt(0.075 / C_F)``.  The negative branch would give
    ``Re < 100``, which the line does not describe, so it is rejected.
    """

    value = _positive_float("cf", cf)
    exponent = 2.0 + math.sqrt(ITTC1957_NUMERATOR / value)
    if not math.isfinite(exponent) or exponent > 300.0:
        raise ValueError("implied Reynolds number is outside the double range")
    return 10.0**exponent


def total_line(reynolds: float, one_plus_k: float = DEFAULT_ONE_PLUS_K) -> float:
    """Return ``(1+k) C_F(Re)``."""

    factor = _positive_float("one_plus_k", one_plus_k)
    return factor * ittc1957_cf(reynolds)


def implied_re_from_ct(ct: float, one_plus_k: float = DEFAULT_ONE_PLUS_K) -> float:
    """Return the Reynolds number whose ``(1+k) C_F`` equals ``ct``."""

    value = _positive_float("ct", ct)
    factor = _positive_float("one_plus_k", one_plus_k)
    return ittc1957_re_from_cf(value / factor)


def ratio_to_line(
    ct: float, reynolds: float, one_plus_k: float = DEFAULT_ONE_PLUS_K
) -> float:
    """Return ``ct / ((1+k) C_F(Re))``."""

    value = _positive_float("ct", ct)
    return value / total_line(reynolds, one_plus_k)


def floating_spacing(value: float, mantissa_bits: int) -> float:
    """Spacing of the binary floating format with ``mantissa_bits`` bits.

    ``mantissa_bits`` counts the stored significand bits excluding the
    implicit leading bit, i.e. 23 for binary32 and 52 for binary64.
    """

    number = _positive_float("value", value)
    if mantissa_bits < 1:
        raise ValueError("mantissa_bits must be positive")
    _, exponent = math.frexp(number)
    return math.ldexp(1.0, exponent - 1 - mantissa_bits)


def quantization_levels(tau_minus_half: float, mantissa_bits: int) -> float:
    """Number of representable steps between ``0.5`` and ``tau``."""

    gap = _positive_float("tau_minus_half", tau_minus_half)
    return gap / floating_spacing(0.5, mantissa_bits)


def relative_quantization_error(tau_minus_half: float, mantissa_bits: int) -> float:
    """Worst-case relative rounding error of ``tau - 0.5``."""

    gap = _positive_float("tau_minus_half", tau_minus_half)
    return 0.5 * floating_spacing(0.5, mantissa_bits) / gap


def implied_re_amplification(ct: float, one_plus_k: float = DEFAULT_ONE_PLUS_K) -> float:
    """Sensitivity ``|d ln(Re_implied) / d ln(C_T)|`` of the inverted line.

    The inversion amplifies a relative error of the coefficient into a larger
    relative error of the implied Reynolds number; the factor grows with the
    implied Reynolds number.
    """

    value = _positive_float("ct", ct)
    factor = _positive_float("one_plus_k", one_plus_k)
    root = math.sqrt(ITTC1957_NUMERATOR / (value / factor))
    return 0.5 * math.log(10.0) * root


# --------------------------------------------------------------------------
# reference loading
# --------------------------------------------------------------------------
def _read_json(path: Path) -> Any:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def load_frozen_anchor(repo_root: Path) -> dict[str, Any]:
    """Load the frozen main anchor from in-repository files.

    The Reynolds number is reconstructed from the benchmark case conventions
    and its first anchor; the total coefficient reference is read from the
    accuracy analysis document, falling back to the benchmark verdict.
    """

    case_rel = "benchmarks/LBM-SUBOFF-BENCH/case.json"
    case = _read_json(repo_root / case_rel)
    conventions = case["reference_recomputation_paths"]["conventions"]
    anchor = case["anchors"][0]
    speed_ms = float(anchor["speed_kn"]) * float(conventions["kn_to_ms"])
    re_exact = speed_ms * float(conventions["L_max_m"]) / float(conventions["nu_m2_s"])
    re_frozen = float(f"{re_exact:.5g}")

    ct_source = None
    ct_frozen = None
    analysis_rel = "docs/suboff_accuracy/SP0_analysis.json"
    analysis_path = repo_root / analysis_rel
    if analysis_path.exists():
        analysis = _read_json(analysis_path)
        value = analysis.get("normalization", {}).get("frozen_gate_reference")
        if value is not None:
            ct_frozen = float(value)
            ct_source = analysis_rel
    if ct_frozen is None:
        verdict_rel = "benchmarks/LBM-SUBOFF-BENCH/verdict.json"
        verdict = _read_json(repo_root / verdict_rel)
        rows = verdict["criteria"]["M1_primary_anchor_error"]["per_anchor"]
        ct_frozen = float(rows[0]["CT_ref_S0"])
        ct_source = verdict_rel

    return {
        "anchor_id": str(anchor["id"]),
        "re_exact": re_exact,
        "re_frozen": re_frozen,
        "ct_reference": ct_frozen,
        "ct_reference_source": ct_source,
        "speed_mps": speed_ms,
        "length_m": float(conventions["L_max_m"]),
        "nu_m2_s": float(conventions["nu_m2_s"]),
        "sources": [case_rel, ct_source],
    }


# --------------------------------------------------------------------------
# extraction
# --------------------------------------------------------------------------
def _escape_pointer(token: str) -> str:
    return token.replace("~", "~0").replace("/", "~1")


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _numeric_sequence(value: Any) -> list[float] | None:
    if _is_number(value):
        return [float(value)]
    if isinstance(value, list) and value and all(_is_number(item) for item in value):
        return [float(item) for item in value]
    return None


def is_total_ct_key(key: str) -> bool:
    lowered = key.lower()
    if lowered not in CT_TOTAL_KEYS:
        return False
    return not any(token in lowered for token in CT_BLOCK_SUBSTRINGS)


#: Concepts whose value is a short numeric list rather than a scalar.
LIST_CONCEPTS = frozenset({"y_plus_bounds"})


def _direct_fields(node: dict[str, Any], pointer: str) -> dict[str, tuple[Any, str]]:
    found: dict[str, tuple[Any, str]] = {}
    for key, value in node.items():
        lowered = key.lower()
        for concept, aliases in FIELD_ALIASES.items():
            if lowered not in aliases or concept in found:
                continue
            if isinstance(value, dict):
                continue
            if isinstance(value, list):
                if concept not in LIST_CONCEPTS or _numeric_sequence(value) is None:
                    continue
            found[concept] = (value, f"{pointer}/{_escape_pointer(key)}")
    return found


def _context_block_fields(
    node: dict[str, Any], pointer: str
) -> dict[str, tuple[Any, str]]:
    found: dict[str, tuple[Any, str]] = {}
    for key, value in node.items():
        if key.lower() not in CONTEXT_BLOCK_KEYS or not isinstance(value, dict):
            continue
        block_pointer = f"{pointer}/{_escape_pointer(key)}"
        for concept, entry in _direct_fields(value, block_pointer).items():
            found.setdefault(concept, entry)
        for concept, entry in _context_block_fields(value, block_pointer).items():
            found.setdefault(concept, entry)
    return found


def _document_fallback_fields(doc: Any) -> dict[str, tuple[Any, str]]:
    """First scalar occurrence of each concept anywhere in the document."""

    found: dict[str, tuple[Any, str]] = {}

    def walk(node: Any, pointer: str) -> None:
        if isinstance(node, dict):
            for concept, entry in _direct_fields(node, pointer).items():
                found.setdefault(concept, entry)
            for key, value in node.items():
                if isinstance(value, (dict, list)):
                    walk(value, f"{pointer}/{_escape_pointer(key)}")
        elif isinstance(node, list):
            if _is_series(node):
                return
            for index, value in enumerate(node):
                if isinstance(value, (dict, list)):
                    walk(value, f"{pointer}/{index}")

    walk(doc, "")
    return found


def _is_series(node: list[Any]) -> bool:
    dicts = [item for item in node if isinstance(item, dict)]
    if len(dicts) < SERIES_MIN_ELEMENTS:
        return False
    return any(
        SERIES_ELEMENT_KEYS & {str(key).lower() for key in item} for item in dicts
    )


def _iter_nodes(
    node: Any, pointer: str, ancestors: tuple[tuple[dict[str, Any], str], ...]
) -> Iterator[tuple[str, Any, str, tuple[tuple[dict[str, Any], str], ...]]]:
    """Yield ``(kind, node, pointer, ancestors)`` for dicts and series lists."""

    if isinstance(node, dict):
        yield ("dict", node, pointer, ancestors)
        for key, value in node.items():
            if isinstance(value, (dict, list)):
                yield from _iter_nodes(
                    value,
                    f"{pointer}/{_escape_pointer(key)}",
                    ancestors + ((node, pointer),),
                )
    elif isinstance(node, list):
        if _is_series(node):
            yield ("series", node, pointer, ancestors)
            return
        for index, value in enumerate(node):
            if isinstance(value, (dict, list)):
                yield from _iter_nodes(
                    value, f"{pointer}/{index}", ancestors
                )


def _resolve_context(
    node: dict[str, Any],
    pointer: str,
    ancestors: Sequence[tuple[dict[str, Any], str]],
    fallback: dict[str, tuple[Any, str]],
) -> tuple[dict[str, tuple[Any, str]], dict[str, str]]:
    """Merge row context and record where each field came from."""

    context: dict[str, tuple[Any, str]] = {}
    origin: dict[str, str] = {}
    for concept, entry in fallback.items():
        context[concept] = entry
        origin[concept] = "document_fallback"
    for ancestor, ancestor_pointer in ancestors:
        for concept, entry in _direct_fields(ancestor, ancestor_pointer).items():
            context[concept] = entry
            origin[concept] = "ancestor"
        for concept, entry in _context_block_fields(ancestor, ancestor_pointer).items():
            context[concept] = entry
            origin[concept] = "context_block"
    if isinstance(node, dict):
        for concept, entry in _context_block_fields(node, pointer).items():
            context[concept] = entry
            origin[concept] = "context_block"
        for concept, entry in _direct_fields(node, pointer).items():
            context[concept] = entry
            origin[concept] = "node"
    return context, origin


def _ct_entries(node: dict[str, Any], pointer: str) -> list[tuple[str, Any, str, str]]:
    """Return ``(key, value, pointer, provenance)`` for total coefficients."""

    entries: list[tuple[str, Any, str, str]] = []
    for key, value in node.items():
        if isinstance(value, (dict, list)):
            continue
        if is_total_ct_key(key) and _is_number(value):
            entries.append((key, value, f"{pointer}/{_escape_pointer(key)}", "scalar"))
    if "block_means" in node and _is_number(node.get("mean")):
        entries.append(
            (
                "mean",
                node["mean"],
                f"{pointer}/mean",
                "block_stationarity_mean",
            )
        )
    return entries


def _series_ct_entries(
    node: list[Any], pointer: str
) -> list[tuple[str, dict[str, Any], str]]:
    """Aggregate total coefficients of a sampled series."""

    samples: dict[str, list[float]] = {}
    steps: list[float] = []
    for item in node:
        if not isinstance(item, dict):
            continue
        for key, value in item.items():
            if is_total_ct_key(key) and _is_number(value):
                samples.setdefault(key, []).append(float(value))
        for key, value in item.items():
            if str(key).lower() in SERIES_ELEMENT_KEYS and _is_number(value):
                steps.append(float(value))
    entries: list[tuple[str, dict[str, Any], str]] = []
    for key, values in samples.items():
        summary = {
            "count": len(values),
            "mean": sum(values) / len(values),
            "min": min(values),
            "max": max(values),
        }
        if steps:
            summary["first_step"] = min(steps)
            summary["last_step"] = max(steps)
        entries.append((key, summary, f"{pointer}/*/{_escape_pointer(key)}"))
    return entries


def classify_record(pointer: str, context: dict[str, tuple[Any, str]]) -> str:
    lowered = pointer.lower()
    if "reference" in lowered or "experimental" in lowered:
        return "reference_point"
    if any(field in context for field in SIMULATION_CONTEXT_FIELDS):
        return "simulation_record"
    return "context_free_pair"


def _scalar_or_aggregate(value: Any, mode: str) -> float | None:
    numbers = _numeric_sequence(value)
    if numbers is None:
        return None
    if mode == "max":
        return max(numbers)
    if mode == "min":
        return min(numbers)
    if mode == "mean":
        return sum(numbers) / len(numbers)
    return numbers[0]


def _path_is_blocked(pointer: str) -> bool:
    lowered = pointer.lower()
    return any(token in lowered for token in PATH_BLOCK_SUBSTRINGS)


def extract_rows(
    doc: Any, source_file: str, stats: dict[str, int] | None = None
) -> list[dict[str, Any]]:
    """Extract one audit row per total resistance coefficient occurrence."""

    fallback = _document_fallback_fields(doc)
    rows: list[dict[str, Any]] = []
    for kind, node, pointer, ancestors in _iter_nodes(doc, "", ()):
        if kind == "dict":
            entries = [
                (key, value, entry_pointer, provenance, None)
                for key, value, entry_pointer, provenance in _ct_entries(node, pointer)
            ]
        elif kind == "series":
            entries = [
                (key, summary["mean"], entry_pointer, "series_mean", summary)
                for key, summary, entry_pointer in _series_ct_entries(node, pointer)
            ]
        else:  # pragma: no cover - defensive
            continue
        if not entries:
            continue
        context, origin = _resolve_context(node, pointer, ancestors, fallback)
        record_class = classify_record(pointer, context)
        for key, value, entry_pointer, provenance, series in entries:
            if _path_is_blocked(entry_pointer):
                if stats is not None:
                    stats["path_blocked"] = stats.get("path_blocked", 0) + 1
                continue
            row: dict[str, Any] = {
                "source_file": source_file,
                "record_class": record_class,
                "ct": float(value),
                "ct_key": key,
                "ct_pointer": entry_pointer,
                "ct_provenance": provenance,
                "series": series,
            }
            provenance_map: dict[str, str] = {}
            for concept, (raw, field_pointer) in context.items():
                provenance_map[concept] = field_pointer
                if concept in NON_NUMERIC_CONCEPTS:
                    row[concept] = raw if isinstance(raw, (str, bool)) else None
                elif concept == "y_plus_bounds":
                    numbers = _numeric_sequence(raw)
                    row[concept] = numbers
                elif concept in ("y_plus_mean",):
                    row[concept] = _scalar_or_aggregate(raw, "mean")
                elif concept in ("y_plus_max",):
                    row[concept] = _scalar_or_aggregate(raw, "max")
                elif concept in ("y_plus_min",):
                    row[concept] = _scalar_or_aggregate(raw, "min")
                else:
                    row[concept] = float(raw) if _is_number(raw) else None
            if record_class == "reference_point":
                # A reference point carries an experimental Reynolds number and
                # coefficient only; inherited simulation context would be
                # meaningless and could fabricate a ladder factor.
                for concept in list(provenance_map):
                    if concept == "re_declared":
                        continue
                    provenance_map.pop(concept, None)
                    origin.pop(concept, None)
                    row.pop(concept, None)
                row["context_stripped"] = True
            row["field_pointers"] = provenance_map
            row["context_origin"] = origin
            rows.append(row)
    return rows


# --------------------------------------------------------------------------
# derivation
# --------------------------------------------------------------------------
def _optional_positive(value: Any) -> float | None:
    if value is None or not _is_number(value):
        return None
    number = float(value)
    if not math.isfinite(number) or number <= 0.0:
        return None
    return number


def _optional_nonnegative(value: Any) -> float | None:
    if value is None or not _is_number(value):
        return None
    number = float(value)
    if not math.isfinite(number) or number < 0.0:
        return None
    return number


def derive_row(
    row: dict[str, Any],
    anchor: dict[str, Any],
    one_plus_k: float = DEFAULT_ONE_PLUS_K,
) -> dict[str, Any]:
    """Add derived bookkeeping quantities and a verdict to an extracted row."""

    derived: dict[str, Any] = {}
    ct = _optional_positive(row.get("ct"))
    re_declared = _optional_positive(row.get("re_declared"))
    re_collision = _optional_positive(row.get("re_collision"))
    re_anchor = _optional_positive(anchor.get("re_frozen"))

    if re_declared and re_collision:
        derived["re_collision_over_declared"] = re_collision / re_declared
    if re_declared and re_declared > MIN_REYNOLDS:
        derived["line_at_declared"] = total_line(re_declared, one_plus_k)
    if re_collision and re_collision > MIN_REYNOLDS:
        derived["line_at_collision"] = total_line(re_collision, one_plus_k)
    if re_anchor and re_anchor > MIN_REYNOLDS:
        derived["line_at_anchor"] = total_line(re_anchor, one_plus_k)

    implied_unavailable = False
    if ct is not None:
        if "line_at_declared" in derived:
            derived["ct_over_line_declared"] = ct / derived["line_at_declared"]
        if "line_at_collision" in derived:
            derived["ct_over_line_collision"] = ct / derived["line_at_collision"]
        if "line_at_anchor" in derived:
            derived["ct_over_line_anchor"] = ct / derived["line_at_anchor"]
        try:
            re_implied = implied_re_from_ct(ct, one_plus_k)
            derived["re_implied"] = re_implied
            derived["re_implied_extrapolated"] = re_implied < ITTC_VALID_MIN_RE
            derived["re_implied_amplification"] = implied_re_amplification(
                ct, one_plus_k
            )
            if re_declared:
                derived["re_implied_over_declared"] = re_implied / re_declared
            if re_collision:
                derived["re_implied_over_collision"] = re_implied / re_collision
        except (ValueError, OverflowError):
            implied_unavailable = True

    collision_nu = _optional_positive(row.get("collision_nu"))
    tau = _optional_positive(row.get("tau"))
    if collision_nu is not None:
        derived["tau_from_collision_nu"] = 0.5 + 3.0 * collision_nu
        if tau is not None:
            derived["tau_consistency_rel_err"] = abs(
                tau - derived["tau_from_collision_nu"]
            ) / derived["tau_from_collision_nu"]
    if tau is not None and tau > 0.5:
        gap = tau - 0.5
        derived["declared_tau_gap"] = gap
        derived["declared_tau_gap_binary32_levels"] = quantization_levels(gap, 23)
        derived["declared_tau_gap_binary32_rel_rounding"] = relative_quantization_error(
            gap, 23
        )
        derived["declared_tau_gap_binary64_levels"] = quantization_levels(gap, 52)

    wall_nu = _optional_positive(row.get("wall_nu"))
    if wall_nu is not None and collision_nu is not None:
        derived["wall_nu_over_collision_nu"] = wall_nu / collision_nu
    lattice_speed = _optional_positive(row.get("lattice_speed"))
    hull_length = _optional_positive(row.get("hull_length"))
    if lattice_speed is not None and hull_length is not None and collision_nu:
        derived["re_from_lattice"] = lattice_speed * hull_length / collision_nu
        if re_collision:
            derived["re_from_lattice_over_collision"] = (
                derived["re_from_lattice"] / re_collision
            )

    bounds = row.get("y_plus_bounds")
    violations: list[str] = []
    if isinstance(bounds, list) and len(bounds) == 2 and all(
        _is_number(item) for item in bounds
    ):
        low, high = float(bounds[0]), float(bounds[1])
        y_mean = _optional_positive(row.get("y_plus_mean"))
        y_max = _optional_positive(row.get("y_plus_max"))
        y_min = _optional_positive(row.get("y_plus_min"))
        if y_max is not None and y_max > high:
            violations.append("y_plus_max_above_declared_upper_bound")
        if y_min is not None and y_min < low:
            violations.append("y_plus_min_below_declared_lower_bound")
        if y_mean is not None and (y_mean > high or y_mean < low):
            violations.append("y_plus_mean_outside_declared_bounds")
    if violations:
        derived["y_plus_bound_violations"] = violations
        rejected = _optional_nonnegative(row.get("maximum_rejected_fraction"))
        if rejected is not None and rejected <= 0.0:
            derived["y_plus_violations_without_rejection"] = True

    verdict = "undetermined"
    if ct is None:
        verdict = "no_positive_ct"
    elif "ct_over_line_declared" in derived:
        ratio = derived["ct_over_line_declared"]
        if CONSISTENCY_LOW <= ratio <= CONSISTENCY_HIGH:
            verdict = "consistent_with_declared_re"
        elif "ct_over_line_collision" in derived and (
            CONSISTENCY_LOW <= derived["ct_over_line_collision"] <= CONSISTENCY_HIGH
        ):
            verdict = "consistent_with_collision_re"
        elif ratio > CONSISTENCY_HIGH:
            verdict = "above_line_at_declared_re"
        else:
            verdict = "below_line_at_declared_re"
    elif "ct_over_line_anchor" in derived:
        ratio = derived["ct_over_line_anchor"]
        if CONSISTENCY_LOW <= ratio <= CONSISTENCY_HIGH:
            verdict = "consistent_with_anchor_re"
        elif ratio > CONSISTENCY_HIGH:
            verdict = "above_line_at_anchor_re"
        else:
            verdict = "below_line_at_anchor_re"

    notes: list[str] = []
    if implied_unavailable:
        notes.append("implied_reynolds_not_computable")
    origin = row.get("context_origin") or {}
    if row.get("context_stripped"):
        notes.append("reference_point_without_simulation_context")
    if origin.get("re_declared") == "document_fallback":
        notes.append("declared_reynolds_from_document_fallback")
    if origin.get("re_collision") == "document_fallback":
        notes.append("collision_reynolds_from_document_fallback")
    if row.get("ct_provenance") == "series_mean":
        notes.append("series_mean_over_all_stored_samples")
    steps = _optional_positive(row.get("steps"))
    if steps is not None and steps < MIN_CREDIBLE_STEPS:
        notes.append("declared_steps_below_credibility_floor")
    if row.get("physical_validation") is False:
        notes.append("record_declares_no_physical_validation")
    if derived.get("re_implied_extrapolated"):
        notes.append("implied_reynolds_below_ittc_validity_range")
    ladder = derived.get("re_collision_over_declared")
    if (
        ladder is not None
        and ladder < 1.0e-2
        and verdict == "consistent_with_declared_re"
    ):
        notes.append("wall_model_mediated_consistency_collision_re_far_below_declared")
    row["notes"] = notes
    row["derived"] = derived
    row["verdict"] = verdict
    return row


# --------------------------------------------------------------------------
# report
# --------------------------------------------------------------------------
def anchor_self_check(anchor: dict[str, Any], one_plus_k: float) -> dict[str, Any]:
    """Invert the frozen reference coefficient and compare with its Reynolds number."""

    ct = float(anchor["ct_reference"])
    re_frozen = float(anchor["re_frozen"])
    re_implied = implied_re_from_ct(ct, one_plus_k)
    rel_err = abs(re_implied - re_frozen) / re_frozen
    return {
        "ct_reference": ct,
        "re_frozen": re_frozen,
        "re_implied_from_ct": re_implied,
        "relative_error": rel_err,
        "within_one_percent": rel_err <= 0.01,
        "amplification": implied_re_amplification(ct, one_plus_k),
        "line_at_anchor": total_line(re_frozen, one_plus_k),
        "reference_over_line": ct / total_line(re_frozen, one_plus_k),
    }


def method_calibration(rows: Iterable[dict[str, Any]], one_plus_k: float) -> dict[str, Any]:
    """Validate the inversion on reference points that carry both Re and C_T."""

    errors: list[float] = []
    used: list[dict[str, Any]] = []
    for row in rows:
        if row["record_class"] != "reference_point":
            continue
        re_declared = _optional_positive(row.get("re_declared"))
        ct = _optional_positive(row.get("ct"))
        if re_declared is None or ct is None or re_declared <= MIN_REYNOLDS:
            continue
        re_implied = implied_re_from_ct(ct, one_plus_k)
        rel_err = abs(re_implied - re_declared) / re_declared
        errors.append(rel_err)
        used.append(
            {
                "source_file": row["source_file"],
                "ct_pointer": row["ct_pointer"],
                "re": re_declared,
                "ct": ct,
                "re_implied": re_implied,
                "relative_error": rel_err,
                "implied_one_plus_k": ct / ittc1957_cf(re_declared),
            }
        )
    if not errors:
        return {"points": 0, "used": [], "max_relative_error": None}
    errors_sorted = sorted(errors)

    by_re: dict[float, list[float]] = {}
    for item in used:
        by_re.setdefault(round(item["re"], 6), []).append(item["ct"])
    spread: list[dict[str, float]] = []
    for reynolds, values in sorted(by_re.items()):
        if len(values) < 2:
            continue
        low, high = min(values), max(values)
        spread.append(
            {
                "re": reynolds,
                "paths": float(len(values)),
                "ct_min": low,
                "ct_max": high,
                "relative_spread": (high - low) / low,
            }
        )
    form_factors = [item["implied_one_plus_k"] for item in used]
    note = None
    if spread:
        worst = max(spread, key=lambda item: item["relative_spread"])
        tightest = min(spread, key=lambda item: item["relative_spread"])
        note = (
            "Reference-transcription disagreement bounds the calibration: at Re="
            f"{worst['re']:.6g} the {int(worst['paths'])} stored transcription paths differ by "
            f"{100.0 * worst['relative_spread']:.3g}%, while at Re={tightest['re']:.6g} they "
            f"differ by {100.0 * tightest['relative_spread']:.3g}%."
        )
    return {
        "points": len(errors),
        "used": used,
        "max_relative_error": errors_sorted[-1],
        "median_relative_error": errors_sorted[len(errors_sorted) // 2],
        "transcription_spread": spread,
        "max_transcription_spread": max(
            (item["relative_spread"] for item in spread), default=None
        ),
        "implied_one_plus_k_min": min(form_factors),
        "implied_one_plus_k_max": max(form_factors),
        "note": note,
    }


def evaluate_predictions(
    rows: Sequence[dict[str, Any]],
    one_plus_k: float,
    min_control_steps: float = MIN_CREDIBLE_STEPS,
) -> dict[str, Any]:
    """Evaluate the preregistered sign and magnitude predictions."""

    high_re = [
        row
        for row in rows
        if row["record_class"] == "simulation_record"
        and _optional_positive(row.get("re_declared")) is not None
        and float(row["re_declared"]) >= 1.0e6
        and "ct_over_line_declared" in row["derived"]
    ]
    sign_violations = [
        {
            "source_file": row["source_file"],
            "ct_pointer": row["ct_pointer"],
            "ct_over_line_declared": row["derived"]["ct_over_line_declared"],
        }
        for row in high_re
        if row["derived"]["ct_over_line_declared"] <= 1.0
    ]
    ladder = [
        row for row in rows if "re_collision_over_declared" in row["derived"]
    ]
    ladder_violations = [
        {
            "source_file": row["source_file"],
            "ct_pointer": row["ct_pointer"],
            "re_collision_over_declared": row["derived"][
                "re_collision_over_declared"
            ],
        }
        for row in ladder
        if row["derived"]["re_collision_over_declared"] >= 1.0e-2
    ]
    control = [
        row
        for row in rows
        if row["record_class"] == "simulation_record"
        and _optional_positive(row.get("re_declared")) is not None
        and float(row["re_declared"]) <= 1.0e4
        and "ct_over_line_declared" in row["derived"]
    ]
    control_ratios = [row["derived"]["ct_over_line_declared"] for row in control]
    control_off_scale = [
        {
            "source_file": row["source_file"],
            "ct_pointer": row["ct_pointer"],
            "ct_over_line_declared": row["derived"]["ct_over_line_declared"],
        }
        for row in control
        if not (CONSISTENCY_LOW <= row["derived"]["ct_over_line_declared"] <= 5.0)
    ]
    credible_control = [
        row
        for row in control
        if _optional_positive(row.get("steps")) is not None
        and float(row["steps"]) >= min_control_steps
    ]
    return {
        "sign_prediction": {
            "statement": "every simulation record declaring Re >= 1e6 sits above the line at its declared Re",
            "records": len(high_re),
            "violations": sign_violations,
            "confirmed": bool(high_re) and not sign_violations,
        },
        "ladder_prediction": {
            "statement": "every record exposing both Reynolds numbers has collision/declared < 1e-2",
            "records": len(ladder),
            "violations": ladder_violations,
            "confirmed": bool(ladder) and not ladder_violations,
        },
        "low_re_control": {
            "statement": "records declaring Re <= 1e4 stay within a factor 5 of their own line",
            "records": len(control),
            "credible_records": len(credible_control),
            "min_steps_required": min_control_steps,
            "min_ratio": min(control_ratios) if control_ratios else None,
            "max_ratio": max(control_ratios) if control_ratios else None,
            "violations": control_off_scale,
            "evaluable": bool(credible_control),
        },
    }


def _counter(values: Iterable[str]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for value in values:
        counts[value] = counts.get(value, 0) + 1
    return dict(sorted(counts.items()))


def _document_has_force_key(doc: Any) -> bool:
    """True when a document stores a mean resistance force but no coefficient."""

    found = False

    def walk(node: Any) -> None:
        nonlocal found
        if found:
            return
        if isinstance(node, dict):
            for key, value in node.items():
                if key.lower() in FIELD_ALIASES["mean_resistance_n"] and _is_number(value):
                    found = True
                    return
                if isinstance(value, (dict, list)):
                    walk(value)
        elif isinstance(node, list):
            for item in node:
                if isinstance(item, (dict, list)):
                    walk(item)

    walk(doc)
    return found


def build_report(
    repo_root: Path,
    source_globs: Sequence[str] = DEFAULT_SOURCE_GLOBS,
    one_plus_k: float = DEFAULT_ONE_PLUS_K,
) -> dict[str, Any]:
    """Scan the repository sources and build the machine-readable audit."""

    anchor = load_frozen_anchor(repo_root)
    files: list[Path] = []
    for pattern in source_globs:
        files.extend(sorted(repo_root.glob(pattern)))
    files = [path for path in files if path.is_file()]

    rows: list[dict[str, Any]] = []
    parse_failures: list[dict[str, str]] = []
    force_only_files: list[str] = []
    stats: dict[str, int] = {}
    for path in files:
        relative = path.relative_to(repo_root).as_posix()
        try:
            doc = _read_json(path)
        except (OSError, ValueError) as exc:
            parse_failures.append({"source_file": relative, "error": type(exc).__name__})
            continue
        file_rows = extract_rows(doc, relative, stats)
        for row in file_rows:
            rows.append(derive_row(row, anchor, one_plus_k))
        if not file_rows and _document_has_force_key(doc):
            force_only_files.append(relative)

    simulation_rows = [row for row in rows if row["record_class"] == "simulation_record"]
    reference_rows = [row for row in rows if row["record_class"] == "reference_point"]
    other_rows = [row for row in rows if row["record_class"] == "context_free_pair"]

    return {
        "schema": "suboff-accuracy-x21-implied-re-audit/v1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "status": "static_bookkeeping_audit",
        "physical_validation": False,
        "cfd_validation": False,
        "solver_runs_performed": 0,
        "ct_normalization": (
            "coefficients are taken verbatim from the archived records; no force "
            "or area conversion is applied, and records with different area "
            "conventions are not compared with each other"
        ),
        "inputs": {
            "one_plus_k": one_plus_k,
            "ittc1957_formula": "C_F = 0.075 / (log10(Re) - 2)^2",
            "ittc_valid_min_re": ITTC_VALID_MIN_RE,
            "consistency_band": [CONSISTENCY_LOW, CONSISTENCY_HIGH],
            "source_globs": list(source_globs),
        },
        "anchor": anchor,
        "anchor_self_check": anchor_self_check(anchor, one_plus_k),
        "method_calibration": method_calibration(reference_rows, one_plus_k),
        "counts": {
            "files_scanned": len(files),
            "parse_failures": len(parse_failures),
            "rows": len(rows),
            "simulation_rows": len(simulation_rows),
            "reference_rows": len(reference_rows),
            "context_free_rows": len(other_rows),
            "simulation_source_files": len(
                {row["source_file"] for row in simulation_rows}
            ),
            "distinct_run_ids": len(
                {
                    row["run_id"]
                    for row in simulation_rows
                    if isinstance(row.get("run_id"), str)
                }
            ),
            "rows_below_credibility_floor": sum(
                1
                for row in simulation_rows
                if "declared_steps_below_credibility_floor" in row.get("notes", [])
            ),
            "force_only_files": len(force_only_files),
            "rows_excluded_by_path": stats.get("path_blocked", 0),
        },
        "verdict_counts": _counter(
            row["verdict"] for row in simulation_rows
        ),
        "force_only_files": force_only_files,
        "parse_failures": parse_failures,
        "predictions": evaluate_predictions(simulation_rows, one_plus_k),
        "rows": rows,
        "interpretation_limits": [
            "The implied Reynolds number inverts a high-Reynolds friction line; below its validity range it is a monotone diagnostic, not a physical Reynolds number.",
            "The inversion amplifies a relative coefficient error by the reported per-row amplification factor, so implied Reynolds numbers are less precise than the coefficient ratios.",
            "The form factor is frozen at the protocol value; the reference ladder shows that it does not track the stored experimental coefficients away from the anchor, so implied Reynolds numbers away from the anchor carry a systematic bias reported in the calibration table.",
            "The stored reference ladder disagrees with itself at the highest speed; that disagreement, not the inversion, dominates the maximum calibration error.",
            "Rows are estimator-level; several rows can describe the same archived run.",
            "A declared Reynolds number taken from a document-level fallback can be a nominal target rather than the Reynolds number of the row; such rows are flagged.",
            "The form factor is frozen at the protocol value and is not a fitted quantity; no record is re-fitted here.",
            "Records with different reference-area conventions are not compared with each other; only ratios against the friction line are used.",
            "Series means are reported for bookkeeping only; no stationarity claim is made and no stationarity criterion is recomputed.",
            "No solver was run, so no new resistance coefficient is produced.",
        ],
    }


def _fmt(value: Any, digits: int = 6) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return f"{float(value):.{digits}g}"
    return str(value)


def render_markdown(report: dict[str, Any]) -> str:
    """Render the audit without introducing numbers by hand."""

    anchor = report["anchor"]
    check = report["anchor_self_check"]
    counts = report["counts"]
    predictions = report["predictions"]
    calibration = report["method_calibration"]
    lines: list[str] = []
    lines.append("# X21 — Implied-Reynolds and two-viscosity bookkeeping audit")
    lines.append("")
    lines.append(
        "Status: static audit of archived records. No solver run, no new resistance "
        "coefficient, no physical validation claim."
    )
    lines.append("")
    lines.append("## 1. Scope and frozen inputs")
    lines.append("")
    lines.append("| Item | Value | Source |")
    lines.append("|---|---:|---|")
    lines.append(
        f"| Frozen anchor Reynolds number | {_fmt(anchor['re_frozen'], 10)} | reconstructed from the benchmark case conventions |"
    )
    lines.append(
        f"| Frozen anchor total coefficient | {_fmt(anchor['ct_reference'], 10)} | `{anchor['ct_reference_source']}` |"
    )
    lines.append(
        f"| Form factor (1+k) | {_fmt(report['inputs']['one_plus_k'])} | frozen protocol input |"
    )
    lines.append(
        f"| Friction line | `{report['inputs']['ittc1957_formula']}` | ITTC-1957 |"
    )
    lines.append(
        f"| Consistency band | {_fmt(report['inputs']['consistency_band'][0])} to {_fmt(report['inputs']['consistency_band'][1])} | predeclared ratio band |"
    )
    lines.append("")
    lines.append("## 2. Method")
    lines.append("")
    lines.append(
        "Every JSON record in the declared source globs is walked; each occurrence of a "
        "total resistance coefficient becomes one row bound to a JSON pointer. Component "
        "coefficients (friction, pressure), reference coefficients and percentage fields "
        "are excluded by key. Row context (declared Reynolds number, collision Reynolds "
        "number, lattice speed, hull length, viscosities, relaxation time, wall-model "
        "applicability bounds) is merged from the row's own node, its ancestors, the "
        "ancestors' configuration-like blocks and finally a document-level fallback, and "
        "the pointer of every inherited field is recorded."
    )
    lines.append("")
    lines.append(
        "Each row is then compared with `(1+k) C_F` at the declared Reynolds number, at "
        "the collision Reynolds number and at the frozen anchor, and the line is inverted "
        "to give an implied Reynolds number."
    )
    lines.append("")
    lines.append("## 3. Anchor self-check and method calibration")
    lines.append("")
    lines.append("| Quantity | Value |")
    lines.append("|---|---:|")
    lines.append(f"| Reference coefficient | {_fmt(check['ct_reference'], 10)} |")
    lines.append(f"| Frozen Reynolds number | {_fmt(check['re_frozen'], 10)} |")
    lines.append(f"| Reynolds number implied by the reference | {_fmt(check['re_implied_from_ct'], 10)} |")
    lines.append(f"| Relative error | {_fmt(check['relative_error'], 6)} |")
    lines.append(f"| Within one percent | {_fmt(check['within_one_percent'])} |")
    lines.append(
        f"| Inversion amplification at the anchor | {_fmt(check['amplification'])} |"
    )
    lines.append(
        f"| Friction line at the anchor | {_fmt(check['line_at_anchor'], 10)} |"
    )
    lines.append(
        f"| Reference over line at the anchor | {_fmt(check['reference_over_line'])} |"
    )
    lines.append(f"| Calibration reference points | {_fmt(calibration['points'])} |")
    lines.append(
        f"| Calibration maximum relative error | {_fmt(calibration.get('max_relative_error'), 6)} |"
    )
    lines.append(
        f"| Calibration median relative error | {_fmt(calibration.get('median_relative_error'), 6)} |"
    )
    lines.append("")
    if calibration.get("used"):
        lines.append("### Calibration points")
        lines.append("")
        lines.append(
            "| Source | C_T pointer | Re | C_T | Re implied | Relative error | Implied (1+k) |"
        )
        lines.append("|---|---|---:|---:|---:|---:|---:|")
        for item in calibration["used"]:
            lines.append(
                "| `{}` | `{}` | {} | {} | {} | {} | {} |".format(
                    item["source_file"],
                    item["ct_pointer"],
                    _fmt(item["re"]),
                    _fmt(item["ct"]),
                    _fmt(item["re_implied"]),
                    _fmt(item["relative_error"]),
                    _fmt(item["implied_one_plus_k"]),
                )
            )
        lines.append("")
        lines.append(
            "Implied form factor over the calibration points: "
            f"{_fmt(calibration['implied_one_plus_k_min'])} to "
            f"{_fmt(calibration['implied_one_plus_k_max'])} against the frozen "
            f"{_fmt(report['inputs']['one_plus_k'])}."
        )
        lines.append("")
        if calibration.get("note"):
            lines.append(calibration["note"])
            lines.append("")
    if calibration.get("transcription_spread"):
        lines.append("### Reference transcription spread at equal Reynolds number")
        lines.append("")
        lines.append("| Re | Paths | C_T min | C_T max | Relative spread |")
        lines.append("|---:|---:|---:|---:|---:|")
        for item in calibration["transcription_spread"]:
            lines.append(
                "| {} | {} | {} | {} | {} |".format(
                    _fmt(item["re"]),
                    _fmt(item["paths"], 3),
                    _fmt(item["ct_min"]),
                    _fmt(item["ct_max"]),
                    _fmt(item["relative_spread"]),
                )
            )
        lines.append("")
    lines.append("## 4. Corpus")
    lines.append("")
    lines.append("| Quantity | Value |")
    lines.append("|---|---:|")
    for key in (
        "files_scanned",
        "parse_failures",
        "rows",
        "simulation_rows",
        "reference_rows",
        "context_free_rows",
        "simulation_source_files",
        "distinct_run_ids",
        "rows_below_credibility_floor",
        "force_only_files",
        "rows_excluded_by_path",
    ):
        lines.append(f"| {key} | {_fmt(counts[key])} |")
    lines.append("")
    lines.append("Rows are estimator-level, not run-level: one archived run can contribute")
    lines.append("several rows (control-volume observer, wall-traction observer, window mean,")
    lines.append("re-derived report values). `distinct_run_ids` counts the archived runs that")
    lines.append("identify themselves with a run identifier.")
    lines.append("")
    lines.append("| Verdict | Rows |")
    lines.append("|---|---:|")
    for verdict, count in report["verdict_counts"].items():
        lines.append(f"| {verdict} | {_fmt(count)} |")
    lines.append("")
    if report["force_only_files"]:
        lines.append(
            "Files that store a mean resistance force but no total coefficient "
            "(not convertible here without a normalization convention):"
        )
        lines.append("")
        for name in report["force_only_files"][:40]:
            lines.append(f"- `{name}`")
        lines.append("")
    lines.append("## 5. Preregistered predictions")
    lines.append("")
    for name in ("sign_prediction", "ladder_prediction", "low_re_control"):
        block = predictions[name]
        lines.append(f"### {name}")
        lines.append("")
        lines.append(f"- Statement: {block['statement']}")
        lines.append(f"- Records evaluated: {_fmt(block['records'])}")
        if "confirmed" in block:
            lines.append(f"- Confirmed: {_fmt(block['confirmed'])}")
        if "evaluable" in block:
            lines.append(f"- Evaluable: {_fmt(block['evaluable'])}")
        if block.get("min_ratio") is not None:
            lines.append(
                f"- Control ratio range: {_fmt(block['min_ratio'])} to {_fmt(block['max_ratio'])}"
            )
        lines.append(f"- Violations: {_fmt(len(block['violations']))}")
        for violation in block["violations"][:10]:
            lines.append(f"  - `{violation['source_file']}` {violation['ct_pointer']}")
        lines.append("")
    lines.append("## 6. Simulation rows")
    lines.append("")
    lines.append(
        "| Source | C_T pointer | C_T | Re declared | Re collision | Re coll/Re decl | C_T/line(decl) | C_T/line(coll) | Re implied | Verdict |"
    )
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---|")
    for row in report["rows"]:
        if row["record_class"] != "simulation_record":
            continue
        derived = row["derived"]
        lines.append(
            "| `{}` | `{}` | {} | {} | {} | {} | {} | {} | {} | {} |".format(
                row["source_file"],
                row["ct_pointer"],
                _fmt(row["ct"]),
                _fmt(row.get("re_declared")),
                _fmt(row.get("re_collision")),
                _fmt(derived.get("re_collision_over_declared")),
                _fmt(derived.get("ct_over_line_declared")),
                _fmt(derived.get("ct_over_line_collision")),
                _fmt(derived.get("re_implied")),
                row["verdict"],
            )
        )
    lines.append("")
    lines.append("## 7. Wall-model applicability and relaxation-time bookkeeping")
    lines.append("")
    lines.append(
        "| Source | C_T pointer | y+ bounds | y+ mean | y+ max | y+ min | tau | tau from collision nu | binary32 levels | violations | rejected fraction |"
    )
    lines.append("|---|---|---|---:|---:|---:|---:|---:|---:|---|---:|")
    for row in report["rows"]:
        derived = row["derived"]
        if "y_plus_bound_violations" not in derived and "tau_from_collision_nu" not in derived:
            continue
        bounds = row.get("y_plus_bounds")
        lines.append(
            "| `{}` | `{}` | {} | {} | {} | {} | {} | {} | {} | {} | {} |".format(
                row["source_file"],
                row["ct_pointer"],
                "null" if not bounds else f"[{_fmt(bounds[0])}, {_fmt(bounds[1])}]",
                _fmt(row.get("y_plus_mean")),
                _fmt(row.get("y_plus_max")),
                _fmt(row.get("y_plus_min")),
                _fmt(row.get("tau")),
                _fmt(derived.get("tau_from_collision_nu")),
                _fmt(derived.get("declared_tau_gap_binary32_levels")),
                "; ".join(derived.get("y_plus_bound_violations", [])) or "none",
                _fmt(row.get("maximum_rejected_fraction")),
            )
        )
    lines.append("")
    lines.append("## 8. Note counts")
    lines.append("")
    note_counts = _counter(
        note for row in report["rows"] for note in row.get("notes", [])
    )
    lines.append("| Note | Rows |")
    lines.append("|---|---:|")
    for note, count in note_counts.items():
        lines.append(f"| {note} | {_fmt(count)} |")
    lines.append("")
    lines.append("## 9. Interpretation limits")
    lines.append("")
    for limit in report["interpretation_limits"]:
        lines.append(f"- {limit}")
    lines.append("")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repo-root", type=Path, default=Path("."))
    parser.add_argument("--out-json", type=Path, default=None)
    parser.add_argument("--out-md", type=Path, default=None)
    parser.add_argument(
        "--source-glob",
        action="append",
        dest="source_globs",
        default=None,
        help="repository-relative glob; may be repeated",
    )
    parser.add_argument("--one-plus-k", type=float, default=DEFAULT_ONE_PLUS_K)
    args = parser.parse_args(argv)

    report = build_report(
        args.repo_root,
        args.source_globs or DEFAULT_SOURCE_GLOBS,
        args.one_plus_k,
    )
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        with args.out_json.open("w", encoding="utf-8") as handle:
            json.dump(report, handle, ensure_ascii=False, indent=1, sort_keys=False)
            handle.write("\n")
    if args.out_md is not None:
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text(render_markdown(report), encoding="utf-8")
    summary = {
        "files_scanned": report["counts"]["files_scanned"],
        "rows": report["counts"]["rows"],
        "simulation_rows": report["counts"]["simulation_rows"],
        "anchor_within_one_percent": report["anchor_self_check"]["within_one_percent"],
    }
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
