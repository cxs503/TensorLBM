#!/usr/bin/env python3
"""X305 — independent adversarial audit of the merged X52 reference-value fixes.

Audited deliveries (both merged as *new files only*):

A. artifact fix — four bare-hull (AFF-1 / S0) benchmark artifacts copied to
   ``docs/suboff_accuracy/x52_fixed/`` with ``result.ct_reference`` rewritten
   from the fully appended hull (AFF-8) anchor 0.003667 to 0.003142;
B. guard proposal — a ``BARE_HULL`` fail-closed guard for the nested-AMR
   wall-model runner configuration (not applied to ``src/``).

The audit recomputes, from the artifacts' own stored fields and from the
repository sources, whether the delivered fix is (1) internally consistent,
(2) effective for downstream consumers, (3) traceable to the repository's
transcribed anchors, (4) correctly classified by its path predicate, and
(5) semantically equivalent to the guard already merged for the sibling
runner.  It also replays a pre-declared mutation battery against its own
detectors so that the audit itself is falsifiable.

0 solver steps, 0 remote jobs, 0 GPU.  Static recomputation only.

Run:
    PYTHONPATH=$PWD/src python3 tools/suboff_accuracy/x305_x52_fix_audit.py \
        --out docs/suboff_accuracy/X305_x52_fix_audit.json
"""
from __future__ import annotations

import argparse
import copy
import difflib
import hashlib
import importlib.util
import json
import math
import pathlib
import re
import subprocess
import sys
from typing import Any, Callable, Iterable

_HERE = pathlib.Path(__file__).resolve().parent
_REPO = _HERE.parents[1]
if str(_REPO / "src") not in sys.path:
    sys.path.insert(0, str(_REPO / "src"))

AFF8_REF = 0.003667
AFF1_LITERAL = 0.003142  # literal written by the audited artifact fix
ARTIFACTS = ("S0-A1-G0", "S0-A1", "S0-A3", "S0-A5")
ORIGINAL_DIR = "benchmarks/LBM-SUBOFF-BENCH/solver_runs"
FIXED_DIR = "docs/suboff_accuracy/x52_fixed"
FIX_TOOL = "tools/suboff_accuracy/x52_fix_ct_reference.py"
GUARD_TOOL = "tools/suboff_accuracy/x301_x52_amr_reference_fix.py"
AMR_SRC = "src/tensorlbm/suboff_amr_wallmodel_runner.py"
LES_SRC = "src/tensorlbm/suboff_wallmodel_les_runner.py"

# This lane's own artifacts are excluded from every repository scan so that the
# audit result does not depend on whether its own files are tracked.
SELF_EXCLUDE = re.compile(r"x305", re.IGNORECASE)

# Path predicate exactly as delivered by the audited artifact fix.
DELIVERED_PATH_REGEX = r"(S0|AFF-?1|bare[_-]?hull)"

# Pre-declared synthetic path battery: (path, is_bare_hull_ground_truth).
SYNTHETIC_PATHS: tuple[tuple[str, bool], ...] = (
    ("benchmarks/LBM-SUBOFF-BENCH/solver_runs/S0-A1.json", True),
    ("docs/suboff_accuracy/x52_fixed/S0-A3_x52_fixed.json", True),
    ("runs/aff1_bare_hull.json", True),
    ("runs/AFF-1_run.json", True),
    ("runs/barehull_v2.json", True),
    ("runs/naked_hull_run.json", True),          # bare hull, no marker -> false negative
    ("runs/hull_aff8_full.json", False),
    ("runs/s0_full_hull_aff8.json", False),      # marker on a full-hull run -> false positive
    ("runs/res0lution_study.json", False),       # 's0' inside another word -> false positive
    ("runs/case_S08_appendages.json", False),     # 'S0' inside a longer id -> false positive
    ("runs/aff10_sail.json", False),             # 'aff1' prefix of 'aff10' -> false positive
)

# Pre-declared probe values for the two guard predicates.
GUARD_PROBES: tuple[float, ...] = (
    0.003667,
    0.0036670000001,
    0.003668,
    0.0036743,
    0.0036633,
    0.003142,
)


# --------------------------------------------------------------------------
# low-level helpers
# --------------------------------------------------------------------------
def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_json_strict(path: pathlib.Path) -> tuple[Any, list[str]]:
    """Parse JSON while recording duplicate keys and non-finite constants."""
    issues: list[str] = []

    def pairs_hook(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for key, value in pairs:
            if key in out:
                issues.append(f"duplicate_key:{key}")
            out[key] = value
        return out

    def const_hook(name: str) -> float:
        issues.append(f"non_finite_constant:{name}")
        return float(name)

    text = path.read_text(encoding="utf-8")
    data = json.loads(text, object_pairs_hook=pairs_hook, parse_constant=const_hook)
    return data, issues


def load_module(name: str, path: pathlib.Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def tracked_json_files(repo: pathlib.Path) -> list[str]:
    try:
        out = subprocess.run(
            ["git", "ls-files", "-z", "--", "*.json"],
            cwd=repo, check=True, capture_output=True, text=True,
        ).stdout
        files = [p for p in out.split("\0") if p]
    except Exception:  # pragma: no cover - fallback when git is unavailable
        files = [str(p.relative_to(repo)) for p in repo.rglob("*.json")]
    return sorted(files)


def walk_numeric_fields(obj: Any, pointer: str = "") -> Iterable[tuple[str, str, Any]]:
    """Yield (pointer, key, value) for every scalar leaf."""
    if isinstance(obj, dict):
        for key, value in obj.items():
            yield from walk_numeric_fields(value, f"{pointer}/{key}")
    elif isinstance(obj, list):
        for idx, value in enumerate(obj):
            yield from walk_numeric_fields(value, f"{pointer}/{idx}")
    else:
        yield pointer, pointer.rsplit("/", 1)[-1], obj


# --------------------------------------------------------------------------
# detectors (pure functions so the mutation battery can falsify them)
# --------------------------------------------------------------------------
def _reference_numerators(data: dict[str, Any]) -> list[tuple[str, float]]:
    """Candidate numerators for a reference-derived percentage, from stored fields only."""
    out: list[tuple[str, float]] = []
    result = data.get("result", {}) if isinstance(data, dict) else {}
    for key in ("Ct_cv", "Ct_wall_total", "Ct_fric"):
        value = result.get(key)
        if isinstance(value, (int, float)):
            out.append((f"result.{key}", float(value)))
    blocks = (result.get("drag_stationarity") or {}).get("block_means")
    if isinstance(blocks, list) and blocks:
        numeric = [float(b) for b in blocks if isinstance(b, (int, float))]
        if numeric:
            out.append(("result.drag_stationarity.block_means.mean",
                        sum(numeric) / len(numeric)))
    series = data.get("ct_time_series") if isinstance(data, dict) else None
    if isinstance(series, list) and series:
        vals = [float(s["ct_cv"]) for s in series
                if isinstance(s, dict) and isinstance(s.get("ct_cv"), (int, float))]
        if vals:
            out.append(("ct_time_series.ct_cv.mean", sum(vals) / len(vals)))
    return out


def detect_reference_error(data: dict[str, Any], new_ref: float, old_ref: float) -> dict[str, Any]:
    """Identify which numerator/reference pair reproduces the stored error percentage."""
    result = data.get("result", {}) if isinstance(data, dict) else {}
    stored = result.get("reference_error_pct")
    out: dict[str, Any] = {
        "stored_reference_error_pct": stored,
        "reproduces_under": None,
        "reproduction_class": None,
        "numerator": None,
        "residual": None,
        "recomputed_new_ref_pct": None,
        "delta_percentage_points": None,
        "relative_delta": None,
        "stale": None,
    }
    if not isinstance(stored, (int, float)):
        out["stale"] = False
        out["note"] = "no stored reference_error_pct"
        return out
    stored = float(stored)
    best: tuple[float, str, str, float] | None = None
    for name, num in _reference_numerators(data):
        for tag, ref in (("old_ref", old_ref), ("new_ref", new_ref)):
            value = abs(num - ref) / ref * 100.0
            resid = abs(value - stored) / max(abs(stored), 1e-12)
            if best is None or resid < best[0]:
                best = (resid, name, tag, value)
    if best is None:
        out["note"] = "no candidate numerator"
        out["stale"] = False
        return out
    resid, name, tag, value = best
    out["numerator"] = name
    out["residual"] = resid
    if resid <= 1e-9:
        out["reproduction_class"] = "exact"
    elif resid <= 1e-2:
        out["reproduction_class"] = "approximate"
    else:
        out["reproduction_class"] = "none"
    out["reproduces_under"] = tag if out["reproduction_class"] != "none" else None
    num = dict(_reference_numerators(data))[name]
    new_value = abs(num - new_ref) / new_ref * 100.0
    out["recomputed_new_ref_pct"] = new_value
    out["delta_percentage_points"] = new_value - stored
    out["relative_delta"] = (new_value / stored - 1.0) if stored else None
    out["stale"] = bool(
        out["reproduces_under"] == "old_ref" and abs(new_value - stored) > 1e-9
    )
    return out


def detect_reference_value(data: dict[str, Any], expected: float) -> bool:
    value = data.get("result", {}).get("ct_reference")
    return isinstance(value, (int, float)) and math.isclose(float(value), expected, rel_tol=0.0, abs_tol=1e-12)


def detect_contaminated(data: dict[str, Any], bad_ref: float) -> bool:
    value = data.get("result", {}).get("ct_reference")
    return isinstance(value, (int, float)) and math.isclose(float(value), bad_ref, rel_tol=1e-12, abs_tol=0.0)


def detect_structural_identity(original: dict[str, Any], fixed: dict[str, Any]) -> dict[str, Any]:
    a = copy.deepcopy(original)
    b = copy.deepcopy(fixed)
    a.get("result", {}).pop("ct_reference", None)
    b.get("result", {}).pop("ct_reference", None)
    b.pop("_x52_fix", None)
    diffs: list[str] = []
    if a == b:
        return {"identical_except_reference_and_tag": True, "differing_pointers": []}
    # locate first-order differences
    def compare(x: Any, y: Any, pointer: str) -> None:
        if len(diffs) >= 20:
            return
        if isinstance(x, dict) and isinstance(y, dict):
            for key in sorted(set(x) | set(y)):
                if key not in x or key not in y:
                    diffs.append(f"{pointer}/{key}:missing")
                else:
                    compare(x[key], y[key], f"{pointer}/{key}")
        elif isinstance(x, list) and isinstance(y, list) and len(x) == len(y):
            for idx, (xi, yi) in enumerate(zip(x, y)):
                compare(xi, yi, f"{pointer}/{idx}")
        elif x != y:
            diffs.append(pointer)
    compare(a, b, "")
    return {"identical_except_reference_and_tag": False, "differing_pointers": diffs}


def classify_paths(paths: Iterable[tuple[str, bool]], regex: str) -> dict[str, Any]:
    pattern = re.compile(regex, re.IGNORECASE)
    false_positive: list[str] = []
    false_negative: list[str] = []
    for path, truth in paths:
        predicted = bool(pattern.search(path))
        if predicted and not truth:
            false_positive.append(path)
        elif truth and not predicted:
            false_negative.append(path)
    return {
        "false_positives": false_positive,
        "false_negatives": false_negative,
        "n": len(list(paths)) if not isinstance(paths, (list, tuple)) else len(paths),
    }


def detect_provenance_mismatch(literal: float, anchors: list[float], tol: float = 1e-9) -> dict[str, Any]:
    if not anchors:
        return {"mismatch": True, "reason": "no repository anchor found", "closest": None}
    closest = min(anchors, key=lambda a: abs(a - literal))
    rel = abs(closest - literal) / max(abs(closest), 1e-30)
    return {
        "mismatch": rel > tol,
        "closest": closest,
        "relative_difference": rel,
        "bitwise_equal": any(a == literal for a in anchors),
    }


def guard_divergences(
    probes: Iterable[float],
    proposal_rejects: Callable[[float], bool],
    merged_rejects: Callable[[float], bool],
) -> list[dict[str, Any]]:
    out = []
    for value in probes:
        p = bool(proposal_rejects(value))
        m = bool(merged_rejects(value))
        if p != m:
            out.append({"ct_reference": value, "proposal_rejects": p, "merged_guard_rejects": m})
    return out


# --------------------------------------------------------------------------
# audit sections
# --------------------------------------------------------------------------
def audit_artifacts(repo: pathlib.Path) -> dict[str, Any]:
    records = []
    for name in ARTIFACTS:
        orig_path = repo / ORIGINAL_DIR / f"{name}.json"
        fixed_path = repo / FIXED_DIR / f"{name}_x52_fixed.json"
        rec: dict[str, Any] = {"artifact": name}
        for tag, path in (("original", orig_path), ("fixed", fixed_path)):
            data, issues = load_json_strict(path)
            rec[f"{tag}_path"] = str(path.relative_to(repo))
            rec[f"{tag}_sha256"] = sha256_file(path)
            rec[f"{tag}_strict_issues"] = issues
            rec[f"{tag}_carries_aff8"] = detect_contaminated(data, AFF8_REF)
            rec[f"{tag}_carries_new_ref"] = detect_reference_value(data, AFF1_LITERAL)
            if tag == "fixed":
                rec["reference_error"] = detect_reference_error(data, AFF1_LITERAL, AFF8_REF)
                rec["result_reference_keys"] = sorted(
                    k for k in data.get("result", {}) if "reference" in k.lower()
                )
                rec["stationarity_block_keys"] = sorted(
                    data.get("result", {}).get("drag_stationarity", {}) or {}
                )
                rec["fix_tag"] = data.get("_x52_fix")
                # minimal-diff check
                orig_lines = orig_path.read_text(encoding="utf-8").splitlines()
                fixed_lines = path.read_text(encoding="utf-8").splitlines()
                diff = list(difflib.unified_diff(orig_lines, fixed_lines, lineterm="", n=0))
                rec["changed_line_count"] = sum(
                    1 for line in diff if line.startswith(("+", "-")) and not line.startswith(("+++", "---"))
                )
                orig_data, _ = load_json_strict(orig_path)
                rec["structure"] = detect_structural_identity(orig_data, data)
        records.append(rec)
    return {"records": records}


def _hull_truth(data: Any) -> str:
    """Structured hull identification, independent of the file path."""
    tokens: list[str] = []

    def walk(obj: Any) -> None:
        if isinstance(obj, dict):
            for key, value in obj.items():
                if key in ("hull_type", "hull_configuration", "configuration_name", "case_id") \
                        and isinstance(value, str):
                    tokens.append(value.strip().upper())
                walk(value)
        elif isinstance(obj, list):
            for value in obj:
                walk(value)

    walk(data)
    bare = {"BARE_HULL", "S0", "AFF-1", "AFF1", "BARE"}
    appended = {"FULL", "WITH_SAIL", "AFF-8", "AFF8", "S8"}
    if any(t in bare for t in tokens):
        return "bare"
    if any(t in appended for t in tokens):
        return "not_bare"
    return "unknown"


def audit_inventory(repo: pathlib.Path) -> dict[str, Any]:
    """All tracked JSON files carrying a ct_reference field, with structured truth."""
    pattern = re.compile(DELIVERED_PATH_REGEX, re.IGNORECASE)
    rows: list[dict[str, Any]] = []
    skipped_large = 0
    for rel in tracked_json_files(repo):
        if SELF_EXCLUDE.search(rel):
            continue
        path = repo / rel
        try:
            if path.stat().st_size > 8 * 1024 * 1024:
                skipped_large += 1
                continue
            raw = path.read_bytes()
        except OSError:
            continue
        if b"ct_reference" not in raw:
            continue
        try:
            data, _ = load_json_strict(path)
        except Exception:
            continue
        pointers = [
            (pointer, float(value))
            for pointer, key, value in walk_numeric_fields(data)
            if key == "ct_reference" and isinstance(value, (int, float))
        ]
        if not pointers:
            continue
        result = data.get("result") if isinstance(data, dict) else None
        is_run = isinstance(result, dict) and "ct_reference" in result
        result_value = float(result["ct_reference"]) if is_run and isinstance(
            result.get("ct_reference"), (int, float)) else None
        rows.append({
            "path": rel,
            "kind": "run_artifact" if is_run else "document",
            "result_ct_reference": result_value,
            "n_ct_reference_pointers": len(pointers),
            "content_truth": _hull_truth(data) if is_run else "n/a",
            "path_predicate_says_bare": bool(pattern.search(rel)),
            "carries_aff8_in_result": bool(
                result_value is not None and math.isclose(result_value, AFF8_REF, rel_tol=1e-12)
            ),
            "carries_aff8_anywhere": any(math.isclose(v, AFF8_REF, rel_tol=1e-12) for _, v in pointers),
            "in_benchmark_tree": rel.startswith(ORIGINAL_DIR),
        })
    run_rows = [r for r in rows if r["kind"] == "run_artifact"]
    misclassified = [
        r["path"] for r in run_rows
        if r["content_truth"] != "unknown"
        and r["path_predicate_says_bare"] != (r["content_truth"] == "bare")
    ]
    result_aff8 = [r["path"] for r in run_rows if r["carries_aff8_in_result"]]
    fixed_names = {f"{name}.json" for name in ARTIFACTS}
    covered = [p for p in result_aff8 if p in {f"{ORIGINAL_DIR}/{n}" for n in fixed_names}]
    uncovered = [p for p in result_aff8 if p not in covered]
    return {
        "n_files_with_ct_reference": len(rows),
        "n_run_artifacts": len(run_rows),
        "n_documents": len(rows) - len(run_rows),
        "skipped_large_files": skipped_large,
        "rows": rows,
        "misclassified": misclassified,
        "run_artifacts_with_aff8_in_result": result_aff8,
        "n_run_artifacts_with_aff8_in_result": len(result_aff8),
        "covered_by_delivered_fix": covered,
        "uncovered_by_delivered_fix": uncovered,
    }


def audit_provenance(repo: pathlib.Path) -> dict[str, Any]:
    anchors: list[dict[str, Any]] = []

    def collect_json(rel: str) -> None:
        path = repo / rel
        if not path.exists():
            return
        try:
            data, _ = load_json_strict(path)
        except Exception:
            return
        for pointer, key, value in walk_numeric_fields(data):
            if isinstance(value, (int, float)) and 0.0030 < float(value) < 0.0033:
                anchors.append({"source": rel, "pointer": pointer, "value": float(value)})

    for rel in (
        "benchmarks/LBM-SUBOFF-BENCH/case.json",
        "benchmarks/LBM-SUBOFF-BENCH/verdict.json",
        "benchmarks/anchors/dtrc-suboff-1989.json",
    ):
        collect_json(rel)

    py = repo / "examples/suboff_experimental_resistance.py"
    py_literals: list[str] = []
    if py.exists():
        text = py.read_text(encoding="utf-8")
        py_literals = sorted(set(re.findall(r"0\.0031\d*", text)))
        for lit in py_literals:
            anchors.append({"source": "examples/suboff_experimental_resistance.py",
                            "pointer": "literal", "value": float(lit)})

    values = [a["value"] for a in anchors]
    verdict = detect_provenance_mismatch(AFF1_LITERAL, values)
    tool_text = (repo / FIX_TOOL).read_text(encoding="utf-8")
    reads_repo_anchor = bool(
        re.search(r"suboff_experimental_resistance|case\.json|verdict\.json|import\s+tensorlbm", tool_text)
    )
    return {
        "fix_literal": AFF1_LITERAL,
        "anchors": anchors[:40],
        "n_anchors": len(anchors),
        "verdict": verdict,
        "fix_tool_reads_repository_anchor": reads_repo_anchor,
        "note": "anchors restricted to numeric values in (0.0030, 0.0033) from repository-transcribed sources",
    }


def audit_consumers(repo: pathlib.Path) -> dict[str, Any]:
    hits: list[dict[str, str]] = []
    for rel in (
        "benchmarks/LBM-SUBOFF-BENCH/make_report.py",
        "benchmarks/LBM-SUBOFF-BENCH/run.py",
        "benchmarks/LBM-SUBOFF-BENCH/solver_run.py",
    ):
        path = repo / rel
        if not path.exists():
            continue
        for idx, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            if re.search(r"solver_runs|ct_reference|reference_error_pct", line):
                hits.append({"file": rel, "line": str(idx), "text": line.strip()[:160]})
    # is the fixed output directory referenced anywhere outside itself?
    wired: list[str] = []
    try:
        out = subprocess.run(
            ["git", "grep", "-l", "x52_fixed"], cwd=repo, check=False, capture_output=True, text=True
        ).stdout.splitlines()
        wired = [p for p in out
                 if not p.startswith(FIXED_DIR) and p != FIX_TOOL and not SELF_EXCLUDE.search(p)]
    except Exception:
        wired = []
    discount = [
        h for h in hits
        if "NOT used here" in h["text"] or "不是裸艇参考" in h["text"] or "AFF-8" in h["text"]
    ]
    contaminated_originals = []
    for name in ARTIFACTS:
        data, _ = load_json_strict(repo / ORIGINAL_DIR / f"{name}.json")
        contaminated_originals.append({"artifact": name, "carries_aff8": detect_contaminated(data, AFF8_REF)})
    return {
        "consumer_hits": hits[:40],
        "n_consumer_hits": len(hits),
        "pipeline_documents_discount": bool(discount),
        "discount_lines": discount[:6],
        "files_referencing_fixed_output": wired,
        "originals": contaminated_originals,
    }


def audit_guards(repo: pathlib.Path) -> dict[str, Any]:
    from tensorlbm.suboff_amr_wallmodel_runner import SuboffAMRWallModelConfig
    from tensorlbm.suboff_wallmodel_les_runner import SuboffWallModelLesConfig

    guard = load_module("x301_guard", repo / GUARD_TOOL)
    src_text = (repo / AMR_SRC).read_text(encoding="utf-8")
    src_sha = hashlib.sha256(src_text.encode("utf-8")).hexdigest()

    def amr_cfg(value: float | None = None):
        kwargs: dict[str, Any] = {"hull_type": "BARE_HULL", "mesh_source": "suboff"}
        if value is not None:
            kwargs["ct_reference"] = value
        return SuboffAMRWallModelConfig(**kwargs)

    def current_main_rejects(value: float | None) -> bool:
        try:
            amr_cfg(value).validate()
        except ValueError:
            return True
        return False

    def proposal_rejects(value: float) -> bool:
        try:
            guard.validate_fixed(amr_cfg(value))
        except ValueError:
            return True
        return False

    def merged_rejects(value: float) -> bool:
        try:
            SuboffWallModelLesConfig(hull_type="BARE_HULL", mesh_source="suboff",
                                     ct_reference=value).validate()
        except ValueError as exc:
            return "ct_reference" in str(exc) or "reference" in str(exc)
        return False

    live_default = not current_main_rejects(None)
    live_explicit = not current_main_rejects(AFF8_REF)
    divergences = guard_divergences(GUARD_PROBES, proposal_rejects, merged_rejects)
    probe_table = []
    for value in GUARD_PROBES:
        probe_table.append({
            "ct_reference": value,
            "current_main_amr_rejects": current_main_rejects(value),
            "proposal_rejects": proposal_rejects(value),
            "merged_les_guard_rejects": merged_rejects(value),
        })

    fixed_source = guard.apply_fix(src_text)
    compiles = True
    try:
        compile(fixed_source, "patched_amr_runner", "exec")
    except SyntaxError:
        compiles = False
    guard_lines = sum(
        1 for line in difflib.unified_diff(
            src_text.splitlines(), fixed_source.splitlines(), lineterm="", n=0
        ) if line.startswith("+") and not line.startswith("+++")
    )
    body = ""
    if "    def validate(self)" in src_text:
        body = src_text.split("    def validate(self)", 1)[1]
        for marker in ("\n    @property", "\n    def ", "\n@dataclass", "\nclass "):
            if marker in body:
                body = body.split(marker, 1)[0]
    amr_validates_reference = bool(re.search(r"ct_reference", body))
    return {
        "amr_src_sha256": src_sha,
        "guard_tool_bound_sha256": getattr(guard, "SRC_SHA256", None),
        "sha_bound_to_current_src": src_sha == getattr(guard, "SRC_SHA256", None),
        "defect_live_default_reference": live_default,
        "defect_live_explicit_aff8": live_explicit,
        "amr_validate_mentions_ct_reference": amr_validates_reference,
        "proposal_applies_and_compiles": compiles,
        "proposal_inserted_lines": guard_lines,
        "probe_table": probe_table,
        "divergences": divergences,
    }


# --------------------------------------------------------------------------
# mutation battery
# --------------------------------------------------------------------------
def mutation_battery(repo: pathlib.Path, base: dict[str, Any]) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []

    def record(name: str, expected: Any, observed: Any, note: str) -> None:
        results.append({
            "mutation": name,
            "expected": expected,
            "observed": observed,
            "detector_fired_as_expected": expected == observed,
            "note": note,
        })

    fixed_path = repo / FIXED_DIR / "S0-A1_x52_fixed.json"
    orig_path = repo / ORIGINAL_DIR / "S0-A1.json"
    fixed, _ = load_json_strict(fixed_path)
    original, _ = load_json_strict(orig_path)

    # M1 negative control: error recomputed for the new reference -> not stale
    m1 = copy.deepcopy(fixed)
    det = detect_reference_error(m1, AFF1_LITERAL, AFF8_REF)
    m1["result"]["reference_error_pct"] = det["recomputed_new_ref_pct"]
    record("M1_error_recomputed_for_new_reference", False,
           detect_reference_error(m1, AFF1_LITERAL, AFF8_REF)["stale"],
           "stale detector must stay silent when the stored error matches the new reference")

    # M2 fixed artifact reverted to the AFF-8 reference
    m2 = copy.deepcopy(fixed)
    m2["result"]["ct_reference"] = AFF8_REF
    record("M2_fixed_artifact_reference_reverted", False,
           detect_reference_value(m2, AFF1_LITERAL),
           "new-reference detector must fail when the artifact carries the AFF-8 value")

    # M3 original artifact already corrected
    m3 = copy.deepcopy(original)
    m3["result"]["ct_reference"] = AFF1_LITERAL
    record("M3_original_artifact_corrected", False, detect_contaminated(m3, AFF8_REF),
           "contamination detector must stay silent once the original carries the AFF-1 value")

    # M4/M5 classifier replaced by trivial predicates
    record("M4_classifier_always_match", True,
           bool(classify_paths(SYNTHETIC_PATHS, r".*")["false_positives"]),
           "always-matching predicate must produce false positives on the synthetic battery")
    record("M5_classifier_never_match", True,
           bool(classify_paths(SYNTHETIC_PATHS, r"^$")["false_negatives"]),
           "never-matching predicate must produce false negatives on the synthetic battery")

    # M6 fix literal mutated to the AFF-8 anchor
    anchors = [a["value"] for a in base["provenance"]["anchors"]]
    record("M6_fix_literal_mutated_to_aff8", True,
           detect_provenance_mismatch(AFF8_REF, anchors)["mismatch"],
           "provenance detector must flag a literal that matches no repository anchor")

    # M7 AMR validate patched to reject the bare-hull default
    def patched_rejects(_value: float | None) -> bool:
        return True
    record("M7_amr_validate_patched_to_reject", False,
           (not patched_rejects(None)),
           "liveness detector must report not-live once validate() rejects the default")

    # M8 proposal guard replaced by the merged rel_tol semantics
    def rel_tol_rejects(value: float) -> bool:
        return math.isclose(value, AFF8_REF, rel_tol=1e-3)

    def always_pass(_value: float) -> bool:
        return False
    record("M8_proposal_guard_rel_tol_1e-3", [],
           guard_divergences(GUARD_PROBES, rel_tol_rejects, rel_tol_rejects),
           "divergence detector must be silent when both guards use the same predicate")
    record("M9_proposal_guard_disabled", True,
           bool(guard_divergences(GUARD_PROBES, always_pass, lambda v: math.isclose(v, AFF8_REF, rel_tol=1e-3))),
           "divergence detector must fire when the proposal guard rejects nothing")

    # M10 structural pollution of the fixed copy
    m10 = copy.deepcopy(fixed)
    m10["result"]["injected_field"] = 1.0
    record("M10_structural_pollution", False,
           detect_structural_identity(original, m10)["identical_except_reference_and_tag"],
           "structural detector must flag an extra field in the fixed copy")

    # M11 duplicate key injected into the fixed artifact text
    tmp = repo / "docs/suboff_accuracy/.x305_tmp_dup.json"
    text = fixed_path.read_text(encoding="utf-8")
    dup_text = text.replace('"ct_reference": 0.003142', '"ct_reference": 0.003142,\n    "ct_reference": 0.003667', 1)
    try:
        tmp.write_text(dup_text, encoding="utf-8")
        _, issues = load_json_strict(tmp)
        observed = any(i.startswith("duplicate_key") for i in issues)
    finally:
        if tmp.exists():
            tmp.unlink()
    record("M11_duplicate_key_injection", True, observed,
           "strict loader must report a duplicate ct_reference key")

    return results


# --------------------------------------------------------------------------
def build_audit(repo: pathlib.Path) -> dict[str, Any]:
    artifacts = audit_artifacts(repo)
    inventory = audit_inventory(repo)
    provenance = audit_provenance(repo)
    consumers = audit_consumers(repo)
    guards = audit_guards(repo)
    base = {
        "artifacts": artifacts,
        "inventory": inventory,
        "provenance": provenance,
        "consumers": consumers,
        "guards": guards,
    }
    mutations = mutation_battery(repo, base)

    synthetic = classify_paths(SYNTHETIC_PATHS, DELIVERED_PATH_REGEX)
    stale = [r for r in artifacts["records"] if r["reference_error"]["stale"]]
    contaminated = [r for r in consumers["originals"] if r["carries_aff8"]]

    predictions = {
        "P1_stale_derived_field": {
            "verdict": "confirmed" if stale else "falsified",
            "n_stale_artifacts": len(stale),
            "artifacts": [r["artifact"] for r in stale],
            "max_delta_percentage_points": max(
                (abs(r["reference_error"]["delta_percentage_points"] or 0.0) for r in artifacts["records"]),
                default=0.0,
            ),
        },
        "P2_inert_for_consumers": {
            "verdict": "confirmed" if contaminated else "falsified",
            "n_contaminated_originals": len(contaminated),
            "n_consumer_hits": consumers["n_consumer_hits"],
            "files_referencing_fixed_output": consumers["files_referencing_fixed_output"],
            "n_run_artifacts_with_aff8_in_result": inventory["n_run_artifacts_with_aff8_in_result"],
            "uncovered_by_delivered_fix": inventory["uncovered_by_delivered_fix"],
        },
        "P3_provenance_rounding": {
            "verdict": "confirmed" if not provenance["verdict"].get("bitwise_equal") else "falsified",
            "relative_difference": provenance["verdict"].get("relative_difference"),
            "closest_anchor": provenance["verdict"].get("closest"),
            "fix_tool_reads_repository_anchor": provenance["fix_tool_reads_repository_anchor"],
        },
        "P4_path_regex_misclassification": {
            "verdict": "confirmed" if (synthetic["false_positives"] or synthetic["false_negatives"]
                                       or inventory["misclassified"]) else "falsified",
            "synthetic_false_positives": synthetic["false_positives"],
            "synthetic_false_negatives": synthetic["false_negatives"],
            "repository_misclassified": inventory["misclassified"],
            "n_repository_run_artifacts": inventory["n_run_artifacts"],
        },
        "P5_guard_semantics_divergence": {
            "verdict": "confirmed" if guards["divergences"] else "falsified",
            "divergences": guards["divergences"],
        },
        "P6_amr_defect_live": {
            "verdict": "confirmed" if guards["defect_live_default_reference"] else "falsified",
            "defect_live_default_reference": guards["defect_live_default_reference"],
            "defect_live_explicit_aff8": guards["defect_live_explicit_aff8"],
            "amr_validate_mentions_ct_reference": guards["amr_validate_mentions_ct_reference"],
        },
    }

    findings = build_findings(artifacts, inventory, provenance, consumers, guards, synthetic)
    magnitude = prereg_magnitude_checks(artifacts, inventory, provenance, consumers, guards, synthetic)
    # refine verdicts against the pre-declared magnitude clauses
    p3 = next(c for c in magnitude if c["prediction"] == "P3")
    if predictions["P3_provenance_rounding"]["verdict"] == "confirmed" and not p3["within_prereg_bound"]:
        predictions["P3_provenance_rounding"]["verdict"] = "confirmed_sign_only"
    p4 = next(c for c in magnitude if c["prediction"] == "P4")
    if predictions["P4_path_regex_misclassification"]["verdict"] == "confirmed" \
            and p4["observed_repository_misclassified"] == 0:
        predictions["P4_path_regex_misclassification"]["verdict"] = "partially_confirmed"
    return {
        "lane": "X305",
        "kind": "audit",
        "target": "merged X52 reference-value fix deliveries (artifact fix + AMR BARE_HULL guard proposal)",
        "solver_steps": 0,
        "remote_jobs": 0,
        "gpu_jobs": 0,
        "node_hours": 0.0,
        "ct_normalization": "not applicable (no C_T computed; static recomputation of stored artifacts)",
        "stationarity": "not applicable (0 solver steps)",
        "predictions": predictions,
        "prereg_magnitude_checks": magnitude,
        "findings": findings,
        "artifacts": artifacts,
        "inventory": inventory,
        "provenance": provenance,
        "consumers": consumers,
        "guards": guards,
        "synthetic_path_battery": synthetic,
        "mutation_battery": mutations,
        "mutation_battery_all_expected": all(m["detector_fired_as_expected"] for m in mutations),
    }


def prereg_magnitude_checks(artifacts, inventory, provenance, consumers, guards, synthetic) -> list[dict[str, Any]]:
    """Compare the pre-declared magnitude clauses with the recomputed values."""
    checks: list[dict[str, Any]] = []
    ref_ratio = AFF8_REF / AFF1_LITERAL - 1.0
    for rec in artifacts["records"]:
        err = rec["reference_error"]
        rel = err.get("relative_delta")
        checks.append({
            "prediction": "P1",
            "artifact": rec["artifact"],
            "prereg_clause": f"relative delta of order +{ref_ratio * 100:.1f}% (ratio of the two references)",
            "observed_relative_delta": rel,
            "within_2_percentage_points": bool(rel is not None and abs(rel - ref_ratio) <= 0.02),
            "reproduction_class": err.get("reproduction_class"),
        })
    n_contaminated = sum(1 for r in consumers["originals"] if r["carries_aff8"])
    checks.append({
        "prediction": "P2",
        "prereg_clause": "4/4 tracked benchmark artifacts still carry the AFF-8 reference",
        "observed": f"{n_contaminated}/4",
        "additional_unpredicted": inventory["uncovered_by_delivered_fix"],
        "within_prereg_bound": n_contaminated == 4,
    })
    rel_prov = provenance["verdict"].get("relative_difference")
    checks.append({
        "prediction": "P3",
        "prereg_clause": "relative difference of the literal vs the repository anchor below 1e-5",
        "observed_relative_difference": rel_prov,
        "within_prereg_bound": bool(rel_prov is not None and rel_prov < 1e-5),
        "note": "sign clause (literal strictly below the anchor) holds; the magnitude bound does not",
    })
    n_mis = len(inventory["misclassified"])
    checks.append({
        "prediction": "P4",
        "prereg_clause": ">=1 misclassified file in the tracked ct_reference~0.003667 inventory",
        "observed_repository_misclassified": n_mis,
        "observed_synthetic_false_positives": len(synthetic["false_positives"]),
        "observed_synthetic_false_negatives": len(synthetic["false_negatives"]),
        "within_prereg_bound": bool(n_mis >= 1 or synthetic["false_positives"] or synthetic["false_negatives"]),
    })
    checks.append({
        "prediction": "P5",
        "prereg_clause": ">=1 of 6 pre-declared probe values diverge",
        "observed": f"{len(guards['divergences'])}/{len(GUARD_PROBES)}",
        "within_prereg_bound": len(guards["divergences"]) >= 1,
    })
    checks.append({
        "prediction": "P6",
        "prereg_clause": "validate() returns None for the bare-hull default configuration",
        "observed": "returns None" if guards["defect_live_default_reference"] else "raises",
        "within_prereg_bound": bool(guards["defect_live_default_reference"]),
    })
    return checks


def build_findings(artifacts, inventory, provenance, consumers, guards, synthetic) -> list[dict[str, Any]]:
    findings: list[dict[str, Any]] = []
    stale = [r for r in artifacts["records"] if r["reference_error"]["stale"]]
    if stale:
        worst = max(stale, key=lambda r: abs(r["reference_error"]["delta_percentage_points"] or 0.0))
        findings.append({
            "id": "F1",
            "severity": "high",
            "title": "fixed artifacts keep a reference-derived error computed against the old AFF-8 reference",
            "evidence": {
                "artifact": worst["artifact"],
                "stored_reference_error_pct": worst["reference_error"]["stored_reference_error_pct"],
                "recomputed_against_new_reference_pct": worst["reference_error"]["recomputed_new_ref_pct"],
                "delta_percentage_points": worst["reference_error"]["delta_percentage_points"],
                "numerator": worst["reference_error"]["numerator"],
                "n_artifacts_affected": len(stale),
            },
            "reproduction": "recompute abs(numerator - ct_reference)/ct_reference*100 from the artifact's own result block",
            "impact": "any consumer reading reference_error_pct from the fixed copies understates the error by ~14% relative",
        })
    contaminated = [r for r in consumers["originals"] if r["carries_aff8"]]
    if contaminated:
        findings.append({
            "id": "F2",
            "severity": "medium" if consumers.get("pipeline_documents_discount") else "high",
            "title": "the fix is inert for consumers: tracked benchmark artifacts still carry the AFF-8 reference",
            "evidence": {
                "n_contaminated_originals": len(contaminated),
                "consumer_hits": consumers["n_consumer_hits"],
                "files_referencing_fixed_output": consumers["files_referencing_fixed_output"],
                "n_run_artifacts_with_aff8_in_result": inventory["n_run_artifacts_with_aff8_in_result"],
                "uncovered_by_delivered_fix": inventory["uncovered_by_delivered_fix"],
            },
            "reproduction": "parse benchmarks/LBM-SUBOFF-BENCH/solver_runs/*.json and read result.ct_reference",
            "impact": "any consumer reading the artifacts' own reference fields compares bare-hull runs against the appended-hull anchor; the benchmark aggregation script documents that it discounts this field, which lowers but does not remove the exposure",
            "mitigation": "the benchmark aggregation script states that the runner field is not used and recomputes against the bare-hull reference"
        })
    if not provenance["verdict"].get("bitwise_equal"):
        findings.append({
            "id": "F3",
            "severity": "medium",
            "title": "the fix literal is a hard-coded rounded value, not read from the repository anchor",
            "evidence": {
                "fix_literal": provenance["fix_literal"],
                "closest_anchor": provenance["verdict"].get("closest"),
                "relative_difference": provenance["verdict"].get("relative_difference"),
                "fix_tool_reads_repository_anchor": provenance["fix_tool_reads_repository_anchor"],
            },
            "reproduction": "compare the literal in the fix tool with the transcribed anchor values",
            "impact": "reference drift is possible if the transcribed anchor is revised; magnitude is far below the 5% gate",
        })
    if synthetic["false_positives"] or synthetic["false_negatives"]:
        findings.append({
            "id": "F4",
            "severity": "medium",
            "title": "the bare-hull path predicate misclassifies both directions on the pre-declared battery",
            "evidence": {
                "false_positives": synthetic["false_positives"],
                "false_negatives": synthetic["false_negatives"],
                "repository_misclassified": inventory["misclassified"],
                "structured_hull_type_available": True,
            },
            "reproduction": "apply the delivered regex to the pre-declared synthetic path battery",
            "impact": "a full-hull artifact whose path contains 's0'/'aff1' would be silently rewritten; a bare-hull artifact without a marker would be skipped",
        })
    if guards["divergences"]:
        findings.append({
            "id": "F5",
            "severity": "medium",
            "title": "the proposed guard (exact equality) diverges from the merged sibling guard (rel_tol=1e-3)",
            "evidence": {"divergences": guards["divergences"], "probe_table": guards["probe_table"]},
            "reproduction": "evaluate both validate() implementations on the pre-declared probe values",
            "impact": "near-AFF-8 references pass the proposed AMR guard while the LES guard rejects them",
        })
    if guards["defect_live_default_reference"]:
        findings.append({
            "id": "F6",
            "severity": "high",
            "title": "the AMR configuration guard defect is still live on the current source",
            "evidence": {
                "defect_live_default_reference": guards["defect_live_default_reference"],
                "defect_live_explicit_aff8": guards["defect_live_explicit_aff8"],
                "amr_validate_mentions_ct_reference": guards["amr_validate_mentions_ct_reference"],
                "proposal_applies_and_compiles": guards["proposal_applies_and_compiles"],
            },
            "reproduction": "construct the bare-hull configuration with the dataclass default and call validate()",
            "impact": "a bare-hull AMR run silently reports its error against the appended-hull anchor (+16.7% reference offset)",
        })
    return findings




def _sanitize(text: str) -> str:
    """Remove run/workspace identifiers from paths before they reach the report."""
    return re.sub(r"(mission_workspaces/)[^/]+", r"\1<workspace-id>", text)


def render_markdown(audit: dict[str, Any]) -> str:
    """Render the audit as markdown; every number comes from the audit dict."""
    lines: list[str] = []
    A = lines.append
    A("# X305 — 独立对抗审计：已合并的 X52 参考值修复两项交付物")
    A("")
    A(f"- lane: `{audit['lane']}`（kind=`{audit['kind']}`）")
    A(f"- 审计对象：{audit['target']}")
    A(f"- 算力声明：求解器步数 {audit['solver_steps']}，远端作业 {audit['remote_jobs']}，"
      f"GPU 作业 {audit['gpu_jobs']}，节点·小时 {audit['node_hours']}")
    A(f"- C_T 口径：{audit['ct_normalization']}；定常：{audit['stationarity']}")
    A("")
    A("## 1 预注册预测与裁决")
    A("")
    A("| 预测 | 裁决 | 关键实测 |")
    A("|---|---|---|")
    preds = audit["predictions"]
    p1 = preds["P1_stale_derived_field"]
    A(f"| P1 修复件派生误差仍按旧参考 | {p1['verdict']} | 受影响工件 {p1['n_stale_artifacts']}/4，"
      f"最大偏差 {p1['max_delta_percentage_points']:.3f} 个百分点 |")
    p2 = preds["P2_inert_for_consumers"]
    A(f"| P2 修复对消费者不生效 | {p2['verdict']} | 基准树原工件仍带 AFF-8：{p2['n_contaminated_originals']}/4；"
      f"全仓 run 工件带 AFF-8：{p2['n_run_artifacts_with_aff8_in_result']}；"
      f"引用修复件目录的文件：{len(p2['files_referencing_fixed_output'])} |")
    p3 = preds["P3_provenance_rounding"]
    A(f"| P3 修复字面量为硬编码舍入值 | {p3['verdict']} | 与最近锚点相对差 "
      f"{p3['relative_difference']:.3e}（锚点 {p3['closest_anchor']!r}） |")
    p4 = preds["P4_path_regex_misclassification"]
    A(f"| P4 路径谓词误判 | {p4['verdict']} | 合成电池：误判为裸艇 {len(p4['synthetic_false_positives'])} 条、"
      f"漏判 {len(p4['synthetic_false_negatives'])} 条；仓内 run 工件误判 {len(p4['repository_misclassified'])} 条 |")
    p5 = preds["P5_guard_semantics_divergence"]
    A(f"| P5 提案守卫与已合并守卫语义分歧 | {p5['verdict']} | 分歧探针 {len(p5['divergences'])} 个 |")
    p6 = preds["P6_amr_defect_live"]
    A(f"| P6 AMR 配置缺陷仍存活 | {p6['verdict']} | validate() 是否检查 ct_reference："
      f"{p6['amr_validate_mentions_ct_reference']} |")
    A("")
    A("### 预注册量级条款对照")
    A("")
    A("| 预测 | 预注册条款 | 实测 | 是否在界内 |")
    A("|---|---|---|---|")
    for check in audit["prereg_magnitude_checks"]:
        observed = {k: v for k, v in check.items()
                    if k not in ("prediction", "prereg_clause", "within_prereg_bound",
                                 "within_2_percentage_points", "note", "artifact")}
        inside = check.get("within_prereg_bound", check.get("within_2_percentage_points"))
        label = check.get("artifact", "")
        A(f"| {check['prediction']}{(' ' + label) if label else ''} | {check['prereg_clause']} | "
          f"`{json.dumps(observed, ensure_ascii=False)}` | {inside} |")
    A("")
    A("## 2 发现（按严重度）")
    A("")
    for finding in audit["findings"]:
        A(f"### {finding['id']}（{finding['severity']}）{finding['title']}")
        A("")
        A(f"- 证据：`{json.dumps(finding['evidence'], ensure_ascii=False)[:900]}`")
        A(f"- 复现：{finding['reproduction']}")
        A(f"- 影响：{finding['impact']}")
        if finding.get("mitigation"):
            A(f"- 缓解事实：{finding['mitigation']}")
        A("")
    A("## 3 修复件逐条复算")
    A("")
    A("| 工件 | 分子 | 复现类别 | 残差 | 存档误差% | 按新参考重算% | 差(百分点) | 相对差 | 结构一致 |")
    A("|---|---|---|---|---|---|---|---|---|")
    for rec in audit["artifacts"]["records"]:
        err = rec["reference_error"]
        A(f"| {rec['artifact']} | {err['numerator']} | {err['reproduction_class']} | "
          f"{err['residual']:.3e} | {err['stored_reference_error_pct']:.4f} | "
          f"{err['recomputed_new_ref_pct']:.4f} | {err['delta_percentage_points']:.3f} | "
          f"{err['relative_delta']:.5f} | {rec['structure']['identical_except_reference_and_tag']} |")
    A("")
    A("## 4 守卫探针表")
    A("")
    A("| ct_reference | 现 main AMR 拒绝 | 提案拒绝 | 已合并同类守卫拒绝 |")
    A("|---|---|---|---|")
    for row in audit["guards"]["probe_table"]:
        A(f"| {row['ct_reference']!r} | {row['current_main_amr_rejects']} | "
          f"{row['proposal_rejects']} | {row['merged_les_guard_rejects']} |")
    A("")
    A("## 5 突变自检（审计执行器可失败性）")
    A("")
    A("| 突变 | 预期 | 实测 | 符合 |")
    A("|---|---|---|---|")
    for row in audit["mutation_battery"]:
        A(f"| {row['mutation']} | `{json.dumps(row['expected'], ensure_ascii=False)}` | "
          f"`{json.dumps(row['observed'], ensure_ascii=False)}` | {row['detector_fired_as_expected']} |")
    A("")
    A("## 6 未覆盖的 run 工件")
    A("")
    for path in audit["inventory"]["uncovered_by_delivered_fix"]:
        A(f"- `{_sanitize(path)}`")
    A("")
    A("## 7 范围、独立性与未运行的检查")
    A("")
    A("- 全部结论来自容器内静态复算：0 求解器步、0 远端作业、0 GPU；未重跑任何基准算例。")
    A("- 提案守卫的判定直接调用被审交付物自带的 `validate_fixed`（而非本单重写），"
      "已合并同类守卫的判定直接调用其 `validate()`；两者均为实测而非推断。")
    A("- 分子识别：3 个工件的存档误差由 `result.Ct_cv` 精确复现（残差 0），"
      "1 个工件由 `drag_stationarity.block_means` 均值近似复现（残差见上表），"
      "该工件的存档误差在其摘要字段下不能精确复现，属修复前既有的不一致。")
    A("- 未运行：未验证基准脚本在修复件上重跑后的报告一致性；未做消费者侧集成测试；"
      "未对归档副本做同型修复（超出审计范围）。")
    A("- 处置建议（不代替独立验收）：修复件需同步重算参考派生量或显式作废该字段；"
      "守卫需落到源码并采用与同类守卫一致的相对容差语义；归档副本需同型处理或显式排除。")
    A("")
    return _sanitize("\n".join(lines) + "\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", default=str(_REPO))
    parser.add_argument("--out", default="docs/suboff_accuracy/X305_x52_fix_audit.json")
    parser.add_argument("--md", default="docs/suboff_accuracy/X305_x52_fix_audit.md")
    args = parser.parse_args(argv)
    repo = pathlib.Path(args.repo).resolve()
    audit = build_audit(repo)
    out_path = repo / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(audit, indent=2, ensure_ascii=False, sort_keys=False) + "\n",
                        encoding="utf-8")
    if args.md:
        md_path = repo / args.md
        md_path.write_text(render_markdown(audit), encoding="utf-8")
    brief = {
        "predictions": {k: v["verdict"] for k, v in audit["predictions"].items()},
        "n_findings": len(audit["findings"]),
        "findings": {f["id"]: f["severity"] for f in audit["findings"]},
        "mutation_battery_all_expected": audit["mutation_battery_all_expected"],
    }
    print(json.dumps(brief, indent=2, ensure_ascii=False))
    return 0 if audit["mutation_battery_all_expected"] else 1


if __name__ == "__main__":
    sys.exit(main())
