#!/usr/bin/env python3
"""X115 - stationarity-aware admissibility gate for SUBOFF sensitivities.

The gate replays the archived X56 dense force histories without running a
solver.  It reconstructs C_T from the recorded inflow and wetted area, checks
the archived normalization, and applies the X92 strict stationarity contract
to every base and perturbed run.  A sensitivity is admissible only when its
base, plus, and minus runs are all stationary; a ranking is admissible only
when all of its component sensitivities are admissible.

Valid but non-stationary evidence is WITHHELD, not an error.  Malformed or
inconsistent evidence fails closed.  Twelve predeclared mutations exercise
the failure paths.

Usage:
    PYTHONPATH=$PWD/src python3 tools/suboff_accuracy/x115_sensitivity_admissibility.py
    PYTHONPATH=$PWD/src python3 tools/suboff_accuracy/x115_sensitivity_admissibility.py --check
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import math
import time
from pathlib import Path
from typing import Any, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
X92_PATH = Path(__file__).with_name("x92_stationarity_contract_audit.py")
DEFAULT_SOURCE = REPO_ROOT / "docs" / "suboff_accuracy" / "X56_sensitivity_robustness.json"
DEFAULT_OUT = REPO_ROOT / "docs" / "suboff_accuracy" / "X115_sensitivity_admissibility.json"
DEFAULT_MD = REPO_ROOT / "docs" / "suboff_accuracy" / "X115_sensitivity_admissibility.md"

SCHEMA = "suboff-accuracy/x115-sensitivity-admissibility/v1"
SOURCE_SCHEMA = "suboff-acc/x56-sensitivity-robustness/v1"
PARAMS = (
    "u_in",
    "re",
    "eps",
    "r_over_l",
    "l_over_d_mult",
    "nose_len_mult",
    "stern_len_mult",
)
WINDOWS = ("last1", "tail20", "tail50")
LENGTHS = (12, 20)
H_VALUES = (0.01, 0.05, 0.1)
REL_TOL = 1.0e-12
MUTATIONS = (
    "flip_base_stationary_flag",
    "flip_perturbation_stationary_flag",
    "zero_ci95_metadata",
    "forge_warmup_metadata",
    "truncate_force_history",
    "nonfinite_force",
    "negative_force",
    "inconsistent_ct_scale",
    "wrong_area",
    "duplicate_elasticity",
    "missing_elasticity",
    "swap_ranking",
)


class GateError(ValueError):
    """Raised when evidence is malformed or internally inconsistent."""


def _load_x92() -> Any:
    spec = importlib.util.spec_from_file_location("_x115_x92_gate", X92_PATH)
    if spec is None or spec.loader is None:
        raise ImportError("cannot load the X92 stationarity gate")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


X92 = _load_x92()


def _display_path(path: Path) -> str:
    try:
        return path.relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return path.name


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _finite_float(value: Any, name: str) -> float:
    if isinstance(value, bool):
        raise GateError(f"{name} must be a finite number, not bool")
    try:
        out = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise GateError(f"{name} must be a finite number") from exc
    if not math.isfinite(out):
        raise GateError(f"{name} must be finite")
    return out


def _positive_float(value: Any, name: str) -> float:
    out = _finite_float(value, name)
    if out <= 0.0:
        raise GateError(f"{name} must be positive")
    return out


def _relative_difference(value: float, reference: float) -> float:
    return abs(value - reference) / max(abs(reference), 1.0e-300)


def _window_mean(values: Sequence[float], window: str) -> float:
    if not values:
        raise GateError("cannot average an empty history")
    if window == "last1":
        count = 1
    elif window == "tail20":
        count = max(1, len(values) // 5)
    elif window == "tail50":
        count = max(1, len(values) // 2)
    else:
        raise GateError(f"unknown window: {window}")
    return math.fsum(values[-count:]) / count


def _run_tag(length: int, param: str, h_rel: float, sign: int) -> str:
    return f"L{length}_{param}_h{h_rel:g}_s{sign:+d}_r0"


def load_source(path: Path = DEFAULT_SOURCE) -> dict[str, Any]:
    """Load X56 evidence and enforce the frozen audit contract."""
    try:
        source = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise GateError("cannot read X56 source JSON") from exc
    if not isinstance(source, dict) or source.get("schema") != SOURCE_SCHEMA:
        raise GateError("unexpected source schema")
    design = source.get("design")
    if not isinstance(design, dict):
        raise GateError("source design must be an object")
    expected = {
        "lengths_lu": list(LENGTHS),
        "h_rel": list(H_VALUES),
        "windows": list(WINDOWS),
        "params": list(PARAMS),
    }
    for key, value in expected.items():
        if design.get(key) != value:
            raise GateError(f"source design {key} differs from the X115 contract")
    if design.get("steps") != 60:
        raise GateError("source design steps must be 60")
    if not isinstance(source.get("runs"), dict) or len(source["runs"]) != 100:
        raise GateError("source must contain exactly 100 runs")
    return source


def _reconstruct_run(run: dict[str, Any], expected_steps: int) -> dict[str, Any]:
    if not isinstance(run, dict):
        raise GateError("run record must be an object")
    tag = str(run.get("tag", "<missing>"))
    steps = run.get("steps")
    if isinstance(steps, bool) or not isinstance(steps, int) or steps != expected_steps:
        raise GateError(f"{tag}: steps must equal {expected_steps}")
    history = run.get("fx_history")
    if not isinstance(history, list) or len(history) != expected_steps:
        raise GateError(f"{tag}: fx_history must contain {expected_steps} dense rows")
    fx_values: list[float] = []
    for expected_step, row in enumerate(history, start=1):
        if not isinstance(row, (list, tuple)) or len(row) != 2:
            raise GateError(f"{tag}: fx_history rows must be [step, fx]")
        step = _finite_float(row[0], f"{tag}.step")
        if step != expected_step:
            raise GateError(f"{tag}: fx_history steps must be dense and one-based")
        fx_values.append(_positive_float(row[1], f"{tag}.fx"))
    u_in = _positive_float(run.get("u_in"), f"{tag}.u_in")
    area = _positive_float(run.get("area_lu2"), f"{tag}.area_lu2")
    scale = 0.5 * u_in * u_in * area
    ct_values = [value / scale for value in fx_values]
    fx_means = run.get("fx_window_means")
    ct_means = run.get("ct_window_means")
    if not isinstance(fx_means, dict) or not isinstance(ct_means, dict):
        raise GateError(f"{tag}: archived window means are missing")
    max_fx_rel = 0.0
    max_ct_rel = 0.0
    max_scale_rel = 0.0
    for window in WINDOWS:
        computed_fx = _window_mean(fx_values, window)
        computed_ct = _window_mean(ct_values, window)
        archived_fx = _positive_float(fx_means.get(window), f"{tag}.fx.{window}")
        archived_ct = _positive_float(ct_means.get(window), f"{tag}.ct.{window}")
        max_fx_rel = max(max_fx_rel, _relative_difference(computed_fx, archived_fx))
        max_ct_rel = max(max_ct_rel, _relative_difference(computed_ct, archived_ct))
        max_scale_rel = max(max_scale_rel, _relative_difference(archived_fx / archived_ct, scale))
    if max_fx_rel > REL_TOL or max_ct_rel > REL_TOL or max_scale_rel > REL_TOL:
        raise GateError(
            f"{tag}: normalization/lineage mismatch "
            f"fx={max_fx_rel:.3e} ct={max_ct_rel:.3e} scale={max_scale_rel:.3e}"
        )
    return {
        "tag": tag,
        "ct_history": ct_values,
        "scale": scale,
        "max_fx_relative_difference": max_fx_rel,
        "max_ct_relative_difference": max_ct_rel,
        "max_scale_relative_difference": max_scale_rel,
    }


def _assess_run(run: dict[str, Any], expected_steps: int) -> dict[str, Any]:
    reconstructed = _reconstruct_run(run, expected_steps)
    archived = run.get("stationarity")
    if not isinstance(archived, dict):
        raise GateError(f"{reconstructed['tag']}: stationarity metadata is missing")
    warmup = archived.get("warmup_steps")
    if isinstance(warmup, bool) or not isinstance(warmup, int):
        raise GateError(f"{reconstructed['tag']}: warmup_steps must be an integer")
    ftt = _positive_float(archived.get("flow_through_steps"), f"{reconstructed['tag']}.flow_through_steps")
    try:
        assessed = X92.assess_stationarity_x92(
            reconstructed["ct_history"],
            total_steps=expected_steps,
            warmup_steps=warmup,
            flow_through_steps=ftt,
        )
    except (TypeError, ValueError, ArithmeticError) as exc:
        raise GateError(f"{reconstructed['tag']}: stationarity assessment failed: {exc}") from exc
    comparisons = {
        "stationary": assessed["stationary"],
        "warmup_steps": assessed["warmup_steps"],
        "flow_through_steps": assessed["flow_through_steps"],
        "warmup_ftt": assessed["warmup_ftt"],
        "window_fraction": assessed["window_fraction"],
        "n_post_warmup_samples": assessed["n_post_warmup_samples"],
        "half_mean_drift_pct": assessed["half_mean_drift_pct"],
        "ci95_pct_ftt_blocks": assessed["ci95_pct_ftt_blocks"],
        "post_warmup_mean": assessed["post_warmup_mean"],
        "precondition_warmup_ge_2ftt": assessed["precondition_warmup_ge_2ftt"],
        "precondition_window_ge_20pct": assessed["precondition_window_ge_20pct"],
        "item2_split_half_le_2pct_and_trend_le_1pct": assessed["item2_split_half_le_2pct_and_trend_le_1pct"],
        "item3_ci95_ftt_le_1pct": assessed["item3_ci95_ftt_le_1pct"],
    }
    for key, recomputed in comparisons.items():
        archived_value = archived.get(key)
        if isinstance(recomputed, bool):
            if not isinstance(archived_value, bool) or archived_value != recomputed:
                raise GateError(f"{reconstructed['tag']}: archived {key} differs from recomputation")
        elif recomputed is None:
            if archived_value is not None:
                raise GateError(f"{reconstructed['tag']}: archived {key} must be null")
        else:
            archived_number = _finite_float(archived_value, f"{reconstructed['tag']}.{key}")
            if _relative_difference(archived_number, float(recomputed)) > REL_TOL:
                raise GateError(f"{reconstructed['tag']}: archived {key} differs from recomputation")
    archived_trend = _finite_float(archived.get("trend_pct"), f"{reconstructed['tag']}.trend_pct")
    if _relative_difference(archived_trend, float(assessed["trend_pct_x86_half_window"])) > REL_TOL:
        raise GateError(f"{reconstructed['tag']}: archived half-window trend differs from recomputation")
    return {
        "tag": reconstructed["tag"],
        "stationary": bool(assessed["stationary"]),
        "stationarity_verdict": assessed["stationarity_verdict"],
        "warmup_steps": assessed["warmup_steps"],
        "flow_through_steps": assessed["flow_through_steps"],
        "half_mean_drift_pct": assessed["half_mean_drift_pct"],
        "trend_pct_full_window": assessed["trend_pct"],
        "trend_pct_archived_half_window": assessed["trend_pct_x86_half_window"],
        "ci95_pct_ftt_blocks": assessed["ci95_pct_ftt_blocks"],
        "reasons": list(assessed["reasons"]),
        "max_fx_relative_difference": reconstructed["max_fx_relative_difference"],
        "max_ct_relative_difference": reconstructed["max_ct_relative_difference"],
        "max_scale_relative_difference": reconstructed["max_scale_relative_difference"],
    }


def _elasticity(ct_plus: float, ct_minus: float, ct_base: float, h_rel: float) -> dict[str, float]:
    ct_plus = _positive_float(ct_plus, "ct_plus")
    ct_minus = _positive_float(ct_minus, "ct_minus")
    ct_base = _positive_float(ct_base, "ct_base")
    h_rel = _finite_float(h_rel, "h_rel")
    if not 0.0 < h_rel < 1.0:
        raise GateError("h_rel must lie in (0, 1)")
    return {
        "log_central": (math.log(ct_plus) - math.log(ct_minus)) / (2.0 * h_rel),
        "linear_central": (ct_plus - ct_minus) / (2.0 * h_rel * ct_base),
        "one_sided_plus": (ct_plus / ct_base - 1.0) / h_rel,
        "one_sided_minus": (ct_minus / ct_base - 1.0) / (-h_rel),
    }


def assess_source(source: dict[str, Any]) -> dict[str, Any]:
    """Recompute stationarity, elasticity lineage, and ranking admissibility."""
    if not isinstance(source, dict) or source.get("schema") != SOURCE_SCHEMA:
        raise GateError("unexpected source schema")
    design = source["design"]
    steps = int(design["steps"])
    runs = source["runs"]
    assessed_runs = {tag: _assess_run(runs[tag], steps) for tag in sorted(runs)}
    published = source.get("elasticities")
    if not isinstance(published, list):
        raise GateError("source elasticities must be a list")
    expected_keys = {
        (length, param, h_rel, window)
        for length in LENGTHS
        for param in PARAMS
        for h_rel in H_VALUES
        for window in WINDOWS
    }
    seen: set[tuple[int, str, float, str]] = set()
    elasticities: list[dict[str, Any]] = []
    max_elasticity_rel = 0.0
    for raw in published:
        try:
            length = int(raw["length_lu"])
            param = str(raw["param"])
            h_rel = float(raw["h_rel"])
            window = str(raw["window"])
        except (KeyError, TypeError, ValueError) as exc:
            raise GateError("malformed elasticity row") from exc
        key = (length, param, h_rel, window)
        if key not in expected_keys or key in seen:
            raise GateError(f"unexpected or duplicate elasticity key: {key}")
        seen.add(key)
        base_tag = f"L{length}_base_start"
        plus_tag = _run_tag(length, param, h_rel, 1)
        minus_tag = _run_tag(length, param, h_rel, -1)
        component_tags = (base_tag, plus_tag, minus_tag)
        if any(tag not in runs for tag in component_tags):
            raise GateError(f"missing component run for {key}")
        ct_base = _positive_float(runs[base_tag]["ct_window_means"].get(window), "ct_base")
        ct_plus = _positive_float(runs[plus_tag]["ct_window_means"].get(window), "ct_plus")
        ct_minus = _positive_float(runs[minus_tag]["ct_window_means"].get(window), "ct_minus")
        values = _elasticity(ct_plus, ct_minus, ct_base, h_rel)
        for metric, value in values.items():
            archived = _finite_float(raw.get(metric), f"published.{metric}")
            max_elasticity_rel = max(max_elasticity_rel, _relative_difference(archived, value))
        if max_elasticity_rel > REL_TOL:
            raise GateError(f"published elasticity lineage mismatch: {max_elasticity_rel:.3e}")
        component_stationarity = {tag: assessed_runs[tag]["stationary"] for tag in component_tags}
        admissible = all(component_stationarity.values())
        elasticities.append(
            {
                "length_lu": length,
                "param": param,
                "h_rel": h_rel,
                "window": window,
                "component_tags": list(component_tags),
                "component_stationarity": component_stationarity,
                "status": "ADMISSIBLE" if admissible else "WITHHELD",
                "reasons": [] if admissible else [f"nonstationary:{tag}" for tag, ok in component_stationarity.items() if not ok],
                "log_central": values["log_central"],
            }
        )
    if seen != expected_keys:
        raise GateError(f"missing elasticity rows: {sorted(expected_keys - seen)}")
    elasticity_by_key = {
        (row["length_lu"], row["param"], row["h_rel"], row["window"]): row for row in elasticities
    }
    ranking_summary = source.get("ranking_summary")
    if not isinstance(ranking_summary, dict) or not isinstance(ranking_summary.get("rows"), list):
        raise GateError("source ranking_summary rows are missing")
    ranking_rows = ranking_summary["rows"]
    expected_ranking_keys = {(length, window, h_rel) for length in LENGTHS for window in WINDOWS for h_rel in H_VALUES}
    seen_rankings: set[tuple[int, str, float]] = set()
    rankings: list[dict[str, Any]] = []
    for raw in ranking_rows:
        try:
            length = int(raw["length_lu"])
            window = str(raw["window"])
            h_rel = float(raw["h_rel"])
        except (KeyError, TypeError, ValueError) as exc:
            raise GateError("malformed ranking row") from exc
        key = (length, window, h_rel)
        if key not in expected_ranking_keys or key in seen_rankings:
            raise GateError(f"unexpected or duplicate ranking key: {key}")
        seen_rankings.add(key)
        component_rows = [elasticity_by_key[(length, param, h_rel, window)] for param in PARAMS]
        recomputed_order = [
            row["param"]
            for row in sorted(component_rows, key=lambda item: (-abs(item["log_central"]), item["param"]))
        ]
        published_order = raw.get("ranking")
        if published_order != recomputed_order:
            raise GateError(f"published ranking order differs from recomputation for {key}")
        eps_rank = recomputed_order.index("eps") + 1
        if raw.get("eps_rank") != eps_rank:
            raise GateError(f"published eps rank differs from recomputation for {key}")
        admissible = all(row["status"] == "ADMISSIBLE" for row in component_rows)
        rankings.append(
            {
                "length_lu": length,
                "window": window,
                "h_rel": h_rel,
                "ranking": recomputed_order,
                "eps_rank": eps_rank,
                "status": "ADMISSIBLE" if admissible else "WITHHELD",
                "reasons": [] if admissible else ["one_or_more_component_sensitivities_withheld"],
            }
        )
    if seen_rankings != expected_ranking_keys:
        raise GateError(f"missing ranking rows: {sorted(expected_ranking_keys - seen_rankings)}")
    if ranking_summary.get("combinations") != len(rankings):
        raise GateError("ranking combination count differs from recomputation")
    eps_first = sum(row["eps_rank"] == 1 for row in rankings)
    if ranking_summary.get("eps_first_count") != eps_first:
        raise GateError("ranking eps-first count differs from recomputation")
    return {
        "runs": assessed_runs,
        "elasticities": elasticities,
        "rankings": rankings,
        "max_elasticity_relative_difference": max_elasticity_rel,
    }


def mutate_source(source: dict[str, Any], name: str) -> dict[str, Any]:
    """Apply one predeclared evidence mutation to a deep copy."""
    if name not in MUTATIONS:
        raise GateError(f"unknown mutation: {name}")
    mutated = copy.deepcopy(source)
    runs = mutated["runs"]
    base = runs["L12_base_start"]
    if name == "flip_base_stationary_flag":
        base["stationarity"]["stationary"] = True
        base["stationarity"]["stationarity_verdict"] = "stationary"
    elif name == "flip_perturbation_stationary_flag":
        tag = next(tag for tag in runs if tag != "L12_base_start")
        runs[tag]["stationarity"]["stationary"] = True
        runs[tag]["stationarity"]["stationarity_verdict"] = "stationary"
    elif name == "zero_ci95_metadata":
        base["stationarity"]["ci95_pct_ftt_blocks"] = 0.0
        base["stationarity"]["item3_ci95_ftt_le_1pct"] = True
    elif name == "forge_warmup_metadata":
        base["stationarity"]["warmup_steps"] = 2400
        base["stationarity"]["warmup_ftt"] = 2.0
        base["stationarity"]["precondition_warmup_ge_2ftt"] = True
    elif name == "truncate_force_history":
        base["fx_history"].pop()
    elif name == "nonfinite_force":
        base["fx_history"][-1][1] = float("nan")
    elif name == "negative_force":
        base["fx_history"][0][1] = -1.0
    elif name == "inconsistent_ct_scale":
        base["ct_window_means"]["tail20"] *= 1.01
    elif name == "wrong_area":
        base["area_lu2"] *= 1.01
    elif name == "duplicate_elasticity":
        mutated["elasticities"].append(copy.deepcopy(mutated["elasticities"][0]))
    elif name == "missing_elasticity":
        mutated["elasticities"].pop()
    elif name == "swap_ranking":
        row = mutated["ranking_summary"]["rows"][0]
        row["ranking"][0], row["ranking"][1] = row["ranking"][1], row["ranking"][0]
    return mutated


def audit_mutations(source: dict[str, Any]) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    for name in MUTATIONS:
        try:
            assess_source(mutate_source(source, name))
        except GateError as exc:
            results.append({"mutation": name, "rejected": True, "error": str(exc)})
        else:
            results.append({"mutation": name, "rejected": False, "error": None})
    return results


def build_evidence(source_path: Path = DEFAULT_SOURCE) -> dict[str, Any]:
    started = time.perf_counter()
    source = load_source(source_path)
    assessed = assess_source(source)
    mutations = audit_mutations(source)
    nonstationary = sum(not row["stationary"] for row in assessed["runs"].values())
    withheld = sum(row["status"] == "WITHHELD" for row in assessed["elasticities"])
    withheld_rankings = sum(row["status"] == "WITHHELD" for row in assessed["rankings"])
    rejected = sum(row["rejected"] for row in mutations)
    checks = {
        "H1_all_100_runs_nonstationary": nonstationary == 100,
        "H2_all_126_elasticities_withheld": withheld == 126,
        "H3_all_18_rankings_withheld": withheld_rankings == 18,
        "H4_all_12_mutations_rejected": rejected == 12,
    }
    return {
        "schema": SCHEMA,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "source": {
            "path": _display_path(source_path),
            "sha256": _sha256_file(source_path),
            "run_count": len(assessed["runs"]),
        },
        "method": {
            "stationarity_gate": "X92 frozen protocol plus full-window trend",
            "ct_normalization": "fx/(0.5*rho0*u_in^2*variant_wetted_area), rho0=1",
            "elasticity_admissibility": "base, plus, and minus runs must all be stationary",
            "ranking_admissibility": "all seven component sensitivities must be admissible",
            "valid_nonstationary_disposition": "WITHHELD",
            "malformed_evidence_disposition": "GateError",
            "solver_steps": 0,
            "remote_jobs": 0,
            "gpu_jobs": 0,
        },
        "summary": {
            "run_count": len(assessed["runs"]),
            "nonstationary_run_count": nonstationary,
            "stationary_run_count": len(assessed["runs"]) - nonstationary,
            "elasticity_count": len(assessed["elasticities"]),
            "admissible_elasticity_count": len(assessed["elasticities"]) - withheld,
            "withheld_elasticity_count": withheld,
            "ranking_count": len(assessed["rankings"]),
            "admissible_ranking_count": len(assessed["rankings"]) - withheld_rankings,
            "withheld_ranking_count": withheld_rankings,
            "mutation_count": len(mutations),
            "mutation_rejected_count": rejected,
            "max_elasticity_relative_difference": assessed["max_elasticity_relative_difference"],
            "max_run_fx_relative_difference": max(row["max_fx_relative_difference"] for row in assessed["runs"].values()),
            "max_run_ct_relative_difference": max(row["max_ct_relative_difference"] for row in assessed["runs"].values()),
            "max_run_scale_relative_difference": max(row["max_scale_relative_difference"] for row in assessed["runs"].values()),
        },
        "hypothesis_checks": checks,
        "claim_acceptance_met": all(checks.values()),
        "runs": assessed["runs"],
        "elasticities": assessed["elasticities"],
        "rankings": assessed["rankings"],
        "mutations": mutations,
        "scope": {
            "physical_C_T_claim": False,
            "experimental_anchor_comparison": False,
            "note": "Static admissibility audit of archived non-stationary micro-runs; no solver step or remote job.",
        },
        "wall_s": time.perf_counter() - started,
    }


def _fmt(value: Any, digits: int = 6) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, bool):
        return "yes" if value else "no"
    return f"{float(value):.{digits}g}"


def render_markdown(evidence: dict[str, Any]) -> str:
    summary = evidence["summary"]
    checks = evidence["hypothesis_checks"]
    lines = [
        "# X115 - stationarity-aware SUBOFF sensitivity admissibility audit",
        "",
        "## Scope and method",
        "",
        f"- Replayed **{summary['run_count']}** archived X56 runs and independently reconstructed every C_T history from raw force, inflow, and wetted area.",
        "- Applied the X92 strict stationarity contract, including the full-window trend correction, to every run.",
        "- Required base/plus/minus stationarity for each of the 126 elasticities and all seven component elasticities for each of the 18 rankings.",
        "- Valid non-stationary evidence is WITHHELD; malformed or inconsistent evidence raises a gate error.",
        "- No solver step, remote job, or GPU job was used.",
        "",
        "## Results",
        "",
        "| Check | Result | Key number |",
        "|---|---|---:|",
        f"| H1 all runs non-stationary | {_fmt(checks['H1_all_100_runs_nonstationary'])} | {summary['nonstationary_run_count']}/{summary['run_count']} |",
        f"| H2 all elasticities withheld | {_fmt(checks['H2_all_126_elasticities_withheld'])} | {summary['withheld_elasticity_count']}/{summary['elasticity_count']} |",
        f"| H3 all rankings withheld | {_fmt(checks['H3_all_18_rankings_withheld'])} | {summary['withheld_ranking_count']}/{summary['ranking_count']} |",
        f"| H4 all mutations rejected | {_fmt(checks['H4_all_12_mutations_rejected'])} | {summary['mutation_rejected_count']}/{summary['mutation_count']} |",
        "",
        "## Independent lineage checks",
        "",
        f"- Maximum elasticity relative difference: **{summary['max_elasticity_relative_difference']:.3e}**.",
        f"- Maximum raw-force window relative difference: **{summary['max_run_fx_relative_difference']:.3e}**.",
        f"- Maximum reconstructed C_T window relative difference: **{summary['max_run_ct_relative_difference']:.3e}**.",
        f"- Maximum normalization-scale relative difference: **{summary['max_run_scale_relative_difference']:.3e}**.",
        "",
        "## Mutation results",
        "",
        "| Mutation | Rejected | Evidence |",
        "|---|---:|---|",
    ]
    for row in evidence["mutations"]:
        lines.append(f"| {row['mutation']} | {_fmt(row['rejected'])} | {row['error'] or 'accepted'} |")
    lines.extend(
        [
            "",
            "## Interpretation and limits",
            "",
            "- The archived X56 ranking is numerically reproducible but physically inadmissible under the frozen stationarity protocol because every component run is a start-up transient.",
            "- WITHHELD is the correct disposition for valid non-stationary evidence; it is not a solver failure and does not falsify the numerical elasticity calculation.",
            "- This audit does not compute a valid SUBOFF C_T, does not compare with the experimental anchor, and does not identify a physically optimal parameter.",
            "- Independent review remains pending.",
            "",
            "## Reproduction",
            "",
            "```bash",
            "PYTHONPATH=$PWD/src python3 tools/suboff_accuracy/x115_sensitivity_admissibility.py --out docs/suboff_accuracy/X115_sensitivity_admissibility.json --md docs/suboff_accuracy/X115_sensitivity_admissibility.md",
            "PYTHONPATH=$PWD/src python3 tools/suboff_accuracy/x115_sensitivity_admissibility.py --check",
            "PYTHONPATH=$PWD/src pytest -q tools/suboff_accuracy/x115_test_sensitivity_admissibility.py",
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def _stable_payload(evidence: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in evidence.items() if key not in {"generated_at", "wall_s"}}


def check_evidence(evidence_path: Path = DEFAULT_OUT, source_path: Path = DEFAULT_SOURCE) -> dict[str, Any]:
    saved = json.loads(evidence_path.read_text(encoding="utf-8"))
    recomputed = build_evidence(source_path)
    problems: list[str] = []
    if saved.get("schema") != SCHEMA:
        problems.append("schema")
    saved_stable = _stable_payload(saved)
    recomputed_stable = _stable_payload(recomputed)
    if saved_stable != recomputed_stable:
        for key in sorted(set(saved_stable) | set(recomputed_stable)):
            if saved_stable.get(key) != recomputed_stable.get(key):
                problems.append(key)
    return {
        "pass": not problems,
        "problems": problems,
        "saved_source_sha256": saved.get("source", {}).get("sha256"),
        "recomputed_source_sha256": recomputed["source"]["sha256"],
        "hypothesis_checks": recomputed["hypothesis_checks"],
        "claim_acceptance_met": recomputed["claim_acceptance_met"],
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--md", type=Path, default=DEFAULT_MD)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    if args.check:
        result = check_evidence(args.out, args.source)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0 if result["pass"] and result["claim_acceptance_met"] else 1
    evidence = build_evidence(args.source)
    args.out.write_text(json.dumps(evidence, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    args.md.write_text(render_markdown(evidence), encoding="utf-8")
    print(
        json.dumps(
            {
                "out": _display_path(args.out),
                "md": _display_path(args.md),
                "summary": evidence["summary"],
                "hypothesis_checks": evidence["hypothesis_checks"],
                "claim_acceptance_met": evidence["claim_acceptance_met"],
                "wall_s": evidence["wall_s"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0 if evidence["claim_acceptance_met"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
